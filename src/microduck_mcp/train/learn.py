"""`duck learn`: one call that teaches the duck a new behavior.

train.py launches a run and reads it; judge.py watches its clips; the sim
hot-swaps an ONNX. Each is a tool an agent can drive by hand, and the hand-
offs between them are where a loop like this goes wrong: a long run
launched without a smoke test, the wrong checkpoint exported, an export
nobody shape-checked, a 65-D policy swapped into a 61-D sim. This module is
the job that chains them, so the hand-offs are code:

    validate -> smoke -> train -> pick -> export -> check -> evaluate
             -> report -> deploy

The first seven run on the GPU box as one resumable driver in tmux
(learn_box.py says how, and why the box never needs wandb credentials).
The last two run here, because the judge's key and the sim live here.

## The job directory, twice

Every job has a directory on the box, `~/duck-runs/<job>/`, which the
driver writes and is the record of what happened there, and a mirror here,
`~/.microduck/learn/<job>/` (or `$DUCK_LEARN_HOME/<job>/`), holding
`job.json` — the spec, every stage's timestamps and outcome, the facts the
box reported — plus whatever was pulled back: the ONNX, the metrics table,
the bench report, the clip, `report.json`. The local job.json is pushed back
to the box at each local transition, so either side can reconstruct the
other; if the mirror is lost, `status` rebuilds it from the box.

## Nothing blocks

`start` returns once tmux is running. `status` is one ssh read of the
driver's files: stage, progress, rsl_rl's own ETA, the last metrics, and
`next` — what to call next. When the box side is done, `report` pulls the
artifacts, has Gemini judge the clip if a key is set, writes report.json,
and deploys if asked. `resume` re-runs the driver after a failure or a
stop (finished stages are skipped; training continues from the newest
checkpoint) or finishes the local stages. `duck learn start --wait` is the
blocking convenience for a human at a terminal.

## Deploy is honest about layouts

Policies come in two observation layouts: legacy 61-D obs -> 14 actions,
and since 2026-12 the mouth family, 65 -> 15 ("mouth-v1"; microduck_rl's
layout.py). The harness sim's PolicyInference (microduck_rl's
infer_policy.py) fixes its joint count and observation builder at boot from
the policies it loaded — the stock set is legacy — and the sim's swap only
checks a new file's obs width against the incumbent in that role. So a
fresh 65 -> 15 policy cannot go into a sim running legacy brains: the swap
would be refused, and into an EMPTY role it would not even be checked and
would fail on the next inference. The deploy stage therefore reads the
layout off the ONNX's own input and output shapes, compares it with what
the running sim reports, and swaps only into a loaded role of the same
width. Otherwise it says so, and the robot-ready artifact (publish
--dry-run's policy.onnx + manifest.json) and the exact `robotctl` commands
are in the report — prepared, never run.
"""

import json
import os
import re
import shutil
import time
from datetime import datetime

from . import learn_box, train
from .executor import Executor, ExecutorError, SshExecutor

STAGES = ("validate", "smoke", "train", "pick", "export", "check",
          "evaluate", "report", "deploy")
BOX_STAGES = STAGES[:7]
LOCAL_STAGES = STAGES[7:]

# "Simple episodic tricks ≈ 1000 iters at 4096 envs" (microduck_rl's
# AGENTS.md). The job ALWAYS passes an explicit budget: a task's own
# max_iterations is 6,000-50,000, which is not a default anyone means.
DEFAULT_ITERATIONS = 1000

DEPLOYS = ("none", "sim", "robot")
EVAL_STEPS = ("bench", "render", "clip", "judge")

# The sim daemon's policy roles (sim/server.py: POLICY_SESSION_ATTRS +
# BEHAVIOR_ROLES), mirrored so a client never imports MuJoCo to validate
# an argument; tests/train/test_learn.py pins the two together.
SIM_ROLES = ("walking", "standing", "sitstand", "ground_pick", "kick_left",
             "kick_right", "roulade")

# The two policy layouts (microduck_rl layout.py / publish/manifest.py).
LAYOUTS = {(65, 15): "mouth-v1", (61, 14): "legacy-61"}

# What a task family maps to, where something in microduck_rl or the sim
# already speaks for it. A family not listed gets no bench, no render and
# no default sim role — the job evaluates it from its training clip and
# asks for --role before a sim deploy. `slot` is the robot daemon's slot
# (publish's SLOTS); durations are not guessed here (see Spec.duration_s).
FAMILIES = {
    "VelStand": dict(role="walking", slot="walk", kind="perpetual",
                     bench=["scripts/velstand_bench.py"],
                     render="velstand"),
    "Velocity": dict(role="walking", slot="walk", kind="perpetual"),
    "SitStand": dict(role="sitstand", slot="sitstand", kind="perpetual",
                     bench=["scripts/sitstand_bench.py"],
                     render="sitstand"),
    "BallKick": dict(role="kick_right", slot="kick_right", kind="episodic",
                     bench=["scripts/kick_bench.py", "--foot", "right"],
                     render="kick-right"),
    "BallKickLeft": dict(role="kick_left", slot="kick_left",
                         kind="episodic",
                         bench=["scripts/kick_bench.py", "--foot", "left"],
                         render="kick-left"),
    "GroundPick": dict(role="ground_pick", slot="ground_pick",
                       kind="episodic"),
    "Roulade": dict(role="roulade", slot="roulade", kind="episodic"),
}

# publish refuses an episodic manifest without a length. The check stage
# only needs SOME value to run publish's shape gate and smoke run; 4 s is
# publish's own example. The report flags it as assumed, so nobody
# publishes a kick that the daemon cuts off at the wrong moment.
DEFAULT_EPISODIC_S = 4.0

POLL_S = 60.0


class LearnError(train.TrainError):
    """A refusal or a dead end the agent should read and act on."""


# --------------------------------------------------------------------------
# Names, families, places
# --------------------------------------------------------------------------

def family_of(task_id: str) -> str:
    """`Mjlab-VelStand-Flat-Backlash-MicroDuck` -> `VelStand`."""
    parts = train.check_task_id(task_id).split("-")
    return parts[1] if len(parts) > 1 and parts[0] == "Mjlab" else parts[0]


def family_defaults(task_id: str) -> dict:
    return dict(FAMILIES.get(family_of(task_id), {}))


def skill_name_for(task_id: str) -> str:
    """`Mjlab-PoliteBow-Flat-MicroDuck` -> `politebow-flat`: the slug minus
    the robot's own name, which every task carries and no skill needs."""
    s = train.slug_for(task_id)
    s = re.sub(r"-?microduck-?", "-", s).strip("-")
    return s or "policy"


def new_job_id(task_id: str, when: datetime | None = None) -> str:
    stamp = (when or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"{train.slug_for(task_id)}-{stamp}"


def local_home() -> str:
    return os.path.abspath(os.path.expanduser(
        os.environ.get("DUCK_LEARN_HOME", "~/.microduck/learn")))


def local_dir(job: str) -> str:
    return os.path.join(local_home(), job)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _executor(executor: Executor | None) -> Executor:
    return executor if executor is not None else SshExecutor()


def _check_job(job: str | None) -> str:
    if not job or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", job):
        raise LearnError(f"{job!r} is not a job id (duck_learn_list shows "
                         f"them)")
    return job


# --------------------------------------------------------------------------
# job.json
# --------------------------------------------------------------------------

def save_job(j: dict) -> None:
    d = local_dir(j["job"])
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, "job.json.part")
    with open(tmp, "w") as f:
        json.dump(j, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, os.path.join(d, "job.json"))


def load_job(job: str, executor: Executor | None = None) -> dict:
    """The local job.json; rebuilt from the box's copy if the mirror is gone."""
    job = _check_job(job)
    path = os.path.join(local_dir(job), "job.json")
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    ex = _executor(executor)
    try:
        ex.fetch(f"{learn_box.job_dir(job)}/job.json", path)
    except ExecutorError as e:
        raise LearnError(f"no job {job!r} here or on the box "
                         f"(duck_learn_list shows the jobs)") from e
    with open(path) as f:
        return json.load(f)


def _push_job(j: dict, ex: Executor) -> None:
    """Mirror job.json to the box. Best effort: the local copy is the one
    the next call reads, so a dropped push costs nothing but the mirror."""
    try:
        ex.run(learn_box.put_script(j["job"], "job.json",
                                    json.dumps(j, indent=2)))
    except train.TrainError:
        pass


def _stage(j: dict, name: str) -> dict:
    return j.setdefault("stages", {}).setdefault(name, {"state": "pending"})


def _set_stage(j: dict, name: str, state: str, detail: str | None = None,
               **extra) -> None:
    s = _stage(j, name)
    if state == "running":
        s["started"] = _now()
        s.pop("ended", None)
    else:
        s.setdefault("started", _now())
        s["ended"] = _now()
    s["state"] = state
    if detail is not None:
        s["detail"] = detail
    s.update(extra)


# --------------------------------------------------------------------------
# Parsing what the box says
# --------------------------------------------------------------------------

def split_sections(text: str) -> dict:
    """`=== name` headed blocks -> {name: [lines]} (train.parse_status's
    convention, so both tools read box output the same way)."""
    out: dict = {}
    key = None
    for line in train.strip_ansi(text).splitlines():
        if line.startswith("=== "):
            key = line[4:].strip()
            out[key] = []
        elif key is not None:
            out[key].append(line)
    return out


def parse_events(lines) -> tuple[dict, list]:
    """events.tsv -> ({stage: record}, driver events).

    A record carries state, started, ended, detail, attempts and notes.
    Rebuilt from scratch every time: the file is append-only, so replaying
    it is always the truth, and a resumed stage's second `start` simply
    supersedes its first `failed`.
    """
    stages: dict = {}
    driver: list = []
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or not parts[0]:
            continue
        stage, event, when = parts[0], parts[1], parts[2]
        detail = parts[3] if len(parts) > 3 else ""
        if stage == "driver":
            driver.append({"event": event, "at": when, "detail": detail})
            continue
        rec = stages.setdefault(stage, {"state": "pending", "attempts": 0})
        if event == "start":
            rec.update(state="running", started=when, attempts=rec.get(
                "attempts", 0) + 1)
            rec.pop("ended", None)
            rec["detail"] = detail
        elif event in ("ok", "skipped", "failed", "stopped"):
            rec.setdefault("started", when)
            rec.update(state=event, ended=when, detail=detail)
        elif event == "note":
            rec.setdefault("notes", []).append(detail)
    return stages, driver


def parse_facts(lines) -> dict:
    out = {}
    for line in lines:
        k, sep, v = line.rstrip("\n").partition("\t")
        if sep and k:
            out[k] = v
    return out


def _num(s):
    if s in (None, "", "-"):
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return int(f) if f.is_integer() and "." not in s else f


def parse_metrics_tsv(text: str) -> list[dict]:
    """metrics.tsv -> rows; a re-trained iteration (after a resume) keeps
    its LAST occurrence, because that is the one the checkpoint came from."""
    rows: dict = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        it = int(parts[0])
        rows[it] = {
            "iteration": it,
            "total": _num(parts[1]),
            "mean_reward": _num(parts[2]),
            "mean_episode_length": _num(parts[3]),
            "steps_per_second": _num(parts[4]),
            "elapsed": parts[5] if parts[5] != "-" else None,
            "eta": parts[6] if parts[6] != "-" else None,
        }
    return [rows[k] for k in sorted(rows)]


def parse_reward_terms(text: str) -> dict:
    """The last iteration block's `Episode_Reward/<term>:` lines.

    These are what microduck_rl says to watch: total reward can rise on
    regularizers while the task term never grows, and every penalty term
    must read <= 0 (the check that catches an inverted reward sign).
    """
    t = train.strip_ansi(text)
    blocks = re.split(r"Learning iteration\s+\d+\s*/\s*\d+", t)
    last = blocks[-1] if len(blocks) > 1 else ""
    out = {}
    for m in re.finditer(r"^\s*(Episode_(?:Reward|Termination)/[\w./-]+):"
                         r"\s*(-?[\d.]+(?:e-?\d+)?)\s*$", last, re.M):
        out[m.group(1)] = float(m.group(2))
    return out


def parse_status_text(text: str) -> dict:
    """The status script's stdout -> a snapshot of the box side."""
    sec = split_sections(text)
    stages, driver = parse_events(sec.get("events", []))
    snap = {
        "alive": [ln.strip() for ln in sec.get("alive", []) if ln.strip()][:1]
        == ["ALIVE"],
        "exists": [ln.strip() for ln in sec.get("exists", [])
                   if ln.strip()][:1] != ["NO"],
        "stages": stages,
        "driver": driver,
        "facts": parse_facts(sec.get("facts", [])),
        "metrics_rows": 0,
        "metrics_last": None,
        "tail_stage": None,
        "tail": None,
    }
    m = [ln for ln in sec.get("metrics", []) if ln.strip()]
    if m and m[0].strip().isdigit():
        snap["metrics_rows"] = int(m[0])
        if len(m) > 1:
            rows = parse_metrics_tsv(m[1])
            snap["metrics_last"] = rows[-1] if rows else None
    tail_key = next((k for k in sec if k.startswith("tail ")), None)
    if tail_key:
        name = tail_key[5:].strip()
        snap["tail_stage"] = None if name == "none" else name
        snap["tail"] = "\n".join(sec[tail_key]).strip() or None
    return snap


def box_state(snap: dict) -> str:
    """running | done | failed | stopped | interrupted | not-started | missing.

    `interrupted` is the honest name for a driver that started and is gone
    without saying why — the box rebooted, or WSL tore the distro down. It
    is resumable like a failure.
    """
    if not snap["exists"]:
        return "missing"
    if snap["alive"]:
        return "running"
    last = snap["driver"][-1]["event"] if snap["driver"] else None
    if last in ("done", "failed", "stopped"):
        return last
    if last == "start":
        return "interrupted"
    return "not-started"


# --------------------------------------------------------------------------
# Merging a snapshot into job.json; the status view
# --------------------------------------------------------------------------

def _merge(j: dict, snap: dict) -> None:
    j.setdefault("facts", {}).update(snap["facts"])
    bstate = box_state(snap)
    for name in BOX_STAGES:
        rec = dict(snap["stages"].get(name) or {"state": "pending"})
        if rec.get("state") == "running" and bstate != "running":
            rec["state"] = "stopped" if bstate == "stopped" else "interrupted"
        prev = j.setdefault("stages", {}).get(name, {})
        # Local annotations (the judge's verdict on evaluate) survive.
        for k in ("judge",):
            if k in prev:
                rec[k] = prev[k]
        j["stages"][name] = rec
    j["box_state"] = bstate
    j["state"] = _overall(j, bstate)


def _overall(j: dict, bstate: str) -> str:
    if bstate != "done":
        return bstate
    local = [(j.get("stages") or {}).get(s, {}).get("state")
             for s in LOCAL_STAGES]
    if all(s in ("ok", "skipped") for s in local):
        return "done"
    if any(s == "failed" for s in local):
        return "failed"
    return "box-done"


def current_stage(j: dict) -> str | None:
    stages = j.get("stages") or {}
    for name in STAGES:
        if stages.get(name, {}).get("state") == "running":
            return name
    for name in STAGES:
        if stages.get(name, {}).get("state") not in ("ok", "skipped"):
            return name
    return None


def _next_hint(j: dict) -> str:
    state, job = j.get("state"), j["job"]
    if state == "running":
        return (f"poll duck_learn_status(job={job!r}) again in a few "
                f"minutes; it never blocks")
    if state == "box-done":
        return (f"the box is done: call duck_learn_report(job={job!r}) to "
                f"pull the artifacts, judge the clip, write the report"
                + (" and deploy" if j["spec"].get("deploy") != "none"
                   else ""))
    if state in ("failed", "stopped", "interrupted"):
        return (f"read `failure`, fix the cause, then "
                f"duck_learn_resume(job={job!r}) — finished stages are "
                f"skipped and training continues from the newest checkpoint")
    if state == "done":
        return f"read duck_learn_report(job={job!r})"
    if state == "missing":
        return ("the box has no directory for this job — it was never "
                "launched, or ~/duck-runs was cleaned")
    return f"duck_learn_resume(job={job!r}) launches the driver"


def _stage_list(j: dict) -> list[dict]:
    out = []
    for name in STAGES:
        rec = dict((j.get("stages") or {}).get(name) or {"state": "pending"})
        rec["name"] = name
        out.append(rec)
    return out


def _view(j: dict, snap: dict | None = None) -> dict:
    """The status an agent reads: where the job is and what to do next."""
    stage = current_stage(j)
    v = {
        "ok": True,
        "job": j["job"],
        "task_id": j["task_id"],
        "state": j.get("state"),
        "stage": stage,
        "session": learn_box.session_for(j["job"]),
        "stages": _stage_list(j),
        "next": _next_hint(j),
    }
    if snap is None:
        return v
    v["alive"] = snap["alive"]
    log = train.parse_log(snap["tail"] or "") if snap["tail"] else {}
    last = snap["metrics_last"]
    if stage in ("train", "smoke") and log.get("total_iterations"):
        it, tot = log["iteration"], log["total_iterations"]
        v["progress"] = {"stage": stage, "iteration": it, "total": tot,
                         "fraction": round(min(1.0, (it + 1) / tot), 4)}
        v["eta"] = log.get("eta")
    elif stage == "smoke":
        v["eta"] = "a few minutes (JIT + scene compile, then 5 iterations)"
    if last:
        v["metrics"] = {k: last[k] for k in ("iteration", "mean_reward",
                                             "mean_episode_length",
                                             "steps_per_second", "elapsed")}
        if snap["tail_stage"] == "train" and snap["tail"]:
            terms = parse_reward_terms(snap["tail"])
            if terms:
                v["metrics"]["reward_terms"] = terms
    if j.get("state") in ("failed", "stopped", "interrupted"):
        v["failure"] = _failure(j, snap)
    return v


def _failure(j: dict, snap: dict) -> dict:
    stages = j.get("stages") or {}
    name = next((s for s in STAGES
                 if stages.get(s, {}).get("state") in
                 ("failed", "stopped", "interrupted")), None)
    rec = stages.get(name, {}) if name else {}
    out = {"stage": name, "state": rec.get("state"),
           "detail": rec.get("detail")}
    if snap.get("tail") and snap.get("tail_stage") == name:
        diag = train.parse_log(snap["tail"]).get("failed")
        if diag:
            out["diagnosis"] = diag
        out["tail"] = "\n".join(snap["tail"].splitlines()[-40:])
    if rec.get("state") == "interrupted":
        out["detail"] = ("the driver stopped without recording why — the "
                         "box rebooted, or WSL tore the distro down "
                         "(see duck_train_start's systemd warning)")
    return out


# --------------------------------------------------------------------------
# The ONNX: layout from its own shapes
# --------------------------------------------------------------------------

def onnx_io(path: str) -> dict:
    """Input/output widths and metadata, read by onnxruntime (no `onnx`
    package needed — it is not a dependency of this repo)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    if len(ins) != 1 or len(outs) != 1:
        raise LearnError(f"{os.path.basename(path)}: expected one input and "
                         f"one output, found {len(ins)} -> {len(outs)}")
    meta = dict(sess.get_modelmeta().custom_metadata_map or {})
    return {"obs_len": int(ins[0].shape[-1]),
            "action_len": int(outs[0].shape[-1]),
            "input": ins[0].name, "output": outs[0].name,
            "metadata": {k: meta[k] for k in sorted(meta)
                         if k in ("layout", "mouth", "task_id", "checkpoint",
                                  "checkpoint_sha256", "export_commit",
                                  "run_path")}}


def detect_layout(obs_len: int | None, action_len: int | None,
                  tag: str | None = None) -> dict:
    """(obs, act) -> which policy family, the way the daemon decides it:
    by the network's shape, with the `layout` metadata as a cross-check."""
    name = LAYOUTS.get((obs_len, action_len))
    out = {"obs_len": obs_len, "action_len": action_len,
           "name": name or "unknown", "legacy": name == "legacy-61"}
    if tag and name and tag != name and name != "legacy-61":
        out["warning"] = (f"metadata says layout {tag!r} but the shape is "
                          f"{name} — the daemon would refuse this file")
    if name is None and obs_len is not None:
        out["warning"] = (f"{obs_len} -> {action_len} is not a microduck "
                          f"policy shape (65 -> 15 or legacy 61 -> 14)")
    return out


# --------------------------------------------------------------------------
# Deploy: the sim when the layouts agree, otherwise a robot-ready plan
# --------------------------------------------------------------------------

def sim_compat(layout: dict, slots: list[dict] | None,
               role: str | None) -> dict:
    """Can this policy be swapped into the running sim, in this role?

    `slots` is the sim's `policy list` (role, loaded, obs_dim, accepts);
    None means no sim answered. A sim that runs both layouts side by side
    (sim/layouts.py) lists the widths every role takes in `accepts` and
    checks a swap's shape in every role, empty ones included, so there only
    the policy's width and a known role count. An older sim ran one layout
    for all its roles (its PolicyInference fixed the joint count at boot):
    the running family is read off the loaded slots and must equal the
    policy's, and the role must be LOADED with that width, because that sim
    checked a swap only against an incumbent and an empty role would take
    any file unchecked and fail on its next inference.
    """
    obs = layout.get("obs_len")
    if slots is None:
        return {"compatible": False, "reason": "no sim is running here "
                "(start one with duck-sim to deploy into it)"}
    widths = sorted({s["obs_dim"] for s in slots
                     if s.get("loaded") and s.get("obs_dim")})
    if not widths:
        return {"compatible": False,
                "reason": "the sim has no policies loaded to compare with"}
    # A sim that runs both layouts per tick (sim/layouts.py) says so in each
    # slot's `accepts`; there, widths may mix and only the policy's counts.
    accepts = [set(s["accepts"]) for s in slots if s.get("accepts")]
    side_by_side = bool(accepts) and len(accepts) == len(slots)
    if side_by_side and all(obs in a for a in accepts):
        widths = [obs]
    if len(widths) > 1:
        return {"compatible": False, "reason": f"the sim reports mixed "
                f"observation widths {widths}; refusing to guess"}
    running = widths[0]
    running_name = {65: "mouth-v1 (65 -> 15)",
                    61: "legacy (61 -> 14)"}.get(running, f"{running}-D")
    if obs != running:
        return {"compatible": False, "sim_obs_len": running, "reason": (
            f"the sim runs {running_name} policies and this one is "
            f"{layout.get('name')} ({obs} -> {layout.get('action_len')}). "
            f"The sim's policy runner fixes its joint count and "
            f"observation layout at boot from the policies it loaded, and "
            f"its swap refuses a different width; restart the sim on a "
            f"{layout.get('name')} policy set to try it there, or deploy "
            f"to the robot.")}
    if not role:
        return {"compatible": False, "sim_obs_len": running,
                "reason": "which role? This task's family has no default "
                          f"sim role — pass role (one of {SIM_ROLES})"}
    slot = next((s for s in slots if s.get("role") == role), None)
    if slot and side_by_side and obs in set(slot["accepts"]):
        return {"compatible": True, "sim_obs_len": running, "role": role}
    if not slot or not slot.get("loaded"):
        return {"compatible": False, "sim_obs_len": running, "reason": (
            f"the sim has no {role} policy loaded: a swap into an empty "
            f"role is not width-checked by the sim, so this job will not "
            f"make one")}
    return {"compatible": True, "sim_obs_len": running, "role": role}


def _install_lines(kind: str, name: str, slot: str | None, repo: str
                   ) -> list[str]:
    """`robotctl` lines for a published policy — mirrors microduck_rl's
    publish.manifest.install_commands so the plan matches the model card."""
    if kind == "episodic" and slot:
        return [f"sudo robotctl policy load {slot} {repo}",
                f"robotctl robot do {slot}"]
    if kind == "episodic":
        return [f"sudo robotctl policy add {name} {repo}",
                f"robotctl robot do {name}"]
    return [f"sudo robotctl policy load {slot or '<slot>'} {repo}"]


def robot_plan(j: dict, layout: dict) -> dict:
    """The commands that would put this policy on a robot. Never run here:
    publishing needs a Hugging Face login, and robotctl needs the robot."""
    spec = j["spec"]
    name = spec["skill_name"]
    fam = family_defaults(j["task_id"])
    slot = fam.get("slot")
    repo = f"<your-hf-user>/microduck-{name}"
    pub = (f"cd ~/microduck_rl && uv run publish --onnx "
           f"{learn_box.job_dir(j['job'])}/policy.onnx --repo {repo} "
           f"--name {name} --kind {spec['kind']}")
    if spec["kind"] == "episodic":
        pub += f" --duration-s {float(spec['duration_s']):g}"
    if slot:
        pub += f" --slot {slot}"
    notes = ["Prepared, not run: publish uploads to the Hub under your "
             "login, and robotctl runs on the robot itself."]
    if j.get("facts", {}).get("publish") == "missing":
        notes.append("The box's microduck_rl has no publish command, so this "
                     "export was never publish-checked: update the checkout "
                     "before running the publish line.")
    if spec.get("duration_assumed"):
        notes.append(f"duration_s {spec['duration_s']:g} is a placeholder "
                     f"— set the real episode length before publishing.")
    if layout.get("name") == "mouth-v1":
        notes.append("A 65 -> 15 policy needs a daemon with model API 3 "
                     "(the mouth family); an older daemon refuses it as "
                     "'update the daemon first'.")
    return {"publish": pub, "install": _install_lines(spec["kind"], name,
                                                      slot, repo),
            "artifact": os.path.join(local_dir(j["job"]), "publish"),
            "notes": notes}


def _sim_slots() -> list[dict] | None:
    from ..sim.client import request
    try:
        resp = request({"cmd": "policy", "action": "list", "client": "learn"},
                       timeout=12.0)
    except (ConnectionRefusedError, FileNotFoundError, TimeoutError, OSError):
        return None
    return resp.get("slots") if resp.get("ok") else None


def _sim_swap(role: str, path: str) -> dict:
    from ..sim.client import request
    return request({"cmd": "policy", "action": "swap", "role": role,
                    "path": path, "client": "learn"}, timeout=12.0)


def deploy(j: dict, layout: dict) -> dict:
    """The deploy stage's decision and, for a compatible sim, the swap."""
    target = j["spec"].get("deploy", "none")
    plan = robot_plan(j, layout)
    if target == "none":
        return {"state": "skipped", "target": "none",
                "detail": "no deploy asked for", "robot": plan}
    if target == "robot":
        return {"state": "ok", "target": "robot",
                "detail": "prepared the robot commands; nothing was run",
                "robot": plan}
    role = j["spec"].get("role")
    compat = sim_compat(layout, _sim_slots(), role)
    if not compat["compatible"]:
        return {"state": "skipped", "target": "sim", "compat": compat,
                "detail": f"not swapped into the sim: {compat['reason']}",
                "robot": plan}
    onnx = os.path.join(local_dir(j["job"]), "policy.onnx")
    resp = _sim_swap(role, onnx)
    if not resp.get("ok"):
        return {"state": "failed", "target": "sim", "compat": compat,
                "detail": f"the sim refused the swap: {resp.get('error')}",
                "robot": plan}
    return {"state": "ok", "target": "sim", "compat": compat, "role": role,
            "file": resp.get("file"), "previous": resp.get("previous"),
            "detail": (f"swapped into the sim's {role} role; undo with "
                       f"duck_policy(action='swap', role={role!r}, "
                       f"path={resp.get('previous')!r})"),
            "robot": plan}


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def downsample(rows: list[dict], n: int = 100) -> list[dict]:
    """At most n evenly spaced rows, always keeping the last."""
    if len(rows) <= n:
        return rows
    step = (len(rows) - 1) / (n - 1)
    idx = sorted({round(i * step) for i in range(n)} | {len(rows) - 1})
    return [rows[i] for i in idx]


def parse_bench(text: str) -> list[dict]:
    """The benches' markdown tables -> [{title, headers, rows}]."""
    tables, cur, title = [], None, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("## "):
            title = s[3:].strip()
            cur = None
        elif s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                continue
            if cur is None:
                cur = {"title": title, "headers": cells, "rows": []}
                tables.append(cur)
            else:
                cur["rows"].append(cells)
        else:
            cur = None
    return tables


def _secs(a: str | None, b: str | None) -> float | None:
    def p(s):
        try:
            return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")
        except (TypeError, ValueError):
            try:
                return datetime.fromisoformat(s)
            except (TypeError, ValueError):
                return None
    ta, tb = p(a), p(b)
    return (tb - ta).total_seconds() if ta and tb else None


def _hms(sec: float | None) -> str | None:
    if sec is None:
        return None
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s"


def verdict_of(j: dict, judge_v: dict | None) -> tuple[str, list[str]]:
    """failed | rejected | promising | unreviewed, with the reasons.

    Numbers alone never earn "promising": reward can climb on
    regularizers while the trick never happens, so without a judge (or a
    human watching the clip) the honest verdict is "unreviewed".
    """
    stages = j.get("stages") or {}
    failed = [s for s in BOX_STAGES[:6]
              if stages.get(s, {}).get("state") not in ("ok", "skipped")]
    if failed:
        return "failed", [f"{failed[0]}: "
                          f"{stages.get(failed[0], {}).get('state')} — "
                          f"{stages.get(failed[0], {}).get('detail') or ''}"
                          .rstrip(" —")]
    if judge_v and judge_v.get("state") == "ok":
        v = judge_v["verdict"]
        if v.get("cheating_suspected"):
            return "rejected", ["the judge suspects the reward is gamed: "
                                + (v.get("summary") or "")]
        if v.get("task_achieved") is False:
            return "rejected", ["the judge did not see the task achieved: "
                                + (v.get("summary") or "")]
        if v.get("task_achieved"):
            return "promising", [f"the judge saw the task achieved "
                                 f"(quality {v.get('quality')}/10)"]
    return "unreviewed", ["no judge verdict — watch the clip before "
                          "trusting the numbers"]


def build_report(j: dict, terms: dict | None = None) -> dict:
    """report.json from the job record and the files pulled back."""
    d = local_dir(j["job"])
    facts = j.get("facts") or {}
    rows = []
    mpath = os.path.join(d, "metrics.tsv")
    if os.path.isfile(mpath):
        with open(mpath) as f:
            rows = parse_metrics_tsv(f.read())
    rewarded = [r for r in rows if r["mean_reward"] is not None]
    key: dict = {}
    if rows:
        key.update(iterations_trained=rows[-1]["iteration"] + 1,
                   iterations_asked=j["spec"]["iterations"],
                   final_mean_episode_length=rows[-1]["mean_episode_length"],
                   steps_per_second=rows[-1]["steps_per_second"],
                   train_elapsed=rows[-1]["elapsed"])
    if rewarded:
        peak = max(rewarded, key=lambda r: r["mean_reward"])
        key.update(first_mean_reward=rewarded[0]["mean_reward"],
                   final_mean_reward=rewarded[-1]["mean_reward"],
                   peak_mean_reward=peak["mean_reward"],
                   peak_iteration=peak["iteration"])
    if terms:
        key["reward_terms"] = terms
    curve = [{"iteration": r["iteration"], "mean_reward": r["mean_reward"],
              "mean_episode_length": r["mean_episode_length"]}
             for r in downsample(rows)]

    layout = j.get("layout") or detect_layout(
        _num(facts.get("obs_len")), _num(facts.get("action_len")))
    judge_v = (j.get("stages") or {}).get("evaluate", {}).get("judge")
    verdict, reasons = verdict_of(j, judge_v)

    bench = None
    bpath = os.path.join(d, "eval", "bench.md")
    if os.path.isfile(bpath):
        with open(bpath) as f:
            bench = parse_bench(f.read())
    clips = {k: os.path.join(d, "eval", f"{k}.mp4")
             for k in ("render", "clip")
             if os.path.isfile(os.path.join(d, "eval", f"{k}.mp4"))}
    onnx_local = os.path.join(d, "policy.onnx")
    driver = j.get("driver_times") or {}
    rep = {
        "job": j["job"],
        "task_id": j["task_id"],
        "written": _now(),
        "verdict": verdict,
        "reasons": reasons,
        "spec": j["spec"],
        "provenance": {k: facts.get(k) for k in ("commit", "branch", "dirty",
                                                 "gpu") if k in facts},
        "metrics": key,
        "reward_curve": curve,
        "checkpoint": {"path": facts.get("checkpoint"),
                       "iteration": _num(facts.get("checkpoint_iter")),
                       "mean_reward": _num(facts.get("checkpoint_reward")),
                       "picked": facts.get("checkpoint_pick")},
        "onnx": {"box": f"{learn_box.job_dir(j['job'])}/policy.onnx",
                 "local": onnx_local if os.path.isfile(onnx_local) else None},
        "layout": layout,
        "evaluation": {"bench": bench, "clips": clips,
                       "judge": judge_v},
        "stages": _stage_list(j),
        "duration": _hms(_secs(driver.get("start"), driver.get("end"))),
    }
    rep["summary"] = _summary(rep)
    return rep


def _summary(rep: dict) -> str:
    """The paragraph a human reads first."""
    spec, m, ck = rep["spec"], rep["metrics"], rep["checkpoint"]
    out = [f"{rep['task_id']}: {spec['iterations']} iterations at "
           f"{spec['num_envs']} envs"
           + (f", {rep['duration']} on the box" if rep.get("duration")
              else "") + "."]
    if "final_mean_reward" in m:
        out.append(f"Mean reward {m['first_mean_reward']:g} -> "
                   f"{m['final_mean_reward']:g} (peak "
                   f"{m['peak_mean_reward']:g} at iteration "
                   f"{m['peak_iteration']}); episode length "
                   f"{m.get('final_mean_episode_length')}.")
    if ck.get("path"):
        lay = rep["layout"]
        out.append(f"Exported model_{ck['iteration']}.pt ({ck['picked']}) "
                   f"-> policy.onnx, {lay['obs_len']} -> "
                   f"{lay['action_len']} ({lay['name']}).")
    judge_v = rep["evaluation"].get("judge")
    if judge_v and judge_v.get("state") == "ok":
        out.append(f"Judge: {judge_v['verdict'].get('summary', '').strip()}")
    elif judge_v:
        out.append(f"Judge: {judge_v.get('state')} "
                   f"({judge_v.get('reason')}).")
    out.append(f"Verdict: {rep['verdict']} — {rep['reasons'][0]}")
    dep = rep.get("deploy")
    if dep:
        out.append(f"Deploy ({dep.get('target')}): {dep.get('detail')}")
    return " ".join(out)


# --------------------------------------------------------------------------
# The verbs
# --------------------------------------------------------------------------

def parse_eval(spec: str | None, task_id: str, video: bool) -> dict:
    """`auto` | `none` | a comma list of bench,render,clip,judge."""
    fam = family_defaults(task_id)
    spec = (spec or "auto").strip().lower()
    if spec == "none":
        return {"bench": [], "render": None, "clip": False, "judge": "no"}
    if spec == "auto":
        return {"bench": fam.get("bench", []), "render": fam.get("render"),
                "clip": video and not fam.get("render"), "judge": "auto"}
    steps = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in steps if s not in EVAL_STEPS]
    if bad:
        raise LearnError(f"unknown eval step(s) {bad}: use auto, none, or a "
                         f"comma list of {', '.join(EVAL_STEPS)}")
    have = ", ".join(f for f, v in FAMILIES.items() if v.get("bench"))
    if "bench" in steps and not fam.get("bench"):
        raise LearnError(f"no bench for the {family_of(task_id)} family — "
                         f"microduck_rl has benches for {have}")
    if "render" in steps and not fam.get("render"):
        raise LearnError(f"render_policy.py has no mode for the "
                         f"{family_of(task_id)} family — use clip")
    if "clip" in steps and not video:
        raise LearnError("eval clip needs training video; drop --no-video")
    return {"bench": fam.get("bench", []) if "bench" in steps else [],
            "render": fam.get("render") if "render" in steps else None,
            "clip": "clip" in steps,
            "judge": "yes" if "judge" in steps else "no"}


def start(task_id: str, iterations: int = DEFAULT_ITERATIONS,
          num_envs: int = train.DEFAULT_NUM_ENVS, force_smoke: bool = False,
          deploy_to: str = "none", role: str | None = None,
          eval: str | None = "auto", describe: str | None = None,
          pick: str = "final", video: bool = True, logger: str = "offline",
          extra_args: str | None = None, kind: str | None = None,
          duration_s: float | None = None, skill_name: str | None = None,
          dry_run: bool = False, executor: Executor | None = None) -> dict:
    """Start a learn job: one call, then poll `status`. Never blocks."""
    task_id = train.check_task_id(task_id)
    if deploy_to not in DEPLOYS:
        raise LearnError(f"deploy must be one of {DEPLOYS}")
    fam = family_defaults(task_id)
    role = role or (fam.get("role") if deploy_to == "sim" else None)
    if role is not None and role not in SIM_ROLES:
        raise LearnError(f"role {role!r} is not a sim role {SIM_ROLES}")
    if deploy_to == "sim" and role is None:
        raise LearnError(f"which sim role should {task_id} replace? Its "
                         f"family has no default; pass role (one of "
                         f"{', '.join(SIM_ROLES)})")
    ev = parse_eval(eval, task_id, video)
    kind = kind or fam.get("kind", "episodic")
    assumed = False
    if kind == "episodic" and duration_s is None:
        duration_s, assumed = DEFAULT_EPISODIC_S, True
    if kind == "perpetual":
        duration_s = None
    job = new_job_id(task_id)
    spec = learn_box.Spec(
        job=job, task_id=task_id, iterations=int(iterations),
        num_envs=int(num_envs), video=video, logger=logger,
        extra_args=extra_args, force_smoke=force_smoke, pick=pick,
        skill_name=skill_name or skill_name_for(task_id), kind=kind,
        duration_s=duration_s, bench=ev["bench"],
        render_mode=ev["render"], clip=ev["clip"])
    driver = learn_box.driver_script(spec)
    j = {
        "schema": 1,
        "job": job,
        "task_id": task_id,
        "family": family_of(task_id),
        "created": _now(),
        "host": _executor(executor).host if not dry_run else None,
        "box_dir": learn_box.job_dir(job),
        "spec": {
            "iterations": spec.iterations, "num_envs": spec.num_envs,
            "force_smoke": force_smoke, "pick": pick, "video": video,
            "logger": logger, "extra_args": extra_args,
            "eval": {"bench": ev["bench"], "render": ev["render"],
                     "clip": ev["clip"], "judge": ev["judge"]},
            "describe": describe, "deploy": deploy_to, "role": role,
            "kind": kind, "duration_s": duration_s,
            "duration_assumed": assumed, "skill_name": spec.skill_name,
        },
        "state": "launching",
        "stages": {s: {"state": "pending"} for s in STAGES},
    }
    launch = learn_box.launch_script(job, driver, json.dumps(j, indent=2))
    if dry_run:
        return {"ok": True, "job": job, "started": False, "spec": j["spec"],
                "script": launch, "driver": driver,
                "note": "dry run — nothing was sent to the box and no job "
                        "was recorded; `driver` is exactly what tmux would "
                        "run"}
    ex = _executor(executor)
    save_job(j)
    rc, text = ex.run(launch)
    if rc == 3 or "REFUSED" in text:
        shutil.rmtree(local_dir(job), ignore_errors=True)
        busy = re.search(r"REFUSED busy (\S+)", text)
        raise LearnError(
            f"the GPU box is busy: tmux session "
            f"{busy.group(1) if busy else '?'} is running. One GPU, one run "
            f"— a second would halve both. Wait for it (duck_learn_status / "
            f"duck_train_status) or stop it first.")
    if rc != 0 or "STARTED" not in text:
        j["state"] = "failed"
        _set_stage(j, "validate", "failed",
                   f"launch failed (rc={rc}): {text.strip()[:300]}")
        save_job(j)
        raise LearnError(f"launch failed (rc={rc}): {text.strip()[:400]}")
    j["state"] = "running"
    save_job(j)
    out = {"ok": True, "job": job, "task_id": task_id, "started": True,
           "session": learn_box.session_for(job), "box_dir": j["box_dir"],
           "local_dir": local_dir(job), "spec": j["spec"],
           "next": (f"poll duck_learn_status(job={job!r}); the smoke run "
                    f"takes a few minutes, the real run hours"),
           "note": ("the driver runs in tmux on the box and needs nothing "
                    "from this machine until the report")}
    init = re.search(r"^INIT=(.*)$", text, re.M)
    if init and init.group(1).strip() and \
            "systemd" not in init.group(1):
        out["warning"] = (
            f"the box's WSL distro runs {init.group(1).strip()!r} as PID 1, "
            f"not systemd — WSL tears the distro down (and detached tmux "
            f"with it) seconds after the last session ends. Hold a session "
            f"open, or enable systemd=true under [boot] in /etc/wsl.conf.")
    return out


def _refresh(job: str, ex: Executor, tail: int = 120) -> tuple[dict, dict]:
    j = load_job(job, ex)
    rc, text = ex.run(learn_box.status_script(job, tail))
    snap = parse_status_text(text)
    _merge(j, snap)
    drv = snap["driver"]
    if drv:
        j["driver_times"] = {
            "start": next((e["at"] for e in drv if e["event"] == "start"),
                          None),
            "end": next((e["at"] for e in reversed(drv)
                         if e["event"] in ("done", "failed", "stopped")),
                        None)}
    save_job(j)
    return j, snap


def _latest_job() -> str:
    jobs = list_jobs()["jobs"]
    if not jobs:
        raise LearnError("no learn jobs yet — start one with "
                         "duck_learn_start")
    return jobs[0]["job"]


def status(job: str | None = None, executor: Executor | None = None,
           tail: int = 120) -> dict:
    """Where a job is, without blocking: one read of the box."""
    ex = _executor(executor)
    j, snap = _refresh(_check_job(job or _latest_job()), ex, tail)
    return _view(j, snap)


def stop(job: str, executor: Executor | None = None,
         grace_s: float = train.STOP_GRACE_S) -> dict:
    ex = _executor(executor)
    job = _check_job(job)
    load_job(job, ex)
    rc, text = ex.run(learn_box.stop_script(job, grace_s),
                      timeout=train.SSH_TIMEOUT_S + grace_s)
    if rc == 4 or "NO SESSION" in text:
        raise LearnError(f"job {job} is not running on the box "
                         f"(duck_learn_status shows where it is)")
    j, snap = _refresh(job, ex)
    _push_job(j, ex)
    v = _view(j, snap)
    v["stopped"] = "STOPPED" in text
    v["note"] = ("stopped. The trainer does not save on Ctrl-C: what "
                 "survives is the last periodic checkpoint (every 250 "
                 "iterations for microduck tasks), and resume continues "
                 "from it.")
    return v


def _box_spec(j: dict) -> learn_box.Spec:
    """The driver's Spec, rebuilt from a saved job (the inverse of start)."""
    sp = j["spec"]
    ev = sp.get("eval") or {}
    return learn_box.Spec(
        job=j["job"], task_id=j["task_id"], iterations=int(sp["iterations"]),
        num_envs=int(sp["num_envs"]), video=sp.get("video", True),
        logger=sp.get("logger", "offline"), extra_args=sp.get("extra_args"),
        force_smoke=sp.get("force_smoke", False), pick=sp.get("pick", "final"),
        skill_name=sp["skill_name"], kind=sp["kind"],
        duration_s=sp.get("duration_s"), bench=ev.get("bench") or [],
        render_mode=ev.get("render"), clip=bool(ev.get("clip")))


def resume(job: str, executor: Executor | None = None) -> dict:
    """Pick a job up where it stopped: relaunch the box driver, or finish
    the local stages if the box side is already done."""
    ex = _executor(executor)
    job = _check_job(job)
    j, snap = _refresh(job, ex)
    state = j["state"]
    if state == "running":
        raise LearnError(f"job {job} is running — nothing to resume "
                         f"(duck_learn_status follows it)")
    if state == "done":
        return {**_view(j, snap), "note": "already done; nothing to resume"}
    if state in ("box-done",) or (state == "failed"
                                  and j.get("box_state") == "done"):
        return finalize(job, ex)
    if state == "missing":
        raise LearnError(f"the box has no ~/duck-runs/{job}/ to resume")
    # Re-run the driver: it skips every stage with a done/ marker. It is
    # rewritten from this code first, so a fix made after the job started
    # (the runbook's "fix it with tests, then resume") reaches the job.
    driver = learn_box.driver_script(_box_spec(j))
    script = (
        "for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do\n"
        "  case \"$s\" in\n"
        f"    duck-train|duck-train-*|{learn_box.SESSION_PREFIX}-*)\n"
        "      echo \"REFUSED busy $s\"; exit 3 ;;\n"
        "  esac\n"
        "done\n"
        f"D=\"{learn_box.RUNS_SH}/{job}\"\n"
        "[ -f \"$D/driver.sh\" ] || { echo 'NO DRIVER'; exit 4; }\n"
        + learn_box._heredoc('"$D/driver.sh"', driver, "DUCK_DRIVER_EOF") +
        f"tmux new-session -d -s {learn_box.session_for(job)} "
        "bash -l \"$D/driver.sh\" || exit 6\n"
        "sleep 1\n"
        f"tmux has-session -t {learn_box.session_for(job)} 2>/dev/null "
        "&& echo STARTED || echo STARTED-AND-ENDED\n"
    )
    rc, text = ex.run(script)
    if rc == 3 or "REFUSED" in text:
        busy = re.search(r"REFUSED busy (\S+)", text)
        raise LearnError(f"the GPU box is busy ({busy.group(1) if busy else '?'}"
                         f"); resume when it is free")
    if rc != 0 or "STARTED" not in text:
        raise LearnError(f"resume failed (rc={rc}): {text.strip()[:300]}")
    for s in LOCAL_STAGES:
        if _stage(j, s).get("state") == "failed":
            j["stages"][s] = {"state": "pending"}
    j, snap = _refresh(job, ex)
    _push_job(j, ex)
    return {**_view(j, snap), "resumed": True,
            "note": "driver relaunched; finished stages are skipped"}


def _fetch_optional(ex: Executor, job: str, rel: str, notes: list) -> bool:
    try:
        ex.fetch(f"{learn_box.job_dir(job)}/{rel}",
                 os.path.join(local_dir(job), rel))
        return True
    except ExecutorError as e:
        notes.append(f"{rel}: {e}")
        return False


def _metrics_now(ex: Executor, job: str) -> None:
    """metrics.tsv from train.log as it stands, written locally."""
    rc, text = ex.run(
        f"L=\"{learn_box.RUNS_SH}/{job}/train.log\"\n"
        f"[ -f \"$L\" ] && tr -d '\\033' < \"$L\" | "
        f"awk '{learn_box.METRICS_AWK}'\nexit 0\n")
    if "iteration\t" in text:
        path = os.path.join(local_dir(job), "metrics.tsv")
        with open(path, "w") as f:
            f.write(text[text.index("iteration\t"):])


def _train_terms(ex: Executor, job: str) -> dict:
    rc, text = ex.run(f"tail -n 200 \"{learn_box.RUNS_SH}/{job}/train.log\" "
                      f"2>/dev/null; exit 0\n")
    return parse_reward_terms(text)


def _judge(j: dict) -> dict:
    """Gemini on the evaluation clip, when there is a key and a clip."""
    mode = j["spec"]["eval"].get("judge", "auto")
    if mode == "no":
        return {"state": "skipped", "reason": "not asked for"}
    if not os.environ.get("GEMINI_API_KEY"):
        return {"state": "skipped", "reason": "no GEMINI_API_KEY here"}
    d = os.path.join(local_dir(j["job"]), "eval")
    clip = next((os.path.join(d, f) for f in ("render.mp4", "clip.mp4")
                 if os.path.isfile(os.path.join(d, f))), None)
    if not clip:
        return {"state": "skipped", "reason": "no clip to judge"}
    from . import judge
    describe = j["spec"].get("describe") or (
        f"whatever behavior the training task {j['task_id']} rewards")
    try:
        v = judge.review(clip, describe)
    except judge.JudgeError as e:
        return {"state": "failed", "reason": str(e), "clip": clip}
    return {"state": "ok", "clip": clip, "verdict": v}


def finalize(job: str, executor: Executor | None = None) -> dict:
    """The local stages: pull artifacts, judge, report, deploy."""
    ex = _executor(executor)
    j, snap = _refresh(job, ex)
    if j.get("box_state") != "done":
        raise LearnError(f"job {job}'s box side is {j.get('box_state')}, "
                         f"not done")
    d = local_dir(job)
    notes: list = []
    rep_stage = _stage(j, "report")
    if rep_stage.get("state") != "ok" or not os.path.isfile(
            os.path.join(d, "report.json")):
        _set_stage(j, "report", "running")
        save_job(j)
        try:
            # publish/ exists only where the box has `publish`
            need = ["metrics.tsv", "policy.onnx"]
            if j.get("facts", {}).get("publish") != "missing":
                need.append("publish/manifest.json")
            for rel in need:
                ex.fetch(f"{learn_box.job_dir(job)}/{rel}",
                         os.path.join(d, rel))
        except ExecutorError as e:
            _set_stage(j, "report", "failed", f"could not pull back the "
                       f"artifacts: {e}")
            j["state"] = "failed"
            save_job(j)
            raise LearnError(str(e)) from e
        for rel in ("publish/README.md", "check.log", "repo.diff"):
            if rel.startswith("publish/") and "publish/manifest.json" not in need:
                continue
            _fetch_optional(ex, job, rel, notes)
        evs = j["spec"]["eval"]
        if evs.get("bench"):
            _fetch_optional(ex, job, "eval/bench.md", notes)
        if evs.get("render"):
            _fetch_optional(ex, job, "eval/render.mp4", notes)
        if evs.get("clip"):
            _fetch_optional(ex, job, "eval/clip.mp4", notes)
        io = onnx_io(os.path.join(d, "policy.onnx"))
        j["layout"] = {**detect_layout(io["obs_len"], io["action_len"],
                                       io["metadata"].get("layout")),
                       "metadata": io["metadata"]}
        _stage(j, "evaluate")["judge"] = _judge(j)
        rep = build_report(j, _train_terms(ex, job))
        if notes:
            rep["notes"] = notes
        _set_stage(j, "report", "ok", f"verdict {rep['verdict']}")
        _write_report(j, rep)
    with open(os.path.join(d, "report.json")) as f:
        rep = json.load(f)

    dep_stage = _stage(j, "deploy")
    if dep_stage.get("state") not in ("ok", "skipped"):
        if rep["verdict"] in ("failed", "rejected") and \
                j["spec"].get("deploy") == "sim":
            dep = {"state": "skipped", "target": "sim",
                   "detail": f"verdict is {rep['verdict']}; not swapping it "
                             f"into the sim",
                   "robot": robot_plan(j, j["layout"])}
        else:
            _set_stage(j, "deploy", "running")
            dep = deploy(j, j["layout"])
        _set_stage(j, "deploy", dep["state"], dep["detail"],
                   target=dep["target"])
        rep["deploy"] = dep
        rep["stages"] = _stage_list(j)
        rep["summary"] = _summary(rep)
        _write_report(j, rep)
    j["state"] = _overall(j, j.get("box_state"))
    save_job(j)
    _push_job(j, ex)
    _push_report(j, rep, ex)
    return {"ok": True, **rep, "state": j["state"],
            "local_dir": d, "next": _next_hint(j)}


def _write_report(j: dict, rep: dict) -> None:
    path = os.path.join(local_dir(j["job"]), "report.json")
    with open(path + ".part", "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    os.replace(path + ".part", path)
    save_job(j)


def _push_report(j: dict, rep: dict, ex: Executor) -> None:
    try:
        ex.run(learn_box.put_script(j["job"], "report.json",
                                    json.dumps(rep, indent=2)))
    except train.TrainError:
        pass


def report(job: str | None = None, executor: Executor | None = None) -> dict:
    """The job's report — finishing the local stages first if they are due.

    A failed or stopped job gets a failure report (what failed, the log's
    diagnosis, how far training got) and no deploy.
    """
    ex = _executor(executor)
    job = _check_job(job or _latest_job())
    j, snap = _refresh(job, ex)
    state = j["state"]
    if state == "running":
        raise LearnError(f"job {job} is still running (stage "
                         f"{current_stage(j)}) — poll duck_learn_status; "
                         f"the report is written when the box is done")
    if j.get("box_state") == "done":
        return finalize(job, ex)
    notes: list = []
    # A run that died mid-train has no metrics.tsv yet (pick writes it), so
    # the curve so far is parsed from train.log now.
    _metrics_now(ex, job)
    rep = build_report(j, _train_terms(ex, job))
    rep["failure"] = _failure(j, snap)
    rep["state"] = state
    if notes:
        rep["notes"] = notes
    _write_report(j, rep)
    return {"ok": True, **rep, "local_dir": local_dir(job),
            "next": _next_hint(j)}


def list_jobs(remote: bool = False, executor: Executor | None = None
              ) -> dict:
    """The jobs this machine knows, newest first (last known state)."""
    home = local_home()
    jobs = []
    if os.path.isdir(home):
        for name in os.listdir(home):
            path = os.path.join(home, name, "job.json")
            if not os.path.isfile(path):
                continue
            try:
                with open(path) as f:
                    j = json.load(f)
            except (OSError, ValueError):
                continue
            rep_path = os.path.join(home, name, "report.json")
            verdict = None
            if os.path.isfile(rep_path):
                try:
                    with open(rep_path) as f:
                        verdict = json.load(f).get("verdict")
                except (OSError, ValueError):
                    pass
            jobs.append({"job": j["job"], "task_id": j["task_id"],
                         "created": j.get("created"),
                         "state": j.get("state"),
                         "stage": current_stage(j), "verdict": verdict})
    jobs.sort(key=lambda r: r.get("created") or "", reverse=True)
    out = {"ok": True, "jobs": jobs, "count": len(jobs),
           "note": "last known state; duck_learn_status reads the box"}
    if remote:
        rc, text = _executor(executor).run(learn_box.list_script())
        out["box"] = [{"job": a, "last_event": b}
                      for a, _, b in (ln.partition("\t")
                                      for ln in text.splitlines() if ln)]
    return out


def new_task(name: str, source: str, dry_run: bool = False,
             executor: Executor | None = None) -> dict:
    """Scaffold a new task in the box's microduck_rl, cloned from `source`."""
    from . import learn_scaffold
    script, n = learn_scaffold.scaffold_script(name, source)
    out = {"ok": True, "task_id": n["task_id"], "source": n["source"],
           "files": [n["module_path"], n["test_path"],
                     f"{learn_scaffold.TASKS_REL}/__init__.py (appended)"],
           "experiment_name": n["experiment"],
           "module": learn_scaffold.module_text(n)}
    if dry_run:
        return {**out, "applied": False, "script": script,
                "note": "dry run — nothing was sent to the box"}
    rc, text = _executor(executor).run(script, timeout=train.TASKS_TIMEOUT_S
                                       * 2)
    if "REGISTERED" not in text or rc != 0:
        reason = text.strip().splitlines()[0] if text.strip() else f"rc={rc}"
        raise LearnError(f"new-task did not apply ({reason}): "
                         f"{text.strip()[:600]}")
    train._TASKS_CACHE.clear()
    return {**out, "applied": True,
            "next": (f"edit customize() in ~/microduck_rl/"
                     f"{n['module_path']}, then duck_learn_start("
                     f"task_id={n['task_id']!r}) — its smoke run is the "
                     f"first proof the new reward builds"),
            "note": "written on the box, not committed; the job records "
                    "the diff as provenance"}


def wait(job: str, executor: Executor | None = None, poll_s: float = POLL_S,
         echo=None) -> dict:
    """Block until the box side ends, then finish (CLI convenience)."""
    ex = _executor(executor)
    last = None
    while True:
        v = status(job, ex)
        line = (v["state"], v["stage"],
                (v.get("progress") or {}).get("iteration"))
        if echo and line != last:
            prog = v.get("progress")
            echo(f"[{datetime.now():%H:%M:%S}] {v['state']} {v['stage']}"
                 + (f" {prog['iteration'] + 1}/{prog['total']}" if prog
                    else "")
                 + (f" eta {v['eta']}" if v.get("eta") else ""))
            last = line
        if v["state"] != "running":
            break
        time.sleep(poll_s)
    if v["state"] in ("box-done", "done", "failed", "stopped",
                      "interrupted"):
        return report(job, ex)
    return v


# --------------------------------------------------------------------------
# `duck learn ...`
# --------------------------------------------------------------------------

ACTIONS = ("start", "status", "resume", "stop", "list", "report", "new-task")


def add_arguments(p) -> None:
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("arg", nargs="?", default=None,
                   help="task id for start, job id for status/resume/stop/"
                        "report, the new task's name for new-task")
    p.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                   help="training iterations, always passed explicitly "
                        f"(default {DEFAULT_ITERATIONS})")
    p.add_argument("--num-envs", type=int, default=train.DEFAULT_NUM_ENVS,
                   help="parallel envs for the real run (the smoke run is "
                        f"always {train.SMOKE_NUM_ENVS})")
    p.add_argument("--no-smoke-skip", action="store_true",
                   dest="force_smoke",
                   help="run the smoke test even if this task already passed "
                        "one at this commit")
    p.add_argument("--pick", choices=learn_box.PICKS, default="final",
                   help="which checkpoint to export: the final one, or the "
                        "best by mean reward")
    p.add_argument("--deploy", choices=DEPLOYS, default="none",
                   help="sim: swap into the running sim if the layouts "
                        "agree; robot: prepare the publish/robotctl "
                        "commands (never run)")
    p.add_argument("--role", choices=SIM_ROLES, default=None,
                   help="the sim role --deploy sim replaces (default: the "
                        "task family's)")
    p.add_argument("--eval", default="auto",
                   help="auto, none, or a comma list of "
                        f"{','.join(EVAL_STEPS)}")
    p.add_argument("--describe", default=None,
                   help="what the policy should do, for the judge")
    p.add_argument("--kind", choices=learn_box.KINDS, default=None,
                   help="episodic or perpetual (default: the family's)")
    p.add_argument("--duration-s", type=float, default=None,
                   help="episodic length for the manifest")
    p.add_argument("--skill-name", default=None,
                   help="the policy's name in the manifest")
    p.add_argument("--no-video", action="store_false", dest="video",
                   help="skip training-video capture (no clip to judge)")
    p.add_argument("--logger", choices=learn_box.LOGGERS, default="offline",
                   help="offline: wandb with WANDB_MODE=offline (no "
                        "credentials on the box)")
    p.add_argument("--extra", default=None,
                   help="extra flags for the trainer, verbatim")
    p.add_argument("--from", dest="source", default=None,
                   help="new-task: the registered task to clone")
    p.add_argument("--wait", action="store_true",
                   help="start/resume: block until the box is done, then "
                        "write the report")
    p.add_argument("--poll-s", type=float, default=POLL_S,
                   help="--wait: seconds between status reads")
    p.add_argument("--remote", action="store_true",
                   help="list: also list the jobs on the box")
    p.add_argument("--dry-run", action="store_true",
                   help="start/new-task: print the scripts, send nothing")


def run(args, executor: Executor | None = None) -> int:
    import sys
    try:
        a = args.action
        if a == "start":
            if not args.arg:
                raise LearnError("start which task? (duck train tasks "
                                 "lists them)")
            out = start(args.arg, iterations=args.iterations,
                        num_envs=args.num_envs, force_smoke=args.force_smoke,
                        deploy_to=args.deploy, role=args.role,
                        eval=args.eval, describe=args.describe,
                        pick=args.pick, video=args.video,
                        logger=args.logger, extra_args=args.extra,
                        kind=args.kind, duration_s=args.duration_s,
                        skill_name=args.skill_name, dry_run=args.dry_run,
                        executor=executor)
            if args.wait and out.get("started"):
                print(json.dumps(out, indent=2))
                out = wait(out["job"], executor, args.poll_s,
                           echo=lambda s: print(s, file=sys.stderr))
        elif a == "status":
            out = status(args.arg, executor)
        elif a == "resume":
            out = resume(args.arg, executor)
            if args.wait and out.get("state") == "running":
                out = wait(args.arg, executor, args.poll_s,
                           echo=lambda s: print(s, file=sys.stderr))
        elif a == "stop":
            if not args.arg:
                raise LearnError("stop which job? (duck learn list)")
            out = stop(args.arg, executor)
        elif a == "list":
            out = list_jobs(remote=args.remote, executor=executor)
        elif a == "report":
            out = report(args.arg, executor)
        else:
            if not args.arg or not args.source:
                raise LearnError("new-task needs a name and --from <task>: "
                                 "duck learn new-task PoliteBow --from "
                                 "Mjlab-StandUp-Flat-MicroDuck")
            out = new_task(args.arg, args.source, dry_run=args.dry_run,
                           executor=executor)
    except train.TrainError as e:
        print(json.dumps({"ok": False, "error": str(e)}, indent=2))
        return 1
    if args.action in ("start", "new-task") and args.dry_run:
        print(out.pop("driver", None) or out.get("script", ""))
        out.pop("script", None)
        out.pop("module", None)
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1
