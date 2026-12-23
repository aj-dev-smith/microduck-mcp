"""The learn job's box side: every script it sends, built as plain text.

learn.py decides; this module writes the shell that carries the decision out
on the GPU box. The split is the same one train.py makes, for the same
reason: a script is the one artifact a person can read before twelve hours
of GPU time depend on it, so each one is a pure function of its inputs and
the tests (and `duck learn start --dry-run`) can show exactly what will run.

## One driver per job, in tmux

The box-side stages — validate, smoke, train, pick, export, check, evaluate —
run as ONE script, `~/duck-runs/<job>/driver.sh`, inside tmux session
`duck-learn-<job>`. Nothing on this machine has to stay awake for a job to
progress: a laptop lid closing, an ssh drop or an MCP server restart costs
nothing, and `status` is a read of files the driver leaves behind.

Each stage is guarded by a marker in `done/`, so re-running the driver is
resuming it: finished stages are skipped, an interrupted stage starts over,
and training picks up from the job's newest checkpoint rather than from
iteration zero. That is the whole of `duck learn resume`.

## What the driver leaves behind

    events.tsv   stage <TAB> event <TAB> time <TAB> detail, append-only.
                 Events: start, ok, skipped, failed, stopped, note.
                 The local side rebuilds every stage's record from this.
    facts.tsv    key <TAB> value, append-only, last one wins (commit,
                 dirty, gpu, checkpoint, obs_len, ...).
    <stage>.log  each stage's own output: validate, smoke, train, export,
                 check, eval/*.
    metrics.tsv  one row per training iteration, extracted from train.log
                 by METRICS_AWK (see below for why the log, not wandb).
    policy.onnx  the export; publish/ holds publish --dry-run's output.

## Metrics without wandb credentials

The box stays credential-free. rsl_rl prints the same per-iteration block
(`Learning iteration N/M`, `Mean reward:`, `ETA:` ...) to stdout under every
logger, and the driver tees it to train.log — so the log is the one metrics
source that exists no matter how the run was configured, and METRICS_AWK
reduces it to a table. The trainer runs with `WANDB_MODE=offline` by
default: rsl_rl's tested wandb code path, writing nothing off the box and
needing no API key (`--agent.logger tensorboard` is untested upstream). The
TensorBoard event files are a second copy either way — rsl_rl's wandb writer
subclasses TensorBoard's SummaryWriter on the same log directory — but
reading them needs the tensorboard package, and the log needs only awk.
"""

import shlex
from dataclasses import dataclass, field

from . import train

RUNS_DIR = "~/duck-runs"
SESSION_PREFIX = "duck-learn"

# rsl_rl's periodic checkpoints are a few MB each, but a run that hits a
# full disk dies inside torch.save and loses everything since the last one
# (train.py's failure table lists it for a reason). 5 GB is generous for a
# job's checkpoints, clips and wandb's offline files, and still a refusal
# before the GPU spends the night on a run that cannot finish.
MIN_FREE_GB = 5

# A smoke job is train.py's smoke run: 64 envs, 5 iterations.
SMOKE_NUM_ENVS = train.SMOKE_NUM_ENVS
SMOKE_ITERATIONS = train.SMOKE_ITERATIONS

LOGGERS = ("offline", "wandb", "tensorboard")
PICKS = ("final", "best")
KINDS = ("episodic", "perpetual")

# The trainer's stdout -> metrics.tsv. Fed through `tr -d '\033'` first:
# rsl_rl bolds the iteration banner, and leaving the stray `[1m` around the
# text is harmless where an escape byte in an awk regex is not (mawk, gawk
# and BSD awk disagree about octal escapes). A row is emitted when its
# block's ETA line arrives — rsl_rl prints a block in one write, so a row
# is complete or absent. No single quotes in here: it is pasted inside a
# single-quoted shell word.
METRICS_HEADER = ("iteration", "total", "mean_reward", "mean_episode_length",
                  "steps_per_second", "elapsed", "eta")
METRICS_AWK = r"""
function emit() {
  if (it != "") print it "\t" tot "\t" r "\t" l "\t" sps "\t" el "\t" eta
  it = ""
}
BEGIN { print "iteration\ttotal\tmean_reward\tmean_episode_length\tsteps_per_second\telapsed\teta" }
/Learning iteration [0-9]+\/[0-9]+/ {
  emit()
  s = substr($0, match($0, /Learning iteration [0-9]+\/[0-9]+/), RLENGTH)
  sub(/Learning iteration /, "", s)
  split(s, a, "/")
  it = a[1]; tot = a[2]
  r = "-"; l = "-"; sps = "-"; el = "-"; eta = "-"
  next
}
it != "" && /^ *Mean reward:/ { r = $NF }
it != "" && /^ *Mean episode length:/ { l = $NF }
it != "" && /^ *Steps per second:/ { sps = $NF }
it != "" && /^ *Time elapsed:/ { el = $NF }
it != "" && /^ *ETA:/ { eta = $NF; emit() }
END { emit() }
""".strip("\n")


def _home(path: str) -> str:
    """`~/x` -> `$HOME/x`, for use inside double quotes where `~` is dead."""
    return "$HOME/" + path[2:] if path.startswith("~/") else path


REPO_SH = _home(train.REPO)
UV_SH = _home(train.UV)
RUNS_SH = _home(RUNS_DIR)


@dataclass
class Spec:
    """Everything the driver needs to know, fixed when the job starts."""

    job: str
    task_id: str
    iterations: int
    num_envs: int = train.DEFAULT_NUM_ENVS
    video: bool = True
    logger: str = "offline"
    extra_args: str | None = None
    force_smoke: bool = False
    pick: str = "final"
    skill_name: str = "policy"
    kind: str = "episodic"
    duration_s: float | None = 4.0
    bench: list[str] = field(default_factory=list)   # argv after `uv run`
    render_mode: str | None = None
    clip: bool = False

    def __post_init__(self):
        train.check_task_id(self.task_id)
        if not _SAFE_WORD(self.job):
            raise train.TrainError(f"job id {self.job!r} is not a safe name")
        if not _SAFE_WORD(self.skill_name):
            raise train.TrainError(
                f"skill name {self.skill_name!r}: letters, digits, - and _")
        if self.iterations < 1:
            raise train.TrainError(f"iterations is {self.iterations}")
        if self.num_envs < 1:
            raise train.TrainError(f"num_envs is {self.num_envs}")
        if self.logger not in LOGGERS:
            raise train.TrainError(f"logger must be one of {LOGGERS}")
        if self.pick not in PICKS:
            raise train.TrainError(f"pick must be one of {PICKS}")
        if self.kind not in KINDS:
            raise train.TrainError(f"kind must be one of {KINDS}")
        if self.kind == "episodic" and not (self.duration_s or 0) > 0:
            raise train.TrainError("an episodic policy needs duration_s > 0 "
                                   "(publish refuses one without)")


def _SAFE_WORD(s: str) -> bool:
    import re
    return bool(s) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) is not None


def session_for(job: str) -> str:
    return f"{SESSION_PREFIX}-{job}"


def job_dir(job: str) -> str:
    return f"{RUNS_DIR}/{job}"


def _q(s) -> str:
    return shlex.quote(str(s))


def _array(name: str, words: list[str]) -> str:
    """A bash array assignment, each word quoted once."""
    return f"{name}=({' '.join(_q(w) for w in words)})"


def _expand(name: str) -> str:
    """`"${A[@]}"` that survives `set -u` on an empty array in old bash."""
    return f'${{{name}[@]+"${{{name}[@]}}"}}'


def logger_args(logger: str) -> tuple[str, list[str]]:
    """(environment line, trainer flags) for a logger choice.

    `offline` and `tensorboard` never touch the network. Model upload is off
    under offline wandb because "upload" there means copying every
    checkpoint into ./wandb/ — the disk filling up twice as fast for a
    sync nobody asked for.
    """
    if logger == "offline":
        return ("export WANDB_MODE=offline",
                ["--agent.upload-model", "False"])
    if logger == "tensorboard":
        return ("", ["--agent.logger", "tensorboard"])
    return ("", [])


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------

# What the trainer's video recorder needs: an offscreen MuJoCo renderer.
GL_PROBE = ("import mujoco; "
            "m = mujoco.MjModel.from_xml_string("
            "'<mujoco><worldbody><geom size=\".1\"/></worldbody></mujoco>'); "
            "mujoco.Renderer(m, 16, 16).render(); print('gl ok')")


# The check stage's fallback on a box whose microduck_rl has no `publish`.
SHAPE_PROBE = ("import sys, onnxruntime as ort; "
               "s = ort.InferenceSession(sys.argv[1]); "
               "print('[shape] %d -> %d' % (s.get_inputs()[0].shape[-1], "
               "s.get_outputs()[0].shape[-1]))")


def _needed_files(spec: Spec) -> list[str]:
    """The microduck_rl eval tools the job will run; validate notes any missing
    (evaluate is never fatal, so a missing one costs a bench, not the job)."""
    need = []
    if spec.bench:
        need.append(spec.bench[0])
    if spec.render_mode:
        need.append("scripts/render_policy.py")
    return need


def driver_script(spec: Spec) -> str:
    """The job, as one resumable bash script (see the module docstring)."""
    env_line, log_flags = logger_args(spec.logger)
    extra = shlex.split(spec.extra_args) if spec.extra_args else []
    publish_kind = ["--kind", spec.kind]
    if spec.kind == "episodic":
        publish_kind += ["--duration-s", f"{float(spec.duration_s):g}"]
    last_smoke = SMOKE_ITERATIONS - 1
    run_globs = ('"$REPO"/logs/rsl_rl/*/*_"$RUN_TAG" '
                 '"$REPO"/logs/rsl_rl/*/*_"$RUN_TAG"-r[0-9]*')

    head = f"""\
#!/usr/bin/env bash
# duck learn job {spec.job} — written by microduck-mcp (train/learn_box.py).
# Re-running this file resumes the job: a stage with a marker in done/ is
# skipped, and training continues from the job's newest checkpoint.
set -u
set -o pipefail
JOB={_q(spec.job)}
TASK={_q(spec.task_id)}
DIR="{RUNS_SH}/$JOB"
REPO="{REPO_SH}"
UV="{UV_SH}"
ITERS={int(spec.iterations)}
ENVS={int(spec.num_envs)}
SMOKE_ENVS={SMOKE_NUM_ENVS}
SMOKE_ITERS={SMOKE_ITERATIONS}
FORCE_SMOKE={1 if spec.force_smoke else 0}
PICK={_q(spec.pick)}
SKILL={_q(spec.skill_name)}
VIDEO={"True" if spec.video else "False"}
MIN_FREE_GB={MIN_FREE_GB}
WSL_NVSMI="${{WSL_NVSMI:-/usr/lib/wsl/lib/nvidia-smi}}"
RUN_TAG="learn-$JOB"
{_array("LOGGER_ARGS", log_flags)}
{_array("EXTRA", extra)}
{_array("KIND_ARGS", publish_kind)}
{_array("NEEDS_FILES", _needed_files(spec))}
{env_line}
cd "$DIR" || exit 1
mkdir -p done eval

now() {{ date '+%Y-%m-%dT%H:%M:%S%z'; }}
clean() {{ printf '%s' "$*" | tr '\\t\\n' '  ' | cut -c1-300; }}
ev() {{ printf '%s\\t%s\\t%s\\t%s\\n' "$1" "$2" "$(now)" "$(clean "${{3:-}}")" >> "$DIR/events.tsv"; }}
fact() {{ printf '%s\\t%s\\n' "$1" "$(clean "$2")" >> "$DIR/facts.tsv"; }}
getfact() {{ awk -F'\\t' -v k="$1" '$1 == k {{ v = $2 }} END {{ print v }}' "$DIR/facts.tsv" 2>/dev/null; }}
is_done() {{ [ -e "$DIR/done/$1" ]; }}
mark_ok() {{ : > "$DIR/done/$1"; ev "$1" ok "${{2:-}}"; }}
die() {{ ev "$STAGE" failed "$1"; ev driver failed "$STAGE"; exit 1; }}
STAGE=driver
trap 'ev "$STAGE" stopped "interrupted (Ctrl-C or kill)"; ev driver stopped "$STAGE"; exit 130' INT TERM HUP
ev driver start "$(hostname 2>/dev/null)"
"""

    validate = """\
# -- validate: the box can run this job at all -------------------------------
STAGE=validate
if ! is_done validate; then
  ev validate start
  [ -x "$UV" ] || die "uv not found at $UV"
  git -C "$REPO" rev-parse HEAD >/dev/null 2>&1 || die "$REPO is not a git checkout of microduck_rl"
  fact commit "$(git -C "$REPO" rev-parse HEAD)"
  fact branch "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  git -C "$REPO" status --porcelain > "$DIR/repo.status" 2>/dev/null
  { git -C "$REPO" diff HEAD
    git -C "$REPO" ls-files --others --exclude-standard | while IFS= read -r f; do
      git -C "$REPO" diff --no-index -- /dev/null "$f"
    done; } > "$DIR/repo.diff" 2>/dev/null
  if [ -s "$DIR/repo.status" ]; then fact dirty true; else fact dirty false; fi
  FREE_KB=$(df -Pk "$REPO" | awk 'NR == 2 { print $4 }')
  fact disk_free_gb "$((${FREE_KB:-0} / 1048576))"
  [ "${FREE_KB:-0}" -ge $((MIN_FREE_GB * 1048576)) ] || die "only $((${FREE_KB:-0} / 1048576)) GB free under $REPO (need $MIN_FREE_GB) — a run that fills the disk dies mid-save"
  # WSL puts nvidia-smi in /usr/lib/wsl/lib, which only interactive shells
  # get on PATH: an ssh-launched driver would otherwise see "no GPU".
  NVSMI=$(command -v nvidia-smi 2>/dev/null || echo "$WSL_NVSMI")
  GPU=$("$NVSMI" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
  fact gpu "${GPU:-none}"
  [ -n "$GPU" ] || ev validate note "nvidia-smi found no GPU"
  # mjlab's list-envs exits with the number of tasks it listed (1.3.0's
  # main returns the count through sys.exit), so its rc is no verdict: a
  # healthy box exits 51. The table is the verdict.
  ( cd "$REPO" && "$UV" run list-envs ) > "$DIR/validate.log" 2>&1
  LE_RC=$?
  if ! awk -F'|' -v t="$TASK" '{ gsub(/[ \\t]/, "", $3); if ($3 == t) f = 1 } END { exit !f }' "$DIR/validate.log"; then
    grep -q '^|' "$DIR/validate.log" || die "uv run list-envs printed no task table, rc=$LE_RC (see validate.log)"
    die "$TASK is not registered on the box (uv run list-envs)"
  fi
  # The stages after train use tools from a recent microduck_rl. Say what
  # a stale checkout lacks now, not after a night of GPU time.
  OLD="the checkout ($(getfact branch) at $(getfact commit | cut -c1-9)) predates it"
  [ -f "$REPO/scripts/export.py" ] || die "$REPO has no scripts/export.py, which the export stage runs: $OLD"
  for f in ${NEEDS_FILES[@]+"${NEEDS_FILES[@]}"}; do
    [ -f "$REPO/$f" ] || ev validate note "$REPO has no $f: $OLD, so evaluate will skip it"
  done
  if grep -Eq '^publish *=' "$REPO/pyproject.toml" 2>/dev/null; then
    fact publish present
  else
    fact publish missing
    ev validate note "$REPO has no publish command: $OLD (develop e2b81dbd), so check will only read the ONNX's shape"
  fi
  if [ "$(getfact dirty)" = true ]; then DIRTY=" (uncommitted changes; diff saved to repo.diff)"; else DIRTY=""; fi
  mark_ok validate "commit $(getfact commit | cut -c1-9)$DIRTY"
fi
"""

    smoke = f"""\
# -- smoke: 64 envs / 5 iterations must pass before the real run -------------
STAGE=smoke
if ! is_done smoke; then
  SMOKE_OK="{RUNS_SH}/.smoke-ok/$TASK@$(getfact commit)"
  if [ "$FORCE_SMOKE" = 0 ] && [ "$(getfact dirty)" = false ] && [ -e "$SMOKE_OK" ]; then
    : > "$DIR/done/smoke"
    ev smoke skipped "passed at this commit already (job $(cat "$SMOKE_OK"))"
  else
    ev smoke start "$SMOKE_ENVS envs, $SMOKE_ITERS iterations"
    ( cd "$REPO" && "$UV" run train "$TASK" --env.scene.num-envs "$SMOKE_ENVS" --agent.max-iterations "$SMOKE_ITERS" --video False --agent.run-name "$RUN_TAG-smoke" {_expand("LOGGER_ARGS")} ) 2>&1 | tee "$DIR/smoke.log"
    rc=${{PIPESTATUS[0]}}
    echo "[duck-train] exit rc=$rc at $(now)" >> "$DIR/smoke.log"
    [ "$rc" = 0 ] || die "smoke run exited rc=$rc"
    SDIR=$(ls -td "$REPO"/logs/rsl_rl/*/*_"$RUN_TAG-smoke" 2>/dev/null | head -n 1)
    [ -n "$SDIR" ] && [ -e "$SDIR/model_{last_smoke}.pt" ] || die "smoke run wrote no final checkpoint (model_{last_smoke}.pt)"
    if [ "$(getfact dirty)" = false ]; then
      mkdir -p "{RUNS_SH}/.smoke-ok" && echo "$JOB" > "$SMOKE_OK"
    fi
    mark_ok smoke "passed ($(basename "$SDIR"))"
  fi
fi
"""

    train_stage = f"""\
# -- train: the real run, resumed from the newest checkpoint if there is one -
STAGE=train
if ! is_done train; then
  LAST=-1; LASTDIR=""
  for d in {run_globs}; do
    [ -d "$d" ] || continue
    for f in "$d"/model_*.pt; do
      [ -e "$f" ] || continue
      n=${{f##*/model_}}; n=${{n%.pt}}
      case "$n" in ''|*[!0-9]*) continue ;; esac
      if [ "$n" -gt "$LAST" ]; then LAST=$n; LASTDIR=$d; fi
    done
  done
  if [ "$LAST" -ge $((ITERS - 1)) ]; then
    mark_ok train "already trained to iteration $LAST"
  else
    if [ "$LAST" -ge 0 ]; then
      N=$(ls -d {run_globs} 2>/dev/null | wc -l | tr -d ' ')
      NAME="$RUN_TAG-r$N"
      LEFT=$((ITERS - LAST))
      # load-run is a regex rsl_rl re.match-es, taking the alphabetically
      # last hit: anchored, so a -smoke or -rN sibling with the same
      # timestamp prefix can never be the run it resumes.
      RESUME=(--agent.resume True --agent.load-run "$(basename "$LASTDIR")\\$" --agent.load-checkpoint "model_$LAST\\.pt\\$")
      ev train start "resuming from model_$LAST.pt: $LEFT more iterations, $ENVS envs"
    else
      NAME="$RUN_TAG"
      LEFT=$ITERS
      RESUME=()
      ev train start "$ITERS iterations, $ENVS envs"
    fi
    # --video True needs a headless EGL context on the CUDA device: mjlab's
    # train pins MUJOCO_EGL_DEVICE_ID to the local rank (0 on one GPU). When
    # that device can't render (on the 4090's WSL the user is not in the
    # render group, so /dev/dri is refused) the trainer dies building its
    # renderer a minute in. Probe the same device first and train blind.
    if [ "$VIDEO" = True ] && ! ( cd "$REPO" && MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 "$UV" run python -c {_q(GL_PROBE)} ) > "$DIR/glprobe.log" 2>&1; then
      VIDEO=False
      ev train note "no headless rendering on the box ($(tail -n 1 "$DIR/glprobe.log")): training without video"
    fi
    echo "[duck-learn] train $NAME started $(now)" >> "$DIR/train.log"
    ( cd "$REPO" && "$UV" run train "$TASK" --env.scene.num-envs "$ENVS" --agent.max-iterations "$LEFT" --video "$VIDEO" --agent.run-name "$NAME" {_expand("RESUME")} {_expand("LOGGER_ARGS")} {_expand("EXTRA")} ) 2>&1 | tee -a "$DIR/train.log"
    rc=${{PIPESTATUS[0]}}
    echo "[duck-train] exit rc=$rc at $(now)" >> "$DIR/train.log"
    [ "$rc" = 0 ] || die "trainer exited rc=$rc"
    mark_ok train "trained to iteration $((ITERS - 1))"
  fi
fi
"""

    pick = f"""\
# -- pick: which checkpoint becomes the policy ---------------------------------
STAGE=pick
if ! is_done pick; then
  ev pick start "$PICK"
  tr -d '\\033' < "$DIR/train.log" | awk '{METRICS_AWK}' > "$DIR/metrics.tsv"
  : > "$DIR/checkpoints.tsv"
  for d in {run_globs}; do
    [ -d "$d" ] || continue
    for f in "$d"/model_*.pt; do
      [ -e "$f" ] || continue
      n=${{f##*/model_}}; n=${{n%.pt}}
      case "$n" in ''|*[!0-9]*) continue ;; esac
      printf '%s\\t%s\\n' "$n" "$f" >> "$DIR/checkpoints.tsv"
    done
  done
  [ -s "$DIR/checkpoints.tsv" ] || die "this job's training left no checkpoints"
  CHOSEN=$(awk -F'\\t' -v pick="$PICK" '
    NR == FNR {{ if ($1 ~ /^[0-9]+$/ && $3 != "-") rw[$1] = $3; next }}
    {{ n = $1 + 0
      if (!seen || n > maxn) {{ seen = 1; maxn = n; last = $0 }}
      if ((n in rw) && (!hb || rw[n] + 0 > br + 0 || (rw[n] + 0 == br + 0 && n > bn))) {{ hb = 1; br = rw[n]; bn = n; best = $0 }} }}
    END {{ if (pick == "best" && hb) print best "\\t" br "\\tbest"
          else print last "\\t" ((maxn in rw) ? rw[maxn] : "-") "\\tfinal" }}' "$DIR/metrics.tsv" "$DIR/checkpoints.tsv")
  CN=$(printf '%s' "$CHOSEN" | cut -f1)
  CK=$(printf '%s' "$CHOSEN" | cut -f2)
  CR=$(printf '%s' "$CHOSEN" | cut -f3)
  HOW=$(printf '%s' "$CHOSEN" | cut -f4)
  fact checkpoint "$CK"
  fact checkpoint_iter "$CN"
  fact checkpoint_reward "$CR"
  fact checkpoint_pick "$HOW"
  fact run_dir "$(dirname "$CK")"
  mark_ok pick "$HOW: model_$CN.pt (mean reward $CR)"
fi
"""

    export = """\
# -- export: checkpoint -> ONNX, normalizer baked in (the only safe path) -----
STAGE=export
if ! is_done export; then
  ev export start
  CK=$(getfact checkpoint)
  rm -f "$DIR/policy.onnx"
  ( cd "$REPO" && "$UV" run scripts/export.py "$TASK" --checkpoint-file "$CK" --onnx-file "$DIR/policy.onnx" --num-envs 1 ) > "$DIR/export.log" 2>&1 || die "scripts/export.py failed (see export.log)"
  [ -s "$DIR/policy.onnx" ] || die "export wrote no ONNX"
  mark_ok export "policy.onnx from $(basename "$CK")"
fi
"""

    check = f"""\
# -- check: publish --dry-run's shape gate and smoke run, no upload ----------
STAGE=check
if ! is_done check; then
  ev check start
  rm -rf "$DIR/publish" "$DIR/publish-$SKILL"
  # asked here too: a job resumed past validate under an older driver
  # never recorded the fact
  if ! grep -Eq '^publish *=' "$REPO/pyproject.toml" 2>/dev/null; then
  [ "$(getfact publish)" = missing ] || fact publish missing
  ( cd "$REPO" && "$UV" run python -c {_q(SHAPE_PROBE)} "$DIR/policy.onnx" ) > "$DIR/check.log" 2>&1 || die "could not read the ONNX's shape (see check.log)"
  DIMS=$(sed -n 's/^\\[shape\\] \\([0-9][0-9]*\\) -> \\([0-9][0-9]*\\)$/\\1 \\2/p' "$DIR/check.log" | head -n 1)
  [ -n "$DIMS" ] || die "could not read the ONNX's shape (see check.log)"
  fact obs_len "${{DIMS% *}}"
  fact action_len "${{DIMS#* }}"
  if [ "$DIMS" = "65 15" ]; then fact mouth robot; else fact mouth none; fi
  mark_ok check "$(getfact obs_len) -> $(getfact action_len), shape only: no publish on the box, nothing smoke-run"
  else
  ( cd "$DIR" && "$UV" run --project "$REPO" publish --onnx "$DIR/policy.onnx" --repo "local/microduck-$SKILL" --name "$SKILL" {_expand("KIND_ARGS")} --dry-run ) > "$DIR/check.log" 2>&1 || die "publish --dry-run refused the ONNX: $(grep -m 1 -i 'error' "$DIR/check.log")"
  mv "$DIR/publish-$SKILL" "$DIR/publish" || die "publish --dry-run wrote no publish-$SKILL/"
  DIMS=$(sed -n 's/^\\[publish\\] [^:]*: \\([0-9][0-9]*\\) -> \\([0-9][0-9]*\\).*/\\1 \\2/p' "$DIR/check.log" | head -n 1)
  [ -n "$DIMS" ] || die "could not read the ONNX's shape from publish's output"
  fact obs_len "${{DIMS% *}}"
  fact action_len "${{DIMS#* }}"
  fact mouth "$(sed -n 's/.*mouth: \\([a-z]*\\), ok.*/\\1/p' "$DIR/check.log" | head -n 1)"
  mark_ok check "$(getfact obs_len) -> $(getfact action_len), smoke-run clean"
  fi
fi
"""

    steps = []
    if spec.bench:
        steps.append(f"""\
  if ( cd "$REPO" && MUJOCO_GL=egl "$UV" run {' '.join(_q(a) for a in spec.bench)} "$DIR/policy.onnx" ) > "$DIR/eval/bench.md" 2>&1; then
    RAN="$RAN bench"
  else
    BAD="$BAD bench"; ev evaluate note "bench failed (see eval/bench.md)"
  fi
""")
    if spec.render_mode:
        steps.append(f"""\
  if ( cd "$REPO" && MUJOCO_GL=egl "$UV" run scripts/render_policy.py {_q(spec.render_mode)} "$DIR/policy.onnx" "$DIR/eval/render.mp4" ) > "$DIR/eval/render.log" 2>&1 && [ -s "$DIR/eval/render.mp4" ]; then
    RAN="$RAN render"
  else
    BAD="$BAD render"; ev evaluate note "render failed (see eval/render.log)"
  fi
""")
    if spec.clip:
        steps.append(f"""\
  CLIP=$(ls -t $(for d in {run_globs}; do [ -d "$d/videos/train" ] && echo "$d"/videos/train/*.mp4; done) 2>/dev/null | head -n 1)
  if [ -n "$CLIP" ] && cp "$CLIP" "$DIR/eval/clip.mp4"; then
    fact clip_source "$CLIP"; RAN="$RAN clip"
  else
    BAD="$BAD clip"; ev evaluate note "no training clip to copy (trained with --video False?)"
  fi
""")
    evaluate = (
        "# -- evaluate: benches / a rendered clip, run on the box; never fatal ----\n"
        "STAGE=evaluate\n"
        "if ! is_done evaluate; then\n"
        f"  ev evaluate start {_q(' '.join(s for s, on in (('bench', spec.bench), ('render', spec.render_mode), ('clip', spec.clip)) if on) or 'nothing to run')}\n"
        "  RAN=\"\"; BAD=\"\"\n"
        + "".join(steps)
        + "  mark_ok evaluate \"ran:${RAN:- nothing}${BAD:+; failed:$BAD}\"\n"
        "fi\n"
    )

    tail = """\
STAGE=driver
ev driver done
"""
    return "\n".join((head, validate, smoke, train_stage, pick, export,
                      check, evaluate, tail))


# --------------------------------------------------------------------------
# The verbs' scripts
# --------------------------------------------------------------------------

def _heredoc(path_sh: str, text: str, tag: str) -> str:
    """Write `text` verbatim to a file. The quoted tag turns off expansion;
    it is asserted absent from the text so the document cannot end early."""
    if any(line == tag for line in text.splitlines()):
        raise train.TrainError(f"heredoc tag {tag} occurs in its own text")
    body = text if text.endswith("\n") else text + "\n"
    return f"cat > {path_sh} <<'{tag}'\n{body}{tag}\n"


def launch_script(job: str, driver: str, job_json: str) -> str:
    """Refuse-or-launch, decided on the box so the check cannot go stale.

    One GPU, one job: any live `duck-train*` or `duck-learn-*` session is a
    refusal naming it — a second run would halve both and make every number
    either reports a lie. The job's files are written before tmux starts,
    so the driver never runs half-written. A driver that already ended
    (a validate failure takes under a second) still counts as started:
    its events say how it ended, and status reports them.
    """
    sess = session_for(job)
    d = f'"{RUNS_SH}/{job}"'
    return (
        f"mkdir -p {d} || exit 5\n"
        "for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do\n"
        "  case \"$s\" in\n"
        f"    duck-train|duck-train-*|{SESSION_PREFIX}-*)\n"
        "      echo \"REFUSED busy $s\"; exit 3 ;;\n"
        "  esac\n"
        "done\n"
        + _heredoc(f"{d}/job.json", job_json, "DUCK_JOB_JSON_EOF")
        + _heredoc(f"{d}/driver.sh", driver, "DUCK_DRIVER_EOF")
        + f"tmux new-session -d -s {_q(sess)} bash -l {d}/driver.sh || exit 6\n"
        "sleep 1\n"
        "echo \"INIT=$(ps -p 1 -o comm= 2>/dev/null)\"\n"
        f"tmux has-session -t {_q(sess)} 2>/dev/null && echo STARTED || {{\n"
        f"  grep -q '^driver\tstart' {d}/events.tsv 2>/dev/null && echo STARTED || echo DIED; }}\n"
    )


def status_script(job: str, tail: int = 120) -> str:
    """One read of everything `status` reports. Read-only by construction."""
    sess = session_for(job)
    d = f'"{RUNS_SH}/{job}"'
    return (
        f"D={d}\n"
        "echo '=== alive'\n"
        f"tmux has-session -t {_q(sess)} 2>/dev/null && echo ALIVE || echo GONE\n"
        "echo '=== exists'\n"
        "[ -d \"$D\" ] && echo YES || echo NO\n"
        "echo '=== events'\n"
        "cat \"$D/events.tsv\" 2>/dev/null\n"
        "echo '=== facts'\n"
        "cat \"$D/facts.tsv\" 2>/dev/null\n"
        "echo '=== metrics'\n"
        "if [ -f \"$D/train.log\" ]; then\n"
        f"  tr -d '\\033' < \"$D/train.log\" | awk '{METRICS_AWK}' | "
        "awk 'NR > 1 { n++; last = $0 } END { print n + 0; if (n) print last }'\n"
        "fi\n"
        "CUR=$(awk -F'\\t' '$1 != \"driver\" && $2 == \"start\" { s = $1 } "
        "END { print s }' \"$D/events.tsv\" 2>/dev/null)\n"
        "echo \"=== tail ${CUR:-none}\"\n"
        "[ -n \"$CUR\" ] && [ -f \"$D/$CUR.log\" ] && "
        f"tail -n {int(tail)} \"$D/$CUR.log\"\n"
        "exit 0\n"
    )


def stop_script(job: str, grace_s: float = train.STOP_GRACE_S) -> str:
    """Ctrl-C the driver (the trainer with it), then kill the session.

    The driver traps the interrupt and records `stopped` itself; the line
    written here covers a driver that was killed before its trap ran.
    """
    sess = _q(session_for(job))
    d = f'"{RUNS_SH}/{job}"'
    return (
        f"if ! tmux has-session -t {sess} 2>/dev/null; then\n"
        f"  echo 'NO SESSION {session_for(job)}'\n"
        "  exit 4\n"
        "fi\n"
        f"tmux send-keys -t {sess} C-c\n"
        f"sleep {float(grace_s):g}\n"
        f"tmux kill-session -t {sess} 2>/dev/null || true\n"
        f"grep -q 'driver\tstopped' {d}/events.tsv 2>/dev/null || "
        f"printf 'driver\\tstopped\\t%s\\tkilled by duck learn stop\\n' "
        f"\"$(date '+%Y-%m-%dT%H:%M:%S%z')\" >> {d}/events.tsv\n"
        f"tmux has-session -t {sess} 2>/dev/null && echo STILL_ALIVE "
        "|| echo STOPPED\n"
    )


def put_script(job: str, name: str, text: str) -> str:
    """Write one text file into the job directory (job.json, report.json)."""
    if "/" in name or not name:
        raise train.TrainError(f"bad file name {name!r}")
    d = f'"{RUNS_SH}/{job}"'
    return (f"mkdir -p {d} || exit 5\n"
            + _heredoc(f"{d}/{name}", text, "DUCK_FILE_EOF")
            + "echo WROTE\n")


def list_script() -> str:
    """The jobs the box knows about, newest first, with their last event."""
    return (
        f"for d in $(ls -td \"{RUNS_SH}\"/*/ 2>/dev/null); do\n"
        "  j=$(basename \"$d\")\n"
        "  last=$(tail -n 1 \"$d/events.tsv\" 2>/dev/null | tr '\\t' ' ')\n"
        "  printf '%s\\t%s\\n' \"$j\" \"$last\"\n"
        "done\n"
    )
