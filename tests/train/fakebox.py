"""A GPU box in a temp directory, for driving `duck learn` end to end.

The learn job's box side is generated bash, and generated bash is only
proven by running it. This builds a HOME that looks like the 4090's from
the scripts' point of view and runs them through LocalExecutor:

- `~/microduck_rl`, a real git repo with a tasks package, so validate's
  commit/dirty logic and new-task's scaffold run against git itself;
- `~/.local/bin/uv`, a stub that answers the five things the job runs:
  `list-envs` (the registry table, including tasks a scaffold registered),
  `train` (tyro-ish flag checks, rsl_rl's console blocks, periodic and
  final checkpoints, a training video, resume from a checkpoint),
  `scripts/export.py` (a REAL ONNX with the configured widths), `publish
  --dry-run` (the publish-<name>/ dir and its shape line), and the
  benches and renderer;
- a `tmux` stub that runs the session's command detached in its own
  process group, so Ctrl-C and kill behave like the real thing.

Behavior is steered through `~/.fakebox/config.json` (see DEFAULTS), read
fresh by every stub invocation, so a test can change it between calls:
die at an iteration, hold at one until released, a reward curve that
peaks, the legacy layout.

The ONNX is hand-encoded protobuf (MatMul + Tanh), because the `onnx`
package is not a dependency here; onnxruntime reads it, which is the
proof that matters.
"""

import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

from microduck_mcp.train.executor import LocalExecutor

BASE_TASKS = [
    "Mjlab-StandUp-Flat-MicroDuck",
    "Mjlab-VelStand-Flat-Backlash-MicroDuck",
    "Mjlab-BallKick-Flat-MicroDuck",
    "Mjlab-PoliteBow-Flat-MicroDuck",
]

DEFAULTS = {
    "save_interval": 3,
    "die_at": None,          # iteration at which train raises (once)
    "hold_at": None,         # iteration a real (not smoke) run waits at
    "reward": "rise",        # or "peak": max in the middle of the run
    "layout": [65, 15],
    "iter_sleep": 0.0,
    "fail_export": False,
    "no_gl": False,          # `uv run python -c` (the GL probe) fails
}


# --------------------------------------------------------------------------
# A minimal ONNX writer
# --------------------------------------------------------------------------

def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint(field << 3 | wire)


def _int(field: int, v: int) -> bytes:
    return _key(field, 0) + _varint(v)


def _bytes(field: int, b) -> bytes:
    if isinstance(b, str):
        b = b.encode()
    return _key(field, 2) + _varint(len(b)) + b


def _value_info(name: str, dims) -> bytes:
    shape = b"".join(_bytes(1, _int(1, d)) for d in dims)
    tensor_type = _int(1, 1) + _bytes(2, shape)        # elem_type FLOAT
    return _bytes(1, name) + _bytes(2, _bytes(1, tensor_type))


def onnx_bytes(obs: int, act: int, metadata: dict | None = None) -> bytes:
    """obs -> MatMul(W) -> Tanh -> actions, IR 8, opset 13."""
    w = struct.pack(f"<{obs * act}f", *([0.01] * (obs * act)))
    init = (_int(1, obs) + _int(1, act) + _int(2, 1) + _bytes(8, "W")
            + _bytes(9, w))
    nodes = (_bytes(1, _bytes(1, "obs") + _bytes(1, "W") + _bytes(2, "h")
                    + _bytes(3, "mm") + _bytes(4, "MatMul"))
             + _bytes(1, _bytes(1, "h") + _bytes(2, "actions")
                      + _bytes(3, "act") + _bytes(4, "Tanh")))
    graph = (nodes + _bytes(2, "policy") + _bytes(5, init)
             + _bytes(11, _value_info("obs", [1, obs]))
             + _bytes(12, _value_info("actions", [1, act])))
    model = (_int(1, 8) + _bytes(2, "fakebox") + _bytes(7, graph)
             + _bytes(8, _bytes(1, "") + _int(2, 13)))
    for k, v in (metadata or {}).items():
        model += _bytes(14, _bytes(1, k) + _bytes(2, str(v)))
    return model


# --------------------------------------------------------------------------
# The stubs (run by the box scripts; they import nothing from this repo)
# --------------------------------------------------------------------------

UV_STUB = r'''
import json, os, re, signal, struct, sys, time
from datetime import datetime

HOME = os.environ["HOME"]
FB = os.path.join(HOME, ".fakebox")
CFG = json.load(open(os.path.join(FB, "config.json")))
REPO = os.path.join(HOME, "microduck_rl")
sys.path.insert(0, FB)
from onnxwriter import onnx_bytes   # noqa: E402

def log_call(argv):
    with open(os.path.join(FB, "calls.log"), "a") as f:
        f.write(json.dumps({"cwd": os.getcwd(), "argv": argv}) + "\n")

def tasks():
    out = list(json.load(open(os.path.join(FB, "tasks.json"))))
    tdir = os.path.join(REPO, "src/mjlab_microduck/tasks")
    init = open(os.path.join(tdir, "__init__.py")).read()
    for f in sorted(os.listdir(tdir)):
        mod = f[:-3]
        if f.endswith("_env_cfg.py") and f".{mod} import" in init:
            m = re.search(r'^TASK_ID = "([^"]+)"', open(os.path.join(tdir, f)).read(), re.M)
            if m:
                out.append(m.group(1))
    return out

def list_envs():
    print("[mdp patch] noise mjlab prints on import")
    print("| # | Task ID |")
    print("|---|---------|")
    for i, t in enumerate(tasks()):
        print(f"| {i} | {t} |")
    # mjlab 1.3.0's main() returns the count through the console script's
    # sys.exit, so a healthy list-envs exits non-zero (51 on the real box).
    return len(tasks())

def flags(args, known, bools):
    """tyro-ish: --a.b-c VALUE pairs; a boolean without a value is the
    FlagConversionOff error the real trainer prints."""
    out, i = {}, 0
    while i < len(args):
        a = args[i]
        if not a.startswith("--"):
            print(f"Unrecognized arguments: {a}"); sys.exit(2)
        k = a[2:].replace("_", "-")
        if k not in known:
            print(f"Unrecognized arguments: {a}"); sys.exit(2)
        if i + 1 >= len(args) or args[i + 1].startswith("--"):
            print(f"Missing value for argument '{a}'"); sys.exit(2)
        v = args[i + 1]
        if k in bools and v not in ("True", "False"):
            print(f"Invalid value for {a}: {v}"); sys.exit(2)
        out[k] = v
        i += 2
    return out

def reward(it, total):
    if CFG["reward"] == "peak":
        mid = total // 2
        return round(10.0 - abs(it - mid) * 1.0, 4)
    return round(0.5 * it - 1.0, 4)

def experiment(task):
    return "microduck_" + re.sub(r"[^a-z0-9]+", "_", task.lower().replace("mjlab-", "").replace("-microduck", "")).strip("_")

def train(argv):
    task, args = argv[0], argv[1:]
    known = {"env.scene.num-envs", "agent.max-iterations", "video",
             "agent.run-name", "agent.resume", "agent.load-run",
             "agent.load-checkpoint", "agent.upload-model", "agent.logger",
             "agent.seed"}
    f = flags(args, known, {"video", "agent.resume", "agent.upload-model"})
    if task not in tasks():
        print(f"KeyError: task {task} not registered"); sys.exit(1)
    n = int(f["agent.max-iterations"])
    exp = os.path.join(REPO, "logs/rsl_rl", experiment(task))
    os.makedirs(exp, exist_ok=True)
    start = 0
    if f.get("agent.resume") == "True":
        runs = sorted(d for d in os.listdir(exp) if re.match(f["agent.load-run"], d))
        if not runs:
            print("ValueError: no run matches load_run"); sys.exit(1)
        src = os.path.join(exp, runs[-1])
        cks = sorted((int(m.group(1)), c) for c in os.listdir(src)
                     for m in [re.match(r"model_(\d+)\.pt$", c)]
                     if m and re.match(f["agent.load-checkpoint"], c))
        if not cks:
            print("ValueError: no checkpoint matches"); sys.exit(1)
        start = cks[-1][0]
        print(f"Loading model from checkpoint: {os.path.join(src, cks[-1][1])}")
    stamp = datetime.now()
    while True:
        run_dir = os.path.join(exp, stamp.strftime("%Y-%m-%d_%H-%M-%S") + "_" + f["agent.run-name"])
        if not os.path.exists(run_dir):
            break
        stamp = datetime.fromtimestamp(stamp.timestamp() + 1)
    os.makedirs(run_dir)
    if os.environ.get("WANDB_MODE") == "offline":
        print("wandb: W&B syncing is set to `offline` in this directory.")
    total = start + n
    si = int(CFG["save_interval"])
    for it in range(start, total):
        smoke = f["agent.run-name"].endswith("-smoke")
        if CFG.get("hold_at") is not None and it == CFG["hold_at"] and not smoke:
            open(os.path.join(FB, "holding"), "w").close()
            while not os.path.exists(os.path.join(FB, "release")):
                time.sleep(0.05)
        die = os.path.join(FB, "died")
        if CFG.get("die_at") is not None and it == CFG["die_at"] and not os.path.exists(die):
            open(die, "w").close()
            print("Traceback (most recent call last):")
            print('  File "train.py", line 1, in <module>')
            print("RuntimeError: CUDA error: an illegal memory access was encountered")
            sys.stdout.flush()
            sys.exit(1)
        r = reward(it, total)
        print("#" * 80)
        print(f"                       \033[1m Learning iteration {it}/{total} \033[0m")
        print(f"                       Computation: 50000 steps/s (collection: 1.0s, learning 0.2s)")
        print(f"Total steps:                  {(it + 1) * 24 * int(f['env.scene.num-envs'])}")
        print(f"Steps per second:             50000")
        print(f"Mean reward:                  {r:.2f}")
        print(f"Mean episode length:          {100 + it}.00")
        print(f"Episode_Reward/task:          {r / 2:.4f}")
        print(f"Episode_Reward/action_rate_l2: -0.0100")
        print(f"Episode_Termination/time_out: 0.5000")
        print("-" * 80)
        print(f"Time elapsed:                 00:00:{it % 60:02d}")
        print(f"ETA:                          00:00:{(total - it) % 60:02d}")
        sys.stdout.flush()
        if it % si == 0:
            open(os.path.join(run_dir, f"model_{it}.pt"), "w").write(str(it))
        if f.get("video") == "True" and it == start:
            os.makedirs(os.path.join(run_dir, "videos/train"), exist_ok=True)
            open(os.path.join(run_dir, "videos/train/rl-video-step-0.mp4"), "wb").write(b"\0\0\0\x18ftypmp42fake")
        time.sleep(float(CFG.get("iter_sleep") or 0))
    open(os.path.join(run_dir, f"model_{total - 1}.pt"), "w").write(str(total - 1))

def export(argv):
    task, args = argv[0], argv[1:]
    f = flags(args, {"checkpoint-file", "onnx-file", "num-envs", "mouth"}, set())
    if CFG.get("fail_export"):
        print("Traceback (most recent call last):\nRuntimeError: export broke"); sys.exit(1)
    if not os.path.isfile(f["checkpoint-file"]):
        print(f"FileNotFoundError: {f['checkpoint-file']}"); sys.exit(1)
    obs, act = CFG["layout"]
    meta = {"task_id": task, "checkpoint": f["checkpoint-file"]}
    if (obs, act) == (65, 15):
        meta.update(layout="mouth-v1", mouth="robot")
    open(f["onnx-file"], "wb").write(onnx_bytes(obs, act, meta))
    print(f"exported {f['onnx-file']}")

def publish(args):
    a, i, dry = {}, 0, False
    while i < len(args):
        if args[i] == "--dry-run":
            dry = True; i += 1; continue
        a[args[i][2:]] = args[i + 1]; i += 2
    if not dry:
        print("error: refusing to upload from a fake box"); sys.exit(1)
    for k in ("onnx", "repo", "name", "kind"):
        if k not in a:
            print(f"error: --{k} is required"); sys.exit(2)
    if a["kind"] == "episodic" and not float(a.get("duration-s", 0)) > 0:
        print("error: episodic needs --duration-s > 0"); sys.exit(2)
    import onnxruntime as ort
    s = ort.InferenceSession(a["onnx"], providers=["CPUExecutionProvider"])
    obs, act = s.get_inputs()[0].shape[-1], s.get_outputs()[0].shape[-1]
    mouth = "robot" if (obs, act) == (65, 15) else "none"
    out = os.path.join(os.getcwd(), "publish-" + a["name"])
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "policy.onnx"), "wb").write(open(a["onnx"], "rb").read())
    json.dump({"name": a["name"], "kind": a["kind"], "obs_len": obs,
               "action_len": act, "model_api": 3 if mouth == "robot" else 1},
              open(os.path.join(out, "manifest.json"), "w"))
    open(os.path.join(out, "README.md"), "w").write("# " + a["name"] + "\n")
    print(f"[publish] policy.onnx: {obs} -> {act}, mouth: {mouth}, ok")
    print(f"[publish] dry run: wrote {out}")

def bench(script, args):
    print(f"## {os.path.basename(script)}")
    print("")
    print("| policy | success | falls |")
    print("|---|---|---|")
    print(f"| {os.path.basename(args[-1])} | 0.92 | 1 |")

def render(args):
    mode, onnx, out = args
    open(out, "wb").write(b"\0\0\0\x18ftypmp42render-" + mode.encode())

def main():
    argv = sys.argv[1:]
    log_call(argv)
    if not argv or argv[0] != "run":
        print("uv stub: only `uv run` is faked"); sys.exit(2)
    argv = argv[1:]
    if argv[:1] == ["--project"]:
        argv = argv[2:]
    cmd, rest = argv[0], argv[1:]
    if cmd == "list-envs":
        sys.exit(list_envs())
    elif cmd == "python" and "[shape]" in rest[1]:
        obs, act = CFG["layout"]
        print(f"[shape] {obs} -> {act}")
    elif cmd == "python":
        if CFG.get("no_gl"):
            print("ImportError: Cannot initialize a EGL device display."); sys.exit(1)
        print("gl ok")
    elif cmd == "train":
        train(rest)
    elif cmd == "scripts/export.py":
        export(rest)
    elif cmd == "publish":
        publish(rest)
    elif cmd.endswith("_bench.py"):
        bench(cmd, rest)
    elif cmd == "scripts/render_policy.py":
        render(rest)
    else:
        print(f"uv stub: unknown command {cmd}"); sys.exit(2)

try:
    main()
except KeyboardInterrupt:
    sys.exit(130)
'''

TMUX_STUB = r'''
import os, signal, subprocess, sys, time

D = os.path.join(os.environ["HOME"], ".fakebox", "tmux")
os.makedirs(D, exist_ok=True)

def alive(name):
    p = os.path.join(D, name + ".pid")
    if not os.path.exists(p):
        return None
    pid = int(open(p).read())
    try:
        os.kill(pid, 0)
        if os.path.exists("/proc/self/stat"):
            st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        else:   # macOS has no /proc: ask ps (empty when the pid is gone)
            st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                                capture_output=True, text=True).stdout.strip()
            st = st[:1] if st else "Z"
        if st == "Z":
            raise ProcessLookupError
    except (ProcessLookupError, FileNotFoundError):
        os.remove(p)
        return None
    except PermissionError:
        pass
    return pid

def target(args):
    return args[args.index("-t") + 1]

a = sys.argv[1:]
cmd = a[0] if a else ""
if cmd == "ls":
    names = [f[:-4] for f in sorted(os.listdir(D)) if f.endswith(".pid")]
    live = [n for n in names if alive(n)]
    if not live:
        print("no server running", file=sys.stderr); sys.exit(1)
    print("\n".join(live))
elif cmd == "new-session":
    name = a[a.index("-s") + 1]
    if alive(name):
        print(f"duplicate session: {name}", file=sys.stderr); sys.exit(1)
    rest = a[a.index("-s") + 2:]
    log = open(os.path.join(D, name + ".pane"), "ab")
    p = subprocess.Popen(rest, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)
    open(os.path.join(D, name + ".pid"), "w").write(str(p.pid))
elif cmd == "has-session":
    sys.exit(0 if alive(target(a)) else 1)
elif cmd == "send-keys":
    pid = alive(target(a))
    if not pid:
        sys.exit(1)
    if "C-c" in a:
        os.killpg(pid, signal.SIGINT)
elif cmd == "kill-session":
    name = target(a)
    pid = alive(name)
    if not pid:
        sys.exit(1)
    try:
        os.killpg(pid, signal.SIGHUP)
        for _ in range(40):
            if not alive(name):
                break
            time.sleep(0.05)
        if alive(name):
            os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        os.remove(os.path.join(D, name + ".pid"))
    except FileNotFoundError:
        pass
else:
    print(f"tmux stub: {a}", file=sys.stderr); sys.exit(2)
'''



def _writer_source() -> str:
    import inspect
    parts = [inspect.getsource(f) for f in (_varint, _key, _int, _bytes,
                                            _value_info, onnx_bytes)]
    return "import struct\n\n" + "\n\n".join(parts)


def _script(path: str, body: str) -> None:
    with open(path, "w") as f:
        f.write(f"#!{sys.executable}\n{body}")
    os.chmod(path, 0o755)


def _git(repo: str, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="fakebox",
               GIT_AUTHOR_EMAIL="fakebox@example.invalid",
               GIT_COMMITTER_NAME="fakebox",
               GIT_COMMITTER_EMAIL="fakebox@example.invalid")
    return subprocess.run(["git", "-C", repo, *args], check=True,
                          capture_output=True, text=True, env=env).stdout


class FakeBox:
    """A temp HOME that the learn job's box scripts can run in."""

    def __init__(self, tasks=None, **config):
        self.root = tempfile.mkdtemp(prefix="fakebox-")
        self.home = os.path.join(self.root, "home")
        self.bin = os.path.join(self.root, "bin")
        self.fb = os.path.join(self.home, ".fakebox")
        self.repo = os.path.join(self.home, "microduck_rl")
        for d in (self.bin, self.fb, os.path.join(self.home, ".local/bin"),
                  os.path.join(self.repo, "src/mjlab_microduck/tasks"),
                  os.path.join(self.repo, "tests")):
            os.makedirs(d, exist_ok=True)
        with open(os.path.join(self.fb, "tasks.json"), "w") as f:
            json.dump(tasks or BASE_TASKS, f)
        with open(os.path.join(self.fb, "onnxwriter.py"), "w") as f:
            f.write(_writer_source())
        self.configure(**{**DEFAULTS, **config})
        _script(os.path.join(self.home, ".local/bin/uv"), UV_STUB)
        _script(os.path.join(self.bin, "tmux"), TMUX_STUB)
        _script(os.path.join(self.bin, "nvidia-smi"),
                "print('NVIDIA GeForce RTX 4090 (fakebox)')\n")
        # the files and entry point the job's later stages need (validate checks)
        with open(os.path.join(self.repo, "pyproject.toml"), "w") as f:
            f.write('[project.scripts]\npublish = "publish.cli:main"\n')
        os.makedirs(os.path.join(self.repo, "scripts"), exist_ok=True)
        for name in ("export.py", "render_policy.py", "velstand_bench.py",
                     "sitstand_bench.py", "kick_bench.py"):
            open(os.path.join(self.repo, "scripts", name), "w").close()
        init = os.path.join(self.repo, "src/mjlab_microduck/tasks/__init__.py")
        with open(init, "w") as f:
            f.write('"""MicroDuck tasks."""\n')
        with open(os.path.join(self.repo, ".gitignore"), "w") as f:
            f.write("logs/\n")
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "fake microduck_rl")
        self.executor = LocalExecutor(self.home, path_prefix=[self.bin],
                                      host="fakebox")

    # -- steering ----------------------------------------------------------
    def configure(self, **kw) -> None:
        path = os.path.join(self.fb, "config.json")
        cfg = {}
        if os.path.exists(path):
            with open(path) as f:
                cfg = json.load(f)
        cfg.update(kw)
        with open(path, "w") as f:
            json.dump(cfg, f)

    def release(self) -> None:
        open(os.path.join(self.fb, "release"), "w").close()

    def wait_for(self, name: str, timeout: float = 30.0) -> None:
        """Wait until a marker file the stubs write exists."""
        path = os.path.join(self.fb, name)
        end = time.time() + timeout
        while not os.path.exists(path):
            if time.time() > end:
                raise AssertionError(f"fakebox: {name} never appeared")
            time.sleep(0.05)

    def calls(self) -> list[dict]:
        path = os.path.join(self.fb, "calls.log")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f]

    def job_path(self, job: str, *rel: str) -> str:
        return os.path.join(self.home, "duck-runs", job, *rel)

    def read(self, job: str, rel: str) -> str:
        with open(self.job_path(job, rel)) as f:
            return f.read()

    def fake_session(self, name: str) -> subprocess.Popen:
        """A live tmux session that is not ours (for busy refusals)."""
        p = subprocess.Popen(["sleep", "60"], start_new_session=True)
        d = os.path.join(self.fb, "tmux")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + ".pid"), "w") as f:
            f.write(str(p.pid))
        self._others = getattr(self, "_others", []) + [p]
        return p

    def wait_session_gone(self, job: str, timeout: float = 60.0) -> None:
        pidfile = os.path.join(self.fb, "tmux", f"duck-learn-{job}.pid")
        end = time.time() + timeout
        while time.time() < end:
            if not os.path.exists(pidfile):
                return
            pid = int(open(pidfile).read())
            try:
                os.kill(pid, 0)
                with open(f"/proc/{pid}/stat") as f:
                    if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                        return
            except (ProcessLookupError, FileNotFoundError):
                return
            time.sleep(0.05)
        raise AssertionError(f"fakebox: job {job}'s driver is still running")

    def close(self) -> None:
        d = os.path.join(self.fb, "tmux")
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".pid"):
                    try:
                        os.killpg(int(open(os.path.join(d, f)).read()),
                                  signal.SIGKILL)
                    except (ProcessLookupError, ValueError, PermissionError):
                        pass
        for p in getattr(self, "_others", []):
            p.kill()
            p.wait()
        shutil.rmtree(self.root, ignore_errors=True)
