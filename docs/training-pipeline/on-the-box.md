# What needs the box

Everything in stages 1 to 7 runs on the GPU box over the same ssh route as
`duck train`:

- `DUCK_TRAIN_HOST`, default `duck-4090-wsl`
- the PowerShell fallback `DUCK_TRAIN_VIA_WSL`

See [The box](../guides/training.md#the-box). Each call sends a bash script
on stdin. Files come back base64-encoded over the same channel, so nothing
needs scp.

The box needs what `duck train` already needs, plus nothing new:

- `~/microduck_rl` with its uv environment and `~/.local/bin/uv`
- tmux
- a WSL distro that keeps detached tmux alive. Enable systemd; see the
  warning in [What the tools enforce](../guides/training.md#what-the-tools-enforce).
  `duck learn start` repeats the warning when PID 1 isn't systemd.
- **No** wandb login: the trainer runs with `WANDB_MODE=offline`.

## The commands, per stage

`$REPO` is `~/microduck_rl`, `$UV` is `~/.local/bin/uv` and `$DIR` is
`~/duck-runs/<job>`. The real run's logger flags are
`--agent.upload-model False` with `WANDB_MODE=offline` in the environment.

| Stage | Runs on the box |
|---|---|
| launch | `tmux new-session -d -s duck-learn-<job> bash -l $DIR/driver.sh`, refused if any `duck-train*` or `duck-learn-*` session is live |
| validate | `git -C $REPO rev-parse HEAD`, `git status --porcelain`, `git diff HEAD` (+ untracked), `df -Pk`, `nvidia-smi --query-gpu=name` (falling back to `/usr/lib/wsl/lib/nvidia-smi`), `cd $REPO && $UV run list-envs` (judged by its table: mjlab 1.3.0 exits with the task count), and whether `$REPO` has `scripts/export.py` (fatal if not), the eval scripts and a `publish` entry point (noted if not) |
| smoke | `cd $REPO && $UV run train <TASK> --env.scene.num-envs 64 --agent.max-iterations 5 --video False --agent.run-name learn-<job>-smoke --agent.upload-model False` |
| train | first, with video on, a one-frame EGL render on device 0 (the device mjlab's train pins); if it fails the run goes on with `--video False` and a note. Then `cd $REPO && $UV run train <TASK> --env.scene.num-envs <N> --agent.max-iterations <ITERS> --video True --agent.run-name learn-<job> --agent.upload-model False [--extra …]` |
| train, resumed | as above with `--agent.max-iterations <ITERS − LAST> --agent.run-name learn-<job>-r<K> --agent.resume True --agent.load-run '<run dir name>$' --agent.load-checkpoint 'model_<LAST>\.pt$'` |
| pick | `awk` over `train.log` and the run directories' `model_*.pt` |
| export | `cd $REPO && $UV run scripts/export.py <TASK> --checkpoint-file <ckpt> --onnx-file $DIR/policy.onnx --num-envs 1` |
| check | `cd $DIR && $UV run --project $REPO publish --onnx $DIR/policy.onnx --repo local/microduck-<skill> --name <skill> --kind <kind> [--duration-s S] --dry-run`; on a checkout without `publish`, only the ONNX's shape, read with onnxruntime |
| evaluate | `MUJOCO_GL=egl $UV run scripts/<family>_bench.py [--foot …] $DIR/policy.onnx`; `$UV run scripts/render_policy.py <mode> $DIR/policy.onnx $DIR/eval/render.mp4`; or a copy of the newest `videos/train/*.mp4` |
| status | `tmux has-session`, `cat events.tsv facts.tsv`, the metrics awk over `train.log`, `tail` of the current stage's log. Read-only. |
| stop | `tmux send-keys C-c`, wait, `tmux kill-session` |
| resume | rewrites `driver.sh` from the current code (so a fix reaches a job already started), then relaunches it; stages with a `done/` marker are skipped |

Here, never on the box:

- the Gemini judge
- `report.json`
- the sim swap, over the local sim socket
- printing the robot commands

Nothing runs on a robot.

## Metrics without wandb

rsl_rl prints the same block every iteration under every logger:
`Learning iteration N/M`, `Mean reward:`, `Mean episode length:`,
`Episode_Reward/<term>:`, `Time elapsed:` and `ETA:`. The driver tees that
block to `train.log`, so the log is the one metrics source that exists no
matter how the run was configured.

An awk script reduces the log to `metrics.tsv`, one row per iteration. A
resumed run's repeated iteration keeps its last row. `status` runs the same
awk on the fly. The reward terms come from the log's last complete block.

Wandb's offline files and the TensorBoard event files are still written,
for anyone who wants them later.

## To verify on the real box

The job was proven against a fake box (`tests/train/fakebox.py`). That fake
is built from mjlab 1.3.0, rsl-rl-lib 5.0.1 and microduck_rl's scripts as
read, not run. Before trusting the first real job, check:

- [ ] `--agent.max-iterations` (hyphen) parses. tyro accepts both forms;
      `duck train` uses the underscore form.
- [ ] `--agent.resume True --agent.load-run '<name>$'` resumes the named
      run. The job anchors the name as a regex, because rsl_rl `re.match`es
      `load_run` and takes the alphabetically last hit. Also check that the
      banner then counts from the loaded iteration, so the final checkpoint
      is `model_<ITERS−1>.pt`.
- [ ] The console block's labels match what METRICS_AWK expects
      (`Mean reward:`, `ETA:` …) under `WANDB_MODE=offline`.
- [ ] `publish --dry-run` prints `[publish] policy.onnx: 65 -> 15, …` and
      writes `publish-<name>/` in the working directory.
- [ ] The benches and `render_policy.py` run headless with `MUJOCO_GL=egl`
      on the box's GPU.
- [ ] The smoke run finishes inside the box's patience. JIT plus scene
      compile is minutes on a cold cache.
