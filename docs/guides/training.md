# Training on the GPU box

The tools elsewhere drive a duck that already knows things. These grow it a new
one: an agent (or you) trains a policy on a remote GPU box, reads the run, and
ends up with the wandb run path that `microduck_rl`'s `scripts/export.py` turns
into the ONNX this sim [hot-swaps](policies.md).

```bash
uv run duck train tasks                                         # the live registry
uv run duck train start Mjlab-StandUp-Flat-MicroDuck --smoke     # ALWAYS first
uv run duck train start Mjlab-StandUp-Flat-MicroDuck --num-envs 4096
uv run duck train status duck-train-standup-flat-microduck
uv run duck train stop   duck-train-standup-flat-microduck
```

| CLI | MCP tool | Hints |
|---|---|---|
| `duck train tasks [--refresh]` | `duck_train_tasks` | read-only |
| `duck train start TASK_ID …` | `duck_train_start` | open-world |
| `duck train status [SESSION]` | `duck_train_status` | read-only |
| `duck train stop SESSION` | `duck_train_stop` | destructive |

`train` never touches the sim: these are the only tools that leave your
machine.

## The box

Everything runs over `ssh` on the host named by `$DUCK_TRAIN_HOST` (default
`duck-4090-wsl`, an ssh alias that lands directly in Linux). On the box the
tools expect `microduck_rl` at `~/microduck_rl`, `uv` at `~/.local/bin/uv`, and
`tmux`; logs go to `~/logs`.

If the box is Windows with WSL and you can only reach PowerShell, set
`DUCK_TRAIN_HOST` to that alias and `DUCK_TRAIN_VIA_WSL=1`: the script then
hops into `wsl -d Ubuntu`.

The scripts the tools build travel on **stdin** to `bash -l -s` — never as a
quoted ssh argument — so no remote shell ever re-parses them, and the tmux
session runs a `~/logs/<session>.sh` written on the box rather than an argument
to `tmux new-session`. A training command is `cd && uv run train … | tee log`
nested two shells deep, and the failure mode of getting the quoting wrong is
finding out twelve hours later. `--dry-run` (MCP: `dry_run=True`) prints the
exact script and sends nothing.

## What the tools enforce

Each rule is here because of a way this has actually gone wrong:

- **One session per task**, named `duck-train-<slug>`. Starting a run for a task
  that already has one is **refused**, never replaced.
- **`--video True`, never a bare `--video`.** mjlab configures tyro with
  `FlagConversionOff`, so booleans take a value; the bare flag is a parse error
  that once killed a 12-hour run at second one. Video is on by default
  (`--no-video` turns it off), which is what [clip judging](judging.md) feeds on.
- **Per-run logs** at `~/logs/train_<slug>_<timestamp>.log`, tee'd live under
  `set -o pipefail` so the recorded exit code is the trainer's, and a re-run
  never clobbers the previous run's evidence.
- **`--smoke` is 64 envs / 5 iterations**: minutes and cents, and it catches
  most config errors before you spend a night of GPU time on them.
- **Status is read-only** and safe to point at a live run. It parses rsl_rl's
  own output — iteration, mean reward, episode length, ETA — plus the wandb URL
  and `entity/project/run_id` path, and diagnoses the known deaths: CLI parse
  error, full disk, CUDA OOM, traceback.
- **Stop is honest about what survives.** The trainer has no interrupt handler,
  so a Ctrl-C keeps the last periodic checkpoint (every 50 iterations by
  default) and nothing since.

| `start` flag | Default | What it does |
|---|---|---|
| `--smoke` | off | 64 envs, 5 iterations |
| `--num-envs N` | `4096` | Parallel environments |
| `--iterations N` | task's own budget | Caps `--agent.max_iterations` |
| `--no-video` | video on | Skip training-video capture |
| `--extra "…"` | — | Flags for the trainer, verbatim |
| `--dry-run` | off | Print the script instead of sending it |

To resume a stopped run, pass the checkpoint through to the trainer:
`--extra "--agent.load-checkpoint model_1500.pt --agent.resume True"`.

## Reading a run

`status` with no session lists every `duck-train-*` session; with one it tails
that run's log (`--tail N` lines, default 200). `alive: false` with a log
present means the run **ended** — read `exit_rc` and `failed` before assuming
it finished. A run says nothing for its first few minutes (JIT and scene
compile); an empty tail that early is normal.

!!! tip "Don't trust the total reward"
    Rising total reward can be pure regularizer while the trick never happens.
    Watch the *main task term* in wandb, check that every
    `Episode_Reward/<penalty>` stays ≤ 0 (the infallible check for an inverted
    reward sign), and [have Gemini watch the videos](judging.md).

Budgets the tool description gives the agent: about 1000 iterations at 4096
envs for a simple episodic trick, 4000–6000 for gaits and curriculum-heavy
recovery.

!!! warning "WSL without systemd"
    If the box's WSL distro does not run `systemd` as PID 1, WSL tears the
    distro down seconds after the last session ends and takes detached tmux
    with it. `start` checks PID 1 and returns a `warning` when a launch that
    "worked" is not going to survive.

## Task names

`duck train tasks` runs `uv run list-envs` on the box — the live registry, not
a list anyone maintains — and caches it, because listing imports every env;
`--refresh` re-reads it after you add an env config to `microduck_rl`. Names
look like `Mjlab-<Family>-<Terrain>-MicroDuck`; a `-Backlash-` variant is the
same task on the backlash robot model, for sim-to-real A/B tests.

## Duck cam: watching a run live

[`scripts/box/launch_viewer.sh`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/scripts/box/launch_viewer.sh)
(run it on the box; see its header) starts mjlab's **viser** viewer in a
`duck-viewer` tmux session beside training: a browser 3D scene where the duck
runs the newest checkpoint of the newest run, with a checkpoint panel that
hot-loads later ones as training writes them. Tunnel it and open
`http://localhost:8080`:

```bash
ssh -f -N -L 8080:localhost:8080 duck-4090-wsl
```

Its companion `play_viser_patched.py` wraps `play` to skip command-GUI sliders
whose degenerate ranges crash viser on some tasks (an mjlab bug; the sim itself
is fine).

## From run to brain

When a run is good, export it with `microduck_rl`'s
`scripts/export.py --wandb-run-path <entity/project/run_id>` and swap the ONNX
into the live sim with [`duck_policy`](policies.md). Closing that loop without
human hands is the job of the [training pipeline](../training-pipeline/index.md).
