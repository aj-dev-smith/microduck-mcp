# Stages

A job has nine stages. Each one is recorded with its start and end times,
an outcome (`ok`, `skipped`, `failed`, `stopped` or `interrupted`) and a
one-line detail. `duck learn status` shows all nine.

## On the box

### 1. validate

Can the box run this job at all? The stage checks four things:

- `uv` is where `duck train` expects it (`~/.local/bin/uv`).
- `~/microduck_rl` is a git checkout. Its commit and branch are recorded,
  and so is whether the tree is dirty. A dirty tree isn't refused: its diff,
  including untracked files, is saved to `repo.diff` as provenance.
- At least 5 GB are free. A run that fills the disk dies mid-save.
- The task is registered: `uv run list-envs` lists it.

The GPU name goes into the facts as a note. A box without `nvidia-smi`
isn't refused here; the smoke run finds out properly.

### 2. smoke

The smoke run is 64 envs for 5 iterations. It must exit cleanly and write
its final checkpoint (`model_4.pt`) before any real GPU time is spent. It
catches the cheap deaths: a reward that won't build, a joint name that
doesn't resolve, a CLI flag that the trainer rejects.

The pass is cached per task and commit. A later job for the same task at
the same **clean** commit skips the smoke run and says which job passed it.
A dirty tree never writes the cache and never reads it.
`--no-smoke-skip` (MCP: `force_smoke=True`) runs it anyway.

### 3. train

The real run, with the budget you gave it:

- `--iterations` is always passed explicitly, because task defaults are
  6,000 to 50,000.
- `--num-envs` defaults to 4096.
- Training video stays on unless you pass `--no-video`.
- Output is tee'd to `train.log`.

When the box already holds checkpoints from this job (after a failure or a
stop), the stage resumes from the newest one. It continues for just the
remaining iterations, in a new run directory named `learn-<job>-r<N>`.

### 4. pick

This stage chooses the checkpoint that becomes the policy:

- `final` (the default) is the last checkpoint written.
- `best` is the checkpoint with the highest mean reward at its iteration.
  On a tie it takes the later checkpoint.

Checkpoints exist only every `save_interval` iterations (250 for microduck
tasks) plus the final one, so `best` chooses among those. This stage also
writes `metrics.tsv`, one row per iteration.

### 5. export

`scripts/export.py` turns the checkpoint into an ONNX with the observation
normalizer baked in. This is microduck_rl's only supported path from a
checkpoint to a runnable policy.

### 6. check

`publish --dry-run` runs from the job directory, so nothing is written into
the repo and nothing is uploaded. Its shape gate and its zero-observation
smoke run are the same ones the robot's publisher applies.

The stage records the policy's observation and action widths, and so its
layout:

- `65 -> 15` is mouth-v1.
- `61 -> 14` is legacy.

It also keeps the `publish/` directory (`policy.onnx`, `manifest.json`,
`README.md`) as the robot-ready artifact.

An episodic policy needs a length for its manifest. When you give none
(`--duration-s`), the job uses a 4 s placeholder and the report flags it.

### 7. evaluate

This stage never fails the job. Its steps run where microduck_rl has
something for the task's family:

| Family | Bench | Rendered clip |
|---|---|---|
| VelStand | `scripts/velstand_bench.py` | `render_policy.py velstand` |
| SitStand | `scripts/sitstand_bench.py` | `render_policy.py sitstand` |
| BallKick | `scripts/kick_bench.py --foot right` | `render_policy.py kick-right` |
| BallKickLeft | `scripts/kick_bench.py --foot left` | `render_policy.py kick-left` |

Any other family gets the newest training video (`eval/clip.mp4`) instead.
`--eval` picks the steps:

- `auto` (the default) is the table above.
- `none` runs nothing.
- A comma list such as `bench,render,clip,judge` runs exactly those steps.

## On this machine

### 8. report

The report stage does four things:

1. It pulls back `metrics.tsv`, `policy.onnx`, `publish/manifest.json` and
   whatever evaluation produced.
2. It reads the layout off the ONNX's own input and output shapes.
3. If a clip exists and `GEMINI_API_KEY` is set, it has the
   [judge](../guides/judging.md) watch the clip. `--describe` (MCP:
   `describe`) says what the policy should do.
4. It writes `report.json`.

The verdict is one of four:

| Verdict | Meaning |
|---|---|
| `promising` | The judge saw the task achieved. |
| `unreviewed` | Nobody has watched it yet. Numbers alone never earn `promising`, because reward climbs on regularizers while the trick never happens. |
| `rejected` | The judge saw no task, or suspects the reward is gamed. |
| `failed` | A stage failed. The report carries the diagnosis and how far training got. |

### 9. deploy

What deploy does depends on `--deploy`:

| `--deploy` | What happens |
|---|---|
| `none` (default) | Nothing. The report still holds the robot commands. |
| `sim` | A swap into the running sim, **only when it is compatible** (below). Otherwise the stage is skipped, with the reason. |
| `robot` | The `publish` and `robotctl` commands are prepared and **never run**. Publishing needs your Hugging Face login, and `robotctl` runs on the robot. |

A `rejected` verdict blocks a sim swap.

## When the sim can take the policy

This project's sim runs both layouts, legacy 61 -> 14 and mouth-v1 65 -> 15,
side by side, picked each tick from the network about to run, and says so in
each slot's `accepts` in `policy list`. Its swap checks a new file's shape in
every role, empty ones included, so against it only the policy's width and
a known role count. An older sim fixed one layout at boot; for one of those
(no `accepts`), all its loaded policies must share the new policy's width,
and the role must be loaded, because that sim didn't check a swap into an
empty role.

So the deploy stage swaps only when all of these hold:

1. The sim answers `policy list`.
2. The sim accepts the new policy's width: every slot's `accepts` lists it,
   or, for an older sim, all its loaded policies share that width.
3. The target role (`--role`, or the family's default, such as `walking`
   for VelStand or `kick_right` for BallKick) is one the sim has. On this
   sim it may be empty; on an older one it must be loaded with that width.

A new task exports 65 -> 15, which this sim takes beside its stock legacy
set, on a sim-era or a current
[microduck_rl](../getting-started/run-the-sim.md#which-microduck_rl).
Against an older one-layout sim the answer is "not swapped": the report
explains why and gives the robot commands.
