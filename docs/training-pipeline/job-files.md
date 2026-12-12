# Job files

Every job has an id, `<task-slug>-<YYYYmmdd-HHMMSS>` (for example
`ballkick-flat-microduck-20261212-131641`), and two directories with that
name: one on the box and one here.

## On the box: `~/duck-runs/<job>/`

The driver writes this directory. It is the record of what happened on the
box.

| File | What it is |
|---|---|
| `driver.sh` | The whole box side of the job. Running it again resumes the job. |
| `job.json` | The spec, mirrored from this machine at each transition. |
| `events.tsv` | `stage⇥event⇥time⇥detail`, append-only. Events are `start`, `ok`, `skipped`, `failed`, `stopped` and `note`; the stage `driver` marks each driver run's start and end. Every stage record is rebuilt from this file. |
| `facts.tsv` | `key⇥value`, append-only, last one wins: `commit`, `branch`, `dirty`, `disk_free_gb`, `gpu`, `checkpoint`, `checkpoint_iter`, `checkpoint_reward`, `checkpoint_pick`, `run_dir`, `obs_len`, `action_len`, `mouth`, `clip_source`. |
| `done/<stage>` | The markers that make re-running the driver a resume. |
| `validate.log`, `smoke.log`, `train.log`, `export.log`, `check.log` | Each stage's own output. `train.log` collects every training attempt. |
| `repo.status`, `repo.diff` | The repo's state at validate. |
| `metrics.tsv` | One row per iteration, parsed from `train.log`. |
| `checkpoints.tsv` | Every checkpoint this job's runs wrote. |
| `policy.onnx` | The export. |
| `publish/` | `publish --dry-run`'s output: the robot-ready artifact. |
| `eval/` | `bench.md`, `render.mp4`, `clip.mp4`, whichever ran. |
| `report.json` | Mirrored from this machine once written. |

The trainer's own run directories stay where the trainer puts them:
`~/microduck_rl/logs/rsl_rl/<experiment>/<timestamp>_learn-<job>` (with
`-smoke` and `-r<N>` siblings).

A smoke pass is cached in `~/duck-runs/.smoke-ok/<task>@<commit>`.

## Here: `~/.microduck/learn/<job>/`

The location is `$DUCK_LEARN_HOME/<job>/` when that variable is set.

| File | What it is |
|---|---|
| `job.json` | The spec, every stage's record, the box's facts, the layout. |
| `report.json` | The report (below). |
| `metrics.tsv`, `policy.onnx`, `publish/`, `eval/`, `check.log`, `repo.diff` | Pulled back by `report`. |

If this directory is lost, `duck learn status <job>` rebuilds `job.json`
from the box's copy.

## `job.json`

```json
{
  "schema": 1,
  "job": "ballkick-flat-microduck-20261212-131641",
  "task_id": "Mjlab-BallKick-Flat-MicroDuck",
  "family": "BallKick",
  "created": "2026-12-12T13:16:41+00:00",
  "host": "duck-4090-wsl",
  "box_dir": "~/duck-runs/ballkick-flat-microduck-20261212-131641",
  "spec": {
    "iterations": 1000, "num_envs": 4096, "force_smoke": false,
    "pick": "final", "video": true, "logger": "offline",
    "eval": {"bench": ["scripts/kick_bench.py", "--foot", "right"],
             "render": "kick-right", "clip": false, "judge": "auto"},
    "deploy": "none", "role": null, "kind": "episodic",
    "duration_s": 4.0, "duration_assumed": true,
    "skill_name": "ballkick-flat"
  },
  "state": "running",
  "stages": {"validate": {"state": "ok", "started": "…", "ended": "…",
                          "detail": "commit 9d928cb27"}, "…": {}},
  "facts": {"commit": "…", "dirty": "false", "…": "…"}
}
```

The job's `state` is one of these:

| State | Meaning |
|---|---|
| `running` | The driver's tmux session is alive. |
| `box-done` | Every box stage finished; `report` runs the local ones. |
| `done` | The report and the deploy are finished. |
| `failed` | A stage failed. |
| `stopped` | `duck learn stop` ended it. |
| `interrupted` | The driver vanished without saying why: the box rebooted, or WSL tore the distro down. |
| `missing` | The box has no directory for the job. |

`failed`, `stopped` and `interrupted` are all resumable.

## `report.json`

| Key | What it holds |
|---|---|
| `verdict`, `reasons`, `summary` | The answer, why, and one paragraph for a person. |
| `metrics` | Iterations trained and asked for; first, final and peak mean reward; the peak's iteration; final episode length; steps per second; the last block's `Episode_Reward/*` and `Episode_Termination/*` terms. |
| `reward_curve` | At most 100 evenly spaced points of iteration, mean reward and episode length. |
| `checkpoint` | Path, iteration, mean reward, and how it was picked. |
| `onnx` | Its path on the box and here. |
| `layout` | Observation and action widths, family name (`mouth-v1`, `legacy-61`, `unknown`), the ONNX's own metadata, and a warning if the two disagree. |
| `evaluation` | Bench tables parsed from markdown, clip paths, the judge's verdict. |
| `deploy` | What happened and why, the sim compatibility decision, and `robot`: the prepared `publish` command, the `robotctl` install lines, and notes. |
| `provenance` | Commit, branch, dirty flag, GPU. |
| `stages`, `duration`, `spec` | The full record. |

A failed job's report adds `failure`: the stage, the detail, the log's
diagnosis and its tail.
