# Training pipeline

The goal: **one command that teaches the duck something new.** Name a task,
and the job trains it on the GPU box, judges the result, exports the brain and
swaps it into the running duck — with a human only where a human adds
something.

!!! wip "In progress — the one-command learn job is not built yet"
    Every stage below exists today as its own tool. What's missing is the
    export step's tool and the job that chains the stages. This page shows the
    loop as you run it by hand now, and the intended shape of the job.

## The loop today, by hand

```mermaid
flowchart LR
    T["duck train start<br/><small>--smoke, then for real</small>"] --> S["duck train status<br/><small>until it ends</small>"]
    S --> J["duck_review_rollout<br/><small>Gemini judges the clips</small>"]
    J --> E["export.py in microduck_rl<br/><small>wandb run → ONNX</small>"]
    E --> P["duck_policy swap<br/><small>into the live sim</small>"]
    P --> W["Watch it<br/><small>duck trick · duck film</small>"]
    W -. "not good enough" .-> T
```

| Stage | Tool | Guide |
|---|---|---|
| 1. Pick the task | `duck train tasks` / `duck_train_tasks` | [Training](../guides/training.md#task-names) |
| 2. Smoke test | `duck train start TASK --smoke` | [Training](../guides/training.md#what-the-tools-enforce) |
| 3. Train | `duck train start TASK` / `duck_train_start` | [Training](../guides/training.md) |
| 4. Follow the run | `duck train status SESSION` / `duck_train_status` | [Training](../guides/training.md#reading-a-run) |
| 5. Judge the clips | `duck_review_rollout` (MCP only) | [Judging clips](../guides/judging.md) |
| 6. Export the ONNX | `scripts/export.py` in `microduck_rl`, by hand | — |
| 7. Swap it in | `duck_policy(action="swap", …)` (MCP only) | [Policies](../guides/policies.md#swap) |
| 8. Try it | `duck trick …`, `duck film …` | [Driving](../guides/driving.md), [Filming](../guides/filming.md) |

Stage 6 is the one manual hand-off: `duck train status` reports the run's wandb
`entity/project/run_id` path, and you feed that to `microduck_rl`'s export
script yourself.

## The intended job <span class="duck-wip">in progress</span>

What the one-command job should do, in order:

1. **Refuse early.** Check the box, the task name and that no session for the
   task is already running — the same rules `duck train start` enforces.
2. **Smoke first, always.** A failed smoke run ends the job before any real GPU
   time is spent.
3. **Train and watch.** Poll status; stop on the known deaths (parse error,
   full disk, CUDA OOM, traceback) and report which one.
4. **Judge.** Have the clips reviewed; a "doesn't do the trick" verdict ends the
   job with the evidence instead of shipping a brain that games its reward.
5. **Export.** The planned `duck_train_export`: a finished run's
   `wandb_run_path` straight to an ONNX in the sim's policy directory (see the
   [roadmap](../roadmap.md)).
6. **Swap, refuse-before-touch.** `duck_policy` already refuses a bad export
   with the old brain still flying, and returns `previous` for rollback.
7. **Report.** What was trained, the judge's verdict, what was swapped, and how
   to roll back.

To be written:

- [ ] The job's name, CLI verb and MCP tool
- [ ] Where a human approves (before the real run? before the swap?)
- [ ] How long-running jobs report progress to an agent
- [ ] What's kept: logs, clips, verdicts, exported files
