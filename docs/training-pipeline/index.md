# Training pipeline

**One command teaches the duck something new.** Name a task and
`duck learn` trains it on the GPU box, picks and exports a checkpoint,
checks the ONNX the way the robot's publisher would, evaluates it, writes a
report and, if you ask and the layouts fit, swaps it into the running sim.

```bash
duck learn start Mjlab-BallKick-Flat-MicroDuck --iterations 1000
duck learn status          # non-blocking; says what to call next
duck learn report          # when status says box-done
```

The same job is five MCP tools for an agent: `duck_learn_start`,
`duck_learn_status`, `duck_learn_report`, `duck_learn_resume` and
`duck_learn_stop` (plus `duck_learn_list` and `duck_learn_new_task`).

## How it works

```mermaid
flowchart LR
    subgraph box["GPU box, one tmux session per job"]
      V[validate] --> S["smoke<br/><small>64 envs × 5 it</small>"]
      S --> T["train<br/><small>your budget</small>"]
      T --> P["pick<br/><small>final or best</small>"]
      P --> E["export<br/><small>ONNX</small>"]
      E --> C["check<br/><small>publish --dry-run</small>"]
      C --> X["evaluate<br/><small>bench · clip</small>"]
    end
    subgraph here["this machine"]
      R["report<br/><small>judge · report.json</small>"] --> D["deploy<br/><small>sim swap or robot plan</small>"]
    end
    X --> R
```

The seven box stages run as **one driver script** in a tmux session on the
box, so nothing here has to stay awake: a closed laptop, a dropped ssh
connection or a restarted MCP server costs nothing. Each stage leaves a
marker when it finishes, so re-running the driver *is* resuming it:
finished stages are skipped and training continues from the job's newest
checkpoint.

The last two stages run on this machine, because the judge's API key and the
sim live here. `duck learn report` runs them the first time it is called
after the box finishes.

Every call but `start` is a read or a short write. Nothing blocks except
`duck learn start --wait`, a convenience for a person at a terminal.

## Read on

| Page | What's in it |
|---|---|
| [Stages](stages.md) | What each stage does, what makes it fail, and what it records |
| [Job files](job-files.md) | `job.json`, `report.json`, the box's job directory, the local mirror |
| [Examples](examples.md) | An agent's loop and a person's session, end to end |
| [What needs the box](on-the-box.md) | The exact commands each stage runs there, and what to check on a real box |

For the hand-driven pieces the job is built from (`duck train`,
`duck_review_rollout` and `duck_policy`), see
[Training on the GPU box](../guides/training.md),
[Judging clips](../guides/judging.md) and
[Policies](../guides/policies.md).
