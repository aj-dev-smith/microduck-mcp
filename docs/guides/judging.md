# Judging clips

The training tools read a run's **numbers**. This one watches its **videos**.
The distinction matters: total reward can climb on regularizers while the trick
never happens, and a vision model watching rendered rollouts catches what the
scalars hide.

`duck_review_rollout` is an MCP tool (there is no CLI verb). It finds the newest
rollout clip the trainer recorded on the GPU box, copies it off with `scp`
(same host alias as [training](training.md)), and asks Gemini to judge it
against the task, returning a structured verdict.

```text
duck_review_rollout(
  task="rise from the ground into a stable stand — ducks that start upright "
       "and merely stay standing don't count",
  match="microduck_stand",            # optional: narrow to one run's clips
  watch_for=["hopping in place"],     # optional: task-specific cheat patterns
)
```

!!! note "Requirements"
    `GEMINI_API_KEY` in the environment of the process running `duck-mcp` (a
    free-tier AI Studio key is plenty), and runs launched with video on — mjlab
    records a clip every couple of thousand env steps of a `--video True` run.

## Why Gemini

Two reasons: a video review costs a fraction of a cent there, and a judge with
different blind spots than the reward's author is a feature in a loop whose
failure mode is self-deception.

## The population rubric

An mjlab training video shows **several** envs at once, each starting in a
different state. A judge that scores "the duck" will confidently describe
whichever one it found salient. So the rubric demands a per-duck account and
credits the task only when a duck that **started outside the goal state**
visibly achieves it — for a stand-up task, ducks that start standing don't
count.

It always looks for common cheats — flailing with no progress, freezing,
jittering while nominally succeeding (bad for real servos), and
physics-surfing — plus anything you add with `watch_for`.

## The verdict

| Field | Meaning |
|---|---|
| `clip`, `step` | The clip judged (a path on the box) and the env step it was recorded at |
| `ducks_seen`, `per_duck` | How many ducks, and one phrase each: start state → what it did |
| `task_achieved` | True only if a duck starting outside the goal state achieved the task |
| `quality` | 0–10 for the population |
| `failure_modes`, `cheating_suspected` | What went wrong, and whether it looks like reward hacking |
| `summary` | The judge's own two or three sentences |
| `model` | Which Gemini model answered |
| `local` | A local copy of the clip, for a second opinion |

The full schema is
[`RolloutVerdict`](../reference/mcp-tools.md#rolloutverdict). Use it freely
alongside `duck_train_status`.
