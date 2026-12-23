# Examples

## An agent's loop

An agent needs nothing but the tools and their `next` field.

```text
duck_learn_start(task_id="Mjlab-BallKick-Flat-MicroDuck", iterations=1000,
                 describe="kick the ball forward with the right foot; "
                          "standing still does not count")
  -> job "ballkick-flat-microduck-20261212-131641", next: "poll duck_learn_status…"

duck_learn_status(job=…)        # every few minutes; it never blocks
  -> state "running", stage "train",
     progress {iteration: 412, total: 1000, fraction: 0.413},
     eta "0:41:10",
     metrics {mean_reward: 18.4, reward_terms: {"Episode_Reward/kick": 3.1, …}}

duck_learn_status(job=…)
  -> state "box-done", next: "call duck_learn_report…"

duck_learn_report(job=…)
  -> verdict "promising", layout {name: "mouth-v1", obs_len: 65, action_len: 15},
     deploy {target: "none", robot: {publish: "…", install: ["sudo robotctl …"]}},
     summary "…"
```

Rules of thumb for the agent:

- **Watch the terms, not just the total.** In `metrics.reward_terms`, the
  task's main term must grow, and every penalty must stay at or below 0. An
  inverted reward sign shows up here first.
- **On `failed`**, read `failure`. `diagnosis` names the known deaths: a CLI
  parse error, a full disk, CUDA out of memory, a traceback. Fix the cause,
  then call `duck_learn_resume(job)`.
- **On `interrupted`**, the box restarted or WSL killed the session. Call
  `duck_learn_resume(job)`; it continues from the newest checkpoint.
- **`unreviewed` is not a pass.** Without a judge, look at the clip before
  trusting the numbers.

### A new behavior from scratch

```text
duck_learn_new_task(name="PoliteBow", source="Mjlab-StandUp-Flat-MicroDuck")
  -> task_id "Mjlab-PoliteBow-Flat-MicroDuck",
     files [".../microduck_polite_bow_env_cfg.py", "tests/test_polite_bow_cfg.py", …]
# edit customize() in that module on the box (the reward, the episode length)
duck_learn_start(task_id="Mjlab-PoliteBow-Flat-MicroDuck", iterations=1000,
                 describe="bow forward and come back up to standing")
```

The scaffold copies the source's observation layout, so the new policy stays
in the same family. Its smoke run is the first proof that the edited reward
builds.

## A person at a terminal

```console
$ duck learn start Mjlab-VelStand-Flat-Backlash-MicroDuck --iterations 4000 --deploy sim
{ "ok": true, "job": "velstand-flat-backlash-microduck-20261212-090000", … }

$ duck learn status
{ "state": "running", "stage": "train",
  "progress": {"iteration": 1203, "total": 4000, "fraction": 0.301}, "eta": "2:10:44", … }

$ duck learn list
$ duck learn report      # once status says box-done
```

`--wait` blocks and prints one line per change, then writes the report:

```console
$ duck learn start Mjlab-SitStand-Flat-MicroDuck --iterations 2000 --wait
[09:00:12] running validate
[09:00:15] running smoke
[09:03:40] running train 1/2000 eta 3:02:11
…
```

To stop a job and pick it up later:

```console
$ duck learn stop velstand-flat-backlash-microduck-20261212-090000
$ duck learn resume velstand-flat-backlash-microduck-20261212-090000
```

To see exactly what will run before anything does:

```console
$ duck learn start Mjlab-BallKick-Flat-MicroDuck --iterations 1000 --dry-run
```

This prints the driver script and sends nothing.

### Options

| Flag | Default | |
|---|---|---|
| `--iterations N` | 1000 | Training iterations, always passed explicitly |
| `--num-envs N` | 4096 | Envs for the real run; the smoke run is always 64 |
| `--no-smoke-skip` | off | Run the smoke test even when this commit already passed one |
| `--pick final\|best` | final | Which checkpoint to export |
| `--eval auto\|none\|LIST` | auto | `bench`, `render`, `clip`, `judge` |
| `--describe TEXT` | the task id | What the judge should look for |
| `--deploy none\|sim\|robot` | none | See [deploy](stages.md#9-deploy) |
| `--role ROLE` | the family's | Which sim role `--deploy sim` replaces |
| `--kind episodic\|perpetual` | the family's | For the manifest |
| `--duration-s S` | 4 (flagged) | Episodic length for the manifest |
| `--no-video` | off | No training clip, so nothing to judge without a bench |
| `--logger offline\|wandb\|tensorboard` | offline | `offline` needs no credentials on the box |
| `--extra "FLAGS"` | | Passed to the real run's trainer verbatim |

The full generated listing is on the [CLI reference](../reference/cli.md).
