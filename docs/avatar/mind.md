# duck-mind: living in the duck

`duck-avatar` lets an agent step into the duck. `duck-mind` keeps one there:
a long-running process on the host that holds the duck, keeps it looking
alive, and wakes Claude when something happens that deserves an answer.

```mermaid
flowchart LR
    D["duck-avatar<br/><small>events, state</small>"] --> G{"wake gate<br/><small>no model</small>"}
    G -- "nothing worth it" --> I["idle life<br/><small>glance, tilt, beak</small>"]
    G -- "speech, petting, a fall,<br/>picked up, low battery" --> T["one Claude turn<br/><small>avatar tools only</small>"]
    T --> M["memory.md"]
    I --> D
    T --> D
```

## Running it

```bash
duck-sim --web 0 &
duck-avatar --body sim --ear mic &      # or --body robot+ssh://…
duck-mind                               # or: duck mind start
```

Try it with no model and no cost first:

```bash
duck mind start --brain echo            # every turn just says why it woke
duck avatar hear --text "hello duck"    # with --ear inject
duck mind status
duck mind tail                          # the mind's journal, live
duck mind stop                          # waits for the process to exit (--timeout 15)
```

`duck mind stop` returns once the mind has detached and exited, so an
immediate `duck mind start` works. If the process is still there after
`--timeout` seconds it says so and exits 1; `--timeout 0` only sends the
signal. Each `turn` line in the journal carries the turn's full text (up to
16,000 characters, with `text_truncated` set past that).

## What wakes the model

Only the wake gate decides, and it costs nothing. These wake a turn by
default:

| Reason | From |
|---|---|
| `speech`, `voice`, `petting` | `heard` events |
| `fell` | the session's fall detection |
| `picked_up` | activity `held` |
| `low_battery` | the body's battery below the floor |
| `controller_returned` | a human handing the duck back |
| `person` | a `seen` event, once a body reports one |

A wake waits `batch_s` for what follows, so one turn sees a whole moment
(a name said twice, petting then speech). An unprompted "curiosity" turn
can run every `curiosity_every_s` when nothing else has happened.

A turn is **not** started when:

- a human has the controls (the gamepad, or another agent's takeover);
- it is quiet hours, unless the duck fell, was picked up or is low on battery;
- the battery is under the floor, with the same exceptions;
- `max_turns_per_hour` have already run;
- it is less than `min_gap_s` since the last turn (urgent reasons excepted).

Each skipped wake is journaled with its reason.

## A turn

A turn is Claude Code headless, locked down:

```text
claude -p <prompt> --output-format json
       --mcp-config <duck-mcp with the mind's lease> --strict-mcp-config
       --tools ""                       # no shell, files or web
       --allowedTools mcp__duck__avatar_observe,…act,…say,…status
       --max-turns 12 --max-budget-usd 0.50 --no-session-persistence
```

- **The prompt** carries the persona, the local time, why it woke, the
  events, the body's state, the skills, and the memory file.
- **The lease.** The turn's `duck-mcp` inherits the mind's lease
  (`DUCK_AVATAR_LEASE`), so it acts as the mind and can neither attach nor
  detach. The mind renews the lease while the turn thinks.
- **Failure.** A turn that fails, times out (`max_turn_s`) or crashes is
  followed by a stop.
- **Memory.** A turn ends its answer with `REMEMBER:` lines to keep
  something; they are appended to `~/.microduck/mind/memory.md` and shown
  to later turns. At most five per turn, each kept short.
- **Auth.** The turn uses whatever Claude Code login the host has. On the
  Mac Mini that is the long-lived token its agents use.

The persona is in `runner.py` (`DEFAULT_PERSONA`); `persona_file` replaces
it.

## Idle life

Between turns the duck glances, tilts its head, looks up, flicks its beak
and looks back to centre, every `idle.every_s` seconds with some jitter. It
never steps and never makes a sound. It pauses while the body is walking,
in a trick, falling or being held, during turns, in quiet hours, under the
battery floor and while a human has the controls.

## Safety

On top of everything in [Safety](safety.md):

- **A human always wins.** When someone takes the duck, the mind stops
  acting, watches `status`, and re-attaches only once nobody holds it. It
  never takes the duck back.
- **Low battery.** Under the floor, the mind stops the body, wakes once to
  say so, then stops waking.
- **Sessions end.** After `session_max_h` the mind detaches and exits.
- **Spend is capped** per turn (`--max-budget-usd`) and per hour
  (`max_turns_per_hour`). `duck mind status` shows the total so far.
- **Everything is journaled** to `~/.microduck/mind/journal.jsonl`: wakes,
  skips and why, turns with their cost, memory notes, stand-downs.

## Configuration

`~/.microduck/mind.toml` (or `DUCK_MIND_CONFIG`). Every key is optional,
and unknown keys are refused.

```toml
agent = "duck-mind"
model = "claude-opus-5-5"            # passed to claude --model
persona_file = "~/.microduck/persona.md"

[wake]
on = ["speech", "voice", "petting", "fell", "picked_up", "person", "low_battery"]
batch_s = 1.5
max_turns_per_hour = 30
min_gap_s = 20
curiosity_every_s = 900              # 0 = never

[limits]
max_turn_s = 120
max_budget_usd_per_turn = 0.50
max_tool_calls_per_turn = 12
session_max_h = 8
battery_floor = 0.15
quiet_hours = "23:00-07:00"          # local time

[idle]
every_s = 25
enabled = true
```

!!! note "Verified so far"
    The loop runs against the live sim with the no-cost brain, and its
    rules are tested against a real `duck-avatar` with a fake body. A turn
    with a real Claude model hasn't been run yet; the command it uses is
    tested against a stand-in `claude`.
