# Behavior machines

An agent should not have to drive every step. A **behavior machine** is a small
state machine, written in TOML, that the sim executes at 50 Hz on its own
thread: nodes bind deterministic behaviors (search for the ball, approach it,
kick, stroll, idle…), and transitions between nodes are guarded by expressions
over **what the robot can sense**. The agent arms it, and the body runs itself
between the agent's decisions.

```bash
uv run duck machine load machines/soccer.toml
uv run duck machine arm      # the duck finds the ball, lines up, kicks — alone
```

The same verbs are the `duck_machine` MCP tool's `action` values.

## A machine in thirty lines

```toml
[machine]
name = "soccer"
initial = "search"

# Checked before any node's own transitions, every tick: the escape hatch.
[[machine.transition]]
when = "not upright and elapsed_s > 0.5 and node != 'celebrate'"
to = "down"

[[node]]
name = "search"
behavior = "search_ball"
[node.params]
wz = 1.5
[[node.transition]]
when = "ball_seen.visible and ball_seen.age_s < 0.4"
to = "approach"

[[node]]
name = "approach"
behavior = "approach_ball"
[[node.transition]]
when = "not ball_seen.visible and elapsed_s > 1.0"
to = "search"

[[node]]
name = "down"
behavior = "idle"
```

Each tick the machine checks the global transitions, then the current node's,
in order; the first guard that holds moves it to a new node. Otherwise the
current node's behavior runs one step. The full schema — every key, every
behavior and its parameters, every path a guard may read — is in the
[Machine TOML reference](../reference/machine-toml.md).

## Fair by construction

Guards are expressions over the **sensed digest**: `ball_seen.*` and
`goal_seen.*` from the head camera, proprioception (`upright`, `sitting`,
`active_policy`, `behavior`), own odometry (`base.*`), the referee's
`goal.*`, the desktop pet's `cursor.*`/`touch.*`, and the machine's own
`node`, `elapsed_s` and `roll`. Ground-truth ball position is simply **not in
the vocabulary** — an armed machine cannot cheat.

The grammar is a strict whitelist: dotted paths, number/string/bool literals,
comparisons, `and`/`or`/`not`. It is validated when the machine loads, and
nothing else parses, so nothing else runs. A comparison against a null field
(a distance while the ball is not visible) is simply false: "not visible" is
the honest answer to any question about where an unseen ball is.

## Live editing

Machine source is meant to be edited while it runs. Change the file, then:

```bash
uv run duck machine reload     # hot-swap: keeps armed state and current node
```

A reload that fails validation is rejected and the old machine keeps running.
`duck machine force NODE` jumps straight to a node; `status` reports the
current node, which nodes wake, speak or emote, and any load-time warnings.
Transitions stream into the [AX page](ax-page.md)'s event feed tagged
`machine`.

While a machine is armed it owns the velocity intent — `duck drive` still
works, but the machine overrides it on its next tick. `disarm` stops it and
zeroes velocity.

## Wake nodes: the machine wakes the agent

The interrupt line runs the other way too. A node declaring `wake = "reason"`
parks a **wake pack** on entry: the reason, the node, the transition that
fired, a snapshot of the sensed digest and the recent event tail. A blocked
`duck machine wait` (or `duck_machine(action="wait")`) returns it.

```bash
uv run duck machine arm --block-s 300   # arm, then block for the first wake
uv run duck machine wait                # block again (55 s by default)
```

A `wait` that runs out returns `no_wake: true` — call it again to keep
listening (the server caps one wait at 600 s). The agent's loop becomes:
**block → wake into context → act → block again**, where acting means forcing
a node, reloading edited source, or speaking.

A robot can't freeze like a paused game while the mind thinks, so the wake
node's own behavior is the holding pattern, and every wake node must declare
its no-answer default **in source**, or the machine will not load:

- a transition guarded on `elapsed_s` — the deadline. If it fires before anyone
  listens, the late listener finds the answer in the pack's `resolved` field;
  or
- `wake_hold = "why parking here forever is safe"`.

Autonomous first, mind optional.

## Speaking and emoting nodes

A node may declare `say = "..."` (up to 400 characters). Entering it puts the
line on the event feed through the same `say` verb `duck say` uses, and the
server speaks it host-side if this session has a voice (`duck-sim --no-voice`
keeps it quiet). `say_mood` gives the line a [mood](voice.md#moods). A node may
also carry `emote = "name"`, and both fire together: the mouth says the line,
the body plays the gesture.

These are annotations: the guards, behaviors and physics play out identically
without them, and an unknown node key is never an error — so a machine with a
voice hot-reloads onto a server without one. Naming an emote the server does
not have is a load-time warning, never a rejection.

## The shipped machines

| Machine | Scene | What it does |
|---|---|---|
| [`soccer.toml`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/machines/soccer.toml) | `ball` | Search, approach, one honest kick, celebrate with a roulade; backs off and retries after a whiff |
| [`striker.toml`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/machines/striker.toml) | `pitch` | Match play: `approach_ball` with `aim = true` walks onto the ball→goal line of fire, kicks only with the remembered goal inside the kick's cone, then watches. Celebrates (and speaks) only when the referee calls the goal; wakes on `won` |
| [`resident.toml`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/machines/resident.toml) | any | Idle life built around wakes: rests, looks around, `perk_up`s and wakes the agent when it spots the ball. Falls get two honest stand attempts before anyone is woken |
| [`pet.toml`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/machines/pet.toml) | `desktop` | The [desktop pet](desktop-pet.md): stroll, pause, glance around, turn at the walls, doze, and react to the mouse |

!!! note "Lineage"
    Deterministic behaviors under guarded transitions, machine source in git,
    hot-swapped live, and blocking wake delivery — the machine deciding what
    deserves a mind's attention — are patterns borrowed from an MCP instrument
    built for playing *Ocarina of Time*, ported from Hyrule to a robot.
