# Machine TOML

A behavior machine is one TOML file: a `[machine]` table and one or more
`[[node]]` tables. `duck machine load PATH` (MCP: `duck_machine`) validates it
on the server; a file that fails any rule below is **rejected with a sentence
saying why**, and on `reload` the old machine keeps running. The guide is
[Behavior machines](../guides/behavior-machines.md); the shipped examples are
in `machines/`.

## `[machine]`

| Key | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | no (default `unnamed`) | Shown in status and on the event feed |
| `initial` | string | **yes** | The node the machine enters on `arm`; must name a node |

### `[[machine.transition]]`

Machine-level transitions, checked **before** the current node's own, every
tick — the place for escape hatches like "fell over".

| Key | Type | Required | Meaning |
|---|---|---|---|
| `when` | string | yes | A [guard](#guards) |
| `to` | string | yes | Target node; must exist |

## `[[node]]`

| Key | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | **yes** | Unique within the file |
| `behavior` | string | no (default `idle`) | One of the [behaviors](#behaviors) |
| `params` | table | no | The behavior's [parameters](#behaviors) |
| `wake` | string | no | Makes this a [wake node](#wake-nodes); the string is the reason |
| `wake_hold` | string | no | Why parking on this wake node forever is safe; requires `wake` |
| `say` | string | no | A line spoken on entry, at most **400** characters |
| `say_mood` | string | no | `neutral`, `excited`, `sad`, `alarmed` or `smug`; requires `say` |
| `emote` | string | no | An [emote](emote-toml.md) played on entry |

Unknown node keys are ignored, not rejected — which is what lets a machine
written for a newer server load on an older one.

### `[[node.transition]]`

Same shape as a machine transition: `when` (a guard) and `to` (an existing
node). A node's transitions are checked in file order, after the machine-level
ones; the **first** guard that holds wins. A transition whose `to` is the
current node is skipped.

## Execution

The machine ticks at **50 Hz** while armed:

1. Fill the digest's machine fields: `elapsed_s` (time in this node), `roll`,
   and own odometry (`base.*`).
2. Check machine-level transitions, then the node's, in order. The first that
   holds enters its target: `elapsed_s` resets, a fresh `roll` is drawn, the
   behavior's per-entry memory is cleared, and the node's `wake`, `say` and
   `emote` fire.
3. If nothing fired, run the current node's behavior for one step.

## Guards

A guard is an expression string over the **sensed digest**. The grammar is
deliberately tiny — anything outside it is a load-time error:

- dotted [paths](#guard-paths) from the list below
- literals: numbers, strings (`'celebrate'`), and the booleans `True` and
  `False` (capitalised; `true` would be read as an unknown path)
- comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=` (chains like `0.2 < x < 0.5`
  work)
- `and`, `or`, `not`, unary minus, parentheses

Any comparison that touches a **null** field is false. A ball that isn't
visible has no distance, so `ball_seen.distance_m < 0.5` is simply false —
"not visible" is the honest answer to every question about where an unseen
ball is.

### Guard paths

| Group | Paths |
|---|---|
| Ball (camera) | `ball_seen.visible`, `ball_seen.distance_m`, `ball_seen.ground_distance_m`, `ball_seen.bearing_deg`, `ball_seen.elevation_deg`, `ball_seen.age_s`, `ball_seen.est_forward_m`, `ball_seen.est_left_m`, `ball_seen.speed_mps` |
| Goal (camera) | `goal_seen.visible`, `goal_seen.bearing_deg`, `goal_seen.width_deg`, `goal_seen.distance_m`, `goal_seen.age_s`, `goal_seen.est_bearing_deg`, `goal_seen.est_distance_m` |
| Body | `upright`, `sitting`, `active_policy`, `behavior` |
| Referee (goal scenes; false/0 elsewhere) | `goal.scored`, `goal.count` |
| Own odometry | `base.x`, `base.y`, `base.yaw_deg`, `base.heading_x`, `base.heading_y` |
| The human (desktop pet) | `cursor.present`, `cursor.x_m`, `cursor.z_m`, `cursor.dx_m`, `cursor.dist_m`, `cursor.age_s`, `cursor.near_floor`, `cursor.speed_mps`, `touch.petted`, `touch.age_s`, `touch.count` |
| Being held | `carried`, `carried_s` |
| The machine itself | `elapsed_s`, `sim_time_s`, `node`, `roll` |

Notes:

- `base.heading_x` / `base.heading_y` are cos/sin of the yaw. Use them instead
  of `base.yaw_deg` near ±180°, where the angle wraps.
- `roll` is a random number in [0, 1) drawn **once per node entry** and held for
  the whole stay, so `roll < 0.15` means "about one visit in seven, decided on
  arrival".
- What each sensed field means is in [What the duck sees](../guides/sensing.md).

## Behaviors

The leaves. Each runs one step per tick while its node is current.

| Behavior | What it does | Params (default) |
|---|---|---|
| `idle` | Zero velocity, head level, once on entry | — |
| `drive` | Set one constant velocity intent on entry | `vx` (0), `vy` (0), `wz` (0) |
| `search_ball` | Turn in place, head level | `wz` (1.5) |
| `stroll` | Walk and hold a world-frame compass heading; point-turns when far off it | `head` (0.0), `vx` (0.30), `heading_deg` (0), `turn_in_deg` (25), `wz_max` (0.4), `gain` (1.0) |
| `approach_ball` | Close on the ball and settle into the kick pocket, head tilted down | `aim` (false), `head_down` (0.5), `pocket_bearing_deg` (0), `pocket_left_max` (−0.020), `pocket_left_min` (−0.080); with `aim`: `kick_skew_deg` (−30), `aim_tol_deg` (14), `standoff_m` (0.45), `pocket_left_m` (−0.055) |
| `kick` | Stop, look up, settle, one kick, then look back down | `settle_s` (0.8), `foot` (`right`), `stage_ball` (false), `head_down` (0.5) |
| `trick` | Fire one trick on entry, then hold | `trick` (`stand`), `stage_ball` (false) |
| `celebrate` | Fire one trick on entry | `trick` (`roulade`) |

`trick` and `celebrate` take the [trick names](cli.md#duck-trick) `duck trick`
accepts.

## Wake nodes

`wake = "reason"` turns a node into the machine's interrupt line: entering it
parks a **wake pack** on the server, and a blocked `duck machine wait` (MCP:
`duck_machine(action="wait")`) returns it. The node's own behavior is the
holding pattern while the agent thinks.

Every wake node needs a default for when nobody answers. Either:

- a transition guarded on `elapsed_s` (the deadline), or
- `wake_hold = "why parking here forever is safe"`.

A wake node with neither is rejected.

The wake pack:

| Field | Meaning |
|---|---|
| `id` | Increasing wake number |
| `reason` | The node's `wake` string |
| `node` | The wake node |
| `via` | What caused the entry: the transition that fired, or `{"action": "arm"}` / `{"action": "force"}` |
| `sim_time_s` | When |
| `digest` | The digest the transition fired on |
| `events` | The last 8 events from the event feed |
| `resolved` | Null while the node is still waiting; once the machine leaves it on its own, `{to, when, sim_time_s}` |

## Speaking and emoting

`say` puts a line on the event feed on entry and the server speaks it
host-side if it can; `say_mood` colours it ([Voice](../guides/voice.md#moods)).
`emote` plays a gesture. All three are **annotations**: nothing in the guards,
behaviors or physics depends on them. An `emote` naming a gesture the server
doesn't have is a **warning** at load and a note when it fires, never a
rejection.

## Errors you may see

All are checked at load and reload:

| Rule | Example message (abridged) |
|---|---|
| A `[machine]` table exists | `missing [machine] table` |
| At least one node | `no [[node]] tables` |
| Every node is named, uniquely | `a [[node]] has no name`, `duplicate node 'x'` |
| Behaviors are known | `node 'x': unknown behavior 'y' (have: …)` |
| Transitions have both keys and valid targets | `transition needs when+to`, `transition to unknown node 'y'` |
| `initial` names a node | `initial node 'x' does not exist` |
| Guards parse and use only the grammar | `guard '…': unknown path 'ball.x'` |
| `wake`, `wake_hold`, `say`, `say_mood`, `emote` are strings | `node 'x': say must be a string` |
| `say` length | `say is 512 chars (max 400)` |
| `say_mood` is known and has a `say` | `unknown say_mood`, `say_mood without say` |
| `wake_hold` has a `wake` | `wake_hold without wake` |
| Wake nodes have a default | `wake node 'x' has no deadline` |
