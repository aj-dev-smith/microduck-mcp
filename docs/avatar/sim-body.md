# Sim body

`DuckSimBody` puts the harness's CPU MuJoCo sim behind the
[Body contract](contract.md). It talks to `duck-sim` over its
[control socket](../reference/socket-protocol.md), so everything it does is
something the CLI and the MCP server can do too — it just says it in the
contract's vocabulary.

`duck-avatar --body sim` serves it to agents; see [Stepping in](daemon.md).

!!! warning "The walking policy on hand needs a firm push"
    With the alpha walking policy in `microduck/policies`, the sim duck barely
    moves for `vx` below about 0.25 m/s: it switches to walking and marks time.
    At 0.30 m/s it walks about 0.3 m in 4 s, drifting left and yawing. That is
    the policy, not the avatar layer (`duck drive 0.15` does the same). A
    policy trained with `duck learn` and loaded with
    [`duck policy`](../guides/policies.md) is the fix; until then, agents in
    the sim should walk at 0.3 m/s.

## Opening it

Spec `sim` (default socket) or `sim:/path/to.sock`. On open it pings the
socket and refuses anything that does not answer as a `microduck-sim`.

## Channels

| Always | Only with a host speaker |
|---|---|
| `move`, `head`, `mouth`, `skills`, `camera`, `policy`, `push`, `reset` | `speaker`, `sound_bank` |

The sim has no speaker or microphone of its own: speech and chirps play on the
host. So the body reports `speaker` and `sound_bank` only when it was handed a
host speaker, and **never** claims `mic`.

## How the contract maps onto the sim

| Contract | Sim |
|---|---|
| `move` / `stop` | `set_velocity` |
| `head` | `look` |
| `mouth` | `mouth` (clamped to 0..1) |
| `skills()` | The six tricks (`sit`, `stand`, `ground_pick`, `kick_left`, `kick_right`, `roulade`), plus every emote on the server as `emote:<name>` |
| `do(skill)` | `trick`, or `emote` for `emote:<name>` |
| `sound(tag)` | `chirp` (the sim may veto — the [wheee](../guides/voice.md#the-nonverbal-voice) rule), then the host speaker plays the tag |
| `frame()` | A camera render (the `head` view unless another is asked for), re-encoded as JPEG; the PNG on disk is deleted — frames are handed over, not hoarded |
| `state()` | `state`, mapped to [`BodyState`](contract.md#bodystate) |

Skill names follow the robot's where the two share a skill, so an agent's
vocabulary survives the move to hardware. The robot's `sit_toggle` is resolved
against the sitting state into `sit` or `stand`, and an emotion the robot has
that the sim doesn't is tried as an emote of the same name.

`BodyState.activity` is derived from the sim's state: `sitting`,
`trick:ground_pick`, `trick:<behavior>`, `walking` (any non-zero velocity
intent) or `standing`. `controller` is always `avatar`. `extra` carries the sim-only fields an agent may want —
`sim_time_s`, `active_policy`, `machine`, `ball_seen`, `goal` — when present.

## Sim-only extras

Beyond the contract: `push(magnitude, angle_deg)`, `reset()`, `policy(...)`
(passes through to the [policy verb](../guides/policies.md)), and
`say_annotate(text, duration_s)`, which puts an utterance on the sim's event
feed so the [film](../guides/filming.md) shows it.
