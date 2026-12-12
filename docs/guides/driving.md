# Driving the duck

The control plane is **intents, never motor writes**: you say how fast to walk,
where to look, which trick to do, and the ONNX policies turn that into joint
targets at 50 Hz. It is the same shape as the real robot's `robotd` contract,
which is what lets a hardware backend slot in later behind the same commands.

| Intent | CLI | MCP tool |
|---|---|---|
| Walk / turn | `duck drive VX [VY] [WZ]` | `duck_drive` |
| Stop | `duck stop` | `duck_stop` |
| Trick | `duck trick NAME` | `duck_trick` |
| Gaze | `duck look [NP] [HP] [HY] [HR]` | `duck_look` |
| Beak | `duck mouth OPENING` | `duck_mouth` |
| A chain of the above | — | `duck_sequence` |
| Shove | `duck push [MAG] [ANGLE]` | `duck_push` |
| Start over | `duck reset` | `duck_reset` |
| Read back | `duck state` | `duck_state` |

## Velocity intents are sticky

`drive` sets a velocity intent that **persists until changed** — the duck keeps
walking between your commands, and between an agent's tool calls. Units are
SI in the trunk frame: `vx` forward and `vy` leftward in m/s, `wz` a
counter-clockwise yaw rate in rad/s. A non-zero intent engages the walking
policy; all zeros hands back to the standing policy.

The sim clips each component to the policy's trained range. Within that range,
the gait has opinions worth knowing (these are the numbers the tool
descriptions give the agent):

- **Forward** tops out at ±0.3 m/s commanded, and the policy tracks roughly
  half of what you ask — command 0.25 or more for a brisk walk.
- **Lateral** (±0.2 m/s) tracks poorly; prefer turning.
- **Turning**: `wz` up to ±1.5 rad/s. Below about 1.2 the duck barely turns in
  place, so command ±1.5 for a point turn (about 45°/s).

For an agent, `duck_drive(vx, vy, wz, duration_s=…)` collapses
drive → wait → stop into one call: it drives for up to 10 s, stops, and returns
the resulting state.

## Tricks

`sit`, `stand`, `ground_pick` (beak to the floor), `kick_left`, `kick_right` and
`roulade` (a forward roll). The kicks and the roulade are **episodic**: they
hand control back to standing by themselves after a few seconds. A trick that
cannot start right now (the duck is busy) is refused rather than queued.

By default a kick **stages** the ball — teleports it to the kicking foot, as
the policy's training resets did. `duck_trick(name, stage_ball=False)` makes
kicks honest: the ball stays where it is and the kick connects only if you
already walked it into the pocket. `duck_state` reports `ball_offset_m` (ball
relative to the trunk, `{forward, left}`); aim for forward ≈ 0.09 m and
left ≈ ±0.042 m (positive for `kick_left`, negative for `kick_right`).

!!! tip "After a fall"
    A roulade often ends with the duck down. When the `sitstand` policy slot
    holds a get-up policy, `duck trick stand` fires it from the floor;
    otherwise `duck reset` is the escape hatch. See
    [Policies](policies.md) for swapping a better brain into that slot.

## Gaze

`duck look` takes four angles in radians — `neck_pitch`, `head_pitch`,
`head_yaw`, `head_roll` — and **positive pitch looks down**. It is a command to
the balance policy, not a servo write: the body compensates. The head camera
moves with the head, so looking is also how the duck searches. The tool
description gives the caps as about ±1.4 yaw, ±1.1 pitch and ±0.31 roll; all
zeros returns to neutral. Like velocity, the gaze intent is sticky.

## Sequences: motion without round-trips

An LLM turn takes seconds; the sim runs in real time. `duck_sequence(steps)`
runs up to 20 steps (30 s total) server-side, back to back, so motion flows
through transitions instead of stopping and settling after every call. Each
step is one of `drive`, `stop`, `trick` or `look`, then holds for `seconds`:

```json
[
  {"do": "drive", "vx": 0.3, "wz": 0.8, "seconds": 2},
  {"do": "stop", "seconds": 0.5},
  {"do": "trick", "name": "kick_right", "stage_ball": false, "seconds": 3.2},
  {"do": "trick", "name": "roulade", "seconds": 2.5}
]
```

The chain is **open loop** from the state you planned it on, so keep it short
and re-check `duck_state` after. It aborts early if the duck falls or a trick
is refused, and velocity is always zeroed at the end.

## Shoves and resets

`duck push [MAGNITUDE] [ANGLE_DEG]` sets the trunk's velocity to `MAGNITUDE`
m/s (clamped to 2.0) in a world-frame direction — random if you omit the
angle. It is how you test push recovery.

`duck reset` puts the duck back at the origin in its default stance and the
ball back at its spawn, and starts a new episode: the referee's scoreboard is
cleared and an armed machine re-enters its current node with fresh memory. It
is marked destructive for agents because it ends the episode.

## Reading the state back

Every mutating MCP tool returns the post-action state, sampled after a short
settle, so an agent rarely needs to poll. The snapshot is stale on arrival —
the sim kept running while it travelled — and the tool descriptions say so.
The full schema is [`DuckState`](../reference/mcp-tools.md#duckstate).
