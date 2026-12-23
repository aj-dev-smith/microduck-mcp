# First commands

With [`duck-sim` running](run-the-sim.md), open another terminal in the repo.
Every `duck` subcommand prints the sim's JSON reply and exits `0` if the reply
says `"ok": true`, `1` otherwise — so the CLI scripts as well as it pokes.

## Is it alive?

```bash
uv run duck ping
uv run duck state
```

`state` is the full snapshot: trunk position and orientation, body-frame
velocity, which policy is driving, `upright`, the beak opening, and the
camera-derived `ball_seen` sighting. The fields are documented in the
[`DuckState`](../reference/mcp-tools.md#duckstate) reference.

## Walk, turn, stop

```bash
uv run duck drive 0.2          # forward at 0.2 m/s — it keeps walking
uv run duck drive 0 0 1.5      # point turn left at full yaw rate
uv run duck stop               # zero the intent: back to the standing policy
```

`drive VX [VY] [WZ]` sets a **sticky** velocity intent: the duck keeps walking
until you change it. Forward is `vx` (m/s), leftward `vy` (m/s), and `wz` is a
counter-clockwise yaw rate (rad/s). The sim clips each to the policy's trained
range; [Driving the duck](../guides/driving.md) covers what the gait actually
tracks.

## Tricks, gaze and a shove

```bash
uv run duck trick sit          # sit, stand, ground_pick, kick_left, kick_right, roulade
uv run duck trick stand
uv run duck look 0 0.3 0 0     # neck_pitch head_pitch head_yaw head_roll (radians)
uv run duck look               # all zeros: head back to neutral
uv run duck push 1.0 90        # shove at 1 m/s towards world +y; omit the angle for a random one
uv run duck reset              # back to the origin, default stance
```

Positive pitch looks **down**, everywhere in this project.

## See what it sees

```bash
uv run duck cam head           # the duck's own camera
uv run duck cam follow --distance 1.2
```

`cam` renders a frame and prints its PNG path. Views are `follow` (the
default), `front`, `side`, `top` and `head`; `--distance` (metres, default 0.7)
applies to the external views.

## Make some noise

These need the [voice prerequisites](install.md#optional-extras):

```bash
uv run duck say "hello!"       # speech host-side, beak lip-synced in the sim
uv run duck chirp inquire      # one call from the duck's own voice bank
uv run duck emote head_tilt    # an authored gesture, played in the sim
uv run duck emote --list       # what this server has
```

## Hand it to a machine

```bash
uv run duck machine load machines/soccer.toml
uv run duck machine arm        # finds the ball, lines up, kicks — alone
uv run duck machine status
uv run duck machine disarm
```

That's [behavior machines](../guides/behavior-machines.md). Next:
[connect an agent](connect-an-agent.md) and let it do the driving.
