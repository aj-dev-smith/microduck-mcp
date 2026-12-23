# What the duck sees

The sim knows exactly where the ball is. The duck shouldn't. So the state
carries two views, and the difference is the point:

| Field | Source | Use it for |
|---|---|---|
| `ball_position_m`, `ball_offset_m` | Simulator ground truth | Debugging, staging honest kicks by hand |
| `ball_seen` | The duck's own head camera | Anything you want to transfer to hardware |
| `goal_seen` | The same camera, pitch scene only | Aiming |

## `ball_seen`: fake mediad

An orange-blob detector runs on a 320×240 render from the duck's own head
camera at about 5 Hz and publishes derived features — not frames — the same
contract the real Microduck's `mediad` service uses:

| Field | Meaning |
|---|---|
| `visible` | The ball was in the last frame |
| `distance_m` | Slant range from the blob's apparent size |
| `ground_distance_m` | Floor-plane range, corrected for camera height |
| `bearing_deg` | Horizontal angle off the optical axis, positive to the duck's **left** — the same sign as `wz`, so turn with positive `wz` to face a positive bearing |
| `elevation_deg` | Vertical angle off the optical axis, positive up |
| `est_forward_m`, `est_left_m` | Ball position in the trunk's yaw frame, from the camera ray plus the robot's kinematics — the sensed twin of `ball_offset_m` |
| `speed_mps` | Ball ground speed from differencing the world-frame estimate across detector ticks |
| `age_s` | Sim seconds since the ball was last seen |

The camera is mounted 20° below the head's forward axis, so a ball on the floor
a few steps ahead reads an elevation around −20°, not 0. A ball behind the duck
is honestly invisible (`visible: false`, null fields) — which makes *searching*
for it a real behavior, and makes `duck look` an instrument rather than a
gesture.

Because the robot's own kinematics cancel its motion, a parked ball reads a
`speed_mps` near zero even mid-stride while a freshly kicked one reads about
1 m/s — which is how a machine can decline to kick a rolling ball.

## `goal_seen`: aiming at what you can't see

On the `pitch` scene the same 5 Hz frame also feeds a goal detector. The white
goal frame is separated from the equally white pitch lines and clouds purely by
ray elevation computed from the robot's own kinematics: only the crossbar band
sits just under the horizon. Range comes from the mouth's angular width.

| Field | Meaning |
|---|---|
| `visible`, `age_s` | As for the ball |
| `bearing_deg` | Angle to the goal-mouth centre in the trunk yaw frame, positive left |
| `width_deg` | Angular width of the detected frame |
| `distance_m` | Coarse (±30%) range; null on partial views |
| `est_bearing_deg`, `est_distance_m` | **Dead-reckoned** from the last sighting via own odometry |

The goal never moves, so the `est_*` fields stay live while the head is tilted
down at the ball and the goal is entirely out of frame. That is how the
[striker machine](behavior-machines.md#the-shipped-machines) aims a kick at a
goal it currently cannot see.

## The referee

A scene with a goal also has a referee. Its scoreboard appears in the state as
`goal`, and in machine guards as `goal.scored` / `goal.count`. A scoreboard is
world infrastructure — "someone scored" is not "where the ball is" — so it is
fair game for a machine. It is also what rations the
[`wheee`](voice.md#the-nonverbal-voice): no goal on the board, no wheee.

!!! tip "Prefer the sensed view"
    Write agent prompts and machines against `ball_seen` and `goal_seen`. The
    guard grammar of a [behavior machine](behavior-machines.md) enforces it:
    ground-truth ball position is not in its vocabulary at all.
