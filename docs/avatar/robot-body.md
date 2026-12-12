# Robot body

`RobotdBody` puts the real Microduck behind the same
[Body contract](contract.md) the sim speaks. It talks to **`robotd`**, the
robot's own daemon, over its unix socket, the same way upstream's own
clients (`padd`, `autod`, `robotctl`) do.

!!! warning "Built and tested against a fake, not yet on hardware"
    The body is written against robotd's source at API v77
    (`pollen-robotics/microduck`). Its tests run against a fake daemon
    that enforces robotd's rules: the deadman, `deny_unknown_fields` on every
    message, `robot.do` refused until the robot is enabled and home, and the
    twist slot's last-writer-wins. Nothing here has met a real duck yet.
    Statements marked **(unverified)** depend on hardware behaviour the source
    alone cannot settle. The
    [bring-up checklist](../real-robot/index.md) is where they get checked.

## Opening it

| Spec | Meaning |
|---|---|
| `robot` | `robotd` on the duck itself, at `/run/robotd.sock` |
| `robot:/path/to.sock` | A `robotd` socket somewhere else, for example one you forwarded yourself |
| `robot+ssh://microduck@host` | Forward `robotd`'s socket (and `mediad`'s) over ssh, then attach. The forward is torn down when the body closes |

```python
from microduck_mcp.avatar.bodies import open_body

body = open_body("robot+ssh://microduck@192.168.1.42")
try:
    print(body.channels())
    print(body.state())
finally:
    body.close()          # stops the robot, then drops the forward
```

Or the parts by hand:

```python
from microduck_mcp.avatar.bodies.robotd import RobotdBody, ssh_forward

local, fwd = ssh_forward("microduck@192.168.1.42", http_port=18080)
body = RobotdBody(local, client="my-agent",
                  camera_http="http://127.0.0.1:18080/frame")
body.on_close(fwd.terminate)
```

`ssh_forward` runs `ssh -N -T -L …` with `ExitOnForwardFailure`,
`ServerAliveInterval=5`, `BatchMode` (so it never waits at a password prompt;
set up a key) and `StreamLocalBindUnlink`. It returns only once robotd answers
a hello through the forward. A plain connect would prove nothing, because ssh
accepts on the local end before it dials the remote one. The local sockets
live in a temporary directory that `terminate()` removes. ssh's own messages
go to `ssh.log` there and are quoted in any error.

### Constructor options

| Option | Default | What it does |
|---|---|---|
| `client` | `"avatar"` | The name sent in `hello`. robotd puts it on every twist this connection sends (`move.source`), so the gamepad and other clients can see who is driving. `"padd"` is refused |
| `move_hz` | `25` | How often a held twist is re-sent. It must be at least 8 Hz so a resend always lands well inside the 500 ms deadman, and at most 50, robotd's loop rate |
| `state_hz` | `25` | The rate asked for in `robot.subscribe`. robotd decimates the 50 Hz stream per subscriber |
| `connect_timeout`, `call_timeout` | 5 s | Connecting, and waiting for any one answer |
| `camera_sock` | auto | mediad's socket. On the robot this is `/run/mediad/media.sock`. Beside a forwarded robotd socket it is the `media.sock` that `ssh_forward` puts there. Otherwise there is none |
| `camera_http` | none | mediad's `/frame` URL, used when the socket gives no frame |
| `auto_enable` | `True` | The first `do()` of a connection sends `robot.enable` (see [Skills](#skills-and-enable)) |
| `take_autonomy` | `True` | Switch the duck's own brain (`autod`) off on the first motion and back on at `close()` |
| `strict_api` | `False` | Refuse any API version other than 77, rather than warn |
| `reconnect` | `True` | Reconnect after a dropped connection (see [Reconnecting](#reconnecting)) |
| `health_ttl` | 2 s | How long a `robot.health` answer is reused (`robotctl monitor` polls it every 2 s) |
| `transport` | unix connect | `fn(path, timeout) -> socket`, for tests or exotic transports |

## Channels

| Channel | Reported | Backed by |
|---|---|---|
| `move` | always | `robot.move` notifications, re-sent by the pacer |
| `head` | always | `robot.head`, held against robotd's idle look-around |
| `mouth` | always | `robot.mouth` |
| `skills` | always | `robot.do` (one-shots, sit/stand, emotions) |
| `sound_bank` | always | `robot.sound` with one of robotd's eight tags |
| `policy` | always | `robot.policies`, `robot.loadPolicy` |
| `hearing` | when the state stream carries `hearing` | robotd's petting flag and noise/voice counters |
| `camera` | when mediad answers a hello, or `camera_http` is set | mediad `media.frame` (UYVY to JPEG), or `/frame` (PNG) |
| `speaker`, `mic` | **never** | see below |

**Why there is no `speaker` or `mic`.** robotd has no call that plays
arbitrary audio. `robot.sound` plays one of eight built-in voice-bank tags
and nothing else. No daemon serves raw microphone audio over a socket
either: `pet-detect` turns it into the hearing counters inside the robot.
Claiming those channels would promise something this body cannot do. Speech
plays on the host for now, and the agent hears the room through the host's
microphone. The options for changing that upstream are in the
[checklist](../real-robot/index.md#audio-what-is-missing-and-what-to-do).

## How each call maps to robotd

| Body call | robotd | Notes |
|---|---|---|
| `move(vx, vy, wz)` | `robot.move {vx, vy, vyaw}` notification | Clamped to the contract's `LIMITS` first. Sent at once, then re-sent every `1/move_hz` while held |
| `stop()` | one zero `robot.move`, then `robot.stop` | robotd answers `robot.stop` once the zero is in the slot. Never refused; allowed while yielding |
| `head(n, p, y, r)` | `robot.head` notification | Clamped by `bound_head`. Re-sent every 0.5 s while held, so robotd's idle look-around (it starts after 2 s without a head command) stays off |
| `look(x, y, z)` | `robot.look` request | robotd solves the IK. The joints it picks become the held head target |
| `release_head()` | (nothing sent) | Stops holding, so the idle look-around comes back |
| `mouth(0..1)` | `robot.mouth {open}` notification | |
| `skills()` | `robot.subscribe`'s acknowledgement | In robotd's own order: `ground_pick`, `sit_toggle`, configured one-shots, emotions |
| `do(skill, command=None)` | `robot.enable` (first time), `robot.policies` (poll `homed`), `robot.do` | `command` is the per-run twist (API v77), accepted only inside the range the skill declares |
| `sound(tag)` | `robot.sound {tag}` | One of `alarm greet inquire peck chirp coo wheee bwep` |
| `state()` | the `robot.state` stream plus `robot.health` | See [State](#state) |
| `drain_heard()` | the `hearing` counters on the stream | See [Hearing](#hearing) |
| `frame()` | mediad `media.frame`, or HTTP `/frame` | See [Camera](#camera) |
| `policies()` | `robot.policies` | |
| `policy_load(slot, path)` | `robot.loadPolicy {slot, path}` | The path must already be on the robot and absolute |
| `health()` | `robot.health` | Battery, motors, bus, CPU temperature, and the reason when something is wrong |
| `set_autonomous(on)` | `robot.autonomous {active}` | |
| `close()` | `stop()`, then restore autonomy | Idempotent. Runs `on_close` callbacks last |

Every request carries a JSON object for `params`, because robotd decodes no
params struct from `null`. Every member sent is one robotd's struct declares,
because each struct is `deny_unknown_fields`.

## Driving and the deadman

robotd stamps each twist when it arrives. When a twist is older than
`[safety] deadman_ms` (500 ms by default) the control loop zeroes it and
reports `deadman` in `move.limited_by`. So a twist only lasts while it keeps
arriving. `move()` stores the intent, and a pacer thread re-sends it at
`move_hz`, 25 Hz by default, which is a resend every 40 ms. The deadman then
only fires when this process stops: crashed, killed or unplugged. The tests
check exactly that by SIGKILLing a client that is driving.

The head has no deadman in robotd. A held head target is re-sent only to keep
the idle look-around from taking it back.

## Sharing the robot

robotd does no arbitration. Each slot (twist, head, mouth) is
last-writer-wins, and the twist carries the name of the connection that wrote
it. `RobotdBody` follows the rule `autod` uses for the gamepad
(`docs/design/autonomous.md` §3 upstream), widened to any other client:

- **Yield.** While someone else's twist is in the slot and fresh (its
  `move.source` is set, isn't ours, and `limited_by` has no `deadman`), the
  body lets go of its held twist and head and sends nothing. `move`, `head`,
  `mouth`, `look` and `do` raise a retryable `BodyError` saying who is
  driving. `sound` and `stop` still work. `state().controller` names the
  driver, and `state().extra["yielding_to"]` says the body is waiting.
- **Take back.** Once the other twist has been stale for 1 s, the body may
  drive again. What it held before is **not** resumed; the agent has to ask
  again.

!!! danger "An idle gamepad still holds the robot"
    With the duck's own brain off, a connected pad re-sends an unchanged
    zero twist every 100 ms (`pad-map/src/continuous.rs`, `HEARTBEAT`).
    `move.source` stays `padd` for as long as the pad is on, so the body
    yields to an idle pad indefinitely. **For an agent session, switch the
    pad off or disconnect it.** Switching it back on is then a human
    takeover that lands within about 100 ms.

    With the duck's own brain **on**, the pad stays silent until touched and
    lets go after 30 s idle (`pad-map/src/engage.rs`). But then `autod` is
    driving too, and `autod` yields only to `padd`, so it would fight an
    agent. That is why the body switches autonomy off on its first motion
    (`take_autonomy=True`) and back on at `close()`.

## Skills and enable

`robot.do` is refused until the policy is driving ("the policy is not driving
— press Start on the pad") and until the robot is at its home pose ("the
robot is still going to its home pose; try again in a moment"). So the first
`do()` of each connection:

1. sends `robot.enable {on: true}` (the pad's Start, which also stands a limp
   robot up),
2. polls `robot.policies` until `homed` is true (8 s at most),
3. sends `robot.do`, and on a "home pose" refusal waits once more and retries.

It does this **once per connection**. If the policy is off again later,
somebody turned it off, and switching it back on behind their back is
something `autod` is careful never to do. robotd's refusal is passed on
instead. After a reconnect the flag starts over, because robotd may have
restarted limp.

Skill names come from the robot, not from the sim. On a stock robot they are
`ground_pick` and `sit_toggle` (when their policies are loaded), the one-shots
`kick_left`, `kick_right` and `roulade`, then the emotions `angry curious
defiant devastated excited impatient laugh mmh mock no sad yes yes_fast`. The
sim's trick and emote names overlap only partly. An agent should read
`skills()` rather than assume either list.

## State

| `BodyState` field | From |
|---|---|
| `position_m`, `yaw_rad` | `odom.position`, `odom.yaw` (robotd's leg odometry) |
| `velocity` | `move.applied`: the twist after robotd's limits, zero when the deadman fired |
| `upright` | `not safety.fallen` |
| `head` | `head` (the four head joints) |
| `mouth` | `joints[9]` mapped from −5°…30° onto 0…1 **(unverified: the joint reading is assumed absolute)** |
| `activity` | `fallen`, `picked_up`, `walking`/`standing` (the gait policies, by whether `applied` is non-zero), `held`, `homing`, or `trick:<policy label>` while a skill or emotion runs |
| `controller` | `move.source`: the hello name of whoever last wrote the twist |
| `battery` | `robot.health` `battery.percent / 100`. The battery isn't on the state stream |
| `healthy` | `robot.health` `healthy` |

`extra` carries the rest: `policy`, `requested`, `limited_by`, `driver_live`,
`yielding_to`, `limp`, `gravity`, `autonomous`, `loop_hz`, `robot_t`,
`api_version`, `daemon_version`, `reconnects`, `hearing`, `battery_v`, and
`health_degraded` / `health_reason` / `health_cpu_temp_c` when present.

When the servo power is off, robotd's loop completes no ticks and sends **no
state frames at all**. `state()` then raises a retryable `BodyError` that
quotes `robot.health`'s reason, rather than reporting a stale pose.

## Hearing

The stream's `hearing` field carries three things: `petting` (a flag) and
the `noises` and `voices` counters. `drain_heard()` turns them into
[`Heard`](contract.md#heard) events:

- each increment of `voices` is a `voice` event, and of `noises` a `sound`
  event (at most 16 per frame);
- `petting` going from false to true is one `petting` event.

The first frame sets the baseline. A counter that goes down means robotd
restarted, and becomes the new baseline. robotd counts its own voice too, so
a noise heard within 1.5 s of this body's own `sound()` is marked
`source="robot-mic/self"` instead of `"robot-mic"`, not dropped. Events carry
no text: speech recognition is a host-side job.

`hearing` is absent from the stream while robotd's microphone worker is off,
and then the channel isn't reported. **On a stock robot it is off.**
`[audio] pet_detect` defaults to off upstream (`AudioParams` in
`robotd-params/src/lib.rs`), so turn it on with `sudo robotctl configure`
and restart robotd. The noise and voice counters come from the same worker
(`robotd/src/main.rs`), so that one switch turns on all three. With it on,
robotd also coos when petting starts.

## Camera

`frame()` opens mediad's socket, says hello, sends `media.frame`, and reads a
JSON header (`width`, `height`, `format: "UYVY"`, `bytes`, `rotate`) followed
by exactly `bytes` raw bytes. That is one frame per connection, and mediad
waits for a fresh capture rather than handing back a cached one. The UYVY is
decoded with the same BT.601 limited-range fixed point as upstream's
`uyvy::rgb_from_uyvy`, and the tests check it pixel by pixel against that
formula. The image is turned `rotate` degrees clockwise and encoded as a JPEG.
If the socket fails and `camera_http` is set, `frame()` falls back to mediad's
console snapshot, an upright PNG.

The default camera mode is 1280×720. The mount on the Zero 3W board is a
quarter turn, so frames there come out 720×1280 **(unverified on the unit)**.

## Policies

`policies()` returns robotd's `PoliciesResult`: the mode, whether it is
enabled, each slot's file, origin and error, the skills, and `homed` /
`sitting`. `policy_load(slot, path)` asks robotd to put an `.onnx` that is
**already on the robot** into a slot. `path=None` drops that slot's override,
and both `None` puts every slot back. The swap happens at the home pose a
moment later, so read `policies()` to see what came of it. Fetching a policy
from the Hub is `robotctl policy load <slot> <repo>`, not robotd's job.

The robot runs two policy families side by side and tells them apart by the
network's shape: the original 61-in/14-out, and the mouth family,
65-in/15-out with ONNX metadata `layout="mouth-v1"`. See the
[checklist](../real-robot/index.md#policies-61-and-65) for what that means
for policies trained here.

## Versions

The body sends `hello` at API **v77**. Upstream's rule, written on
`API_VERSION` in `duck-ipc-proto/src/lib.rs`, is that no daemon refuses a
version difference. A call whose route or shape moved fails by name, on that
call alone. The body follows that rule:

- **v77**: silent.
- **v60 to v76, or newer than v77**: one warning, then carry on. A moved
  call fails with robotd's own error (for example
  ``unknown field `command` `` from `do(..., command=...)` on a v76 robot).
  `strict_api=True` refuses any skew instead.
- **below v60**: refused. A v59 robotd rejects `hello.client`, and without
  `move.source` the body couldn't see a gamepad take over.

## Reconnecting

If the connection drops (robotd restarted, ssh blinked), the body reconnects
with backoff (0.1 s doubling to 2 s), says hello, and subscribes again.
Until it is back, every call raises a retryable `BodyError` and `stop()`
returns quietly, because there is nothing to stop: no twist is arriving, so
the deadman has already stopped the robot.

**A held twist or head is never resumed after a drop.** Moving again after a
gap the agent never saw would be motion nobody asked for. The enable-once
flag resets too. `state().extra["reconnects"]` counts the reconnects.

## Errors an agent will see

| Situation | `BodyError` reason (abridged) | Retryable |
|---|---|---|
| Socket missing or not allowed | `robotd unreachable at …` (with a `robot` group hint on permission denied) | yes |
| Connection down, reconnecting | `robotd connection is down; reconnecting` | yes |
| Someone else driving | `padd is driving; move waits until its twist has been stale for 1 s` | yes |
| No state frames | `robotd sends no state frames …; robot.health says: …` | yes |
| robotd declines a discrete intent | `robotd refused robot.do: <robotd's own words>` | no |
| A call this robotd doesn't know | `robot.x: [-32601] … (this robotd has no robot.x; it speaks API vN)` | no |
| Unknown skill or sound | the list of names the robot does have | no |
| No camera at all | `Unsupported(camera)` | no |

robotd's refusal reasons are written to be read by a person, and the body
passes them on unchanged.

## And the avatar's safety envelope

The body clamps every twist and head target to the contract's
[`LIMITS`](safety.md#the-safety-envelope) before sending. robotd applies its
own limits on top (joint clamps, the fall reflex, the impact guard), and
`move.limited_by` names any that bit. One known mismatch: `LIMITS` allows
`wz` up to 1.5 rad/s, while the pad's default limit is 1.0 rad/s, and robotd
does not bound `robot.move` from other clients. Until that has been tried on
the floor, drive with smaller turn rates than the envelope allows.

## Testing without a robot

`tests/avatar/fake_robotd.py` is a fake robotd that keeps robotd's rules, with
every message shape taken from the Rust types (paths in its docstring). It
also has a `FakePad` that heartbeats like `padd` and a `FakeMediad` that
serves a known UYVY frame. `tests/avatar/test_robotd_body.py` runs the body
against them in about 15 s.

## Upstream references

Paths in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck):

- `duck-ipc-proto/src/lib.rs`: every message type, the error codes, the
  version rule
- `robotd/src/main.rs`: connection handling, `dispatch`, refusal strings,
  `do_names`
- `robotd/src/intents.rs`: the intent slots and the twist stamp
- `robotd-params/src/lib.rs`: `[safety] deadman_ms`, `[idle] after_s`
- `pad-map/src/continuous.rs`, `pad-map/src/engage.rs`: the pad's
  heartbeat and engagement
- `docs/design/autonomous.md`: how `autod` yields
- `mediad/src/frame.rs`, `uyvy/src/lib.rs`: the frame endpoint and the
  decode
- `duck-control/src/obs.rs`, `duck-control/src/policy.rs`: the policy
  families and the load-time checks

See also the [real-robot bring-up checklist](../real-robot/index.md).
