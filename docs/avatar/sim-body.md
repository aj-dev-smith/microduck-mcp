# Sim body

`DuckSimBody` puts the harness's CPU MuJoCo sim behind the
[Body contract](contract.md). It talks to `duck-sim` over its
[control socket](../reference/socket-protocol.md), so everything it does is
something the CLI and the MCP server can do too — it just says it in the
contract's vocabulary.

`duck-avatar --body sim` serves it to agents; see [Stepping in](daemon.md).

!!! warning "The sim duck needs a firm push to walk — and the networks are why"
    Asked for less than about 0.2 m/s, every walking network the sim can run
    switches to walking and marks time. Agents in the sim should walk at
    0.3 m/s. The avatar layer isn't the cause: `duck drive 0.15` does the same.

    The suspect was the sim's motors: the sim-era runner drives MuJoCo
    position servos, while Pollen trains against BAM's model of the XL330's
    voltage and friction, with a 3–6 step command delay. The sim now runs
    exactly that (see [Actuators](#actuators)), and the deadband stayed.
    Distance moved in 5 s at each commanded speed, Dec 21, 2026:

    | Walking network | Runner | 0.10 | 0.15 | 0.20 | 0.30 m/s |
    |---|---|---|---|---|---|
    | alpha (harness default) | sim-era, position servos | 0.00 | 0.01 | 0.01 | 0.51 m |
    | alpha | current, BAM | 0.00 | 0.00 | 0.01 | 0.62 m |
    | alpha, Aug 17 | sim-era, position servos | 0.00 | 0.00 | 0.44 | 1.01 m |
    | alpha, Aug 17 | current, BAM | 0.00 | 0.00 | 0.48 | 0.74 m |
    | alpha, Aug 4 | sim-era, position servos | 0.00 | 0.00 | 0.30 | 1.00 m |
    | alpha, Aug 4 | current, BAM | 0.00 | 0.00 | 0.00 | 0.74 m |
    | Pollen's `velstand.onnx` | sim-era, position servos | 0.00 | 0.00 | 0.26 | 0.54 m (4 s) |

    "Current, BAM" is microduck_rl `5cb94ac`: BAM M6, plastic gears (how
    these networks were trained), the command delay, and the production-CAD
    model. The Aug 17 and Aug 4 walkers are earlier `alpha_walking.onnx`
    files from the `microduck` repo's history. Metal gears and no command
    delay changed nothing below 0.3 m/s either.

    - **Not the cause:** the motors, the command delay, the model, or
      robotd's action scale and filter (see below). Each was swapped for
      the trained one and slow walking stayed the same.
    - **What it is:** these networks don't step for small commands. Near
      0.2 m/s, whether a walker starts at all is chancy: a second sim-era run
      of the Aug 4 walker at 0.20 moved 0.00 m, not 0.30. Pollen trains
      walking on −0.4 to 0.4 m/s, so a newer network may behave differently.
    - **Still to measure:** `velstand.onnx` on BAM. Its row above is from the
      position servos, and it lives on the Hugging Face Hub, which wasn't
      reachable when this was measured.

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

## Actuators

On a current `microduck_rl`, the sim drives the joints with the actuator
model Pollen trains every policy against. This is BAM's model of the XL330:
the servo's voltage control and its load-dependent friction, on a 7.4 V
battery with a little sag. Each physics step it acts on a target 3–6 steps
old, which is training's command delay. Both come from the runner itself
(`microduck_rl: scripts/infer_policy.py`, `load_mujoco_with_bam` and
`BamCommandDelay`), so the sim follows wherever Pollen takes them.

`--gears` picks the knee, hip-pitch and neck-pitch servos. Training has used
metal-gear XL330-M288-Ts there since Dec 1, 2026, and all-plastic before.
A robot has one set of gears, so the sim picks one at boot: `auto` gives
metal when any 65-wide policy is loaded and plastic for an all-61-wide set.
The difference is real: in 2.5 s at a 1.5 rad/s turn command, the alpha
walker turned 100° on plastic but only 10° on metal. So a mixed directory
runs its 61-wide networks on gears they weren't trained on, and the boot log
says so; `--gears plastic` rehearses them on their own. A live swap never
changes the gears, but its reply carries a `warning` when the new network's
family trained on the other set.

A sim-era `microduck_rl` has none of this and drives the MJCF's position
servos, as before. So does `--actuator position`. See
[Run the sim](../getting-started/run-the-sim.md#which-microduck_rl) for
what's needed.

## Two policy families, side by side

The robot runs networks of both families in one process and tells them apart
by shape (`upstream:duck-control/src/obs.rs`): legacy, 61 inputs to 14
actions, and `mouth-v1`, 65 to 15, where the mouth is joint 9 of the
position, velocity and previous-action blocks and a 1-wide mouth command
follows the 13-wide command block. The sim does the same, on both clones. A
policies directory may mix them, a [live swap](../guides/policies.md) may
put either family in any role, and the network about to run is fed its own
layout every tick. A legacy walk can hand over to a `mouth-v1` trick and
back.

That takes one piece of the sim's own: `src/microduck_mcp/sim/layouts.py`.
microduck_rl's runner builds a single layout for every network it holds, and
a current runner refuses outright to load networks with different action
sizes. So the sim builds the runner on the family of the first driving role
it finds (walking, then standing, then sitstand), binds the other family's
networks afterwards the way a live swap does, and takes over observation
building from the runner: `PolicyIO` builds whichever layout the running
network takes, from the runner's own sensors and command block, and hands
back actions in the runner's width, so robotd's tuning, the BAM command
delay and the runner's actuator write never see the other family. The suite
checks it against the runner's own observation builder, value for value, on
both clones and both ways of building the runner
(`tests/sim/test_layouts.py`).

| | Sim-era clone | Current clone |
|---|---|---|
| Runner built on | legs only (14 joints) | the first driving role's family: 14 joints, or 15 with the mouth |
| The mouth a 65-wide network sees | the plate's opening as an angle, and its rate | the beak joint's own angle and velocity |
| Where its mouth action goes | the plate, if the network owns the mouth | the beak servo, if the network owns the mouth |

## The mouth

On the production-CAD model the beak is a real joint with a servo, and the
sim moves it the way the robot does. The opening from a `mouth` intent, a
spoken line or an emote becomes the servo's target, from −5° closed to 30°
open, set before each inference:

- under a 61-wide policy, the mouth holds that target while the policy
  drives the other 14 joints;
- under a 65-wide (`mouth-v1`) policy, the target is the policy's 1-wide
  mouth command. Unless the network's ONNX metadata says
  `mouth = "policy"`, its mouth action is replaced by the one that puts the
  beak on that command, `(target − home) / action scale`, and that is the
  previous action the next observation sees, as robotd does. Under
  `"policy"` its mouth action drives the beak. Any other value is refused,
  at boot or at the swap, as the daemon refuses it.

On a sim-era model, which has no mouth joint, the beak is a mocap plate that
opens without touching the physics. A 65-wide network still gets a mouth: the
angle the plate's opening stands for, and that angle's rate per tick. A
network that owns the mouth moves the plate; the commanded opening it sees
stays the one the sim was asked for.

## Control tuning

The sim turns each action into joint targets the way robotd does
(upstream `robotd/src/control.rs`):

- the walking network runs at action scale 0.9, and the other networks at
  1.0;
- every target goes through a first-order low-pass against the previous
  tick's target, 0.5 on the four head joints and 0.7 on the legs. These are
  the values the networks were trained with. The mouth is never filtered.

The current runner applies no scale or filter of its own, so nothing is
applied twice. Its command delay is the servo's own lag, which comes after
robotd's filter on the robot too.

`duck-sim --control-tuning legacy` restores the prototype runner's
behaviour: scale 1.0 everywhere and no filter.

## Sim-only extras

Beyond the contract: `push(magnitude, angle_deg)`, `reset()`, `policy(...)`
(passes through to the [policy verb](../guides/policies.md)), and
`say_annotate(text, duration_s)`, which puts an utterance on the sim's event
feed so the [film](../guides/filming.md) shows it.
