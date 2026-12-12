# Real robot

Today every tool here drives the simulator. The plan is for the same tools —
through the [avatar layer](../avatar/index.md) — to drive the real Microduck,
reached through `robotd` on the robot.

!!! wip "Stub — the robot hasn't arrived yet"
    This is a **day-one bring-up checklist**: what to verify, in order, the
    first time the harness meets real hardware. Items are intent, not tested
    procedure; the author will turn them into real steps once there's a duck on
    the desk. Nothing on this page exists as a command yet unless it links to
    one.

## Before power-on

- [ ] Robot assembled and flashed per Pollen's
      [microduck](https://github.com/pollen-robotics/microduck) docs
- [ ] `robotd` running on the robot; its socket at `/run/robotd.sock`
- [ ] ssh access as the robot's user from the machine that runs the harness
      (needed for `robot+ssh://` — see [Robot body](../avatar/robot-body.md))
- [ ] Clear floor, a soft surface, and a hand near the power switch

## First contact (read-only)

- [ ] The body opens and reports its channels
- [ ] `state` reads back: upright, head angles, battery, health
- [ ] A camera frame comes back and looks like the room
- [ ] Hearing events (`petting`, `voice`) arrive when you pet it or talk to it

## First motion (smallest steps)

- [ ] Head: small moves on each of the four angles, inside the
      [safety envelope](../avatar/safety.md#the-safety-envelope)
- [ ] Mouth open/close
- [ ] Stand, then sit, then stand
- [ ] Walk forward at a small `vx` for a second, then **stop**
- [ ] The deadman: stop sending intents and confirm the duck stops by itself
- [ ] Turn in place at a small `wz`

## Parity with the sim

- [ ] The same agent session runs against `sim` and against `robot` with no
      changes except the body spec
- [ ] Skill names line up with the sim's (see [Sim body](../avatar/sim-body.md))
- [ ] Fall recovery: what the robot does after a fall, compared with the sim's
      [getup brain](../guides/policies.md#falls-you-can-recover-from)

## Record what you learn

- [ ] Note every mismatch between sim and robot behaviour here, with the date
- [ ] Update the [roadmap](../roadmap.md)
