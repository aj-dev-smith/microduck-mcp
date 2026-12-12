# Robot body <span class="duck-wip">in progress</span>

!!! wip "Stub — the author will fill this in"
    `RobotdBody` is planned, not written. This page records the intent so the
    shape is clear; it will become real documentation when the duck arrives
    and the body is built against it.

`RobotdBody` will put the real Microduck behind the same
[Body contract](contract.md) the sim speaks, by talking to **`robotd`**, the
robot's own daemon.

## How you'll reach it

| Spec | Meaning |
|---|---|
| `robot` | `robotd` on the duck itself, at `/run/robotd.sock` |
| `robot:/path/to.sock` | A `robotd` socket somewhere else (for example one you forwarded) |
| `robot+ssh://microduck@host` | Forward `robotd`'s socket over ssh from your machine and attach to it; the forward is torn down when the body closes |

## What should differ from the sim

- **No `push` or `reset`.** Those are simulation-only channels.
- **`hearing` instead of raw `mic`, at first.** The robot exposes derived audio
  features — its petting classifier and a voice counter — as
  [`Heard`](contract.md#heard) events of kind `petting` and `voice`.
- **Speech.** The robot may not be able to play arbitrary speech on its own
  speaker yet; if so it will not claim `speaker`, and speech plays host-side.
- **Real health.** `battery`, `healthy` and `controller` (robotd's
  `move.source`) in [`BodyState`](contract.md#bodystate) become meaningful.

## To be written

- [ ] Channel set the first `RobotdBody` reports
- [ ] Skill names and how they line up with the sim's tricks and emotes
- [ ] Camera frames: resolution, rate, encoding
- [ ] How `robotd`'s own safety interacts with the avatar
  [safety envelope](safety.md)
- [ ] Failure modes and what an agent sees for each

See also the [real-robot bring-up checklist](../real-robot/index.md).
