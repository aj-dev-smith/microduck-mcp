# Safety: leases & deadman

A body that walks into furniture is a sim bug; a robot that does is a broken
robot. The avatar layer keeps safety **above** the body, in one place, so every
backend gets the same guarantees.

!!! wip "Partly in code"
    The safety envelope is in the contract today. The lease and the event
    journal belong to the avatar session, which is <span class="duck-wip">in
    progress</span>; their sections below describe intent.

## The safety envelope

The daemon clamps **every** intent to one set of limits, whatever the body.
They are chosen to sit inside both the sim policy's and the robot's trained
command ranges:

| Quantity | Min | Max | Unit |
|---|---|---|---|
| `vx` | −0.15 | 0.30 | m/s |
| `vy` | −0.15 | 0.15 | m/s |
| `wz` | −1.5 | 1.5 | rad/s |
| `neck_pitch` | −0.6 | 0.6 | rad |
| `head_pitch` | −0.8 | 0.8 | rad |
| `head_yaw` | −1.2 | 1.2 | rad |
| `head_roll` | −0.5 | 0.5 | rad |

Clamping reports **what** it clamped, by name, so a session can tell the agent
"your `vx` was limited" instead of silently doing something else.

## The deadman

A velocity intent is not fire-and-forget. The contract says the body keeps a
`move` alive only until `stop()` or a new intent, and the daemon bounds how long
any one intent may last. An agent that stops talking — crashed, slow, or just
thinking — stops the duck, rather than leaving it walking.

<span class="duck-wip">in progress</span> — the bound's value and how it is
renewed will be documented with the session code.

## Leases <span class="duck-wip">in progress</span>

One body, possibly many would-be drivers: an agent, a human at the CLI, a
behavior machine. The session will grant a **lease** — who is driving right now
— so control changes hands explicitly instead of by whoever wrote last.
`BodyState.controller` (robotd's `move.source` on the real robot) is the field
that says who last moved the body.

To be written:

- [ ] How a lease is taken, renewed, and released
- [ ] What happens to a lease when its holder goes quiet (and how that relates
  to the deadman)
- [ ] How behavior machines and leases interact

## The event journal <span class="duck-wip">in progress</span>

Every intent, clamp, refusal and lease change recorded in order — the avatar's
equivalent of the sim's event feed on the [AX page](../guides/ax-page.md).
