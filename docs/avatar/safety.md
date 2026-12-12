# Safety: leases & deadman

A body that walks into furniture is a sim bug; a robot that does is a broken
robot. The avatar layer keeps safety **above** the body, in one place, so every
backend gets the same guarantees.

## The safety envelope

The daemon clamps **every** intent to one set of limits, whatever the body.
They are chosen to sit inside both the sim policy's and the robot's trained
command ranges:

| Quantity | Min | Max | Unit |
|---|---|---|---|
| `vx` | −0.15 | 0.30 | m/s |
| `vy` | −0.15 | 0.15 | m/s |
| `wz` | −1.0 | 1.0 | rad/s |
| `neck_pitch` | −0.6 | 0.6 | rad |
| `head_pitch` | −0.8 | 0.8 | rad |
| `head_yaw` | −1.2 | 1.2 | rad |
| `head_roll` | −0.5 | 0.5 | rad |

Clamping reports **what** it clamped, by name, so a session can tell the agent
"your `vx` was limited" instead of silently doing something else.

## Bounded moves

A move is never fire-and-forget. Every move carries a duration (1 s unless the
agent asks for more, 5 s at most) and the session stops the body when it runs
out, with a `move_done` event. To keep walking, an agent sends the move again.
An agent that stops talking, whether crashed, slow or thinking, stops the duck
within 5 s at the latest.

Underneath, the real robot has its own deadman: robotd stops the robot when no
move arrives for `deadman_ms` (500 ms by default), which the robot body keeps
fed while a move is live. If `duck-avatar` itself dies, the robot stops within
half a second.

## Falls

When the body reports it is no longer upright, the session stops any move and
emits `fell`. Tricks that roll the duck on purpose (a roulade) are not falls;
a trick that **ends** with the duck lying down is reported as `fell` with
`after` naming the trick.

## Leases

One body, possibly many would-be drivers. The session grants one **lease** at a
time, so control changes hands explicitly instead of by whoever wrote last.

- `attach` takes the lease and returns its token. Another agent's `attach` is
  refused while it is held, unless it passes `takeover`, which stops the body
  and hands the lease over (the old holder's next call is refused).
- **Every call renews it**: act, say, observe, frame.
- A lease lives 20 s without a call (`--lease-ttl`, 3 to 600 s). When it runs
  out, the body stops and `lease_expired` is journaled. A long-polling
  `observe` renews it when it returns, so an agent idling in a loop of
  `observe(wait_s=10)` stays attached.
- `detach` stops the body and frees the lease.
- `status` and `hear` need no lease: one is a question, the other is the world
  talking to the duck.

A human outranks the lease. On the robot, the gamepad wins whenever it is on,
and the agent sees a `controller` event naming `padd`. `BodyState.controller`
(robotd's `move.source`) always says who last moved the body.

## The event journal

Every event (intents, clamps, speech heard and said, falls, lease changes,
the body going quiet) is appended to `~/.microduck/avatar/journal.jsonl` in
order, one JSON object per line with its `seq` and time. `duck avatar watch`
follows it live, and a surprising session can be replayed from it.
