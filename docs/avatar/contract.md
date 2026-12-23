# The Body contract

An agent that inhabits the duck never talks to a simulator or a robot daemon
directly. It talks to a **`Body`**. Everything above the contract — the avatar
daemon, the MCP tools, the CLI — is written against these types alone, which is
what lets the same session drive the CPU sim today and the real Microduck the
day it arrives.

This page documents contract version **1** (`CONTRACT_VERSION`).

!!! wip "In progress"
    The contract is in code and stable enough to build bodies against, but the
    layers that consume it (the daemon, its MCP surface) are still being
    written. Expect additions; changes that break a body will bump
    `CONTRACT_VERSION`.

## Conventions

Inherited from the robot (microduck's `duck-ipc-proto`, API 79) so nothing has
to be translated twice:

- **SI units:** metres, radians, seconds, m/s, rad/s.
- **Trunk frame:** x forward, y left, z up. A positive `wz` turns left.
- **Head:** four angles in this order — `neck_pitch`, `head_pitch`, `head_yaw`,
  `head_roll`. Positive pitch looks **down**.
- **Mouth:** an opening in 0..1 (0 closed, 1 fully open).

## Channels

What a body can do. They are strings on the wire.

| Channel | Meaning |
|---|---|
| `move` | Velocity intents (`vx`, `vy`, `wz`) |
| `head` | Head angles / look-at |
| `mouth` | Beak opening |
| `skills` | Named one-shot behaviours (tricks, emotions) |
| `sound_bank` | The duck's own nonverbal calls, played on the body |
| `camera` | Head-camera frames |
| `speaker` | Arbitrary audio out (speech) — host or body |
| `mic` | Arbitrary audio in — host or body |
| `hearing` | Derived audio features only (petting, noises, voices) |
| `policy` | Inspect / swap the ONNX brains |
| `push` | External shove (simulation only) |
| `reset` | Teleport home (simulation only) |

A body that lacks a channel raises **`Unsupported`** from the matching method.

## The `Body` protocol

| Method | Contract |
|---|---|
| `name` | Backend id, e.g. `duck-sim` |
| `channels()` | The set of channels this body has |
| `state()` | A [`BodyState`](#bodystate) snapshot |
| `move(vx, vy=0, wz=0)` | Set the velocity intent. The body keeps it alive (deadman) until `stop()` or a new intent; the daemon bounds how long it may last |
| `stop()` | Zero the velocity intent |
| `head(neck_pitch, head_pitch, head_yaw, head_roll)` | Point the head |
| `mouth(opening)` | Set the beak, 0..1 |
| `skills()` | Names of the one-shot behaviours this body has |
| `do(skill)` | Start one; returns the body's own reply |
| `sound(tag)` | Play a call from the voice bank |
| `frame()` | One camera [`Frame`](#frame) |
| `close()` | Release the body |

## Types

### `BodyState`

What the body knows about itself right now. **Every field is sensed.**

| Field | Type | Meaning |
|---|---|---|
| `t` | float | Host wall clock when sampled |
| `body` | str | Backend id, e.g. `duck-sim`, `robotd` |
| `simulated` | bool | True for a simulator |
| `position_m` | (x, y, z) | Odometry / world position |
| `yaw_rad` | float | Heading |
| `upright` | bool | Not fallen |
| `velocity` | (vx, vy, wz) | Body-frame velocity as applied |
| `head` | (neck_pitch, head_pitch, head_yaw, head_roll) | Head angles |
| `mouth` | float or null | Beak opening |
| `activity` | str | `walking`, `standing`, `trick:<name>`, … |
| `controller` | str or null | Who last moved the body (robotd's `move.source`) |
| `battery` | float or null | 0..1 when known |
| `healthy` | bool or null | Body health, when known |
| `extra` | dict | Backend-specific extras |

### `Frame`

One camera frame, already encoded for an agent.

| Field | Meaning |
|---|---|
| `data` | JPEG or PNG bytes |
| `mime` | `image/jpeg` or `image/png` |
| `width`, `height` | Pixels |
| `t` | Host clock when captured |
| `source` | `head` for the duck's own eye |

### `Heard`

Something the duck heard. Raw audio stays on disk; agents get this.

| Field | Meaning |
|---|---|
| `kind` | `speech` (an utterance, with text when a transcriber is present), `sound` (a loud non-speech event), `petting` (the robot's pet-detect classifier), `voice` (the robot's hearing counter: a voice, no text) |
| `t`, `duration_s` | When, and for how long |
| `text` | Transcript, when there is one |
| `level_db` | Loudness, when measured |
| `source` | Default `host-mic` |
| `audio_path` | Where the raw audio was kept, if anywhere |

### Errors

- **`BodyError(reason, retryable=False)`** — a body refused or failed an
  action; `reason` is human-readable, and `retryable` says whether trying again
  might work (an unreachable sim is retryable).
- **`Unsupported(channel, body)`** — a `BodyError` for a channel the body
  doesn't have.

## Opening a body

Bodies are picked from a short spec string:

| Spec | Body |
|---|---|
| `sim` or `sim:/path/to.sock` | The harness sim (`duck-sim`), on its default or a given socket |
| `robot` or `robot:/run/robotd.sock` | `robotd` on the duck itself, or a forwarded socket |
| `robot+ssh://microduck@host` | `robotd` reached by forwarding its socket over ssh |

The code that implements all of this is listed in the
[code map](../reference/code-map.md#avatar).
