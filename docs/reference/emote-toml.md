# Emote TOML

An emote is a short keyframed gesture — head and beak, no motion — in one TOML
file under the emote directory (`emotes/` in the repo; see
[`DUCK_EMOTES`](environment.md)). Files are re-read when they change on disk,
so tuning a gesture is a save away. The guide is [Emotes](../guides/emotes.md).

```toml title="emotes/nod.toml"
[emote]
name = "nod"

[[key]]
t = 0.0

[[key]]
t = 0.3
head_pitch = 0.30
ease = "smooth"

[[key]]
t = 0.6
head_pitch = 0.0
ease = "smooth"
```

## `[emote]`

| Key | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | **yes** | Must equal the file name without `.toml` — machines name an emote by its file. Must be a valid identifier (letters, digits, `_`) |
| `sound` | string | no | A voice-bank tag played with the gesture (see [Voice](../guides/voice.md#the-nonverbal-voice)) |

## `[[key]]`

At least **two** keys. Each key is a pose at a time:

| Key | Type | Meaning |
|---|---|---|
| `t` | number, **required** | Seconds from the start |
| `ease` | string | How the gesture travels **into** this key: `smooth` (cosine, the default), `linear`, or `hold` (stay on the previous pose, then step) |
| `neck_pitch` | number | Radians; positive looks **down** |
| `head_pitch` | number | Radians; positive looks **down** |
| `head_yaw` | number | Radians |
| `head_roll` | number | Radians |
| `mouth` | number | Beak opening, 0 to 1 |

No other keys are allowed in a key table.

## Rules

- The first key is at `t = 0.0`.
- Key times strictly increase.
- The last key's `t` is the duration: at most **8 seconds**.
- A channel a key leaves out **carries** the previous key's value; a channel the
  first key leaves out starts at 0.0. Write only the channels the gesture is
  about.
- `mouth` stays within 0..1. Head angles are not limited here: the sim clamps
  them to what the neck can do when the gesture plays.

## Playback

The gesture is rendered to 50 Hz channel arrays and played against the sim's
clock:

- **Head:** the emote overrides whatever the current behavior asked for, then
  hands the head back where it found it. But a request from outside a machine
  is refused while a behavior that steers by the head camera owns it
  (approaching or kicking the ball). A machine node's own `emote` skips that
  check.
- **Beak:** speech wins. While the duck is talking, the emote's mouth channel
  yields. When the gesture ends the beak shuts.
- **One at a time:** an emote requested mid-emote is refused, not queued.

A file that fails to parse stays in the listing (`duck emote --list`) with its
error, so a broken gesture is visible rather than missing.
