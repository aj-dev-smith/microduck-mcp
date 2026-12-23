# Emotes

The duck has words (`duck say`) and calls (`duck chirp`). Emotes are the third
channel, the one with no sound required: a short authored **gesture** — a
keyframed head pose plus beak, optionally with a voice-bank call over the
top — kept as TOML in [`emotes/`](https://github.com/aj-dev-smith/microduck-mcp/tree/main/emotes).

```bash
uv run duck emote --list       # what this server has, and whether each parses
uv run duck emote head_tilt
```

For an agent: `duck_emote(name)`, or `duck_emote(action="list")`.

## The shelf

| Emote | Sound | Reads as |
|---|---|---|
| `head_tilt` | `inquire` | Curiosity: the sideways look at a thing not yet understood |
| `nod` | — | Yes: two dips, deliberately silent |
| `perk_up` | `greet` | Alert — the startle `resident.toml` plays on spotting the ball |
| `droop` | `coo` | Dejected: `perk_up` at a third of the speed with the sign flipped |
| `double_take` | `inquire` | Glance away, glance back, then the big look |
| `nuzzle` | `coo` | Content: a slow lean into a gentle hand, twice |
| `yawn` | `coo` | Sleepy: wind-up, beak wide, a held beat, a lazy close |
| `shiver` | — | A silent feather-ruffle; a rare idle fidget |
| `new_brain` | `chirp` | A policy swap just landed and the body feels different |

The sound column is each file's `sound` key as shipped; run `duck emote --list`
for what your server actually has.

## Writing one

```toml
[emote]
name = "head_tilt"        # must match the file name: emotes/head_tilt.toml
sound = "inquire"         # optional voice-bank tag, played at t = 0

[[key]]
t = 0.0                   # the first key is always t = 0: the starting pose

[[key]]                   # channels: neck_pitch, head_pitch, head_yaw,
t = 0.4                   # head_roll (radians), mouth (0..1) — omit one and
head_roll = 0.30          # it carries the previous key's value
ease = "smooth"           # how to travel INTO this key: smooth | linear | hold

[[key]]
t = 1.2
ease = "hold"             # hold the pose: the beat IS the question

[[key]]
t = 1.7
head_roll = 0.0
```

Save it and trigger it — the next play uses the edit. The library caches parsed
files by modification time, so there is no reload verb and no restart. A file
that doesn't parse shows up in `--list` with its error rather than vanishing.
The complete rules are in the [Emote TOML reference](../reference/emote-toml.md).

Signs follow the rest of the project: **positive pitch looks down**. Values
are clamped to the policy's head limits when applied, so a file can be wrong
about taste but not about the neck. The policy was trained to ±0.31 rad of
head roll — a command past the training range is not a bigger tilt, it is an
untrained one.

## Who owns the head

The gesture is rendered to 50 Hz channel arrays and played by the sim against
its own clock, writing the head offset through the same gaze command
`duck look` uses (the balance policy compensates) and the beak through the
mouth plate the voice drives. The head belongs to somebody, so:

- **Speech beats emote for the beak.** Emote under a `duck say` and the head
  still moves; the beak keeps lip-syncing the words.
- **Emote beats the behavior for the head**, for as long as the gesture lasts,
  and then hands the head back where it found it.
- An **externally triggered** gesture is refused while an armed machine is in
  `approach_ball` or `kick` — both steer by the head camera, and the kick
  policy fed a bowed head does not swing.
- A gesture arriving mid-gesture is refused rather than restarted.

A machine's own `emote = "…"` node bypasses the ownership refusal: the author
already made that call in source. Every start and every refusal lands on the
event feed, so the [film](filming.md) and the [AX page](ax-page.md) show them.
