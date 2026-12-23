# Filming a match

`duck film` shoots an autonomous match on the `pitch` scene and cuts it to an
mp4:

```bash
uv run duck film                                   # -> ./duck_match.mp4
uv run duck film -o goal.mp4 --takes 3 --select goal
```

!!! warning "Needs ffmpeg"
    `ffmpeg` must be on `PATH` (`brew install ffmpeg`), or pass
    `--ffmpeg /path/to/it` (or set `DUCK_FFMPEG`). Frames are piped into it raw,
    and it is deliberately not a Python dependency. The check runs before the
    model loads, so a missing encoder costs a second rather than a shoot.

## What's in every frame

Each 960×540 frame composites four things worth showing at once:

- **The broadcast camera** — a touchline shot tracking duck and ball, which
  swings round for the celebration so the goal frame stops blocking the shot.
- **The duck cam** picture-in-picture — the same 70° head camera the detectors
  run on, so the viewer sees what the robot sees.
- **The sensed-state HUD** — `ball_seen.*` and `goal_seen.est_*` straight out of
  the machine's digest: the entire vocabulary the machine steers on.
- **The control-surface feed** — real events from the sim's command ring: the
  MCP calls that armed the machine, each transition, and the **guard
  expression that fired it**, plus the referee's goal call.

What the duck knows and why it just did that, on screen, frame by frame.

## Takes

The shoot runs cold-start takes from known-good spawns and keeps the first
keeper. With `--select won` (the default) a keeper scored *and* landed the
celebration, falling back to any goal; `--select goal` keeps the first take
that scores. Takes that never score are discarded, and the goal moment
cold-opens the cut so it becomes the timeline thumbnail.

| Flag | Default | What it does |
|---|---|---|
| `-o`, `--output` | `duck_match.mp4` | Where to write the film |
| `--takes N` | all spawns | How many spawns to try, in order (1–5) |
| `--select` | `won` | `won` or `goal`, as above |
| `--cap-seconds S` | `150` | Give up on a take after this much sim time |
| `--machine PATH` | `machines/striker.toml` | The behavior machine to arm |
| `--scene` | `pitch` | Scene to film — it needs a goal |
| `--keep-takes` | off | Keep every scoring take beside the output |
| `--no-cards` | off | Drop the title and credit cards |
| `--quiet` | off | Print only the finished film's path |

## The soundtrack

The film has a voice, cut from the take's **own event timeline** on the same
sim clock the frames are sampled on — not scored to the picture by ear. The
duck speaks a line as the machine arms, chirps on the kick, and the referee's
goal — *only* the referee's goal — gets the `wheee`, with the celebration line
behind it. There is no music bed: every sound is the duck's own voice or its
own voice bank.

The lines are rendered before the shoot, which buys the lip-sync: the same
trajectory that places the audio drives the beak on camera and the meter in the
HUD.

| Flag | What it does |
|---|---|
| `--line-arm TEXT` | What the duck says as the machine arms (empty string: nothing) |
| `--line-goal TEXT` | What it says after a goal (empty string: let the wheee speak) |
| `--voice-bank DIR` | The bank for chirps and the wheee; without one the shoot tries to render its own with the `sounds` crate beside `--policies` |
| `--tts-voice NAME` | The TTS voice the duck's voice is built from |
| `--no-audio` | Film silently |

Sound is an enhancement, never a new way for a shoot to fail: no cargo, no
crate, no TTS, a mux that errors — each is a note on stderr and a quieter film,
and the goal you just filmed still gets cut.

## It brings its own sim

Unlike every other subcommand, `film` does **not** talk to a running
`duck-sim`. Filming needs raw frame buffers, per-take resets and chosen spawns,
none of which are socket intents, so it boots its own headless sim (taking the
same `--rl-repo` / `--policies` defaults as `duck-sim`) and leaves any sim you
have running alone.
