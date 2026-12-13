# Voice & chirps

The duck speaks, and its beak moves while it does.

```bash
uv run duck say "hello A J — watch the beak"
uv run duck say "now with chirps" --voice-bank bank/
```

For an agent: `duck_say(text, voice_bank?, mood?)`. It blocks until the
utterance finishes (roughly one second per twelve characters, 400 characters
at most).

!!! note "Requirements"
    Speech is rendered and played **host-side** — the sim gets only the beak.
    `duck say` needs macOS `say`, `ffmpeg` and `afplay` on the machine running
    it (for `duck_say`, the machine running `duck-mcp`). `duck chirp` needs only
    `afplay` and a voice bank.

## An honestly synthetic voice

The voice is built to sound like an AI in a duck, not a person in a duck suit.
Text goes through TTS (macOS `say` for now — the TTS stage is a one-function
boundary meant for a phoneme-timed engine later), is pitched up about two
semitones, and is run through the modulation of the duck's own synthesized
personality: the vibrato and amplitude-wobble rates that seed 42 of the real
robot's voice synth uses for its calls. Then **chirp grains** from the voice
bank are blended into the stressed syllables — chirps as an accent living in
the words, not punctuation between them.

The **beak lip-sync** comes from the same loudness envelope: fast attack,
slower release (a beak snaps open and eases shut), streamed to the sim as
`mouth` intents against the audio playback clock, so the two cannot drift. The
shipped MJCF has no mouth joint, so at load time the sim rebuilds the model
with a soft mouth plate on a mocap body — no new degrees of freedom; the walk
policy sees a byte-identical world.

| Flag | What it does |
|---|---|
| `--voice-bank DIR` | Voice-bank wavs to cut chirp grains from (default `$DUCK_VOICE_BANK`); without one the duck talks chirpless |
| `--mood NAME` | `neutral` (default), `excited`, `sad`, `alarmed`, `smug` |
| `--voice NAME` | The macOS TTS voice the duck's voice is built from (default `Samantha`) |
| `--wav-out PATH` | Also keep the rendered wav |
| `--audio-only` | Skip the sim: just render and play |
| `--ffmpeg PATH` | Which ffmpeg to use |

`duck mouth 0.6` (or `duck_mouth`) holds a beak expression by hand: 0 closed, 1
open, sticky until changed.

## Moods

```bash
uv run duck say "I found the ball" --mood excited --voice-bank bank/
uv run duck say "the ball went behind the goal" --mood sad
```

The recipe above is the duck's *identity*, and it does not move. A mood only
leans on knobs the pipeline already has — pitch, tempo, the two modulation
depths, which voice-bank tag the grains are cut from and how loud, how many
syllables carry one, and how fast the beak shuts. A sad duck is this duck,
slower and lower and cooing over `coo` grains; an alarmed one is not higher
but faster and shakier, over `alarm`. `neutral` is the absence of overrides.

A [behavior machine](behavior-machines.md#speaking-and-emoting-nodes) node can
carry a mood on its line with `say_mood`.

## The nonverbal voice

Words are the borrowed part. The voice bank holds the duck's *own* vocabulary,
and `duck chirp TAG` plays one call straight — beak driven by that call's own
envelope, no TTS and no ffmpeg in the path:

```bash
uv run duck chirp inquire --voice-bank bank/
uv run duck chirp chirp --variant 1       # wavs are sorted, so a variant is stable
```

Tags: `alarm`, `greet`, `inquire`, `peck`, `chirp`, `coo`, and `wheee`. The
agent's version is `duck_chirp(tag, variant?, voice_bank?)`, which defaults the
bank to `$DUCK_VOICE_BANK`.

!!! warning "The wheee has to be earned"
    `wheee` is the goal celebration, and the sim **refuses it unless the
    referee has a goal on the board this episode** — no goal, or no scene with
    a goal in it, no wheee, whoever is holding the socket.

## Rendering a voice bank

The bank is rendered by the real robot's voice code, the `sounds` crate in
[pollen-robotics/microduck](https://github.com/pollen-robotics/microduck):

```bash
cargo run -p sounds -- render chirp bank/chirp.wav --seed 42
```

Point `--voice-bank` (or `DUCK_VOICE_BANK`) at the directory of wavs. The sim
takes one too (`duck-sim --voice-bank DIR`) for the chirps that emotes and
machine lines use.
