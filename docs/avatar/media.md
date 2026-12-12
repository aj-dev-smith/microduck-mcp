# Host media: voice and ears

The body owns motion and the camera. Audio is split, because neither body can
do all of it today:

- the sim has no speaker or microphone at all;
- the real robot plays only its own sound bank and hears only through a
  classifier (petting, noises, voices), never raw audio. See
  [what is missing](../real-robot/index.md#audio-what-is-missing-and-what-to-do).

So speech and listening run on the **host**, the machine `duck-avatar` runs
on, and the body gets the parts it can do: a beak trajectory for every
utterance, and whatever hearing it has. When the robot grows an audio API, a
body that reports `speaker` or `mic` takes over and these become fallbacks.

## The speaker

`Speaker.say(text, mood)` renders the duck's voice with the
[voice pipeline](../guides/voice.md) (system TTS, then the duck modulation and
chirp grains), then performs it: the wav plays on the host while the beak
trajectory streams to the body at the voice's mouth rate. Rendering happens
before `say` returns, so a missing TTS engine is an error the agent sees;
playing happens in the background unless `block` is set. One utterance at a
time.

| Host | TTS | Player |
|---|---|---|
| macOS | `say` | `afplay` |
| Linux | `espeak-ng` | `ffplay`, then `paplay` or `aplay` |

`ffmpeg` is needed for the modulation. With `--speaker silent` nothing plays,
but the wav is kept and the beak still moves, which is how headless sessions
and tests speak.

Chirps (`sound` in an act) come from the body's own sound bank when it has
one (the robot does), and otherwise from a voice bank on the host
(`--voice-bank`).

## The ears

Every ear produces the same `heard` events.

| Ear | Source | Use |
|---|---|---|
| `inject` | Files sent with `hear` or `duck avatar hear` | The sim, tests, and talking to the duck from a script |
| `mic` | The host's default microphone through ffmpeg (avfoundation on macOS, PulseAudio on Linux, DirectShow on Windows) | A live session |
| `none` | Nothing | Motion-only sessions |

Audio goes through one segmenter whatever the source: a deterministic energy
detector at 16 kHz with a slowly adapting noise floor. An utterance opens when
the level sits 12 dB above the floor for 0.12 s and closes after 0.45 s of
quiet. Its **voiced** length decides the kind: 0.35 s or more is `speech`,
anything shorter is `sound`. Each utterance is saved as a wav and its path is
in the event.

While the duck is speaking, the host microphone's input is ignored, so the
duck does not hear itself. Injected audio is never muted.

## Transcription

Optional. With `--transcribe` and [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
installed, speech events carry `text`. The model is `base.en` unless
`DUCK_WHISPER_MODEL` names another. Without it, speech arrives with its audio
and no text, and an agent that can listen to audio can still use it. A caller
that already knows the words (`hear --text`) supplies them directly.
