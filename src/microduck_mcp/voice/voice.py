r"""The duck's speaking voice: `duck say` — words out the speakers, beak in sync.

Pipeline (offline render, then a timed performance):

    text --say--> speech --ffmpeg--> duck-modulated 48 kHz wav
         --envelope--> syllable nuclei --> chirp grains blended INTO the
                                           stressed syllables
                   \--> mouth trajectory (the SAME envelope, resampled with a
                        fast attack and a slower release)

then the wav plays host-side (afplay — the sim has no speaker) while the mouth
trajectory streams to the running sim as `mouth` intents against the playback
clock. One envelope drives both the chirp placement and the beak, which is
what keeps them honest to each other: the beak opens exactly where the voice
leans.

`duck chirp` is the same performance with the render stage cut out: a tag from
the voice bank (alarm, greet, inquire, peck, chirp, coo, wheee) played straight,
the beak driven by that call's own envelope. The bank is the duck's OWN
vocabulary — the words are the borrowed part — so a chirp is the honest
reaction and a sentence is the translation.

The duckness lives IN the voice, not under it: the speech is pitched up and
run through the modulation parameters of the duck's own synthesized
personality (see the constants below), and the chirps are grains of a real
voice-bank chirp riding the syllables the enunciation already hits hardest —
an accent, not punctuation. TTS is a stand-in boundary: macOS `say` today, a
phoneme-timed engine (e.g. Piper) later.

A MOOD is weather over that climate. The recipe below is the duck's identity
and it does not move; a mood only leans on the knobs it already has — pitch,
tempo, the two modulation depths, which bank tag the grains are cut from and
how loud, how many syllables get one, and how fast the beak shuts. Same duck,
different weather: a sad duck is this duck, slower and lower and cooing, not
a different voice and never a human one.
"""

import argparse
import glob
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np

from ..film.film import FilmError, find_ffmpeg

SR = 48000

# Duck modulation, from the robot's own voice synthesis: seed 42's Personality
# (`sounds show --seed 42` in pollen-robotics/microduck) has vibrato at 8.6 Hz
# and amplitude modulation at 25.9 Hz; depths here are scaled for speech (the
# synth's full depths are tuned for calls, not words). Pitch-up ~2 semitones
# (54240/48000) sits the voice above an adult human without chipmunking it.
# Recipe ratified as the v4 POC (2026-08-28).
PITCH_ASETRATE = 54240
PITCH_TEMPO = 0.885  # duration compensation for the asetrate pitch-up
VIBRATO_HZ, VIBRATO_DEPTH = 8.6, 0.10
TREMOLO_HZ, TREMOLO_DEPTH = 25.9, 0.18

# Chirp blending (the v4 POC numbers): 90 ms grains at gain 0.75, placed on
# the syllables with the sharpest attack, each grain shaped by the word's own
# envelope so it inherits the articulation instead of interrupting it.
GRAIN_S = 0.09
GRAIN_GAIN = 0.75
GRAIN_PRE_S = 0.03
GRAIN_FADE_S = 0.012

# Envelope / mouth. The envelope runs at 1 kHz (block-averaged |x|, then a
# 25 Hz one-pole); the mouth resamples it to MOUTH_RATE_HZ with an asymmetric
# smoother — beaks snap open and ease shut. The floor keeps breath noise from
# fluttering the beak, and silence closes it completely.
ENV_RATE = 1000
ENV_CUTOFF_HZ = 25.0
MOUTH_RATE_HZ = 40
MOUTH_ATTACK_S = 0.015
MOUTH_RELEASE_S = 0.090
MOUTH_FLOOR = 0.10

DEFAULT_TTS_VOICE = "Samantha"
MAX_SAY_CHARS = 400


# ---------- moods ----------

@dataclass(frozen=True)
class Mood:
    """The knobs a mood is allowed to move — and nothing else.

    Every field defaults to the ratified recipe above, so a mood is written
    as the handful of values it CHANGES and `Mood()` is, by construction,
    exactly today's pipeline. Retuning by ear is meant to be a one-line edit
    in MOODS, which is why each knob is a named field and not a curve.
    """

    asetrate: int = PITCH_ASETRATE
    tempo: float = PITCH_TEMPO
    vibrato_depth: float = VIBRATO_DEPTH
    tremolo_depth: float = TREMOLO_DEPTH
    grain_tag: str = "chirp"
    grain_gain: float = GRAIN_GAIN
    syllable_share: float = 0.5     # of the peaks, by attack; floor of 2
    mouth_release_s: float = MOUTH_RELEASE_S


# Five weathers over one climate. The numbers are ear-guesses pending a live
# tuning pass; the INTENT behind each is the part that should survive retuning:
#
#   excited  brighter and quicker, and chirpier — more syllables carry a grain.
#   sad      lower, slower, tremolo flattened to a dulled affect, coo grains,
#            and a droopy beak (long release). Still well above human pitch:
#            sad, not human.
#   alarmed  NOT higher — faster and shakier, with alarm grains riding the
#            stresses. Alarm calls are long, but grains still clip to GRAIN_S,
#            which is what keeps them accents instead of sirens.
#   smug     a drawl: slow, wide vibrato, and sparse dry peck grains low in the
#            mix — a tut-tut, not a chirp.
MOODS = {
    "neutral": Mood(),
    "excited": Mood(asetrate=56800, tempo=1.00,
                    vibrato_depth=0.16, tremolo_depth=0.22,
                    grain_gain=0.90, syllable_share=2 / 3,
                    mouth_release_s=0.070),
    "sad": Mood(asetrate=51600, tempo=0.74,
                vibrato_depth=0.04, tremolo_depth=0.06,
                grain_tag="coo", grain_gain=0.60, syllable_share=1 / 3,
                mouth_release_s=0.140),
    "alarmed": Mood(tempo=1.03, vibrato_depth=0.13, tremolo_depth=0.33,
                    grain_tag="alarm", grain_gain=0.85, syllable_share=2 / 3,
                    mouth_release_s=0.070),
    "smug": Mood(tempo=0.78,
                 vibrato_depth=0.20, tremolo_depth=0.10,
                 grain_tag="peck", grain_gain=0.55, syllable_share=1 / 3,
                 mouth_release_s=0.110),
}
NEUTRAL = MOODS["neutral"]


class VoiceError(Exception):
    """A problem worth a clean sentence, not a stack trace."""


def resolve_mood(mood) -> Mood:
    """A mood name (or an already-resolved Mood) -> the parameter set.

    The one place a mood name becomes numbers, so every surface — CLI, MCP,
    machine node, direct call — refuses an unknown one with the same sentence.
    """
    if isinstance(mood, Mood):
        return mood
    try:
        return MOODS[mood]
    except (KeyError, TypeError):
        raise VoiceError(f"{mood!r} is not a mood (have: "
                         f"{', '.join(sorted(MOODS))})") from None


# ---------- wav I/O ----------

def load_wav48(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR:
            raise VoiceError(f"{path}: expected {SR} Hz, got {w.getframerate()}")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        x = x.astype(np.float32)
        if w.getnchannels() == 2:
            x = x.reshape(-1, 2).mean(axis=1)
        return x / 32768.0


def save_wav48(path: str, x: np.ndarray):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------- the render pipeline ----------

def find_say() -> str:
    """The TTS boundary: macOS `say`, else espeak-ng on Linux.

    The duck's character lives in the modulation, grains and beak that come
    after this stage, so any plain speech engine will do here. espeak-ng is
    the fallback because it is one apt package on every Linux host this
    harness runs on (the GPU box, a robot's companion machine, CI).
    """
    path = shutil.which("say") or shutil.which("espeak-ng")
    if path is None:
        raise VoiceError(
            "no text-to-speech engine — the TTS stage uses macOS `say`, or "
            "`espeak-ng` on Linux (apt install espeak-ng). Or render a wav "
            "elsewhere and wire it in at voice.find_say/tts_render.")
    return path


def tts_render(text: str, out_path: str, voice: str = DEFAULT_TTS_VOICE):
    engine = find_say()
    if os.path.basename(engine) == "say":
        # say writes AIFF unless told otherwise, and refuses a .wav name
        # with "Opening output file failed: fmt?" — the avatar's ear asks
        # for a wav it then reads itself.
        fmt = (["--file-format=WAVE", "--data-format=LEI16@22050"]
               if out_path.lower().endswith(".wav") else [])
        subprocess.run([engine, "-v", voice, *fmt, "-o", out_path, text],
                       check=True)
    else:
        # espeak-ng writes a wav whatever the file is called; ffmpeg probes
        # the content, so the stage after this one does not care.
        subprocess.run([engine, "-v", "en-us", "-w", out_path, text],
                       check=True)


def find_player() -> list[str] | None:
    """argv prefix that plays a wav on this host's speaker, or None."""
    if shutil.which("afplay"):
        return ["afplay"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
    for name in ("paplay", "aplay"):
        if shutil.which(name):
            return [name]
    return None


def modulation_chain(mood: Mood = NEUTRAL) -> str:
    """The ffmpeg filter chain that turns speech into this duck, this mood.

    The rates are the personality's (they ARE the duck); the mood moves the
    pitch, the tempo and the two depths.
    """
    return (f"aresample={SR},asetrate={mood.asetrate},aresample={SR},"
            f"atempo={mood.tempo},"
            f"vibrato=f={VIBRATO_HZ}:d={mood.vibrato_depth},"
            f"tremolo=f={TREMOLO_HZ}:d={mood.tremolo_depth},"
            f"aformat=sample_rates={SR}:channel_layouts=mono")


def duck_modulate(src: str, dst_wav: str, ffmpeg: str, mood: Mood = NEUTRAL):
    """Pitch the speech up and run it through the personality's modulation."""
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src,
                    "-af", modulation_chain(mood), dst_wav], check=True)


def envelope(x: np.ndarray) -> np.ndarray:
    """Loudness envelope at ENV_RATE Hz: block-averaged |x|, 25 Hz one-pole.

    The same signal a live mouth-driver would compute chunk by chunk — and the
    one signal both the chirp placement and the beak trajectory read.
    """
    block = SR // ENV_RATE
    n = len(x) // block * block
    coarse = np.abs(x[:n]).reshape(-1, block).mean(axis=1)
    a = 1.0 - math.exp(-2 * math.pi * ENV_CUTOFF_HZ / ENV_RATE)
    env = np.empty_like(coarse)
    acc = 0.0
    for i, v in enumerate(coarse):
        acc += a * (v - acc)
        env[i] = acc
    return env


def syllable_peaks(env: np.ndarray, min_gap_s: float = 0.18,
                   floor: float = 0.35, attack_win_s: float = 0.06,
                   share: float = NEUTRAL.syllable_share) -> list:
    """Stressed-syllable nuclei: local envelope maxima with a sharp attack.

    Returns [(env_index, amplitude, attack)] for the syllables leaned on
    hardest — the top `share` by attack ramp, at least two. Deterministic.

    `share` is the mood's: an excited duck chirps on two thirds of its
    syllables, a sad one on a third. The floor of two stays whatever the mood
    is, because one grain in a sentence reads as a glitch rather than a voice.
    """
    if not len(env) or env.max() <= 0.0:
        return []
    gap = int(min_gap_s * ENV_RATE)
    win = int(attack_win_s * ENV_RATE)
    thresh = floor * env.max()
    peaks = []
    i = win
    while i < len(env) - 1:
        if env[i] > thresh and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            peaks.append((i, float(env[i]), float(env[i] - env[i - win])))
            i += gap
        else:
            i += 1
    peaks.sort(key=lambda p: -p[2])
    # +1e-9 so a third of six is two: the shares are exact fractions on paper
    # and a hair under them in binary floating point.
    return sorted(peaks[: max(2, int(len(peaks) * share + 1e-9))])


def bank_wavs(bank_dir: str | None, tag: str) -> list:
    """Every `<tag>*.wav` in the bank, sorted — the tag's variants.

    Sorted, so a tag names the same wav on every host and every run: the bank
    is content, and content the duck reacts with must not depend on readdir
    order. Empty list for no bank and for a bank without that tag; the callers
    decide which of those is fatal.
    """
    if not bank_dir or not os.path.isdir(bank_dir):
        return []
    return sorted(glob.glob(os.path.join(bank_dir, f"{tag}*.wav")))


def bank_wav_path(bank_dir: str | None, tag: str, variant: int = 0) -> str:
    """The wav a `<tag>[, variant]` names, or a VoiceError saying why not."""
    if not tag or not tag.isidentifier():
        raise VoiceError(f"{tag!r} is not a voice-bank tag (try alarm, greet, "
                         "inquire, peck, chirp, coo, wheee)")
    if not bank_dir:
        raise VoiceError(
            "no voice bank — pass --voice-bank DIR (or set DUCK_VOICE_BANK) "
            "pointing at wavs rendered by the microduck `sounds` crate")
    hits = bank_wavs(bank_dir, tag)
    if not hits:
        raise VoiceError(f"no {tag}*.wav in {bank_dir} — render it with the "
                         f"`sounds` crate, or pick a tag the bank has")
    if not 0 <= variant < len(hits):
        raise VoiceError(f"{tag} has {len(hits)} variant(s) in {bank_dir}; "
                         f"there is no variant {variant}")
    return hits[variant]


def load_grain(bank_dir: str | None, tag: str = "chirp") -> np.ndarray | None:
    """First `<tag>` wav from a voice bank rendered by the `sounds` crate.

    The material the mood's grains are cut from — chirp by default, coo for a
    sad duck, alarm for a rattled one. Tag resolution is bank_wavs', the same
    sorted lookup `duck chirp` uses, so a mood names the same wav everywhere.

    No bank, no grains: the voice degrades to unblended speech with a note,
    because a duck that cannot chirp should still be able to talk. A bank
    missing THIS mood's tag degrades identically — a coo the bank never had
    is not a reason to refuse the sentence.
    """
    if not bank_dir:
        return None
    hits = bank_wavs(bank_dir, tag)
    if not hits:
        print(f"note: no {tag}*.wav in {bank_dir} — speaking without chirps",
              file=sys.stderr)
        return None
    return load_wav48(hits[0])


def blend_chirps(speech: np.ndarray, chirp: np.ndarray | None,
                 env: np.ndarray, mood: Mood = NEUTRAL) -> tuple[np.ndarray, list]:
    """Ride chirp grains on the stressed syllables. Returns (audio, hits)."""
    hits = syllable_peaks(env, share=mood.syllable_share)
    if chirp is None or not hits:
        return speech, hits if chirp is not None else []
    grain = chirp[: int(GRAIN_S * SR)].copy()
    fade = int(GRAIN_FADE_S * SR)
    grain[:fade] *= np.linspace(0, 1, fade)
    grain[-fade:] *= np.linspace(1, 0, fade)
    peak = float(np.abs(grain).max()) or 1.0
    out = speech.copy()
    block = SR // ENV_RATE
    for ei, amp, _ in hits:
        start = max(0, ei * block - int(GRAIN_PRE_S * SR))
        seg = out[start: start + len(grain)]
        # local envelope, upsampled to shape the grain by the word itself
        idx = (start + np.arange(len(seg))) / block
        shape = np.interp(idx, np.arange(len(env)), env) / (amp or 1.0)
        seg += grain[: len(seg)] * (mood.grain_gain * amp / peak) * shape
    return out, hits


def mouth_trajectory(env: np.ndarray, rate_hz: int = MOUTH_RATE_HZ,
                     mood: Mood = NEUTRAL) -> np.ndarray:
    """Beak openings in [0, 1] at rate_hz, from the shared envelope.

    Fast attack, slower release (a beak snaps open and eases shut), a noise
    floor so breath does not flutter it, normalized per utterance, and a
    guaranteed 0.0 on silence. The release is the mood's — a sad duck's beak
    droops shut, an excited one's snaps.
    """
    if not len(env) or env.max() <= 0.0:
        return np.zeros(0, dtype=np.float32)
    aa = 1.0 - math.exp(-1.0 / (MOUTH_ATTACK_S * ENV_RATE))
    ar = 1.0 - math.exp(-1.0 / (mood.mouth_release_s * ENV_RATE))
    sm = np.empty_like(env)
    acc = 0.0
    for i, v in enumerate(env):
        acc += (aa if v > acc else ar) * (v - acc)
        sm[i] = acc
    floor = MOUTH_FLOOR * sm.max()
    span = sm.max() - floor
    opening = np.clip((sm - floor) / span, 0.0, 1.0) if span > 0 else np.zeros_like(sm)
    step = ENV_RATE // rate_hz
    return opening[::step].astype(np.float32)


def render_voice(text: str, ffmpeg: str, voice: str = DEFAULT_TTS_VOICE,
                 bank_dir: str | None = None, out_wav: str | None = None,
                 mood: str | Mood = "neutral"):
    """text -> (wav_path, mouth trajectory, duration_s). The whole render.

    `mood` is resolved once, here, and then carried through every stage: the
    modulation, the grains, and the beak all read the SAME parameter set, so
    a mood cannot end up half-applied.
    """
    if not text.strip():
        raise VoiceError("nothing to say")
    if len(text) > MAX_SAY_CHARS:
        raise VoiceError(f"text too long ({len(text)} chars, max {MAX_SAY_CHARS})")
    params = resolve_mood(mood)
    chirp = load_grain(bank_dir, params.grain_tag)
    with tempfile.TemporaryDirectory(prefix="duck-say-") as tmp:
        raw = os.path.join(tmp, "speech.aiff")
        mod = os.path.join(tmp, "speech48.wav")
        tts_render(text, raw, voice=voice)
        duck_modulate(raw, mod, ffmpeg, params)
        speech = load_wav48(mod)
    env = envelope(speech)
    audio, hits = blend_chirps(speech, chirp, env, params)
    if hits:
        print(f"chirps on {len(hits)} syllables", file=sys.stderr)
    traj = mouth_trajectory(env, mood=params)
    wav_path = out_wav or os.path.join(
        tempfile.gettempdir(), f"duck_say_{os.getpid()}.wav")
    save_wav48(wav_path, audio)
    return wav_path, traj, len(audio) / SR


# ---------- the performance ----------

def perform(wav_path: str, traj: np.ndarray, annotation: dict,
            sock_path: str | None = None, play_audio: bool = True,
            rate_hz: int = MOUTH_RATE_HZ) -> None:
    """Play a wav host-side while streaming the beak to the sim.

    The shared performance behind both of the duck's voices: `duck say` hands
    it a rendered sentence, `duck chirp` a call straight out of the bank. One
    shared t0 and absolute per-sample deadlines (the sim loop's own pacing
    rule): drift never accumulates, and the beak cannot slide against the
    audio because both run off the same clock.

    `annotation` is the intent that puts the act on the control surface before
    a sound is made — and the server's chance to REFUSE it (the wheee is
    reserved for goals the duck actually scored), which is why its reply is
    read rather than merely drained: a refused sound is not played.
    """
    import json
    import socket as socketlib

    from ..sim.client import DEFAULT_SOCKET

    client = annotation.get("client", "say")
    sock = socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(sock_path or DEFAULT_SOCKET)
    except (ConnectionRefusedError, FileNotFoundError) as e:
        sock.close()
        raise VoiceError(
            f"sim server not running (socket {sock_path or DEFAULT_SOCKET}) — "
            "start it with `duck-sim` (mjpython + --viewer to watch the beak), "
            "or pass --audio-only to just hear the voice") from e
    f = sock.makefile("rwb")

    def send(req: dict) -> dict:
        f.write((json.dumps(req) + "\n").encode())
        f.flush()
        line = f.readline()  # ack; keep the pipe drained
        try:
            return json.loads(line)
        except (ValueError, TypeError):
            return {"ok": True}

    player = None
    try:
        resp = send(annotation)
        if not resp.get("ok"):
            raise VoiceError(resp.get("error", "the sim refused the sound"))
        if play_audio:
            afplay = shutil.which("afplay")
            if afplay is None:
                raise VoiceError("no `afplay` — use --audio-only elsewhere, "
                                 "or play the --wav-out file yourself")
            player = subprocess.Popen([afplay, wav_path])
        t0 = time.perf_counter()
        for i, opening in enumerate(traj):
            deadline = t0 + i / rate_hz
            now = time.perf_counter()
            if deadline > now:
                time.sleep(deadline - now)
            send({"cmd": "mouth", "client": client, "opening": float(opening)})
    finally:
        try:
            send({"cmd": "mouth", "client": client, "opening": 0.0})
        finally:
            f.close()
            sock.close()
        if player is not None:
            player.wait()


def speak(wav_path: str, traj: np.ndarray, text: str, duration_s: float,
          sock_path: str | None = None, play_audio: bool = True,
          rate_hz: int = MOUTH_RATE_HZ) -> None:
    """`duck say`'s performance: the rendered line, annotated as speech."""
    perform(wav_path, traj,
            {"cmd": "say", "client": "say", "text": text,
             "duration_s": round(duration_s, 2)},
            sock_path=sock_path, play_audio=play_audio, rate_hz=rate_hz)


# ---------- the nonverbal voice ----------

def chirp_render(bank_dir: str | None, tag: str, variant: int = 0):
    """(wav path, mouth trajectory) for one call out of the voice bank.

    The same two signals speech produces, one stage shorter: a bank wav is
    already the duck's own voice at 48 kHz, so there is nothing to synthesize
    and nothing to modulate. The beak still comes from the call's own
    envelope — a duck that chirped with its beak shut would be a speaker.
    """
    path = bank_wav_path(bank_dir, tag, variant)
    return path, mouth_trajectory(envelope(load_wav48(path)))


def add_chirp_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("tag", help="voice-bank tag: alarm, greet, inquire, "
                        "peck, chirp, coo — plus wheee, which the sim grants "
                        "only when the referee has a goal on the board")
    parser.add_argument("--variant", type=int, default=0, metavar="N",
                        help="which wav when the bank holds several for the "
                        "tag (sorted; default the first)")
    parser.add_argument("--voice-bank", default=os.environ.get("DUCK_VOICE_BANK"),
                        metavar="DIR",
                        help="directory of voice-bank wavs rendered by the "
                        "microduck `sounds` crate")
    parser.add_argument("--audio-only", action="store_true",
                        help="skip the sim: just play the call")


def run_chirp(args) -> int:
    """`duck chirp`. Returns a process exit code."""
    try:
        wav, traj = chirp_render(args.voice_bank, args.tag, args.variant)
        if args.audio_only:
            afplay = shutil.which("afplay")
            if afplay is None:
                raise VoiceError(f"no `afplay`; the call is at {wav}")
            subprocess.run([afplay, wav], check=True)
        else:
            perform(wav, traj,
                    {"cmd": "chirp", "client": "chirp", "tag": args.tag,
                     "variant": args.variant},
                    sock_path=getattr(args, "socket", None))
    except VoiceError as e:
        print(f"duck chirp: {e}", file=sys.stderr)
        return 1
    return 0


# ---------- the machine's own voice ----------

class SayPlayer:
    """The duck talking on its own initiative, off the sim thread.

    `duck say` is a performance a person asks for and waits through. This is
    the same pipeline for lines the behavior machine decides to say while
    nobody is asking: entering a node with a `say` annotation hands the line
    here, and the 50 Hz control loop carries on within microseconds — the TTS
    render alone takes about a second, which is fifty control steps the duck
    is not allowed to spend on talking.

    One line at a time. A line arriving while another is playing is DROPPED,
    not queued: a duck that talks over itself sounds broken, and a backlog of
    stale celebrations played after the fact is worse than silence.

    The only thing the worker touches back in the sim is `mouth_opening` — a
    mocap plate with no collision geometry and no dofs, exactly what the
    socket `mouth` intent writes. The policy's observation never sees it, so a
    talking duck and a silent one step identical physics.
    """

    def __init__(self, ffmpeg: str, bank_dir: str | None = None,
                 tts_voice: str = DEFAULT_TTS_VOICE, player: str = None):
        self.ffmpeg = ffmpeg
        self.bank_dir = bank_dir
        self.tts_voice = tts_voice
        self.player = player or shutil.which("afplay")
        self._busy = threading.Lock()

    @classmethod
    def available(cls, ffmpeg: str = "ffmpeg", bank_dir: str | None = None,
                  tts_voice: str = DEFAULT_TTS_VOICE):
        """A player, or None with a reason on stderr. Never raises.

        A robot that cannot speak is a robot, not an error: every missing
        piece of the toolchain means the machine's lines stay on the control
        surface and out of the air.
        """
        try:
            resolved = find_ffmpeg(ffmpeg)
            find_say()
            if shutil.which("afplay") is None:
                raise VoiceError("no `afplay` to play the rendered voice")
        except (FilmError, VoiceError) as e:
            print(f"note: the duck has no voice this session ({e}) — machine "
                  f"`say` lines will still show on the control surface",
                  file=sys.stderr)
            return None
        return cls(resolved, bank_dir=bank_dir, tts_voice=tts_voice)

    @property
    def busy(self) -> bool:
        """Is a line playing right now? The mouth's ownership question: while
        this is True the beak belongs to the words, and an emote gesturing at
        the same time leaves it alone."""
        return self._busy.locked()

    def speak(self, text: str, sim=None, mood: str = "neutral") -> bool:
        """Start a line, in a mood. False if the duck is already mid-sentence.

        The mood is validated on the worker, not here: this call happens on
        the 50 Hz control thread, and a machine author's typo is a note on
        stderr, not an exception thrown into the walking.
        """
        if not self._busy.acquire(blocking=False):
            return False
        threading.Thread(target=self._run, args=(text, sim, mood),
                         daemon=True, name="duck-say").start()
        return True

    def _run(self, text: str, sim, mood: str = "neutral"):
        wav = None
        try:
            fd, wav = tempfile.mkstemp(prefix="duck-say-", suffix=".wav")
            os.close(fd)
            _, traj, _ = render_voice(text, self.ffmpeg, voice=self.tts_voice,
                                      bank_dir=self.bank_dir, out_wav=wav,
                                      mood=mood)
            self._perform(wav, traj, sim)
        except Exception as e:
            # The line is already on the control surface; failing to voice it
            # must not take the sim down with it.
            print(f"note: the duck could not say {text!r} ({e})",
                  file=sys.stderr)
        finally:
            if wav and os.path.exists(wav):
                os.unlink(wav)
            self._busy.release()

    def _perform(self, wav_path: str, traj: np.ndarray, sim,
                 rate_hz: int = MOUTH_RATE_HZ):
        """Play, and walk the beak against the same absolute clock as speak()."""
        proc = subprocess.Popen([self.player, wav_path]) if self.player else None
        try:
            t0 = time.perf_counter()
            for i, opening in enumerate(traj):
                deadline = t0 + i / rate_hz
                now = time.perf_counter()
                if deadline > now:
                    time.sleep(deadline - now)
                if sim is not None:
                    sim.mouth_opening = float(opening)
        finally:
            if sim is not None:
                sim.mouth_opening = 0.0
            if proc is not None:
                proc.wait()


# ---------- CLI ----------

def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("text", help="what the duck says (English in, duck out)")
    parser.add_argument("--voice-bank", default=os.environ.get("DUCK_VOICE_BANK"),
                        metavar="DIR",
                        help="directory of voice-bank wavs rendered by the "
                        "microduck `sounds` crate (chirp*.wav is used); "
                        "without it the voice has no chirps")
    parser.add_argument("--voice", default=DEFAULT_TTS_VOICE,
                        help=f"TTS voice (default {DEFAULT_TTS_VOICE})")
    parser.add_argument("--mood", default="neutral", choices=sorted(MOODS),
                        help="same duck, different weather: the mood leans on "
                        "pitch, tempo, modulation, which bank tag the grains "
                        "come from, and the beak (default neutral)")
    parser.add_argument("--wav-out", default=None, metavar="PATH",
                        help="also keep the rendered wav here")
    parser.add_argument("--audio-only", action="store_true",
                        help="skip the sim: just render and play the voice")
    parser.add_argument("--ffmpeg", default="ffmpeg",
                        help="ffmpeg binary to use (default: ffmpeg on PATH)")


def run(args) -> int:
    """`duck say`. Returns a process exit code."""
    try:
        ffmpeg = find_ffmpeg(args.ffmpeg)
        wav, traj, duration = render_voice(
            args.text, ffmpeg, voice=args.voice,
            bank_dir=args.voice_bank, out_wav=args.wav_out,
            mood=getattr(args, "mood", "neutral"))
        if args.audio_only:
            afplay = shutil.which("afplay")
            if afplay is None:
                raise VoiceError(f"no `afplay`; rendered wav is at {wav}")
            subprocess.run([afplay, wav], check=True)
        else:
            speak(wav, traj, args.text, duration,
                  sock_path=getattr(args, "socket", None))
    except (FilmError, VoiceError) as e:
        print(f"duck say: {e}", file=sys.stderr)
        return 1
    finally:
        if args.wav_out is None:
            tmp = os.path.join(tempfile.gettempdir(), f"duck_say_{os.getpid()}.wav")
            if os.path.exists(tmp):
                os.unlink(tmp)
    return 0
