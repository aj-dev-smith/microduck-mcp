"""Host-side media: the duck's voice out and its ears in.

The body owns motion and the camera. Audio is split, because neither body
can do all of it today:

* the sim has no speaker or microphone at all;
* the real robot plays only its own sound bank (robotd owns the PCM) and
  hears only through a classifier (petting, noises, voices), never raw audio.

So speech and listening run on the HOST — the machine the avatar daemon runs
on — and the body gets the parts it can do: a beak trajectory for every
utterance, and whatever hearing it has. When the robot grows an audio API,
a body that reports SPEAKER/MIC takes over and these become fallbacks.

    Speaker    say(text, mood) renders the duck's voice (voice.py), drives the
               beak through `mouth`, and plays the wav (or, headless, only
               renders it — the beak still moves and the wav is kept).
    Ear        drain() -> list[Heard]. HostMicEar captures the default input
               with ffmpeg and cuts utterances by energy; InjectEar accepts a
               wav from a caller ("say this into the duck's ear") and runs it
               through the same segmenter, which is how a sim session and
               the tests hear speech. A transcriber is optional.
"""

from __future__ import annotations

import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable

import numpy as np

from .contract import Heard, HeardKind, now

MouthFn = Callable[[float], None]

# ---------------------------------------------------------------- speaker


class Speaker:
    """The duck's voice on the host speaker, with the beak in sync."""

    def __init__(self, *, ffmpeg: str = "ffmpeg", bank_dir: str | None = None,
                 play: bool = True, out_dir: str | None = None,
                 render=None):
        from ..voice import voice
        self._voice = voice
        self.ffmpeg = shutil.which(ffmpeg) or ffmpeg
        self.bank_dir = bank_dir
        self.player = voice.find_player() if play else None
        self.out_dir = out_dir or tempfile.mkdtemp(prefix="duck-avatar-voice-")
        # render(text, mood, out_wav) -> (wav, traj, duration); injectable.
        self._render = render or self._render_voice
        self._lock = threading.Lock()
        self._busy = threading.Event()
        self._n = 0

    @classmethod
    def available(cls) -> tuple[bool, str]:
        """(usable, reason). Usable means speech can be rendered here."""
        from ..voice import voice
        if shutil.which("ffmpeg") is None:
            return False, "no ffmpeg on this host"
        try:
            voice.find_say()
        except voice.VoiceError as e:
            return False, str(e)
        return True, "ok"

    def _render_voice(self, text, mood, out_wav):
        return self._voice.render_voice(text, self.ffmpeg, bank_dir=self.bank_dir,
                                        out_wav=out_wav, mood=mood)

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def say(self, text: str, mood: str = "neutral", mouth: MouthFn | None = None,
            block: bool = False) -> dict:
        """Render now (errors surface to the caller), perform in the
        background unless `block`. Returns what was said and how long."""
        with self._lock:
            if self._busy.is_set():
                raise RuntimeError("already speaking")
            self._n += 1
            out = os.path.join(self.out_dir, f"say_{self._n:04d}.wav")
            wav, traj, duration = self._render(text, mood, out)
            self._busy.set()
        t = threading.Thread(target=self._perform, args=(wav, traj, mouth),
                             daemon=True, name="avatar-say")
        t.start()
        if block:
            t.join()
        return {"text": text, "mood": mood, "duration_s": round(duration, 2),
                "audio_path": wav, "played": self.player is not None}

    def play_tag(self, tag: str, mouth: MouthFn | None = None) -> dict:
        """One call from the voice bank (`duck chirp`), beak included."""
        wav, traj = self._voice.chirp_render(self.bank_dir, tag)
        with self._lock:
            if self._busy.is_set():
                raise RuntimeError("already speaking")
            self._busy.set()
        threading.Thread(target=self._perform, args=(wav, traj, mouth),
                         daemon=True, name="avatar-chirp").start()
        return {"tag": tag, "audio_path": wav}

    def _perform(self, wav, traj, mouth):
        rate = self._voice.MOUTH_RATE_HZ
        player = None
        try:
            if self.player:
                player = subprocess.Popen(self.player + [wav],
                                          stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
            t0 = time.perf_counter()
            for i, opening in enumerate(traj):
                deadline = t0 + i / rate
                d = deadline - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                if mouth is not None:
                    try:
                        mouth(float(opening))
                    except Exception:
                        mouth = None      # a body that lost its beak: keep talking
        finally:
            if mouth is not None:
                try:
                    mouth(0.0)
                except Exception:
                    pass
            if player is not None:
                player.wait()
            self._busy.clear()


# ---------------------------------------------------------------- ears

SR = 16000            # what speech recognisers want; plenty for a VAD
FRAME_S = 0.03


class Segmenter:
    """Energy VAD: cuts a mono 16 kHz stream into utterances.

    Deliberately simple and deterministic. The noise floor adapts slowly,
    an utterance opens when energy sits `open_db` above it for `min_on_s`
    and closes after `hang_s` of quiet. Long enough sounds become SPEECH
    candidates (a transcriber decides); short loud ones become SOUND.
    """

    TAIL_FRAMES = 3      # quiet kept after an utterance (~90 ms)

    def __init__(self, *, open_db: float = 12.0, min_on_s: float = 0.12,
                 hang_s: float = 0.45, min_speech_s: float = 0.35,
                 max_utt_s: float = 20.0, floor_db: float = -60.0):
        self.open_db, self.min_on_s, self.hang_s = open_db, min_on_s, hang_s
        self.min_speech_s, self.max_utt_s = min_speech_s, max_utt_s
        self.floor = floor_db
        self._buf: list[np.ndarray] = []
        self._on = 0.0
        self._quiet = 0.0
        self._active = False
        self._peak = -120.0
        self._voiced = 0.0
        self._pending = np.zeros(0, dtype=np.float32)

    @staticmethod
    def db(x: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
        return 20.0 * np.log10(max(rms, 1e-6))

    def feed(self, samples: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
        """Returns finished (audio, peak_db, voiced_s) utterances; voiced_s
        counts only the loud frames, so pre-roll and tail never turn a clap
        into speech."""
        out = []
        x = np.concatenate([self._pending, samples.astype(np.float32)])
        n = int(SR * FRAME_S)
        k = len(x) // n
        self._pending = x[k * n:]
        for i in range(k):
            fr = x[i * n:(i + 1) * n]
            level = self.db(fr)
            loud = level > self.floor + self.open_db
            if not self._active:
                # adapt the floor only while idle, slowly upward, fast down
                a = 0.02 if level > self.floor else 0.2
                self.floor += a * (level - self.floor)
                self._on = self._on + FRAME_S if loud else 0.0
                self._buf.append(fr)
                self._buf = self._buf[-int(self.min_on_s / FRAME_S) - 2:]
                if self._on >= self.min_on_s:
                    self._active, self._quiet, self._peak = True, 0.0, level
                    self._voiced = self._on
            else:
                self._buf.append(fr)
                self._peak = max(self._peak, level)
                self._quiet = 0.0 if loud else self._quiet + FRAME_S
                if loud:
                    self._voiced += FRAME_S
                dur = len(self._buf) * FRAME_S
                if self._quiet >= self.hang_s or dur >= self.max_utt_s:
                    # drop the trailing hang (keep a short tail) so the
                    # length is the voiced length: a 0.2 s clap stays a SOUND
                    drop = max(0, int(round(self._quiet / FRAME_S)) - self.TAIL_FRAMES)
                    audio = np.concatenate(self._buf[:len(self._buf) - drop])
                    out.append((audio, self._peak, round(self._voiced, 3)))
                    self._buf, self._active, self._on = [], False, 0.0
        return out

    def flush(self) -> list[tuple[np.ndarray, float, float]]:
        if self._active and self._buf:
            audio = np.concatenate(self._buf)
            self._buf, self._active = [], False
            return [(audio, self._peak, round(self._voiced, 3))]
        return []


Transcriber = Callable[[str], "str | None"]


def default_transcriber() -> Transcriber | None:
    """faster-whisper if installed, else None (utterances arrive untexted)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None
    model = WhisperModel(os.environ.get("DUCK_WHISPER_MODEL", "base.en"),
                         compute_type="int8")

    def run(path: str) -> str | None:
        segs, _ = model.transcribe(path, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        return text or None
    return run


class _SegmentingEar:
    def __init__(self, out_dir: str | None, transcriber: Transcriber | None,
                 source: str):
        self.out_dir = out_dir or tempfile.mkdtemp(prefix="duck-avatar-ear-")
        self.transcriber = transcriber
        self.source = source
        self.seg = Segmenter()
        self._q: queue.Queue[Heard] = queue.Queue()
        self._n = 0
        self.muted_until = 0.0     # set while the duck itself is talking

    def _emit(self, audio: np.ndarray, peak: float, t_end: float,
              voiced_s: float | None = None):
        dur = len(audio) / SR
        voiced = dur if voiced_s is None else voiced_s
        if self.source == "host-mic" and t_end < self.muted_until:
            return                 # our own voice through the host mic
        self._n += 1
        path = os.path.join(self.out_dir, f"heard_{self._n:04d}.wav")
        write_wav16(path, audio)
        kind = HeardKind.SPEECH if voiced >= self.seg.min_speech_s else HeardKind.SOUND
        text = None
        if kind is HeardKind.SPEECH and self.transcriber is not None:
            try:
                text = self.transcriber(path)
            except Exception:
                text = None
        self._q.put(Heard(kind=kind, t=t_end - dur, duration_s=round(dur, 2),
                          text=text, level_db=round(peak, 1),
                          source=self.source, audio_path=path))

    def drain(self) -> list[Heard]:
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        pass


class InjectEar(_SegmentingEar):
    """An ear you speak into with files: `hear(path)` or `hear_text(text)`.

    For the sim (which has no microphone) and for tests. Audio goes through
    the same segmenter as a live mic, so an agent sees identical events.
    `text` overrides transcription when the caller already knows the words.
    """

    def __init__(self, out_dir=None, transcriber=None):
        super().__init__(out_dir, transcriber, "inject")

    def hear(self, path: str, text: str | None = None) -> int:
        audio = read_wav_mono16k(path)
        tail = np.zeros(int(SR * 1.0), dtype=np.float32)   # let it close
        before = self._q.qsize()
        # lead-in silence so the floor settles below the speech
        lead = np.zeros(int(SR * 0.5), dtype=np.float32) + 1e-4
        t0 = now()
        chunks = self.seg.feed(np.concatenate([lead, audio, tail])) + self.seg.flush()
        for a, peak, voiced in chunks:
            self._emit(a, peak, t0 + len(a) / SR, voiced)
        added = self._q.qsize() - before
        if text is not None and added:
            items = self.drain()
            for h in items:
                if h.kind is HeardKind.SPEECH:
                    h.text = text
                self._q.put(h)
        return added

    def hear_text(self, text: str, speaker=None) -> int:
        """Synthesize plain speech (no duck modulation) and hear it."""
        from ..voice import voice
        path = os.path.join(self.out_dir, f"tts_{time.time_ns()}.wav")
        voice.tts_render(text, path)
        return self.hear(path, text=text)


class HostMicEar(_SegmentingEar):
    """The host's default microphone, captured by ffmpeg."""

    def __init__(self, out_dir=None, transcriber=None, device: str | None = None):
        super().__init__(out_dir, transcriber, "host-mic")
        self.argv = mic_argv(device)
        self._proc = subprocess.Popen(self.argv, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="avatar-mic")
        self._t.start()

    def _run(self):
        n = int(SR * 0.1) * 2
        while not self._stop.is_set():
            data = self._proc.stdout.read(n)
            if not data:
                break
            x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            for a, peak, voiced in self.seg.feed(x):
                self._emit(a, peak, now(), voiced)

    def close(self):
        self._stop.set()
        self._proc.terminate()


def mic_argv(device: str | None = None) -> list[str]:
    """ffmpeg capturing the default input as raw 16 kHz mono s16le."""
    sysname = platform.system()
    if sysname == "Darwin":
        src = ["-f", "avfoundation", "-i", f":{device or 'default'}"]
    elif sysname == "Linux":
        src = ["-f", "pulse", "-i", device or "default"]
    else:
        src = ["-f", "dshow", "-i", f"audio={device or 'default'}"]
    return ["ffmpeg", "-loglevel", "quiet", *src, "-ac", "1", "-ar", str(SR),
            "-f", "s16le", "-"]


class NullEar:
    def drain(self) -> list[Heard]:
        return []

    def close(self):
        pass


# ---------------------------------------------------------------- wav io


def write_wav16(path: str, x: np.ndarray, sr: int = SR):
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav_mono16k(path: str) -> np.ndarray:
    """Any audio file -> mono float32 at 16 kHz (ffmpeg does the work)."""
    ff = shutil.which("ffmpeg")
    if ff is None:
        with wave.open(path, "rb") as w:
            if w.getframerate() != SR or w.getsampwidth() != 2:
                raise RuntimeError("need ffmpeg to read non-16k-s16 audio")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            ch = w.getnchannels()
        return (x.reshape(-1, ch).mean(axis=1) / 32768.0).astype(np.float32)
    raw = subprocess.run([ff, "-loglevel", "error", "-i", path, "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
