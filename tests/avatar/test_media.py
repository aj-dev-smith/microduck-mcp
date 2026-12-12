"""Host media: the energy segmenter, the inject ear and the speaker."""

import os
import shutil
import tempfile
import time
import unittest

import numpy as np

from microduck_mcp.avatar import media
from microduck_mcp.avatar.contract import HeardKind

SR = media.SR


def tone(seconds, amp=0.3, hz=220):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def quiet(seconds):
    return np.full(int(SR * seconds), 1e-4, dtype=np.float32)


class TestSegmenter(unittest.TestCase):
    def test_silence_is_nothing(self):
        s = media.Segmenter()
        self.assertEqual(s.feed(quiet(3.0)) + s.flush(), [])

    def test_one_utterance_with_its_length(self):
        s = media.Segmenter()
        out = s.feed(np.concatenate([quiet(0.5), tone(1.0), quiet(1.0)]))
        self.assertEqual(len(out), 1)
        audio, peak, voiced = out[0]
        self.assertAlmostEqual(voiced, 1.0, delta=0.1)
        self.assertAlmostEqual(len(audio) / SR, 1.0, delta=0.25)
        self.assertGreater(peak, -20)

    def test_two_utterances_split_by_a_pause(self):
        s = media.Segmenter()
        x = np.concatenate([quiet(0.5), tone(0.6), quiet(0.8), tone(0.6), quiet(1)])
        self.assertEqual(len(s.feed(x)), 2)

    def test_a_click_is_ignored(self):
        s = media.Segmenter()
        self.assertEqual(s.feed(np.concatenate([quiet(0.5), tone(0.05), quiet(1)])), [])

    def test_chunking_does_not_matter(self):
        x = np.concatenate([quiet(0.5), tone(0.8), quiet(1.0)])
        whole = media.Segmenter().feed(x)
        s = media.Segmenter()
        parts = []
        for i in range(0, len(x), 777):
            parts += s.feed(x[i:i + 777])
        self.assertEqual(len(whole), len(parts))
        self.assertEqual(len(whole[0][0]), len(parts[0][0]))

    def test_max_length_cuts(self):
        s = media.Segmenter(max_utt_s=2.0)
        out = s.feed(np.concatenate([quiet(0.5), tone(5.0)]))
        self.assertGreaterEqual(len(out), 2)


class TestInjectEar(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def wav(self, x):
        p = os.path.join(self.tmp, f"in_{time.time_ns()}.wav")
        media.write_wav16(p, x)
        return p

    def test_speech_with_known_text(self):
        ear = media.InjectEar(out_dir=self.tmp)
        self.assertEqual(ear.hear(self.wav(tone(1.2)), text="hi duck"), 1)
        (h,) = ear.drain()
        self.assertIs(h.kind, HeardKind.SPEECH)
        self.assertEqual(h.text, "hi duck")
        self.assertEqual(h.source, "inject")
        self.assertTrue(os.path.exists(h.audio_path))
        self.assertEqual(ear.drain(), [])

    def test_transcriber_is_used_and_may_fail(self):
        ear = media.InjectEar(out_dir=self.tmp, transcriber=lambda p: "quack")
        ear.hear(self.wav(tone(1.0)))
        self.assertEqual(ear.drain()[0].text, "quack")

        def boom(p):
            raise RuntimeError("model fell over")
        ear = media.InjectEar(out_dir=self.tmp, transcriber=boom)
        ear.hear(self.wav(tone(1.0)))
        self.assertIsNone(ear.drain()[0].text)

    def test_short_sound_is_a_sound(self):
        ear = media.InjectEar(out_dir=self.tmp, transcriber=lambda p: "nope")
        ear.hear(self.wav(tone(0.2, amp=0.6)))
        (h,) = ear.drain()
        self.assertIs(h.kind, HeardKind.SOUND)
        self.assertIsNone(h.text)

    def test_injected_audio_is_never_muted(self):
        ear = media.InjectEar(out_dir=self.tmp)
        ear.muted_until = time.time() + 60
        self.assertEqual(ear.hear(self.wav(tone(1.0))), 1)

    def test_host_mic_is_muted_while_the_duck_talks(self):
        ear = media._SegmentingEar(self.tmp, None, "host-mic")
        ear.muted_until = time.time() + 60
        ear._emit(tone(1.0), -10.0, time.time())
        self.assertEqual(ear.drain(), [])

    def test_wav_round_trip(self):
        x = tone(0.5)
        y = media.read_wav_mono16k(self.wav(x))
        self.assertEqual(len(y), len(x))
        self.assertLess(float(np.max(np.abs(x - y))), 1e-3)


class TestSpeaker(unittest.TestCase):
    def make(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)

        def render(text, mood, out_wav):
            media.write_wav16(out_wav, quiet(0.2))
            # a short beak trajectory at the voice's mouth rate
            return out_wav, [0.0, 0.6, 1.0, 0.4, 0.0], 0.2
        return media.Speaker(play=False, out_dir=tmp, render=render)

    def test_say_moves_the_beak_and_closes_it(self):
        sp = self.make()
        beak = []
        r = sp.say("hello", mood="excited", mouth=beak.append, block=True)
        self.assertEqual(r["duration_s"], 0.2)
        self.assertFalse(r["played"])
        self.assertIn(1.0, beak)
        self.assertEqual(beak[-1], 0.0)
        self.assertFalse(sp.busy)

    def test_one_utterance_at_a_time(self):
        sp = self.make()
        sp.say("a long thing", mouth=lambda v: time.sleep(0.05))
        with self.assertRaises(RuntimeError):
            sp.say("interrupt")
        deadline = time.time() + 3
        while sp.busy and time.time() < deadline:
            time.sleep(0.02)
        self.assertFalse(sp.busy)

    def test_mic_argv_is_raw_16k_mono(self):
        argv = media.mic_argv()
        self.assertEqual(argv[0], "ffmpeg")
        self.assertEqual(argv[-7:-1], ["-ac", "1", "-ar", "16000", "-f", "s16le"])
        self.assertIn("16000", argv)
        self.assertEqual(argv[-1], "-")


if __name__ == "__main__":
    unittest.main()
