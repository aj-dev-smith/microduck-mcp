"""AvatarSession: leases, bounded motion, clamping, events, safety stops."""

import os
import tempfile
import threading
import time
import unittest

from microduck_mcp.avatar import contract as c
from microduck_mcp.avatar.contract import Channel, Heard, HeardKind
from microduck_mcp.avatar.session import AvatarSession, LeaseError

from .fake_body import FakeBody


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.t

    def advance(self, dt):
        with self.lock:
            self.t += dt


class SpeakerStub:
    bank_dir = None

    def __init__(self):
        self.busy = False
        self.said = []

    def say(self, text, mood="neutral", mouth=None, block=False):
        self.said.append((text, mood))
        if mouth:
            mouth(0.5)
            mouth(0.0)
        return {"text": text, "mood": mood, "duration_s": 1.2,
                "audio_path": "/tmp/x.wav", "played": False}

    def play_tag(self, tag, mouth=None):
        self.said.append(("tag", tag))
        return {"tag": tag}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="avatar-test-")
        self.clock = Clock()
        self.body = FakeBody()
        self.speaker = SpeakerStub()
        self.s = AvatarSession(
            self.body, speaker=self.speaker, lease_ttl_s=10.0,
            journal_path=os.path.join(self.tmp, "j.jsonl"),
            frames_dir=os.path.join(self.tmp, "frames"),
            tick_s=0.01, clock=self.clock)
        self.addCleanup(self.s.close)

    def settle(self, n=6):
        time.sleep(0.01 * n)

    def types(self, since=0):
        return [e["type"] for e in self.s.events_since(since)]


class TestLease(Base):
    def test_attach_reports_the_body(self):
        a = self.s.attach("claude")
        self.assertEqual(a["body"], "fake")
        self.assertIn("move", a["channels"])
        self.assertIn("speaker", a["channels"])
        self.assertEqual(a["skills"], ["sit", "roulade"])
        self.assertEqual(a["limits"], c.LIMITS)
        self.assertEqual(a["contract_version"], c.CONTRACT_VERSION)

    def test_one_holder_and_takeover(self):
        a = self.s.attach("one")
        with self.assertRaises(LeaseError):
            self.s.attach("two")
        b = self.s.attach("two", takeover=True)
        self.assertNotEqual(a["lease"], b["lease"])
        with self.assertRaises(LeaseError):
            self.s.act(a["lease"], stop=True)
        self.assertIn("taken_over", self.types())
        self.assertIn("stop", self.body.names())   # takeover stops the body

    def test_expiry_stops_the_body(self):
        a = self.s.attach("claude")
        self.s.act(a["lease"], move={"vx": 0.1, "duration_s": 5})
        self.clock.advance(10.5)
        self.settle()
        self.assertIn("lease_expired", self.types())
        self.assertEqual(self.body.twist, (0.0, 0.0, 0.0))
        with self.assertRaises(LeaseError):
            self.s.observe(a["lease"])

    def test_every_call_renews(self):
        a = self.s.attach("claude")
        for _ in range(5):
            self.clock.advance(6)
            self.s.observe(a["lease"])
        self.settle()
        self.assertNotIn("lease_expired", self.types())

    def test_detach_stops(self):
        a = self.s.attach("claude")
        self.s.act(a["lease"], move={"vx": 0.1})
        self.s.detach(a["lease"])
        self.assertEqual(self.body.twist, (0.0, 0.0, 0.0))
        self.assertIsNone(self.s.status()["held_by"])

    def test_ttl_is_bounded(self):
        self.assertEqual(self.s.attach("x", ttl_s=0.1)["ttl_s"], 3.0)


class TestActs(Base):
    def setUp(self):
        super().setUp()
        self.lease = self.s.attach("claude")["lease"]

    def test_move_is_clamped_and_reported(self):
        r = self.s.act(self.lease, move={"vx": 9, "vy": -9, "wz": 9,
                                         "duration_s": 99})
        self.assertEqual(sorted(r["clamped"]["move"]),
                         ["duration_s", "vx", "vy", "wz"])
        self.assertEqual(self.body.twist, (0.30, -0.15, 1.0))

    def test_move_ends_by_itself(self):
        self.s.act(self.lease, move={"vx": 0.1, "duration_s": 2})
        self.clock.advance(1.0)
        self.settle()
        self.assertEqual(self.body.twist[0], 0.1)
        self.clock.advance(1.1)
        self.settle()
        self.assertEqual(self.body.twist, (0.0, 0.0, 0.0))
        self.assertIn("move_done", self.types())

    def test_head_dict_and_list_and_clamp(self):
        r = self.s.act(self.lease, head={"head_yaw": 5.0})
        self.assertEqual(r["clamped"]["head"], ["head_yaw"])
        self.assertEqual(self.body.calls[-1], ("head", 0.0, 0.0, 1.2, 0.0))
        self.s.act(self.lease, head=[0.1, 0.2])
        self.assertEqual(self.body.calls[-1], ("head", 0.1, 0.2, 0.0, 0.0))

    def test_order_and_partial_failure(self):
        r = self.s.act(self.lease, stop=True, head={}, mouth=2.0,
                       move={"vx": 0.1}, skill="backflip", sound="greet")
        self.assertEqual(r["applied"], ["stop", "head", "mouth", "move", "sound"])
        self.assertIn("backflip", r["errors"]["skill"])
        self.assertEqual(self.body.mouth_v, 1.0)
        self.assertEqual(self.body.names()[:4], ["stop", "head", "mouth", "move"])

    def test_missing_channel_is_an_error_not_a_crash(self):
        self.body._ch = frozenset({Channel.MOVE})
        self.s.speaker = None
        r = self.s.act(self.lease, sound="greet")
        self.assertIn("sound_bank", r["errors"]["sound"])

    def test_sound_falls_back_to_host_bank(self):
        self.body._ch = frozenset({Channel.MOVE, Channel.MOUTH})
        r = self.s.act(self.lease, sound="greet")
        self.assertEqual(r["applied"], ["sound"])
        self.assertIn(("tag", "greet"), self.speaker.said)

    def test_say_drives_the_beak_and_is_an_event(self):
        r = self.s.say(self.lease, "hello", mood="excited")
        self.assertEqual(r["duration_s"], 1.2)
        self.assertIn(("mouth", 0.5), self.body.calls)
        ev = [e for e in self.s.events_since(0) if e["type"] == "said"][0]
        self.assertEqual(ev["text"], "hello")

    def test_frame_is_written(self):
        f = self.s.frame(self.lease)
        with open(f["path"], "rb") as fh:
            self.assertTrue(fh.read().startswith(b"\xff\xd8"))
        o = self.s.observe(self.lease, frame=True)
        self.assertIn("frame", o)


class TestSenses(Base):
    def setUp(self):
        super().setUp()
        self.lease = self.s.attach("claude")["lease"]

    def wait_for(self, type_, since=0, timeout=2.0):
        evs = self.s.events_since(since, wait_s=timeout, types={type_})
        self.assertTrue(evs, f"no {type_} event; got {self.types(since)}")
        return evs[0]

    def test_body_hearing_becomes_events(self):
        self.body.heard.append(Heard(kind=HeardKind.PETTING, t=c.now(),
                                     source="robot-mic"))
        ev = self.wait_for("heard")
        self.assertEqual(ev["kind"], "petting")
        self.assertIn("started_at", ev)

    def test_fall_stops_motion(self):
        self.s.act(self.lease, move={"vx": 0.1, "duration_s": 5})
        seq = self.s.seq
        self.body.upright = False
        self.clock.advance(0.6)
        self.wait_for("fell", since=seq)
        self.assertEqual(self.body.twist, (0.0, 0.0, 0.0))

    def test_a_roulade_is_not_a_fall_unless_it_ends_lying_down(self):
        self.clock.advance(0.6)
        self.settle()
        seq = self.s.seq
        self.body.activity = "trick:roulade"
        self.body.upright = False
        self.clock.advance(0.6)
        self.settle(10)
        self.assertNotIn("fell", self.types(seq))
        self.body.activity = "standing"
        self.clock.advance(0.6)
        ev = self.wait_for("fell", since=seq)
        self.assertEqual(ev["after"], "trick:roulade")

    def test_human_takeover_is_an_event(self):
        self.clock.advance(0.6)
        self.settle()
        seq = self.s.seq
        self.body.controller = "padd"
        self.clock.advance(0.6)
        ev = self.wait_for("controller", since=seq)
        self.assertEqual(ev["controller"], "padd")

    def test_observe_long_polls(self):
        seq = self.s.seq
        t0 = time.monotonic()
        threading.Timer(0.2, lambda: self.s.act(self.lease, skill="sit")).start()
        o = self.s.observe(self.lease, since=seq, wait_s=5)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertIn("skill", [e["type"] for e in o["events"]])

    def test_unreachable_body_is_reported_once(self):
        self.clock.advance(0.6)
        self.settle()
        seq = self.s.seq
        self.body.fail_state = True
        for _ in range(3):
            self.clock.advance(0.6)
            self.settle()
        self.assertEqual(self.types(seq).count("body_unreachable"), 1)
        self.body.fail_state = False
        self.clock.advance(0.6)
        self.wait_for("body_back", since=seq)

    def test_journal(self):
        self.s.act(self.lease, skill="sit")
        self.s.close()
        with open(self.s.journal_path) as f:
            lines = f.read().splitlines()
        self.assertTrue(any('"skill"' in ln for ln in lines))
        self.assertTrue(self.body.closed)


if __name__ == "__main__":
    unittest.main()
