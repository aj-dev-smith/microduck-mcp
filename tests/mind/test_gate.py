"""The wake gate: what wakes the model, and what stops it waking."""

import datetime as dt
import unittest

from microduck_mcp.mind.config import MindConfig, parse_quiet
from microduck_mcp.mind.gate import Gate, classify


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


NOON = dt.datetime(2026, 12, 20, 12, 0)
MIDNIGHT = dt.datetime(2026, 12, 20, 23, 30)


class TestClassify(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(classify({"type": "heard", "kind": "speech"}, 0.15), "speech")
        self.assertEqual(classify({"type": "heard", "kind": "petting"}, 0.15), "petting")
        self.assertIsNone(classify({"type": "heard", "kind": "sound"}, 0.15))
        self.assertEqual(classify({"type": "fell"}, 0.15), "fell")
        self.assertEqual(classify({"type": "activity", "activity": "held"}, 0.15), "picked_up")
        self.assertEqual(classify({"type": "battery", "level": 0.1}, 0.15), "low_battery")
        self.assertIsNone(classify({"type": "battery", "level": 0.5}, 0.15))
        self.assertIsNone(classify({"type": "said", "text": "hi"}, 0.15))
        self.assertIsNone(classify({"type": "move_done"}, 0.15))


class TestGate(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cfg = MindConfig(max_turns_per_hour=3, min_gap_s=10, curiosity_every_s=100,
                              quiet_hours=parse_quiet("23:00-07:00"))
        self.g = Gate(self.cfg, self.clock)

    def test_reasons_deduplicate_and_respect_config(self):
        evs = [{"type": "heard", "kind": "speech"}, {"type": "heard", "kind": "speech"},
               {"type": "skill"}]
        self.assertEqual(self.g.wake_reasons(evs), ["speech"])
        self.cfg.wake_on = ("petting",)
        self.assertEqual(self.g.wake_reasons(evs), [])

    def test_rate_limits(self):
        for _ in range(3):
            self.assertIsNone(self.g.blocked_by(NOON, ["speech"]))
            self.g.turn_started()
            self.g.turn_ended()
            self.clock.t += 11
        self.assertIn("turns this hour", self.g.blocked_by(NOON, ["speech"]))
        self.clock.t += 3600
        self.assertIsNone(self.g.blocked_by(NOON, ["speech"]))

    def test_min_gap_but_urgent_goes_through(self):
        self.g.turn_started()
        self.g.turn_ended()
        self.clock.t += 2
        self.assertEqual(self.g.blocked_by(NOON, ["speech"]), "too soon after the last turn")
        self.assertIsNone(self.g.blocked_by(NOON, ["fell"]))

    def test_quiet_hours(self):
        self.assertEqual(self.g.blocked_by(MIDNIGHT, ["speech"]), "quiet hours")
        self.assertIsNone(self.g.blocked_by(MIDNIGHT, ["picked_up"]))
        self.assertTrue(self.cfg.in_quiet_hours(dt.datetime(2026, 12, 21, 6, 59)))
        self.assertFalse(self.cfg.in_quiet_hours(dt.datetime(2026, 12, 21, 7, 0)))

    def test_a_human_at_the_controls_blocks_everything(self):
        self.g.observe({"type": "controller", "controller": "padd"})
        self.assertEqual(self.g.blocked_by(NOON, ["fell"]), "a human has the controls")
        self.g.observe({"type": "controller", "controller": "avatar"})
        self.assertIsNone(self.g.blocked_by(NOON, ["speech"]))

    def test_battery_floor(self):
        self.g.note_state({"battery": 0.1, "controller": "avatar"})
        self.assertEqual(self.g.blocked_by(NOON, ["speech"]), "battery below the floor")
        self.assertIsNone(self.g.blocked_by(NOON, ["low_battery"]))

    def test_curiosity(self):
        self.assertFalse(self.g.curiosity_due())
        self.clock.t = 101
        self.assertTrue(self.g.curiosity_due())
        self.g.turn_started(curiosity=True)
        self.g.turn_ended()
        self.assertFalse(self.g.curiosity_due())
        self.cfg.curiosity_every_s = 0
        self.clock.t = 10_000
        self.assertFalse(self.g.curiosity_due())


class TestConfig(unittest.TestCase):
    def test_defaults_and_file(self):
        import os
        import tempfile

        from microduck_mcp.mind import config
        self.assertEqual(config.load("/nonexistent/mind.toml").agent, "duck-mind")
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write('model = "m"\n[wake]\nmax_turns_per_hour = 5\n'
                    '[limits]\nquiet_hours = "22:30-06:00"\n')
        self.addCleanup(os.unlink, f.name)
        cfg = config.load(f.name)
        self.assertEqual((cfg.model, cfg.max_turns_per_hour), ("m", 5))
        self.assertEqual(cfg.quiet_hours[0], dt.time(22, 30))

    def test_unknown_keys_are_refused(self):
        import os
        import tempfile

        from microduck_mcp.mind import config
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write('modle = "typo"\n')
        self.addCleanup(os.unlink, f.name)
        with self.assertRaises(ValueError):
            config.load(f.name)
        with self.assertRaises(ValueError):
            parse_quiet("late")
