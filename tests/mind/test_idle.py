"""Idle life: small, in place, and never while busy."""

import random
import unittest

from microduck_mcp.mind.idle import IdleLife


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class TestIdle(unittest.TestCase):
    def setUp(self):
        self.c = Clock()
        self.i = IdleLife(10, self.c, random.Random(1))

    def test_not_before_due(self):
        self.assertFalse(self.i.due({"activity": "standing"}))
        self.c.t = 11
        self.assertTrue(self.i.due({"activity": "standing"}))

    def test_never_while_busy(self):
        self.c.t = 11
        for act in ("walking", "held", "fallen", "trick:roulade", "getting_up"):
            self.assertFalse(self.i.due({"activity": act}))
            self.c.t += 11

    def test_gestures_never_walk_or_sound(self):
        self.c.t = 11
        for _ in range(50):
            name, act = self.i.next_act()
            self.assertTrue(set(act) <= {"head", "mouth"}, act)
            self.c.t = self.i.next_at

    def test_beak_closes_after_it_opens(self):
        self.c.t = 11
        for _ in range(100):
            name, act = self.i.next_act()
            if name == "beak":
                self.c.t = self.i.next_at
                self.assertEqual(self.i.next_act(), ("beak_close", {"mouth": 0.0}))
                return
            self.c.t = self.i.next_at
        self.fail("no beak gesture in 100 tries")

    def test_disabled(self):
        i = IdleLife(0, self.c)
        self.c.t = 1e6
        self.assertFalse(i.due({}))
