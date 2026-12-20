"""Signs of life between turns, with no model at all.

A duck that freezes between model turns looks broken; one that wanders
looks unsupervised. So idle life is small and in place: a glance, a tilt,
a beak flick, now and then a look back to centre. It never walks, never
plays a sound, and stands down while a turn runs, while the body is busy
(walking, a trick, falling, being held) or while a human has the controls.
"""

from __future__ import annotations

import random

GESTURES = (
    ("glance_left", {"head": {"head_yaw": 0.45}}),
    ("glance_right", {"head": {"head_yaw": -0.45}}),
    ("look_up", {"head": {"head_pitch": -0.3}}),
    ("tilt", {"head": {"head_roll": 0.25, "head_yaw": 0.15}}),
    ("beak", {"mouth": 0.5}),
    ("centre", {"head": {}}),
)

BUSY = ("walking", "falling", "fallen", "getting_up", "held", "picked_up", "resting")


class IdleLife:
    def __init__(self, every_s: float, clock, rng: random.Random | None = None):
        self.every_s = every_s
        self.clock = clock
        self.rng = rng or random.Random()
        self.next_at = clock() + every_s
        self.last = None
        self._close_beak = False

    def postpone(self) -> None:
        self.next_at = self.clock() + self.every_s

    def due(self, state: dict | None) -> bool:
        if self.every_s <= 0 or self.clock() < self.next_at:
            return False
        act = (state or {}).get("activity") or ""
        if act in BUSY or act.startswith("trick"):
            self.postpone()
            return False
        return True

    def next_act(self) -> tuple[str, dict]:
        """The gesture to send now. A beak flick is followed by a close."""
        if self._close_beak:
            self._close_beak = False
            self.next_at = self.clock() + 0.4
            return "beak_close", {"mouth": 0.0}
        choices = [g for g in GESTURES if g[0] != self.last]
        name, act = self.rng.choice(choices)
        self.last = name
        if name == "beak":
            self._close_beak = True
            self.next_at = self.clock() + 0.25
        else:
            jitter = self.rng.uniform(0.6, 1.4)
            self.next_at = self.clock() + self.every_s * jitter
        return name, act
