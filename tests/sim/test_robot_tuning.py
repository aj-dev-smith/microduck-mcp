"""RobotTuning: the sim turns actions into targets the way robotd does."""

import unittest

import numpy as np

from microduck_mcp.sim.server import RobotTuning


class FakePolicy:
    def __init__(self):
        self.current_policy = "walking"
        self.default_pose = np.zeros(14)


class TestRobotTuning(unittest.TestCase):
    def setUp(self):
        self.p = FakePolicy()
        self.ctrl = np.zeros(14)
        self.t = RobotTuning(self.p, self.ctrl)

    def test_walking_scale_and_first_tick_unfiltered(self):
        self.t.apply(np.ones(14))
        np.testing.assert_allclose(self.ctrl, 0.9)

    def test_other_networks_run_at_full_scale(self):
        for name in ("standing", "sit", "ground_pick"):
            self.p.current_policy = name
            self.t.reset()
            self.t.apply(np.ones(14))
            np.testing.assert_allclose(self.ctrl, 1.0)

    def test_low_pass_head_and_legs(self):
        self.p.current_policy = "standing"
        self.t.apply(np.zeros(14))
        self.t.apply(np.ones(14))
        legs = [i for i in range(14) if not 5 <= i < 9]
        np.testing.assert_allclose(self.ctrl[legs], 0.7)
        np.testing.assert_allclose(self.ctrl[5:9], 0.5)
        self.t.apply(np.ones(14))
        np.testing.assert_allclose(self.ctrl[legs], 0.7 + 0.3 * 0.7)
        np.testing.assert_allclose(self.ctrl[5:9], 0.75)

    def test_targets_are_around_the_default_pose(self):
        self.p.default_pose = np.arange(14, dtype=float)
        self.p.current_policy = "standing"
        self.t.apply(np.zeros(14))
        np.testing.assert_allclose(self.ctrl, np.arange(14))

    def test_reset_forgets_the_previous_target(self):
        self.p.current_policy = "standing"
        self.t.apply(np.zeros(14))
        self.t.reset()
        self.t.apply(np.ones(14))
        np.testing.assert_allclose(self.ctrl, 1.0)
