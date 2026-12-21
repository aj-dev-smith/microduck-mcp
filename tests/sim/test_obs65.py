"""The sim's 65-wide mouth-v1 observation, checked index by index against
upstream duck-control/src/obs.rs's table."""

import math

import numpy as np
import pytest

from microduck_mcp.sim import obs65


def pieces():
    return dict(
        gyro=[1, 2, 3], gravity=[4, 5, 6],
        joint_pos14=np.arange(100, 114), joint_vel14=np.arange(200, 214),
        last_action14=np.arange(300, 314),
        command13=np.arange(400, 413), mouth_pos=-1.0, mouth_vel=-2.0,
        mouth_last_action=-3.0, mouth_cmd=-4.0)


def test_the_layout_matches_obs_rs():
    o = obs65.build_mouth_obs(**pieces())
    assert o.shape == (65,) and o.dtype == np.float32
    assert list(o[0:3]) == [1, 2, 3] and list(o[3:6]) == [4, 5, 6]
    # joint blocks are 15 wide with the mouth at joint 9
    assert o[15] == -1.0 and o[30] == -2.0 and o[45] == -3.0
    assert list(o[6:15]) == list(range(100, 109))      # joints 0..8
    assert list(o[16:21]) == list(range(109, 114))     # joints 10..14
    assert list(o[21:30]) == list(range(200, 209))
    assert list(o[36:45]) == list(range(300, 309))
    assert list(o[51:64]) == list(range(400, 413))     # command at 51
    assert o[64] == -4.0


def test_the_command_block_must_be_13():
    p = pieces()
    p["command13"] = np.zeros(3)
    with pytest.raises(ValueError):
        obs65.build_mouth_obs(**p)


def test_mouth_command_and_target_follow_model_rs():
    assert obs65.mouth_target(0.0) == pytest.approx(math.radians(-5))
    assert obs65.mouth_target(1.0) == pytest.approx(math.radians(30))
    assert obs65.mouth_target(7.0) == obs65.mouth_target(1.0)
    assert obs65.mouth_target(float("nan")) == obs65.mouth_target(0.0)
    assert obs65.mouth_command(1.0) == pytest.approx(math.radians(30))
    assert obs65.mouth_command(float("nan")) == pytest.approx(math.radians(-5))
    assert obs65.opening_for(obs65.mouth_target(0.4)) == pytest.approx(0.4)


def test_families_are_both_widths_together():
    assert obs65.family(61, 14) == (61, 14)
    assert obs65.family(65, 15) == (65, 15)
    assert obs65.family(65, 14) is None and obs65.family(61, 15) is None


def test_with_and_without_mouth_are_inverses():
    v = np.arange(14, dtype=np.float32)
    w = obs65.with_mouth(v, 99.0)
    assert len(w) == 15 and w[9] == 99.0
    assert list(obs65.without_mouth(w)) == list(v)


# ── the runner ──────────────────────────────────────────────────────────────

class Port:
    def __init__(self, name, dim):
        self.name, self.shape = name, [1, dim]


class Meta:
    def __init__(self, meta):
        self.custom_metadata_map = meta


class Session:
    def __init__(self, obs, act, meta=None, out=None):
        self.obs, self.act, self.meta, self.seen = obs, act, meta or {}, []
        self.out = out

    def get_inputs(self):
        return [Port("obs", self.obs)]

    def get_outputs(self):
        return [Port("actions", self.act)]

    def get_modelmeta(self):
        return Meta(self.meta)

    def run(self, names, feeds):
        x = feeds["obs"]
        self.seen.append(x)
        out = self.out if self.out is not None else np.arange(self.act) / 100
        return [np.asarray(out, dtype=np.float32).reshape(1, -1)]


class Policy:
    """The parts of microduck_rl's PolicyInference the runner touches."""

    def __init__(self, session):
        self.ort_session = session
        self.use_projected_gravity = True
        self.last_action = np.zeros(14, dtype=np.float32)
        self.command = np.arange(13, dtype=np.float32)
        self.action_scale = 1.0
        self.legacy_calls = 0

    def get_base_ang_vel(self):
        return np.zeros(3)

    def get_projected_gravity(self):
        return np.array([0, 0, -1.0])

    def get_joint_pos_relative(self):
        return np.full(14, 0.5)

    def get_joint_vel(self):
        return np.full(14, 0.25)

    def get_observations(self):
        return np.zeros(61, dtype=np.float32)

    def infer(self):
        self.legacy_calls += 1
        return np.zeros(14, dtype=np.float32)


def install(session, opening=0.0):
    box = {"opening": opening}
    p = Policy(session)
    t = obs65.TwoLayouts(p, lambda: box["opening"],
                         lambda v: box.__setitem__("opening", v), 0.02)
    return p, t, box


def test_a_legacy_network_runs_the_legacy_path_untouched():
    p, _, _ = install(Session(61, 14))
    a = p.infer()
    assert p.legacy_calls == 1 and a.shape == (14,)


def test_a_mouth_network_sees_65_and_the_sim_gets_14():
    s = Session(65, 15)
    p, t, box = install(s, opening=1.0)
    a = p.infer()
    assert s.seen[0].shape == (1, 65)
    assert a.shape == (14,) and p.last_action.shape == (14,)
    # action 9 (the mouth) is held for the next observation, not actuated
    assert t.mouth_last_action == pytest.approx(0.09)
    assert list(a) == pytest.approx(list(obs65.without_mouth(np.arange(15) / 100)))
    o = s.seen[0][0]
    assert o[64] == pytest.approx(math.radians(30))       # mouth command
    assert o[15] == pytest.approx(math.radians(30))       # mouth position
    p.infer()
    o2 = s.seen[1][0]
    assert o2[45] == pytest.approx(0.09)                  # previous mouth action
    assert box["opening"] == 1.0                          # robot owns the mouth


def test_the_mouth_velocity_is_its_rate_per_tick():
    s = Session(65, 15)
    p, _, box = install(s, opening=0.0)
    p.infer()
    box["opening"] = 1.0
    p.infer()
    dv = (obs65.mouth_target(1.0) - obs65.mouth_target(0.0)) / 0.02
    assert s.seen[1][0][30] == pytest.approx(dv, rel=1e-4)


def test_a_policy_owned_mouth_sets_the_opening():
    s = Session(65, 15, meta={"mouth": "policy"},
                out=[0] * 9 + [math.radians(30)] + [0] * 5)
    p, _, box = install(s, opening=0.0)
    p.infer()
    assert box["opening"] == pytest.approx(1.0)


def test_switching_layouts_mid_run():
    legacy, mouth = Session(61, 14), Session(65, 15)
    p, t, _ = install(legacy)
    p.infer()
    p.ort_session = mouth
    p.infer()
    p.ort_session = legacy
    p.infer()
    assert p.legacy_calls == 2 and len(mouth.seen) == 1
    assert t.mouth_last_action == 0.0


def test_a_mouth_width_with_the_wrong_outputs_is_an_error():
    p, _, _ = install(Session(65, 14))
    with pytest.raises(ValueError):
        p.infer()
