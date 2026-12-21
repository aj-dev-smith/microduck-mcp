"""Both policy layouts, legacy 61 -> 14 and mouth-v1 65 -> 15, side by side.

Three layers: the layout itself, checked index by index against upstream
duck-control/src/obs.rs's table; PolicyIO against a fake runner in both of
its views (legs: 14 joints, mouth: 15); and PolicyIO against microduck_rl's
real runner, field for field, on whichever clone MICRODUCK_RL_REPO names
(sim-era bf19b34: legs view only; current: both views, crossed).
"""

import math
import os
import sys

import numpy as np
import pytest

from microduck_mcp.sim import layouts
from microduck_mcp.sim.layouts import (
    LEGACY,
    MOUTH_V1,
    JointMouth,
    MouthObs,
    PlateMouth,
    PolicyIO,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "train"))
from fakebox import onnx_bytes  # noqa: E402


def pieces():
    return dict(
        gyro=[1, 2, 3], gravity=[4, 5, 6],
        joint_pos14=np.arange(100, 114), joint_vel14=np.arange(200, 214),
        last_action14=np.arange(300, 314), command13=np.arange(400, 413))


MOUTH = MouthObs(pos=-1.0, vel=-2.0, last_action=-3.0, command=-4.0)


# ── the layouts ─────────────────────────────────────────────────────────────

def test_the_mouth_layout_matches_obs_rs():
    o = layouts.build_observation(MOUTH_V1, **pieces(), mouth=MOUTH)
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


def test_the_legacy_layout_has_no_mouth_anywhere():
    o = layouts.build_observation(LEGACY, **pieces(), mouth=MOUTH)
    assert o.shape == (61,)
    assert list(o[6:20]) == list(range(100, 114))
    assert list(o[20:34]) == list(range(200, 214))
    assert list(o[34:48]) == list(range(300, 314))
    assert list(o[48:61]) == list(range(400, 413))
    assert -1.0 not in o and -4.0 not in o


def test_the_blocks_must_have_their_widths():
    p = pieces()
    p["command13"] = np.zeros(3)
    with pytest.raises(ValueError, match="command block"):
        layouts.build_observation(LEGACY, **p)
    p = pieces()
    p["joint_pos14"] = np.zeros(15)
    with pytest.raises(ValueError, match="14 wide"):
        layouts.build_observation(MOUTH_V1, **p, mouth=MOUTH)
    with pytest.raises(ValueError, match="mouth's state"):
        layouts.build_observation(MOUTH_V1, **pieces())


def test_mouth_command_and_target_follow_model_rs():
    assert layouts.mouth_target(0.0) == pytest.approx(math.radians(-5))
    assert layouts.mouth_target(1.0) == pytest.approx(math.radians(30))
    assert layouts.mouth_target(0.5) == pytest.approx(math.radians(12.5))
    assert layouts.mouth_target(7.0) == layouts.mouth_target(1.0)
    assert layouts.mouth_target(-1.0) == layouts.mouth_target(0.0)
    assert layouts.mouth_target(float("nan")) == layouts.mouth_target(0.0)
    assert layouts.mouth_target(1.0, -0.1, 0.4) == pytest.approx(0.4)
    assert layouts.mouth_command(1.0) == pytest.approx(math.radians(30))
    assert layouts.mouth_command(float("nan")) == pytest.approx(math.radians(-5))
    assert layouts.opening_for(layouts.mouth_target(0.4)) == pytest.approx(0.4)


def test_families_are_both_widths_together():
    assert layouts.family_of(61, 14) is LEGACY
    assert layouts.family_of(65, 15) is MOUTH_V1
    assert layouts.family_of(65) is MOUTH_V1
    for obs, act in ((61, 15), (65, 14), (51, 14), (64, 15)):
        with pytest.raises(ValueError, match="no policy family"):
            layouts.family_of(obs, act)
    assert layouts.WIDTHS == [61, 65]


def test_with_and_without_mouth_are_inverses_at_any_slot():
    v = np.arange(14, dtype=np.float32)
    for at in (9, 0, 14):
        w = layouts.with_mouth(v, 99.0, at)
        assert len(w) == 15 and w[at] == 99.0
        assert list(layouts.without_mouth(w, at)) == list(v)


# ── fakes of microduck_rl's runner and an ONNX session ───────────────────────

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


class Runner:
    """The parts of microduck_rl's PolicyInference that PolicyIO touches, in
    the legs view (14) or the mouth view (15, the mouth at `mouth_slot`)."""

    def __init__(self, session, n=14):
        self.ort_session = session
        self.n_joints = n
        self.mouth_in_policy = n == 15
        self.mouth_slot = 9 if n == 15 else None
        self.use_projected_gravity = True
        self.last_action = np.zeros(n, dtype=np.float32)
        self.command = np.arange(13, dtype=np.float32)
        self.action_scale = 1.0
        self.native_calls = 0
        self.jp = np.full(n, 0.5, dtype=np.float32)
        self.jv = np.full(n, 0.25, dtype=np.float32)

    def get_base_ang_vel(self):
        return np.array([0.1, 0.2, 0.3])

    def get_projected_gravity(self):
        return np.array([0, 0, -1.0])

    def get_joint_pos_relative(self):
        return self.jp

    def get_joint_vel(self):
        return self.jv

    def get_observations(self):
        return np.concatenate([self.get_base_ang_vel(), self.get_projected_gravity(),
                               self.jp, self.jv, self.last_action,
                               self.command]).astype(np.float32)

    def infer(self):
        self.native_calls += 1
        return np.zeros(self.n_joints, dtype=np.float32)


def install(session, opening=0.0, n=14):
    box = {"opening": opening}
    r = Runner(session, n)
    io = PolicyIO(r, PlateMouth(lambda: box["opening"], 0.02))
    return r, io, box


HOLD_OPEN = layouts.mouth_target(1.0)       # the robot-owned mouth's action, open


# ── the legs view (sim-era runner; current runner on a legacy first network) ──

def test_a_legacy_network_gets_exactly_the_runners_61():
    s = Session(61, 14)
    r, io, _ = install(s)
    r.last_action[:] = np.arange(14) / 7
    want = r.get_observations()
    a = r.infer()
    assert r.native_calls == 0                    # PolicyIO built it, not the runner
    np.testing.assert_array_equal(s.seen[0][0], want)
    assert a.shape == (14,) and io.view == "legs"
    assert io.last_family is LEGACY


def test_a_mouth_network_sees_65_and_the_sim_gets_14():
    s = Session(65, 15)
    r, io, box = install(s, opening=1.0)
    a = r.infer()
    assert s.seen[0].shape == (1, 65)
    assert a.shape == (14,) and r.last_action.shape == (14,)
    assert list(a) == pytest.approx(list(layouts.without_mouth(np.arange(15) / 100)))
    o = s.seen[0][0]
    assert o[64] == pytest.approx(math.radians(30))       # mouth command
    assert o[15] == pytest.approx(math.radians(30))       # mouth position
    assert o[45] == 0.0                                    # no previous action yet
    # Robot-owned (no metadata): action 9 is replaced by the action that puts
    # the servo on the command, and that is the next tick's previous mouth
    # action (upstream daemon; infer_policy 291e7b8 rehearses the same).
    assert io.mouth_last_action == pytest.approx(HOLD_OPEN)
    r.infer()
    assert s.seen[1][0][45] == pytest.approx(HOLD_OPEN)
    assert box["opening"] == 1.0


def test_the_hold_uses_the_scale_this_tick_runs_at():
    s = Session(65, 15)
    r, io, _ = install(s, opening=1.0)
    r.action_scale = 0.9
    r.infer()
    assert io.mouth_last_action == pytest.approx(HOLD_OPEN / 0.9)


def test_the_plate_mouths_velocity_is_its_rate_per_tick():
    s = Session(65, 15)
    r, _, box = install(s, opening=0.0)
    r.infer()
    box["opening"] = 1.0
    r.infer()
    dv = (layouts.mouth_target(1.0) - layouts.mouth_target(0.0)) / 0.02
    assert s.seen[1][0][30] == pytest.approx(dv, rel=1e-4)


def test_a_policy_owned_mouth_drives_the_plate_not_the_command():
    s = Session(65, 15, meta={"mouth": "policy"},
                out=[0] * 9 + [math.radians(30)] + [0] * 5)
    r, io, box = install(s, opening=0.0)
    r.infer()
    assert io.mouth.shown_opening() == pytest.approx(1.0)
    assert io.mouth_last_action == pytest.approx(math.radians(30))
    assert box["opening"] == 0.0                       # the intent is the sim's
    r.infer()
    o = s.seen[1][0]
    assert o[15] == pytest.approx(math.radians(30))    # where the mouth is
    assert o[64] == pytest.approx(math.radians(-5))    # what it was asked


def test_switching_layouts_mid_run():
    legacy, mouth = Session(61, 14), Session(65, 15)
    r, io, _ = install(legacy)
    r.infer()
    r.ort_session = mouth
    r.infer()
    assert io.last_family is MOUTH_V1
    r.ort_session = legacy
    r.infer()
    assert len(legacy.seen) == 2 and len(mouth.seen) == 1
    assert legacy.seen[1].shape == (1, 61) and io.last_family is LEGACY
    # a legacy tick leaves the robot's hold as the mouth's previous action
    assert io.mouth_last_action == pytest.approx(layouts.mouth_target(0.0))


def test_reset_forgets_the_mouths_history():
    s = Session(65, 15, meta={"mouth": "policy"}, out=[0.3] * 15)
    r, io, _ = install(s)
    r.infer()
    io.reset()
    assert io.mouth_last_action == 0.0 and io.last_family is None
    assert io.mouth.driven is None


def test_a_mouth_width_with_the_wrong_outputs_is_an_error():
    r, _, _ = install(Session(65, 14))
    with pytest.raises(ValueError, match="no policy family"):
        r.infer()


def test_an_unknown_mouth_owner_is_refused():
    with pytest.raises(ValueError, match="daemon refuses"):
        layouts.check_session(Session(65, 15, meta={"mouth": "both"}))
    assert layouts.check_session(Session(65, 15, meta={"mouth": "policy"})) is MOUTH_V1
    # a legacy network has no mouth to own
    assert layouts.check_session(Session(61, 14, meta={"mouth": "both"})) is LEGACY


# ── the mouth view (current runner on a mouth-v1 first network) ───────────────

def mouth_view(session, opening=0.0):
    box = {"opening": opening}
    r = Runner(session, n=15)
    r.jp[9], r.jv[9] = 0.2, 0.7               # the beak, a real joint
    io = PolicyIO(r, PlateMouth(lambda: box["opening"], 0.02))
    return r, io


def test_a_mouth_network_in_the_mouth_view_is_the_runners_own_layout():
    s = Session(65, 15)
    r, io = mouth_view(s, opening=1.0)
    r.last_action[:] = np.arange(15) / 10
    native = np.concatenate([r.get_observations(), [math.radians(30)]])
    a = r.infer()
    o = s.seen[0][0]
    np.testing.assert_allclose(o, native, rtol=0, atol=1e-7)
    assert a.shape == (15,) and io.view == "mouth"
    assert a[9] == pytest.approx(HOLD_OPEN)            # robot-owned mouth


def test_a_legacy_network_in_the_mouth_view_holds_the_mouth():
    s = Session(61, 14)
    r, io = mouth_view(s, opening=1.0)
    r.last_action[:] = np.arange(15) / 10
    a = r.infer()
    o = s.seen[0][0]
    assert o.shape == (61,)
    np.testing.assert_allclose(o[6:20], layouts.without_mouth(r.jp))
    np.testing.assert_allclose(o[34:48], layouts.without_mouth(np.arange(15) / 10))
    assert a.shape == (15,)
    np.testing.assert_allclose(layouts.without_mouth(a), np.arange(14) / 100)
    assert a[9] == pytest.approx(HOLD_OPEN)            # the mouth holds the command
    np.testing.assert_array_equal(r.last_action, a)


def test_a_runner_of_another_width_is_refused():
    with pytest.raises(ValueError, match="drives 13 joints"):
        PolicyIO(Runner(Session(61, 14), n=13), PlateMouth(lambda: 0.0, 0.02))


# ── JointMouth: a servoed beak ───────────────────────────────────────────────

class Data:
    def __init__(self):
        self.qpos = np.zeros(4)
        self.qvel = np.zeros(4)


def test_a_joint_mouth_reads_the_joint_and_drives_the_held_target():
    d = Data()
    d.qpos[2], d.qvel[1] = 0.3, -1.5
    r = Runner(Session(65, 15))
    r.mouth_target = 0.0
    m = JointMouth(d, 2, 1, lambda: 0.25, r)
    assert m.state() == (pytest.approx(0.3), pytest.approx(-1.5))
    assert m.command() == 0.25
    m.drive(9.0)
    assert r.mouth_target == pytest.approx(layouts.MOUTH_OPEN)
    m.drive(None)                                      # robot-owned: untouched
    assert r.mouth_target == pytest.approx(layouts.MOUTH_OPEN)
    assert m.shown_opening() == pytest.approx(layouts.opening_for(0.3))


def test_a_joint_mouth_feeds_the_65_wide_observation():
    d = Data()
    d.qpos[2], d.qvel[1] = 0.3, -1.5
    s = Session(65, 15)
    r = Runner(s)
    io = PolicyIO(r, JointMouth(d, 2, 1, lambda: 0.25, r))
    r.infer()
    o = s.seen[0][0]
    assert o[15] == pytest.approx(0.3) and o[30] == pytest.approx(-1.5)
    assert o[64] == pytest.approx(0.25)
    assert io.mouth_last_action == pytest.approx(0.25)


# ── against microduck_rl's real runner ───────────────────────────────────────

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RL_REPO = os.environ.get("MICRODUCK_RL_REPO",
                         os.path.join(REPO, os.pardir, "microduck_rl"))
SCENE = os.path.join(RL_REPO, "src/mjlab_microduck/robot/microduck/scene.xml")
needs_clone = pytest.mark.skipif(
    not os.path.isfile(os.path.join(RL_REPO, "scripts", "infer_policy.py"))
    or not os.path.isfile(SCENE),
    reason=f"no microduck_rl clone at {RL_REPO}")


@pytest.fixture(scope="module")
def rl():
    from microduck_mcp.sim.model import (
        infer_policy_api,
        load_infer_policy_module,
    )
    ip = load_infer_policy_module(RL_REPO)
    return ip, infer_policy_api(ip)


def onnx(tmp_path, obs, act, name, meta=None):
    f = tmp_path / name
    f.write_bytes(onnx_bytes(obs, act, meta))
    return str(f)


def scrambled(model, seed=0):
    """MjData with every joint somewhere and moving, sensors computed."""
    import mujoco
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[:] = model.qpos0
    data.qpos[0:3] = [0.0, 0.0, 0.12]
    q = rng.normal(size=4)
    data.qpos[3:7] = q / np.linalg.norm(q)
    data.qpos[7:] += rng.uniform(-0.3, 0.3, size=model.nq - 7)
    data.qvel[:] = rng.uniform(-2, 2, size=model.nv)
    mujoco.mj_forward(model, data)
    return data


def runner(ip, model, data, walking):
    r = ip.PolicyInference(model, data, walking_onnx_path=walking,
                           new_cmd_obs=True, use_projected_gravity=True)
    r.set_vel_cmd(0.12, -0.05, 0.4)
    r.head_offset[:] = [0.1, -0.2, 0.3, 0.05]
    r.body_cmd[:] = [0.01, -0.01, 0.02, 0.1, -0.1, 0.05]
    r._update_command()
    return r


@needs_clone
def test_legs_view_legacy_obs_is_the_runners_own(rl, tmp_path):
    import mujoco
    ip, _ = rl
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = scrambled(model)
    r = runner(ip, model, data, onnx(tmp_path, 61, 14, "walk61.onnx"))
    r.last_action = np.linspace(-1, 1, r.n_joints).astype(np.float32)
    native_infer = r.infer
    io = PolicyIO(r, PlateMouth(lambda: 0.0, 0.02))
    assert io.view == "legs"
    np.testing.assert_array_equal(io.observation(LEGACY), r.get_observations())
    expected = native_infer()
    r.last_action = np.linspace(-1, 1, r.n_joints).astype(np.float32)
    np.testing.assert_allclose(r.infer(), expected, rtol=0, atol=1e-6)


@needs_clone
def test_both_views_build_both_layouts_alike(rl, tmp_path):
    """On a current clone: the legs-view runner (built on a 61-wide network)
    and the mouth-view runner (built on a 65-wide one), reading one body,
    agree with each other's native observations through PolicyIO, and the
    mouth view's actions equal the runner's own robot-owned inference."""
    import mujoco
    ip, api = rl
    if not api.mouth:
        pytest.skip("a sim-era clone has no mouth joint: legs view only")
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = scrambled(model, seed=3)
    legs = runner(ip, model, data, onnx(tmp_path, 61, 14, "walk61.onnx"))
    mouth = runner(ip, model, data, onnx(tmp_path, 65, 15, "walk65.onnx",
                                         {"mouth": "robot"}))
    assert legs.n_joints == 14 and mouth.n_joints == 15
    target = layouts.mouth_target(0.6)
    for r in (legs, mouth):
        r.set_mouth(target)
        r.action_scale = 0.9
    mouth.last_action = np.linspace(-1, 1, 15).astype(np.float32)
    legs.last_action = layouts.without_mouth(mouth.last_action, mouth.mouth_slot)
    mj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mouth")
    native_mouth_infer = mouth.infer
    io_legs = PolicyIO(legs, JointMouth(data, model.jnt_qposadr[mj],
                                        model.jnt_dofadr[mj], lambda: target, legs))
    io_legs.mouth_last_action = float(mouth.last_action[mouth.mouth_slot])
    io_mouth = PolicyIO(mouth, JointMouth(data, model.jnt_qposadr[mj],
                                          model.jnt_dofadr[mj], lambda: target, mouth))
    assert (io_legs.view, io_mouth.view) == ("legs", "mouth")
    want61, want65 = legs.get_observations(), mouth.get_observations()
    assert want65.shape == (65,)
    for io in (io_legs, io_mouth):
        np.testing.assert_allclose(io.observation(LEGACY), want61, rtol=0, atol=1e-7)
        np.testing.assert_allclose(io.observation(MOUTH_V1), want65, rtol=0, atol=1e-7)
    expected = native_mouth_infer()
    mouth.last_action = np.linspace(-1, 1, 15).astype(np.float32)
    got = mouth.infer()
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)
    assert got[mouth.mouth_slot] == pytest.approx(target / 0.9)
