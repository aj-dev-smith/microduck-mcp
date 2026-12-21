"""The sim on a current microduck_rl: API detection, policy families, the
mouth slot, BAM stepping — all against fakes, no microduck_rl clone needed.

microduck_rl's runner (scripts/infer_policy.py) comes in two generations the
sim drives: sim-era (bf19b34, position servos, 61-wide only) and current
(BAM's XL330 model, training's command delay, the 65-wide mouth family).
These pin how the sim tells them apart and what it does differently.
"""

import math
import os
import sys
import types

import mujoco
import numpy as np
import pytest

from microduck_mcp.sim import model as sm
from microduck_mcp.sim.layouts import LEGACY, MOUTH_V1, mouth_target
from microduck_mcp.sim.model import (
    InferPolicyApi,
    infer_policy_api,
    load_model_with_mouth,
    local_scene_xml,
    robot_xml_rel,
)
from microduck_mcp.sim.server import (
    BEHAVIOR_DURATIONS,
    DECIMATION,
    DuckSim,
    RobotTuning,
    resolve_actuator,
    resolve_gears,
)

# ── fakes of the two infer_policy.py generations ─────────────────────────────


def sim_era_module():
    mod = types.ModuleType("infer_policy")

    class PolicyInference:
        def __init__(self, model, data, walking_onnx_path=None, action_scale=1.0,
                     delay_min_lag=0, delay_max_lag=0, new_cmd_obs=False):
            pass

    mod.PolicyInference = PolicyInference
    return mod


def current_module(command_delay=True, mouth=True, per_joint=True):
    mod = types.ModuleType("infer_policy")

    class PolicyInference:
        def __init__(self, model, data, walking_onnx_path=None, action_scale=1.0,
                     bam_ctrl=None, delay_min_lag=0, delay_max_lag=0,
                     mouth_owner=None):
            pass

    if mouth:
        PolicyInference.set_mouth = lambda self, value: None
    mod.PolicyInference = PolicyInference
    mod.load_bam_model = lambda kp_fw, vin, max_current: None
    if per_joint:
        def load_mujoco_with_bam(xml_path, bam_model, timestep, vin_drop_gain,
                                 vin_min, per_joint_motors=()):
            pass
    else:
        def load_mujoco_with_bam(xml_path, bam_model, timestep, vin_drop_gain,
                                 vin_min):
            pass
    mod.load_mujoco_with_bam = load_mujoco_with_bam
    if command_delay:
        mod.BamCommandDelay = type("BamCommandDelay", (), {})
    return mod


# ── API generation ───────────────────────────────────────────────────────────


def test_sim_era_runner_is_detected():
    api = infer_policy_api(sim_era_module())
    assert api == InferPolicyApi()
    assert api.name == "sim-era"


def test_current_runner_is_detected():
    api = infer_policy_api(current_module())
    assert api == InferPolicyApi(bam=True, command_delay=True, mouth=True,
                                 per_joint_motors=True)
    assert api.name == "current"


def test_in_between_clone_gets_exactly_what_it_has():
    # efddced..154fd6a: BAM, but no command delay, no mouth, one servo model.
    api = infer_policy_api(current_module(command_delay=False, mouth=False,
                                          per_joint=False))
    assert api.bam and not api.command_delay
    assert not api.mouth and not api.per_joint_motors


def test_loaders_without_the_policy_hook_are_not_bam():
    # A module with BAM helpers but a PolicyInference that cannot take them.
    mod = sim_era_module()
    mod.load_bam_model = current_module().load_bam_model
    mod.load_mujoco_with_bam = current_module().load_mujoco_with_bam
    assert not infer_policy_api(mod).bam


def test_rl_src_goes_on_sys_path_once(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts" / "infer_policy.py").write_text("X = 1\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for _ in range(2):
        assert sm.load_infer_policy_module(str(tmp_path)).X == 1
    assert sys.path.count(str(tmp_path / "src")) == 1


# ── which actuator, which gears ──────────────────────────────────────────────

CURRENT = InferPolicyApi(bam=True, command_delay=True, mouth=True,
                         per_joint_motors=True)


def test_auto_takes_bam_only_when_both_halves_are_there(capsys):
    assert resolve_actuator("auto", CURRENT, True) == "bam"
    assert resolve_actuator("auto", InferPolicyApi(), True) == "position"
    assert resolve_actuator("auto", InferPolicyApi(), False) == "position"
    assert capsys.readouterr().out == ""
    assert resolve_actuator("auto", CURRENT, False) == "position"
    assert "NOT the actuator" in capsys.readouterr().out


def test_bam_on_request_refuses_what_cannot_be_had():
    with pytest.raises(ValueError, match="sim-era"):
        resolve_actuator("bam", InferPolicyApi(), True)
    with pytest.raises(ValueError, match="sim-bam"):
        resolve_actuator("bam", CURRENT, False)
    assert resolve_actuator("bam", CURRENT, True) == "bam"
    assert resolve_actuator("position", CURRENT, True) == "position"
    with pytest.raises(ValueError):
        resolve_actuator("servo", CURRENT, True)


def test_gears_follow_the_families_unless_told():
    assert resolve_gears("auto", {"mouth-v1"}) == "metal"
    assert resolve_gears("auto", {"legacy"}) == "plastic"
    assert resolve_gears("auto", set()) == "plastic"
    assert resolve_gears("auto", None) == "plastic"
    assert resolve_gears("auto", "mouth-v1") == "metal"      # one name is fine
    # one robot, one gearing: any 65-wide network makes it metal
    assert resolve_gears("auto", {"legacy", "mouth-v1"}) == "metal"
    assert resolve_gears("metal", {"legacy"}) == "metal"
    assert resolve_gears("plastic", {"mouth-v1"}) == "plastic"


# ── policy families at boot: side by side, one runner ────────────────────────
# (the layouts themselves, and the families by shape: tests/sim/test_layouts.py)


def test_the_runner_is_built_on_the_first_driving_roles_family():
    fams = {"walking": MOUTH_V1, "standing": LEGACY, "kick_left": LEGACY}
    paths = dict.fromkeys(fams, "x")
    assert DuckSim._base_family(paths, fams) is MOUTH_V1
    del paths["walking"], fams["walking"]
    assert DuckSim._base_family(paths, fams) is LEGACY
    assert DuckSim._base_family({"sitstand": "x"}, {"sitstand": MOUTH_V1}) is MOUTH_V1
    # no driving role: the runner refuses that itself
    assert DuckSim._base_family({"roulade": "x"}, {"roulade": LEGACY}) is None


def test_read_policies_takes_a_mixed_directory_and_names_a_bad_file(monkeypatch, tmp_path):
    shapes = {"stand.onnx": (61, 14), "walk.onnx": (65, 15), "odd.onnx": (51, 14)}
    mod = types.ModuleType("onnxruntime")
    mod.InferenceSession = lambda path: Session(*shapes[os.path.basename(path)])
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    sim = object.__new__(DuckSim)
    sessions, fams = sim._read_policies({"standing": "/p/stand.onnx",
                                         "walking": "/p/walk.onnx"})
    assert fams == {"standing": LEGACY, "walking": MOUTH_V1}
    assert set(sessions) == {"standing", "walking"}
    with pytest.raises(ValueError, match=r"/p/odd.onnx: 51 -> 14 is no policy family"):
        sim._read_policies({"roulade": "/p/odd.onnx"})


def test_a_behaviour_bound_late_gets_the_runners_auto_return():
    sim = object.__new__(DuckSim)
    sim.policy = types.SimpleNamespace(behavior_sessions={}, behavior_durations={},
                                       sit_session=None, is_sitstand=False)
    sess = Session(65, 15)
    sim._bind_session("roulade", sess)
    assert sim.policy.behavior_sessions["roulade"] is sess
    assert sim.policy.behavior_durations["roulade"] == BEHAVIOR_DURATIONS["roulade"]
    sim._bind_session("sitstand", sess)
    assert sim.policy.sit_session is sess and sim.policy.is_sitstand
    # a duration the runner already had is kept
    sim.policy.behavior_durations["kick_left"] = 9.0
    sim._bind_session("kick_left", sess)
    assert sim.policy.behavior_durations["kick_left"] == 9.0


# ── RobotTuning with a 15-joint (mouth-v1) policy ────────────────────────────


class MouthPolicy:
    """The parts of a current PolicyInference that RobotTuning touches."""

    def __init__(self):
        self.current_policy = "walking"
        self.default_pose = np.zeros(15)
        self.mouth_in_policy = True
        self.mouth_slot = 9
        self.action_scale = 1.0
        self.written = []

    def set_position_targets(self, targets):
        self.written.append(np.array(targets))


def test_targets_go_through_the_runner_when_it_has_a_writer():
    p = MouthPolicy()
    ctrl = np.full(15, -7.0)
    t = RobotTuning(p, ctrl)
    t.apply(np.ones(15))
    np.testing.assert_allclose(p.written[-1], 0.9)
    np.testing.assert_allclose(ctrl, -7.0)  # never written directly


def test_the_mouth_is_not_low_passed():
    p = MouthPolicy()
    p.current_policy = "standing"
    t = RobotTuning(p)
    t.apply(np.zeros(15))
    t.apply(np.ones(15))
    out = p.written[-1]
    assert out[9] == pytest.approx(1.0)
    np.testing.assert_allclose(out[5:9], 0.5)
    legs = [i for i in range(15) if not 5 <= i <= 9]
    np.testing.assert_allclose(out[legs], 0.7)


def test_a_legacy_policy_has_no_mouth_index():
    p = MouthPolicy()
    p.mouth_in_policy = False
    assert RobotTuning(p).mouth_index() is None
    assert RobotTuning(types.SimpleNamespace()).mouth_index() is None


def test_prepare_hands_the_runner_this_ticks_scale():
    # The runner rewrites a robot-owned mouth action as
    # (command - home) / action_scale; with the scale apply() uses, the
    # target lands exactly on the command.
    p = MouthPolicy()
    t = RobotTuning(p)
    t.prepare()
    assert p.action_scale == pytest.approx(0.9)
    command = 0.3
    action = np.zeros(15)
    action[9] = (command - p.default_pose[9]) / p.action_scale
    t.apply(action)
    assert p.written[-1][9] == pytest.approx(command)
    p.current_policy = "standing"
    t.prepare()
    assert p.action_scale == 1.0


# ── the beak: a joint's target, fed before inference ─────────────────────────


class BeakPolicy:
    def __init__(self):
        self.mouth_cmd = None
        self.seen_at_infer = []
        self.default_pose = np.zeros(14)

    def set_mouth(self, value):
        self.mouth_cmd = value

    def infer(self):
        self.seen_at_infer.append(self.mouth_cmd)
        return np.zeros(14)

    def apply_action(self, action):
        pass


def bare_sim(policy, mouth_joint=True):
    sim = object.__new__(DuckSim)
    sim.policy = policy
    sim.mouth_joint = mouth_joint
    sim.mouth_opening = 0.0
    return sim


def test_the_opening_is_the_mouth_command_before_inference():
    p = BeakPolicy()
    sim = bare_sim(p)
    sim.mouth_opening = 1.0
    sim.policy_step()
    assert p.seen_at_infer == [pytest.approx(mouth_target(1.0))]
    sim.mouth_opening = 0.0
    sim.policy_step()
    assert p.seen_at_infer[-1] == pytest.approx(mouth_target(0.0))


def test_the_runners_own_mouth_range_wins():
    p = BeakPolicy()
    sim = bare_sim(p)
    sim._mouth_range = (-0.1, 0.4)
    sim.mouth_opening = 1.0
    sim._feed_mouth()
    assert p.mouth_cmd == pytest.approx(0.4)


def test_no_mouth_joint_no_mouth_command():
    p = BeakPolicy()
    sim = bare_sim(p, mouth_joint=False)
    sim.mouth_opening = 1.0
    sim.policy_step()
    assert p.seen_at_infer == [None]


# ── BAM stepping and the default pose ────────────────────────────────────────

TINY = """
<mujoco>
  <worldbody>
    <body name="b"><joint name="j" type="hinge"/><geom size="0.1" mass="1"/></body>
  </worldbody>
  <actuator><motor name="j" joint="j"/></actuator>
</mujoco>
"""


class Log:
    def __init__(self):
        self.calls = []


class FakeBam:
    def __init__(self, log):
        self.log = log
        self.q_target = np.zeros(1)

    def update(self):
        self.log.calls.append("update")

    def reset(self, qpos):
        self.log.calls.append(("reset", np.array(qpos)))


class FakeDelay:
    def __init__(self, log):
        self.log = log

    def apply(self, bam):
        self.log.calls.append("delay")

    def reset(self, target):
        self.log.calls.append(("delay_reset", np.array(target)))


def test_physics_step_ages_the_command_then_runs_the_servo_each_step():
    log = Log()
    sim = object.__new__(DuckSim)
    sim.model = mujoco.MjModel.from_xml_string(TINY)
    sim.data = mujoco.MjData(sim.model)
    sim.bam_ctrl = FakeBam(log)
    sim.policy = types.SimpleNamespace(bam_delay=FakeDelay(log))
    sim.physics_step()
    assert log.calls == ["delay", "update"] * DECIMATION
    assert sim.data.time == pytest.approx(DECIMATION * sim.model.opt.timestep)


def test_physics_step_without_bam_is_plain_mujoco():
    sim = object.__new__(DuckSim)
    sim.model = mujoco.MjModel.from_xml_string(TINY)
    sim.data = mujoco.MjData(sim.model)
    sim.policy = types.SimpleNamespace()
    sim.physics_step()
    assert sim.data.time == pytest.approx(DECIMATION * sim.model.opt.timestep)


class PosePolicy(BeakPolicy):
    def __init__(self):
        super().__init__()
        self.default_pose = np.array([0.5])
        self.targets = []

    def full_targets(self, t):
        return np.append(t, self.mouth_cmd)

    def set_position_targets(self, t):
        self.targets.append(np.array(t))


def test_default_pose_clears_bam_and_refills_the_delay():
    log = Log()
    p = PosePolicy()
    p.bam_delay = FakeDelay(log)
    sim = bare_sim(p)
    sim.data = types.SimpleNamespace(qpos=np.array([0.1, 0.2]))
    sim.bam_ctrl = FakeBam(log)
    sim._hold_default_pose()
    assert log.calls[0][0] == "reset"
    np.testing.assert_allclose(log.calls[0][1], [0.1, 0.2])
    assert log.calls[1][0] == "delay_reset"
    # The delay queue holds the full target, beak included (closed).
    np.testing.assert_allclose(log.calls[1][1], [0.5, mouth_target(0.0)])
    np.testing.assert_allclose(p.targets[-1], [0.5])


def test_default_pose_without_a_writer_is_the_ctrl_vector():
    p = types.SimpleNamespace(default_pose=np.array([0.3, 0.4]))
    sim = bare_sim(p, mouth_joint=False)
    sim.data = types.SimpleNamespace(ctrl=np.zeros(2))
    sim._hold_default_pose()
    np.testing.assert_allclose(sim.data.ctrl, [0.3, 0.4])


# ── swaps: either family in any role, anything else refused untouched ────────


class Shape:
    def __init__(self, dim):
        self.shape = [1, dim]


class Session:
    def __init__(self, obs, act):
        self.obs, self.act = obs, act

    def get_inputs(self):
        return [Shape(self.obs)]

    def get_outputs(self):
        return [Shape(self.act)]


def swap_server(monkeypatch, new_session, gears=None):
    srv = object.__new__(DuckSim)
    srv.policy = types.SimpleNamespace(
        walking_session=None, standing_session=Session(61, 14),
        sit_session=None, ground_pick_session=None, behavior_sessions={},
        is_sitstand=False, current_policy="standing")
    srv.policy_paths = {}
    srv.gears = gears
    mod = types.ModuleType("onnxruntime")
    mod.InferenceSession = lambda path: new_session
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    return srv


def test_a_mouth_network_goes_in_beside_legacy_ones(monkeypatch, tmp_path):
    f = tmp_path / "velstand.onnx"
    f.write_bytes(b"x")
    fresh = Session(65, 15)
    srv = swap_server(monkeypatch, fresh)
    out = srv._handle_policy({"action": "swap", "role": "walking", "path": str(f)})
    assert out["ok"], out
    assert out["family"] == "mouth-v1" and "warning" not in out
    assert srv.policy.walking_session is fresh
    listed = srv._handle_policy({"action": "list"})
    assert listed["families"] == ["legacy", "mouth-v1"]
    by_role = {s["role"]: s for s in listed["slots"]}
    assert by_role["walking"]["family"] == "mouth-v1"
    assert by_role["standing"]["family"] == "legacy"
    assert by_role["roulade"]["family"] is None


def test_an_unknown_shape_is_refused(monkeypatch, tmp_path):
    f = tmp_path / "odd.onnx"
    f.write_bytes(b"x")
    srv = swap_server(monkeypatch, Session(51, 14))
    out = srv._handle_policy({"action": "swap", "role": "walking", "path": str(f)})
    assert not out["ok"] and "no policy family" in out["error"]
    assert "incumbent untouched" in out["error"]
    assert srv.policy.walking_session is None  # empty slot stayed empty


def test_same_family_swaps_and_list_names_the_family(monkeypatch, tmp_path):
    f = tmp_path / "walk.onnx"
    f.write_bytes(b"x")
    srv = swap_server(monkeypatch, Session(61, 14))
    out = srv._handle_policy({"action": "swap", "role": "walking", "path": str(f)})
    assert out["ok"], out
    assert srv._handle_policy({"action": "list"})["families"] == ["legacy"]


def test_a_swap_off_the_sims_gears_says_so(monkeypatch, tmp_path):
    f = tmp_path / "walk.onnx"
    f.write_bytes(b"x")
    srv = swap_server(monkeypatch, Session(61, 14), gears="metal")
    out = srv._handle_policy({"action": "swap", "role": "walking", "path": str(f)})
    assert out["ok"] and "plastic" in out["warning"]


# ── scenes on a current clone ────────────────────────────────────────────────

ROBOT = """<mujoco model="r">
  <compiler angle="radian" meshdir="assets"/>
  <worldbody>
    <body name="trunk_base" pos="0 0 0.1"><freejoint name="trunk_base_freejoint"/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="head"><joint name="{j}" type="hinge"/><geom size="0.02"/></body>
    </body>
  </worldbody>
  <actuator><position name="{j}" joint="{j}"/></actuator>
</mujoco>
"""
BALL = """<mujoco><worldbody><body name="ball" pos="0.3 0 0.035">
  <freejoint name="ball_free"/><geom type="sphere" name="ball_geom" size="0.035"/>
</body></worldbody></mujoco>
"""


def fake_rl(tmp_path, groundcontact=True, joint="mouth"):
    d = tmp_path / "src/mjlab_microduck/robot/microduck"
    (d / "assets").mkdir(parents=True)
    (d / "robot_allcollisions.xml").write_text(ROBOT.format(j="neck_pitch"))
    if groundcontact:
        (d / "robot_groundcontact.xml").write_text(ROBOT.format(j=joint))
    (d / "ball.xml").write_text(BALL)
    return str(tmp_path)


def test_scenes_bind_to_the_newer_robot_name(tmp_path):
    rl = fake_rl(tmp_path)
    assert robot_xml_rel(rl).endswith("robot_groundcontact.xml")


def test_scenes_fall_back_to_the_sim_era_robot(tmp_path):
    rl = fake_rl(tmp_path, groundcontact=False)
    assert robot_xml_rel(rl).endswith("robot_allcollisions.xml")


def test_the_ball_fallback_compiles_on_the_clones_parts(tmp_path):
    rl = fake_rl(tmp_path)
    text, path = local_scene_xml("ball", rl)
    assert os.path.basename(path) == "scene_ball.xml"
    for token in ("@ROBOT_XML@", "@BALL_XML@", "@MESHDIR@"):
        assert token not in text
    m = mujoco.MjModel.from_xml_string(text)
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "mouth") >= 0


def test_a_real_mouth_joint_gets_no_plate(tmp_path):
    rl = fake_rl(tmp_path)
    text, path = local_scene_xml("ball", rl)
    m, plate = load_model_with_mouth(path, text)
    assert plate is False
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mouth_plate") < 0


# ── the head camera is aimed through the CAD's camera site ───────────────────

HEAD = """
<mujoco>
  <worldbody>
    <body name="head" pos="0 0 0.25" quat="{hq}">
      <geom size="0.02"/>
      <site name="head_camera" pos="{sp}" quat="{sq}"/>
      <camera name="head_camera" pos="{sp}" quat="0 0 -1 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def quat_between(head_q):
    """A site quat that makes the site frame world-identity under head_q."""
    inv = np.zeros(4)
    mujoco.mju_negQuat(inv, np.asarray(head_q, dtype=float))
    return inv


@pytest.mark.parametrize("head_q", [(1, 0, 0, 0), (0.5, 0.5, 0.5, -0.5),
                                    (0.7071068, 0, 0.7071068, 0)])
def test_head_camera_looks_forward_and_down_whatever_the_head_frame(head_q):
    sq = quat_between(head_q)
    xml = HEAD.format(hq=" ".join(map(str, head_q)), sp="0.01 0.02 0.03",
                      sq=" ".join(map(str, sq)))
    sim = object.__new__(DuckSim)
    sim.model = mujoco.MjModel.from_xml_string(xml)
    sim.data = mujoco.MjData(sim.model)
    cid = sim._setup_head_camera()
    mujoco.mj_forward(sim.model, sim.data)
    R = sim.data.cam_xmat[cid].reshape(3, 3)
    look = -R[:, 2]
    p = math.radians(20.0)
    np.testing.assert_allclose(look, [math.cos(p), 0.0, -math.sin(p)], atol=1e-6)
    np.testing.assert_allclose(R[:, 0], [0.0, -1.0, 0.0], atol=1e-6)  # level
    sid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "head_camera")
    np.testing.assert_allclose(sim.data.cam_xpos[cid] - sim.data.site_xpos[sid],
                               [0.012, 0.0, 0.0], atol=1e-6)
