"""Building the MuJoCo model the daemon runs.

Which scene (microduck_rl's own, or a template that ships with this repo and
is bound to the microduck_rl clone at load time), compiled with the beak's
visual geom moved onto a mocap body so `mouth` intents can open it — plus the
import of microduck_rl's infer_policy.py, whose PolicyInference the sim drives,
and what that import can do (`InferPolicyApi`): microduck_rl's runner has two
generations the sim speaks, told apart by what the module defines.
"""

import importlib.util
import inspect
import os
import sys
from dataclasses import dataclass

import mujoco
import numpy as np

from ..paths import CHECKOUT_ROOT, PACKAGE_DIR

SCENES = {
    "ball": "src/mjlab_microduck/robot/microduck/scene_ball.xml",
    "pitch": "src/mjlab_microduck/robot/microduck/scene_pitch.xml",
    "plain": "src/mjlab_microduck/robot/microduck/scene.xml",
}

# Scenes this repo can stand in for when the microduck_rl clone has none.
# microduck_rl's own scene_ball.xml went with the production-CAD export
# (fc22603, 2026-11); its runner still names it, so a current clone has a
# ball.xml and no scene to put it in. Same templating as LOCAL_SCENES.
FALLBACK_SCENES = {"ball": "scene_ball.xml"}

# Scenes that ship with THIS repo rather than microduck_rl. They are templates,
# not loadable MJCF: MuJoCo resolves <include> relative to the including file
# but `meshdir` relative to the MAIN file, so a scene living outside
# microduck_rl can reach the robot MJCF by no fixed relative path at all. The
# daemon is the only thing that knows where the clone is (--rl-repo), so it
# substitutes both absolute paths at load time — see local_scene_xml().
LOCAL_SCENES = {"desktop": "scene_desktop.xml"}
# The robot a scene of ours binds to: the model microduck_rl's own scene.xml
# includes. It changed name under us — "allcollisions" became
# "groundcontact" (8d5c18b) and "allcollisions" now names a heavier
# every-part-collides export — so the newer name wins when the clone has it.
ROBOT_XML_RELS = (
    "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml",
    "src/mjlab_microduck/robot/microduck/robot_allcollisions.xml",
)
ROBOT_XML_REL = ROBOT_XML_RELS[-1]  # the sim-era name, kept for callers

# Policy families, told apart by shape exactly as the robot does
# (upstream:duck-control/src/obs.rs `Family`): obs width -> (name, actions).
# Legacy skips the mouth on both sides; mouth-v1 makes it joint 9 and adds a
# one-wide mouth command at obs[64].
POLICY_FAMILIES = {61: ("legacy", 14), 65: ("mouth-v1", 15)}

# The beak's range, absolute joint angles from HOME (upstream:duck-control/
# src/model.rs MOUTH_CLOSED / MOUTH_OPEN, and infer_policy's own copy).
MOUTH_CLOSED_RAD = -0.0872664626
MOUTH_OPEN_RAD = 0.5235987756

# The mouth. The real robot has a mouth servo (one of the five neck/head/mouth
# XL330s) and a `robot.mouth` verb: opening 0 (closed) to 1 (open), sent as a
# continuous notification. The shipped MJCF has no mouth joint — the whole
# beak (`jaw` mesh, the yellow bill with the round pivot boss on its side) is
# fixed to the head body — so at load time the model is rebuilt with the
# beak's VISUAL geom (group 2) moved onto a mocap body, posed every tick from
# the head's own kinematics plus the commanded opening. Its collision twin
# (group 3) stays on the head, so physics is byte-identical to the stock
# model and no qpos/dof shifts under the walk policy. The pink soft-mouth
# interior stays on the head too — dropping the beak reveals it, BD-X style.
# Hinge placement was tuned against rendered frames: the beak pivots at the
# boss (rear-top, the visible hinge on the real robot) and swings down.
MOUTH_BODY = "jaw_soft"
MOUTH_MESH = "jaw"
MOUTH_HINGE_POS = (0.005, 0.0, -0.018)  # boss center, head body frame
MOUTH_HINGE_AXIS = (0.0, 1.0, 0.0)
MOUTH_MAX_RAD = 0.45


def load_infer_policy_module(rl_repo: str):
    """Import microduck_rl's scripts/infer_policy.py as a module.

    The clone's `src/` goes on sys.path too (once): the current runner's BAM
    path imports `mjlab_microduck.bam_servos`, a numpy-only module, at call
    time — microduck_rl runs it from its own installed package, which this
    process does not have (and should not: it drags in mjlab and torch).
    """
    path = os.path.join(rl_repo, "scripts", "infer_policy.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"infer_policy.py not found at {path} — pass --rl-repo pointing at a "
            "clone of https://github.com/pollen-robotics/microduck_rl"
        )
    src = os.path.join(os.path.abspath(rl_repo), "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.append(src)
    spec = importlib.util.spec_from_file_location("infer_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class InferPolicyApi:
    """What a loaded infer_policy.py can do, read off the module itself.

    `sim-era` is microduck_rl as the harness was built against (bf19b34,
    2026-08): MuJoCo position actuators, 61-wide policies only. `current`
    (from efddced on, 5cb94ac when this was written) drives the joints
    through BAM's voltage-controlled XL330 model; its later commits add the
    training command delay and the 65-wide mouth family, each detected on
    its own so an in-between clone gets exactly what it has.
    """

    bam: bool = False            # load_bam_model, load_mujoco_with_bam, PolicyInference(bam_ctrl=)
    command_delay: bool = False  # BamCommandDelay: training's 3-6 physics-step lag
    mouth: bool = False          # PolicyInference.set_mouth: the mouth actuator, 65-wide policies
    per_joint_motors: bool = False  # load_mujoco_with_bam(per_joint_motors=): metal gears

    @property
    def name(self) -> str:
        return "current" if self.bam else "sim-era"


def infer_policy_api(mod) -> InferPolicyApi:
    """Detect the infer_policy.py generation `mod` belongs to."""
    pi = getattr(mod, "PolicyInference", None)
    try:
        params = inspect.signature(pi.__init__).parameters if pi else {}
    except (TypeError, ValueError):
        params = {}
    loader = getattr(mod, "load_mujoco_with_bam", None)
    try:
        loader_params = inspect.signature(loader).parameters if loader else {}
    except (TypeError, ValueError):
        loader_params = {}
    bam = (callable(loader) and callable(getattr(mod, "load_bam_model", None))
           and "bam_ctrl" in params)
    return InferPolicyApi(
        bam=bam,
        command_delay=bam and callable(getattr(mod, "BamCommandDelay", None)),
        mouth=callable(getattr(pi, "set_mouth", None)),
        per_joint_motors=bam and "per_joint_motors" in loader_params,
    )


def bam_importable() -> bool:
    """Whether BAM (`pip install 'microduck-mcp[sim-bam]'`) is installed."""
    try:
        import bam.model  # noqa: F401
        import bam.mujoco  # noqa: F401
    except Exception:
        return False
    return True


def policy_family(obs_dim: int, act_dim: int | None = None) -> str:
    """The family a network's shape names, or ValueError for any other."""
    fam = POLICY_FAMILIES.get(int(obs_dim))
    if fam is None or (act_dim is not None and int(act_dim) != fam[1]):
        known = ", ".join(f"obs[1,{o}] -> actions[1,{a}] ({n})"
                          for o, (n, a) in POLICY_FAMILIES.items())
        raise ValueError(f"obs[1,{obs_dim}] -> actions[1,{act_dim}] is no "
                         f"policy family the sim runs ({known})")
    return fam[0]


def choose_policy_family(shapes: dict) -> str | None:
    """One family for a set of networks, {name: (obs_dim, act_dim)}.

    The robot hot-swaps networks of either family side by side; microduck_rl's
    runner, which the sim drives, builds one observation layout for all of
    them and refuses a mix (`loaded policies disagree on the action size`).
    So the sim picks the family the files themselves name and refuses a mix
    up front, saying which file is which, rather than at the first tick.
    None for an empty set.
    """
    fams = {}
    for name, (obs, act) in shapes.items():
        fams.setdefault(policy_family(obs, act), []).append(name)
    if len(fams) > 1:
        detail = "; ".join(f"{f}: {', '.join(sorted(n))}"
                           for f, n in sorted(fams.items()))
        raise ValueError(
            "policies of two families in one directory — the sim runs one "
            f"observation layout at a time ({detail})")
    return next(iter(fams), None)


def mouth_target(opening: float, closed: float = MOUTH_CLOSED_RAD,
                 open_: float = MOUTH_OPEN_RAD) -> float:
    """Joint angle for a mouth opening in [0, 1] (upstream mouth_target):
    0 is closed (-5 deg, the daemon's idle), 1 fully open (30 deg)."""
    o = float(np.clip(opening, 0.0, 1.0)) if np.isfinite(opening) else 0.0
    return closed + o * (open_ - closed)


def robot_xml_rel(rl_repo: str) -> str:
    """The robot MJCF a scene of ours binds to, relative to the clone."""
    root = os.path.abspath(os.path.expanduser(rl_repo))
    for rel in ROBOT_XML_RELS:
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return ROBOT_XML_REL


def local_scenes_dir() -> str:
    """Where this repo's `scenes/` lives.

    The same ladder `--emotes` walks, two rungs longer: an explicit env
    override, then the copy inside the installed package (pyproject
    force-includes `scenes/` as `microduck_mcp/scenes`, so a wheel is not a
    daemon that cannot open `--scene desktop`), then the checkout the package
    is running out of (so a dev daemon started from anywhere still finds the
    editable one), then the working directory.
    """
    env = os.environ.get("DUCK_SCENES")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    packaged = os.path.join(PACKAGE_DIR, "scenes")
    if os.path.isdir(packaged):
        return packaged
    repo = os.path.join(CHECKOUT_ROOT, "scenes")
    if os.path.isdir(repo):
        return repo
    return os.path.abspath("scenes")


# The stock STAND pose by joint name (microduck_rl scene.xml's STAND key, the
# STAND2 stance), and the mouth, on a robot that has one, at its home.
STAND_POSE = {
    "left_hip_yaw": 0.0, "left_hip_roll": -0.08726646259971647,
    "left_hip_pitch": -0.457924, "left_knee": -0.004940,
    "left_ankle": 0.452984,
    "neck_pitch": 0.3490658503988659, "head_pitch": 0.3490658503988659,
    "head_yaw": 0.0, "head_roll": 0.0, "mouth": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.08726646259971647,
    "right_hip_pitch": 0.457924, "right_knee": 0.004940,
    "right_ankle": -0.452984,
}


def stand_key(robot_xml: str) -> tuple[str, str]:
    """The STAND keyframe's joint qpos and ctrl for this robot MJCF, in its
    own joint and actuator order, as two space-separated strings."""
    m = mujoco.MjModel.from_xml_path(robot_xml)
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
              for j in range(m.njnt)
              if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    acts = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0]))
            for a in range(m.nu)]
    fmt = lambda names: " ".join(repr(STAND_POSE.get(n, 0.0)) for n in names)  # noqa: E731
    return fmt(joints), fmt(acts)


def local_scene_xml(name: str, rl_repo: str) -> tuple[str, str]:
    """Read one of LOCAL_SCENES (or FALLBACK_SCENES) and bind it to this
    microduck_rl clone.

    Returns (xml_text, template_path). The template names the robot MJCF and
    its mesh directory as @ROBOT_XML@ / @MESHDIR@ because neither can be
    reached relatively from outside microduck_rl: MuJoCo resolves an <include>
    against the including file but `meshdir` against the MAIN file, so a scene
    over here would need two different relative roots and gets neither.
    """
    fname = LOCAL_SCENES.get(name) or FALLBACK_SCENES[name]
    path = os.path.join(local_scenes_dir(), fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"scene template {fname!r} not found at {path} — set "
            "DUCK_SCENES to microduck-mcp's scenes/ directory")
    robot = os.path.join(os.path.abspath(os.path.expanduser(rl_repo)),
                         robot_xml_rel(rl_repo))
    if not os.path.isfile(robot):
        raise FileNotFoundError(
            f"robot MJCF not found at {robot} — pass --rl-repo pointing at a "
            "clone of https://github.com/pollen-robotics/microduck_rl")
    with open(path) as f:
        text = f.read()
    text = text.replace("@ROBOT_XML@", robot)
    text = text.replace("@BALL_XML@", os.path.join(os.path.dirname(robot), "ball.xml"))
    if "@STAND_QPOS@" in text or "@STAND_CTRL@" in text:
        qpos, ctrl = stand_key(robot)
        text = text.replace("@STAND_QPOS@", qpos).replace("@STAND_CTRL@", ctrl)
    text = text.replace("@MESHDIR@", os.path.join(os.path.dirname(robot), "assets"))
    return text, path


def load_model_with_mouth(xml_path: str, xml_text: str | None = None):
    """Compile the scene with the mouth plate moved onto a mocap body.

    Returns (model, mouth_ok). Any failure — an MJCF without the head body or
    plate mesh, an older mujoco without MjSpec — falls back to the stock model
    with the mouth disabled, never a broken sim.

    `xml_text` compiles an in-memory scene (a bound LOCAL_SCENES template)
    instead of a file; `xml_path` is then only what gets printed and blamed.
    """
    try:
        spec = (mujoco.MjSpec.from_string(xml_text) if xml_text is not None
                else mujoco.MjSpec.from_file(xml_path))
        if any(a.name == "mouth" for a in spec.actuators):
            # A current export: the beak is a real joint with a servo, driven
            # like the robot's (DuckSim.mouth_tick). No plate to fake.
            return spec.compile(), False
        plate = None
        for body in spec.bodies:
            if body.name == MOUTH_BODY:
                for geom in body.geoms:
                    # the beak has a visual/collision twin pair; take the
                    # visual (group 2) and leave the collision copy in place
                    if geom.meshname == MOUTH_MESH and geom.group == 2:
                        plate = geom
        if plate is None:
            raise ValueError(f"no visual {MOUTH_MESH} geom on body {MOUTH_BODY!r}")
        pos, quat, mat = plate.pos.copy(), plate.quat.copy(), plate.material
        spec.delete(plate)
        mouth = spec.worldbody.add_body(name="mouth_plate", mocap=True)
        mouth.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=MOUTH_MESH,
                       pos=pos, quat=quat, material=mat,
                       contype=0, conaffinity=0, group=2)
        return spec.compile(), True
    except Exception as e:
        print(f"note: mouth disabled ({e}) — loading stock model")
        if xml_text is not None:
            return mujoco.MjModel.from_xml_string(xml_text), False
        return mujoco.MjModel.from_xml_path(xml_path), False


def mouth_pose(head_pos, head_quat, opening: float):
    """World pose for the mouth plate's mocap body.

    The plate's home pose coincides with the head body; opening it is a hinge
    rotation about MOUTH_HINGE_AXIS at MOUTH_HINGE_POS (head frame), so
    opening=0 reproduces the stock model exactly.
    """
    theta = float(np.clip(opening, 0.0, 1.0)) * MOUTH_MAX_RAD
    qh = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qh, np.asarray(MOUTH_HINGE_AXIS, dtype=np.float64), theta)
    hinge = np.asarray(MOUTH_HINGE_POS, dtype=np.float64)
    swung = np.zeros(3)
    mujoco.mju_rotVecQuat(swung, hinge, qh)
    local = hinge - swung  # translation that keeps the hinge point fixed
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, np.asarray(head_quat, dtype=np.float64), qh)
    offset = np.zeros(3)
    mujoco.mju_rotVecQuat(offset, local, np.asarray(head_quat, dtype=np.float64))
    return np.asarray(head_pos, dtype=np.float64) + offset, quat
