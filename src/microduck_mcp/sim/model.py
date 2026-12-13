"""Building the MuJoCo model the daemon runs.

Which scene (microduck_rl's own, or a template that ships with this repo and
is bound to the microduck_rl clone at load time), compiled with the beak's
visual geom moved onto a mocap body so `mouth` intents can open it — plus the
import of microduck_rl's infer_policy.py, whose PolicyInference the sim drives.
"""

import importlib.util
import os

import mujoco
import numpy as np

from ..paths import CHECKOUT_ROOT, PACKAGE_DIR

SCENES = {
    "ball": "src/mjlab_microduck/robot/microduck/scene_ball.xml",
    "pitch": "src/mjlab_microduck/robot/microduck/scene_pitch.xml",
    "plain": "src/mjlab_microduck/robot/microduck/scene.xml",
}

# Scenes that ship with THIS repo rather than microduck_rl. They are templates,
# not loadable MJCF: MuJoCo resolves <include> relative to the including file
# but `meshdir` relative to the MAIN file, so a scene living outside
# microduck_rl can reach the robot MJCF by no fixed relative path at all. The
# daemon is the only thing that knows where the clone is (--rl-repo), so it
# substitutes both absolute paths at load time — see local_scene_xml().
LOCAL_SCENES = {"desktop": "scene_desktop.xml"}
ROBOT_XML_REL = "src/mjlab_microduck/robot/microduck/robot_allcollisions.xml"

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
    """Import microduck_rl's scripts/infer_policy.py as a module."""
    path = os.path.join(rl_repo, "scripts", "infer_policy.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"infer_policy.py not found at {path} — pass --rl-repo pointing at a "
            "clone of https://github.com/pollen-robotics/microduck_rl"
        )
    spec = importlib.util.spec_from_file_location("infer_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def local_scene_xml(name: str, rl_repo: str) -> tuple[str, str]:
    """Read one of LOCAL_SCENES and bind it to this microduck_rl clone.

    Returns (xml_text, template_path). The template names the robot MJCF and
    its mesh directory as @ROBOT_XML@ / @MESHDIR@ because neither can be
    reached relatively from outside microduck_rl: MuJoCo resolves an <include>
    against the including file but `meshdir` against the MAIN file, so a scene
    over here would need two different relative roots and gets neither.
    """
    path = os.path.join(local_scenes_dir(), LOCAL_SCENES[name])
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"scene template {LOCAL_SCENES[name]!r} not found at {path} — set "
            "DUCK_SCENES to microduck-mcp's scenes/ directory")
    robot = os.path.join(os.path.abspath(os.path.expanduser(rl_repo)),
                         ROBOT_XML_REL)
    if not os.path.isfile(robot):
        raise FileNotFoundError(
            f"robot MJCF not found at {robot} — pass --rl-repo pointing at a "
            "clone of https://github.com/pollen-robotics/microduck_rl")
    with open(path) as f:
        text = f.read()
    text = text.replace("@ROBOT_XML@", robot)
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
