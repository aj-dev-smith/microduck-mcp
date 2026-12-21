"""The sim's two observation layouts: legacy 61 -> 14 and mouth-v1 65 -> 15.

The sim's policy runner is microduck_rl's `PolicyInference`, which builds the
61-wide legacy observation only. `duck learn` exports the 65-wide mouth
family, so this module teaches the runner the second layout, following
upstream `duck-control/src/obs.rs` (microduck repo):

    index   width  contents (mouth-v1)
    0..3        3  gyro
    3..6        3  projected gravity
    6..21      15  joint position minus home, all 15 (mouth at joint 9)
    21..36     15  joint velocity, all 15
    36..51     15  previous action, all 15
    51..64     13  command block, as legacy
    64          1  mouth command: target, rad from home, MOUTH_CLOSED..OPEN

The width is read off the network about to run, every tick, so a legacy
walk and a mouth-family trick can be loaded side by side, as on the robot.

The sim's mouth is not a MuJoCo joint: it is a mocap plate posed from
`DuckSim.mouth_opening` (0 closed .. 1 open). Its "joint position" is the
angle that opening stands for (upstream `mouth_target`), its velocity that
angle's rate of change per control tick. A mouth-family network's action 9
is discarded unless its ONNX metadata says `mouth = "policy"` (upstream
`MouthOwner`), in which case it sets the opening.
"""

from __future__ import annotations

import math

import numpy as np

LEGACY = (61, 14)
MOUTH = (65, 15)
FAMILIES = (LEGACY, MOUTH)

MOUTH_INDEX = 9                       # in the 15-joint order
MOUTH_HOME = 0.0                      # DEFAULT_POSITION[MOUTH_INDEX]
MOUTH_CLOSED = math.radians(-5.0)
MOUTH_OPEN = math.radians(30.0)
COMMAND_LEN = 13


def family(obs_len: int, action_len: int) -> tuple[int, int] | None:
    """The layout a network of this shape belongs to, or None (both widths
    together: 65 in with 14 out is no family)."""
    shape = (int(obs_len), int(action_len))
    return shape if shape in FAMILIES else None


def mouth_target(opening: float) -> float:
    """Joint angle for an opening fraction, clamped (upstream model.rs)."""
    o = opening if math.isfinite(opening) else 0.0
    o = min(max(o, 0.0), 1.0)
    return MOUTH_CLOSED + o * (MOUTH_OPEN - MOUTH_CLOSED)


def mouth_command(target: float) -> float:
    """obs[64]: the target clamped to the mouth's travel, from home."""
    t = target if math.isfinite(target) else MOUTH_CLOSED
    return min(max(t, MOUTH_CLOSED), MOUTH_OPEN) - MOUTH_HOME


def opening_for(target: float) -> float:
    """The inverse of mouth_target: an opening fraction for a joint angle."""
    t = min(max(target, MOUTH_CLOSED), MOUTH_OPEN)
    return (t - MOUTH_CLOSED) / (MOUTH_OPEN - MOUTH_CLOSED)


def with_mouth(values14, mouth: float) -> np.ndarray:
    """Insert the mouth at joint 9: 14 policy joints -> all 15."""
    v = np.asarray(values14, dtype=np.float32)
    return np.concatenate([v[:MOUTH_INDEX], [np.float32(mouth)], v[MOUTH_INDEX:]])


def without_mouth(values15) -> np.ndarray:
    """Drop joint 9: all 15 -> the 14 the sim actuates."""
    v = np.asarray(values15, dtype=np.float32)
    return np.concatenate([v[:MOUTH_INDEX], v[MOUTH_INDEX + 1:]])


def build_mouth_obs(gyro, gravity, joint_pos14, joint_vel14, last_action14,
                    command13, mouth_pos: float, mouth_vel: float,
                    mouth_last_action: float, mouth_cmd: float) -> np.ndarray:
    """The 65-wide observation, from the legacy pieces plus the mouth's."""
    command13 = np.asarray(command13, dtype=np.float32)
    if command13.shape != (COMMAND_LEN,):
        raise ValueError(f"the command block is {COMMAND_LEN} wide, "
                         f"got {command13.shape}")
    obs = np.concatenate([
        np.asarray(gyro, dtype=np.float32),
        np.asarray(gravity, dtype=np.float32),
        with_mouth(joint_pos14, mouth_pos),
        with_mouth(joint_vel14, mouth_vel),
        with_mouth(last_action14, mouth_last_action),
        command13,
        np.array([mouth_cmd], dtype=np.float32),
    ]).astype(np.float32)
    assert obs.shape == (MOUTH[0],)
    return obs


def mouth_owner(session) -> str:
    """'robot' (the default, every export to date) or 'policy'."""
    try:
        meta = session.get_modelmeta().custom_metadata_map or {}
    except Exception:
        return "robot"
    return "policy" if meta.get("mouth", "") == "policy" else "robot"


class TwoLayouts:
    """Installed on a `PolicyInference`: its `infer` builds whichever layout
    the running session takes, and always returns the 14 actions the sim
    actuates. `get_opening`/`set_opening` reach the sim's mouth plate."""

    def __init__(self, policy, get_opening, set_opening, control_dt: float):
        self.p = policy
        self.get_opening = get_opening
        self.set_opening = set_opening
        self.dt = control_dt
        self.mouth_last_action = 0.0      # the mouth slot of the last action
        self._prev_mouth = None
        self._legacy_infer = policy.infer
        policy.infer = self.infer
        policy.two_layouts = self

    def reset(self) -> None:
        self.mouth_last_action = 0.0
        self._prev_mouth = None

    def _mouth_state(self) -> tuple[float, float]:
        pos = mouth_target(float(self.get_opening())) - MOUTH_HOME
        vel = 0.0 if self._prev_mouth is None else (pos - self._prev_mouth) / self.dt
        self._prev_mouth = pos
        return pos, vel

    def observation(self, width: int) -> np.ndarray:
        p = self.p
        if width == LEGACY[0]:
            self._mouth_state()           # keep the mouth's rate current
            return p.get_observations()
        if width != MOUTH[0]:
            raise ValueError(f"no observation layout is {width} wide "
                             f"(the sim builds 61 and 65)")
        pos, vel = self._mouth_state()
        gravity = (p.get_projected_gravity() if p.use_projected_gravity
                   else p.get_raw_accelerometer())
        return build_mouth_obs(
            p.get_base_ang_vel(), gravity, p.get_joint_pos_relative(),
            p.get_joint_vel(), p.last_action, p.command, pos, vel,
            self.mouth_last_action,
            mouth_command(mouth_target(float(self.get_opening()))))

    def infer(self) -> np.ndarray:
        p = self.p
        sess = p.ort_session
        width = int(sess.get_inputs()[0].shape[-1])
        if width == LEGACY[0]:
            self.mouth_last_action = 0.0
            self._mouth_state()
            return self._legacy_infer()
        obs = self.observation(width)
        action = sess.run([sess.get_outputs()[0].name],
                          {sess.get_inputs()[0].name: obs.reshape(1, -1)})[0]
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (MOUTH[1],):
            raise ValueError(f"a {width}-wide network must return "
                             f"{MOUTH[1]} actions, got {action.shape[0]}")
        self.mouth_last_action = float(action[MOUTH_INDEX])
        if mouth_owner(sess) == "policy":
            self.set_opening(opening_for(
                MOUTH_HOME + self.mouth_last_action * p.action_scale))
        legs_and_head = without_mouth(action)
        p.last_action = legs_and_head.copy()
        return legs_and_head
