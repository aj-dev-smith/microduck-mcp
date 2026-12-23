"""Policy layouts: legacy 61 -> 14 and mouth-v1 65 -> 15, side by side.

The real robot hot-swaps networks of both families in one process
(upstream `duck-control/src/obs.rs` tells them apart by shape), and so does
the sim. This module is the one place the sim turns body state into a
network's observation and a network's action back into joint targets, for
both families, on both generations of microduck_rl's runner:

    index   legacy (61)              mouth-v1 (65)
    0..3    gyro                     gyro
    3..6    projected gravity        projected gravity
    6..     joint pos - home, 14     joint pos - home, 15 (mouth = joint 9)
    ..      joint velocity, 14       joint velocity, 15
    ..      previous action, 14      previous action, 15
    ..      command block, 13        command block, 13
    64      -                        mouth command: target rad from home

`PolicyIO` is installed on the runner (`PolicyInference.infer` is replaced)
and builds whichever layout the network about to run takes, every tick, from
one snapshot of the runner's own sensors and commands. The runner keeps what
it is good at: sensors, the command block, the sessions and which one
drives, and the actuator write. Its own observation builder is not used
(tests/sim/test_layouts.py checks that ours matches it, field for field, on
real clones of both generations).

The runner is built in one of two *views* and the sim takes either:

- legs (n_joints 14): the sim-era runner always; a current runner whose
  first network is legacy. The mouth is not a policy joint: on a sim-era
  model it is a mocap plate (`PlateMouth`), on a current one a servoed joint
  holding its target (`JointMouth`, `PolicyInference.mouth_target`).
- mouth (n_joints 15): a current runner whose first network is mouth-v1.
  The mouth is joint `mouth_slot` of the runner's targets.

Either way `PolicyIO.infer` returns the runner's native width, so
RobotTuning, the BAM command delay and the runner's writer never see the
other family.

The mouth follows the daemon (upstream `MouthOwner`, ONNX metadata
`mouth`): under "robot" (every export to date) the servo goes to the
commanded target and action 9 is replaced by the action that puts it
there, `(target - home) / action_scale`, which is also what the next
observation sees as the mouth's previous action. Under "policy" action 9
drives the mouth. A legacy network leaves the mouth to the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Family:
    name: str
    obs: int
    act: int

    def __str__(self) -> str:
        return f"{self.name} ({self.obs} -> {self.act})"


LEGACY = Family("legacy", 61, 14)
MOUTH_V1 = Family("mouth-v1", 65, 15)
FAMILIES = {f.obs: f for f in (LEGACY, MOUTH_V1)}
WIDTHS = sorted(FAMILIES)                 # what `policy list` says a role accepts

MOUTH_INDEX = 9                           # the mouth's place among 15 joints (obs.rs)
MOUTH_HOME = 0.0                          # its default pose
# The beak's travel, absolute joint angles from HOME (upstream:duck-control/
# src/model.rs MOUTH_CLOSED / MOUTH_OPEN; infer_policy.py keeps a copy).
MOUTH_CLOSED = -0.0872664626              # -5 deg, where the daemon idles it
MOUTH_OPEN = 0.5235987756                 # 30 deg
COMMAND_LEN = 13
MOUTH_OWNERS = ("robot", "policy")


# ── families, by shape ──────────────────────────────────────────────────────

def session_shape(sess) -> tuple[int, int | None]:
    """(obs width, action width) of an ONNX session."""
    obs = int(sess.get_inputs()[0].shape[-1])
    outs = getattr(sess, "get_outputs", None)
    return obs, (int(outs()[0].shape[-1]) if outs else None)


def family_of(obs: int, act: int | None = None) -> Family:
    """The family a network of this shape belongs to, or ValueError. Both
    widths count: 65 in with 14 out is no family."""
    fam = FAMILIES.get(int(obs))
    if fam is None or (act is not None and int(act) != fam.act):
        known = ", ".join(f"{f.obs} -> {f.act} {f.name}" for f in FAMILIES.values())
        raise ValueError(f"{obs} -> {act} is no policy family the sim runs ({known})")
    return fam


def mouth_owner(sess) -> str:
    """Who writes the mouth servo while `sess` drives: ONNX metadata `mouth`,
    'robot' when absent. Any other value is refused, as the daemon does."""
    meta = getattr(sess.get_modelmeta(), "custom_metadata_map", None) or {}
    owner = meta.get("mouth", "") or "robot"
    if owner not in MOUTH_OWNERS:
        raise ValueError(f"ONNX metadata mouth={owner!r}: the daemon refuses "
                         f"it ({' or '.join(MOUTH_OWNERS)})")
    return owner


def check_session(sess) -> Family:
    """Everything the sim needs to run `sess`, checked before it is bound:
    its shape names a family and, for a mouth-v1 network, its mouth owner is
    one the daemon takes. ValueError says what is wrong."""
    fam = family_of(*session_shape(sess))
    if fam is MOUTH_V1 and hasattr(sess, "get_modelmeta"):
        mouth_owner(sess)
    return fam


# ── the mouth's numbers ─────────────────────────────────────────────────────

def mouth_target(opening: float, closed: float = MOUTH_CLOSED,
                 open_: float = MOUTH_OPEN) -> float:
    """Joint angle for an opening fraction, 0 closed .. 1 open, clamped
    (upstream mouth_target)."""
    o = float(opening) if math.isfinite(opening) else 0.0
    return closed + min(max(o, 0.0), 1.0) * (open_ - closed)


def clamp_mouth(target: float) -> float:
    """A target clamped to the mouth's travel; non-finite reads as closed."""
    t = float(target) if math.isfinite(target) else MOUTH_CLOSED
    return min(max(t, MOUTH_CLOSED), MOUTH_OPEN)


def mouth_command(target: float) -> float:
    """obs[64]: the target clamped to the mouth's travel, from home."""
    return clamp_mouth(target) - MOUTH_HOME


def opening_for(target: float) -> float:
    """The inverse of mouth_target: an opening fraction for a joint angle."""
    return (clamp_mouth(target) - MOUTH_CLOSED) / (MOUTH_OPEN - MOUTH_CLOSED)


def with_mouth(values14, mouth: float, at: int = MOUTH_INDEX) -> np.ndarray:
    """Insert the mouth at joint `at`: 14 values -> 15."""
    v = np.asarray(values14, dtype=np.float32)
    return np.concatenate([v[:at], [np.float32(mouth)], v[at:]])


def without_mouth(values15, at: int = MOUTH_INDEX) -> np.ndarray:
    """Drop joint `at`: 15 values -> 14."""
    v = np.asarray(values15, dtype=np.float32)
    return np.concatenate([v[:at], v[at + 1:]])


# ── the one observation builder ─────────────────────────────────────────────

@dataclass(frozen=True)
class MouthObs:
    """The mouth's four numbers in a mouth-v1 observation."""
    pos: float          # joint position minus home
    vel: float          # joint velocity
    last_action: float  # the previous action's mouth slot
    command: float      # obs[64]


def build_observation(family: Family, gyro, gravity, joint_pos14, joint_vel14,
                      last_action14, command13,
                      mouth: MouthObs | None = None) -> np.ndarray:
    """The observation `family` takes, from the 14 non-mouth joints plus,
    for mouth-v1, the mouth's numbers."""
    command13 = np.asarray(command13, dtype=np.float32)
    if command13.shape != (COMMAND_LEN,):
        raise ValueError(f"the command block is {COMMAND_LEN} wide, "
                         f"got {command13.shape}")
    blocks = [joint_pos14, joint_vel14, last_action14]
    for b in blocks:
        if np.shape(b) != (LEGACY.act,):
            raise ValueError(f"joint blocks are {LEGACY.act} wide before the "
                             f"mouth goes in, got {np.shape(b)}")
    tail = []
    if family is MOUTH_V1:
        if mouth is None:
            raise ValueError("a mouth-v1 observation needs the mouth's state")
        blocks = [with_mouth(joint_pos14, mouth.pos),
                  with_mouth(joint_vel14, mouth.vel),
                  with_mouth(last_action14, mouth.last_action)]
        tail = [np.array([mouth.command], dtype=np.float32)]
    elif family is not LEGACY:
        raise ValueError(f"no observation layout for {family}")
    obs = np.concatenate([
        np.asarray(gyro, dtype=np.float32),
        np.asarray(gravity, dtype=np.float32),
        *[np.asarray(b, dtype=np.float32) for b in blocks],
        command13, *tail,
    ]).astype(np.float32)
    if obs.shape != (family.obs,):
        raise ValueError(f"built {obs.shape[0]} values for {family}")
    return obs


# ── where the mouth's state comes from ──────────────────────────────────────

class PlateMouth:
    """A model with no mouth joint (sim-era: the beak is a mocap plate posed
    from the opening, cosmetic). Its "joint position" is the angle the shown
    opening stands for, its velocity that angle's rate per control tick. A
    policy-owned mouth drives what the plate shows; the commanded opening
    (obs[64]) stays the sim's."""

    def __init__(self, get_opening, control_dt: float):
        self.get_opening = get_opening
        self.dt = control_dt
        self.driven = None            # a policy's angle, while it owns the mouth
        self._prev = None

    def command(self) -> float:
        return mouth_target(float(self.get_opening()))

    def state(self) -> tuple[float, float]:
        pos = (self.driven if self.driven is not None else self.command()) - MOUTH_HOME
        vel = 0.0 if self._prev is None else (pos - self._prev) / self.dt
        self._prev = pos
        return pos, vel

    def drive(self, angle) -> None:
        self.driven = None if angle is None else clamp_mouth(angle)

    def shown_opening(self) -> float:
        """The opening the plate should show this tick."""
        if self.driven is not None:
            return opening_for(self.driven)
        return float(self.get_opening())

    def reset(self) -> None:
        self.driven = None
        self._prev = None


class JointMouth:
    """A model whose beak is a servoed joint (a current microduck_rl). Its
    state is read off the joint; the commanded target is the sim's opening,
    fed to the runner before inference (DuckSim._feed_mouth). A policy-owned
    mouth under a legs-view runner overrides the target the runner holds."""

    def __init__(self, data, qpos_adr: int, dof_adr: int, command, runner):
        self.data = data
        self.qpos_adr, self.dof_adr = int(qpos_adr), int(dof_adr)
        self.command = command        # () -> the commanded target angle
        self.runner = runner

    def state(self) -> tuple[float, float]:
        return (float(self.data.qpos[self.qpos_adr]) - MOUTH_HOME,
                float(self.data.qvel[self.dof_adr]))

    def drive(self, angle) -> None:
        if angle is not None and hasattr(self.runner, "mouth_target"):
            self.runner.mouth_target = clamp_mouth(angle)

    def shown_opening(self) -> float:
        return opening_for(float(self.data.qpos[self.qpos_adr]) + MOUTH_HOME)

    def reset(self) -> None:
        pass


# ── the runner's inference, both layouts ────────────────────────────────────

class PolicyIO:
    """Installed on a microduck_rl `PolicyInference`: its `infer` runs the
    active session in that session's own layout and returns the runner's
    native width (14 in the legs view, 15 in the mouth view)."""

    def __init__(self, runner, mouth):
        self.runner = runner
        self.mouth = mouth
        n = int(runner.n_joints)
        if n == LEGACY.act:
            self.slot = None
        elif n == MOUTH_V1.act and getattr(runner, "mouth_in_policy", False):
            self.slot = int(runner.mouth_slot)
        else:
            raise ValueError(f"the runner drives {n} joints; the sim knows 14 "
                             "(legs) and 15 with the mouth among them")
        self.mouth_last_action = 0.0
        self._families = {}           # id(session) -> Family
        self._owners = {}             # id(session) -> mouth owner
        self.last_family = None       # the family that ran the last tick
        runner.infer = self.infer
        runner.policy_io = self

    @property
    def view(self) -> str:
        return "legs" if self.slot is None else "mouth"

    def reset(self) -> None:
        self.mouth_last_action = 0.0
        self.last_family = None
        self.mouth.reset()

    def family(self, sess) -> Family:
        key = id(sess)
        if key not in self._families:
            self._families[key] = check_session(sess)
        return self._families[key]

    def owner(self, sess) -> str:
        key = id(sess)
        if key not in self._owners:
            self._owners[key] = mouth_owner(sess)
        return self._owners[key]

    def _parts(self):
        """The 14 non-mouth joints' blocks and the mouth's position,
        velocity and previous action, from the runner's view."""
        r = self.runner
        jp = np.asarray(r.get_joint_pos_relative(), dtype=np.float32)
        jv = np.asarray(r.get_joint_vel(), dtype=np.float32)
        last = np.asarray(r.last_action, dtype=np.float32)
        if self.slot is None:
            pos, vel = self.mouth.state()
            return jp, jv, last, pos, vel, self.mouth_last_action
        s = self.slot
        return (without_mouth(jp, s), without_mouth(jv, s), without_mouth(last, s),
                float(jp[s]), float(jv[s]), float(last[s]))

    def observation(self, family: Family) -> np.ndarray:
        r = self.runner
        jp, jv, last, mpos, mvel, mlast = self._parts()
        gravity = (r.get_projected_gravity() if r.use_projected_gravity
                   else r.get_raw_accelerometer())
        mouth = MouthObs(mpos, mvel, mlast, mouth_command(self.mouth.command()))
        return build_observation(family, r.get_base_ang_vel(), gravity, jp, jv,
                                 last, r.command, mouth)

    def infer(self) -> np.ndarray:
        r = self.runner
        sess = r.ort_session
        fam = self.family(sess)
        obs = self.observation(fam)
        out = sess.run([sess.get_outputs()[0].name],
                       {sess.get_inputs()[0].name: obs.reshape(1, -1)})[0]
        action = np.asarray(out, dtype=np.float32).reshape(-1)
        if action.shape != (fam.act,):
            raise ValueError(f"a {fam.obs}-wide network must return {fam.act} "
                             f"actions, got {action.shape[0]}")
        scale = float(r.action_scale)
        # The robot-owned mouth: the action that puts the servo on the command.
        hold = (clamp_mouth(self.mouth.command()) - MOUTH_HOME) / scale
        if fam is MOUTH_V1:
            legs = without_mouth(action)
            if self.owner(sess) == "policy":
                mouth_a = float(action[MOUTH_INDEX])
                self.mouth.drive(MOUTH_HOME + mouth_a * scale)
            else:
                mouth_a = hold
                self.mouth.drive(None)
        else:
            legs, mouth_a = action, hold
            self.mouth.drive(None)
        self.mouth_last_action = float(mouth_a)
        self.last_family = fam
        native = legs if self.slot is None else with_mouth(legs, mouth_a, self.slot)
        r.last_action = native.copy()
        return native
