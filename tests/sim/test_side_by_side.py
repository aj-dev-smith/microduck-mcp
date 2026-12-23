"""A whole DuckSim, booted on a real microduck_rl clone, running legacy
(61 -> 14) and mouth-v1 (65 -> 15) networks side by side.

Runs on whichever clone MICRODUCK_RL_REPO names (skipped without one): the
sim-era clone (bf19b34) always builds its runner in the legs view with a
mocap-plate mouth; a current one (5cb94ac) builds it on the first driving
role's family, legs or mouth view, with a servoed beak, and BAM actuators
when the `sim-bam` extra is installed. The networks are fakebox's tiny
MatMul+Tanh exports, so this pins plumbing, not walking.
"""

import os
import sys

import numpy as np
import pytest

from microduck_mcp.sim.layouts import LEGACY, MOUTH_V1, JointMouth, PlateMouth
from microduck_mcp.sim.server import DECIMATION, TIMESTEP, DuckSim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "train"))
from fakebox import onnx_bytes  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RL_REPO = os.environ.get("MICRODUCK_RL_REPO",
                         os.path.join(REPO, os.pardir, "microduck_rl"))
pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(RL_REPO, "scripts", "infer_policy.py")),
    reason=f"no microduck_rl clone at {RL_REPO}")

DT = DECIMATION * TIMESTEP
SHAPE = {LEGACY: (61, 14), MOUTH_V1: (65, 15)}


def write(path, family, meta=None):
    obs, act = SHAPE[family]
    with open(path, "wb") as f:
        f.write(onnx_bytes(obs, act, meta))
    return str(path)


def boot(tmp_path, walking, standing, roulade):
    d = tmp_path / "policies"
    d.mkdir()
    write(d / "alpha_walking.onnx", walking)
    write(d / "alpha_stand.onnx", standing)
    write(d / "roulade.onnx", roulade)
    return DuckSim(RL_REPO, str(d), "plain", str(tmp_path / "frames"))


def tick(sim, n=1):
    for _ in range(n):
        sim.policy.update_ground_pick_phase(DT)
        sim.policy.update_behavior(DT)
        sim.policy_step()
        sim.mouth_tick()
        sim.physics_step()
        sim.sim_time += DT
    assert np.all(np.isfinite(sim.data.qpos))


MIXES = {
    "all legacy": (LEGACY, LEGACY, LEGACY),
    "all mouth-v1": (MOUTH_V1, MOUTH_V1, MOUTH_V1),
    "mouth-v1 walk, legacy stand": (MOUTH_V1, LEGACY, LEGACY),
    "legacy walk, mouth-v1 stand and roulade": (LEGACY, MOUTH_V1, MOUTH_V1),
}


@pytest.mark.parametrize("mix", list(MIXES))
def test_boot_and_run_side_by_side(tmp_path, mix):
    walking, standing, roulade = MIXES[mix]
    sim = boot(tmp_path, walking, standing, roulade)
    io = sim.policy_io
    # the view: the runner is built on the first driving role's family
    if sim.mouth_joint:
        assert isinstance(io.mouth, JointMouth)
        assert io.view == ("mouth" if walking is MOUTH_V1 else "legs")
    else:
        assert isinstance(io.mouth, PlateMouth) and io.view == "legs"
    listed = sim._handle_policy({"action": "list"})
    assert listed["families"] == sorted({f.name for f in MIXES[mix]})
    roles = {s["role"]: s for s in listed["slots"]}
    assert roles["walking"]["family"] == walking.name
    assert roles["standing"]["family"] == standing.name
    assert roles["roulade"]["family"] == roulade.name

    sim.mouth_opening = 0.7
    tick(sim, 5)
    assert sim.policy.current_policy == "standing" and io.last_family is standing
    sim.policy.set_vel_cmd(0.2, 0.0, 0.0)
    tick(sim, 5)
    assert sim.policy.current_policy == "walking" and io.last_family is walking
    sim.policy.set_vel_cmd(0.0, 0.0, 0.0)
    sim.policy.trigger_behavior("roulade")
    tick(sim, 3)
    assert io.last_family is roulade
    tick(sim, int(2.0 / DT))                       # the roulade's auto-return
    assert sim.policy.behavior_mode is None
    assert sim._handle_reset()["ok"]
    assert io.mouth_last_action == 0.0
    tick(sim, 2)


def test_a_live_swap_crosses_families(tmp_path):
    sim = boot(tmp_path, LEGACY, LEGACY, LEGACY)
    f = write(tmp_path / "velstand.onnx", MOUTH_V1, {"mouth": "robot"})
    out = sim._handle_policy({"action": "swap", "role": "walking", "path": f})
    assert out["ok"] and out["family"] == "mouth-v1", out
    sim.policy.set_vel_cmd(0.2, 0.0, 0.0)
    tick(sim, 5)
    assert sim.policy_io.last_family is MOUTH_V1
    back = sim._handle_policy({"action": "swap", "role": "walking",
                               "path": out["previous"]})
    assert back["ok"] and back["family"] == "legacy"
    tick(sim, 2)
    assert sim.policy_io.last_family is LEGACY


def test_a_bad_mouth_owner_stops_the_boot(tmp_path):
    d = tmp_path / "policies"
    d.mkdir()
    write(d / "alpha_stand.onnx", MOUTH_V1, {"mouth": "both"})
    with pytest.raises(ValueError, match="alpha_stand.onnx: ONNX metadata mouth='both'"):
        DuckSim(RL_REPO, str(d), "plain", str(tmp_path / "frames"))


def test_every_policy_session_runs_inline(tmp_path):
    """No ORT worker pools: the runner's own sessions, the boot's family
    read, a live swap. A pool's idle workers spin between the loop's Runs,
    which on the long run cost the sim two cores (see policy_session_options)."""
    tasks = "/proc/self/task"
    before = len(os.listdir(tasks)) if os.path.isdir(tasks) else None
    sim = boot(tmp_path, LEGACY, MOUTH_V1, LEGACY)
    f = write(tmp_path / "velstand.onnx", LEGACY)
    assert sim._handle_policy({"action": "swap", "role": "walking", "path": f})["ok"]
    tick(sim, 5)
    sessions = [sim._policy_session(r) for r in ("walking", "standing", "roulade")]
    assert all(s is not None for s in sessions)
    for s in sessions:
        so = s.get_session_options()
        assert (so.intra_op_num_threads, so.inter_op_num_threads) == (1, 1)
        assert so.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    if before is not None:
        # MuJoCo and the runner start none of their own on a headless boot;
        # a default ORT session starts one worker per physical core.
        assert len(os.listdir(tasks)) == before
