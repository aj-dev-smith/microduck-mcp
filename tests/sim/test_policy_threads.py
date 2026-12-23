"""The sim's policy sessions run inline: one thread, no spin-waiting.

ORT's defaults give each session a pool of one worker per physical core,
and idle workers spin between Runs. At 50 Hz on a 0.2 ms network that kept
two cores busy in a sim whose loop did ~6% of one (sim/model.py,
policy_session_options). Worker threads are what spin, so the regression
check is that building the policies starts none.
"""

import os
import sys
import textwrap
import types

import numpy as np
import onnxruntime as ort
import pytest

from microduck_mcp.sim.model import (
    lean_policy_sessions,
    policy_session,
    policy_session_options,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "train"))
from fakebox import onnx_bytes  # noqa: E402

LINUX_TASKS = "/proc/self/task"
needs_proc = pytest.mark.skipif(not os.path.isdir(LINUX_TASKS),
                                reason="counts threads through /proc")


def native_threads() -> int:
    return len(os.listdir(LINUX_TASKS))


@pytest.fixture
def net(tmp_path):
    p = tmp_path / "stand.onnx"
    p.write_bytes(onnx_bytes(61, 14))
    return str(p)


def run_once(sess):
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: np.zeros((1, 61), np.float32)})[0]
    assert out.shape == (1, 14)


def assert_lean(sess):
    so = sess.get_session_options()
    assert so.intra_op_num_threads == 1
    assert so.inter_op_num_threads == 1
    assert so.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert so.get_session_config_entry("session.inter_op.allow_spinning") == "0"


def test_the_options_are_one_thread_and_no_spin():
    so = policy_session_options()
    assert so.intra_op_num_threads == 1
    assert so.inter_op_num_threads == 1
    assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert so.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert so.get_session_config_entry("session.inter_op.allow_spinning") == "0"


@needs_proc
def test_a_policy_session_starts_no_worker_threads(net):
    before = native_threads()
    sessions = [policy_session(net) for _ in range(7)]   # the sim loads ~7 roles
    for s in sessions:
        run_once(s)
        assert_lean(s)
    assert native_threads() == before


RUNNER = textwrap.dedent("""
    import onnxruntime as ort

    class PolicyInference:
        # As microduck_rl's runner builds its sessions: no options at all.
        def __init__(self, walking, standing, explicit=None):
            self.walking_session = ort.InferenceSession(walking)
            self.standing_session = ort.InferenceSession(standing)
            self.explicit = (ort.InferenceSession(walking, explicit)
                             if explicit is not None else None)
            # the current runner reads its sessions back this way
            self.n = sum(isinstance(v, ort.InferenceSession)
                         for v in vars(self).values())
""")


def runner_module():
    mod = types.ModuleType("infer_policy_fake")
    exec(RUNNER, mod.__dict__)
    return mod


@needs_proc
def test_lean_sessions_reach_a_runner_that_builds_its_own(net):
    ip = runner_module()
    real = ort.InferenceSession
    before = native_threads()
    with lean_policy_sessions():
        p = ip.PolicyInference(net, net)
    assert ort.InferenceSession is real            # put back on the way out
    assert native_threads() == before
    assert p.n == 2
    for s in (p.walking_session, p.standing_session):
        assert isinstance(s, real)
        assert_lean(s)
        run_once(s)


def test_a_runner_that_passes_its_own_options_keeps_them(net):
    ip = runner_module()
    mine = ort.SessionOptions()
    mine.intra_op_num_threads = 2
    with lean_policy_sessions():
        p = ip.PolicyInference(net, net, explicit=mine)
    assert p.explicit.get_session_options().intra_op_num_threads == 2
    assert_lean(p.walking_session)


def test_the_class_comes_back_when_the_runner_raises(net):
    real = ort.InferenceSession
    with pytest.raises(RuntimeError), lean_policy_sessions():
        raise RuntimeError("runner refused")
    assert ort.InferenceSession is real
