"""The head pose reaches the sim's state reply and the avatar's BodyState.

The avatar reported a level head after every `look` because the sim's state
had no `head` key (found by the first duck-mind turn with a real model).
"""

import types

import numpy as np

from microduck_mcp.avatar.bodies.duck_sim import DuckSimBody
from microduck_mcp.sim.server import DuckSim


def shell():
    srv = object.__new__(DuckSim)
    srv.policy = types.SimpleNamespace(
        head_offset=np.zeros(4, dtype=np.float32), head_max=0.8,
        _update_command=lambda: None)
    return srv


def test_look_shows_up_in_the_head_state():
    srv = shell()
    assert srv._head_state() == [0.0, 0.0, 0.0, 0.0]
    srv._set_head_offset([0.1, 0.3, -0.2, 0.0])
    assert srv._head_state() == [0.1, 0.3, -0.2, 0.0]


def test_the_head_state_is_the_clamped_command():
    srv = shell()
    srv._set_head_offset([0.0, 2.0, 0.0, 0.0])
    assert srv._head_state()[1] == 0.8


def test_the_avatar_reads_the_head_from_sim_state():
    replies = {"ping": {"ok": True, "server": "microduck-sim"},
               "state": {"ok": True, "position_m": [0, 0, 0.116],
                         "rpy_deg": [0, 0, 0], "head": [0.1, 0.3, -0.2, 0.0]}}
    body = DuckSimBody(transport=lambda req: replies.get(req["cmd"], {"ok": True}))
    assert body.state().head == (0.1, 0.3, -0.2, 0.0)
