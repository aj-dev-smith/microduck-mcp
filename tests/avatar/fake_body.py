"""An in-memory Body for session tests: records every call, fakes state."""

from __future__ import annotations

import threading

from microduck_mcp.avatar import contract as c
from microduck_mcp.avatar.contract import BodyError, BodyState, Channel, Frame


class FakeBody:
    name = "fake"

    def __init__(self, channels=None):
        self._ch = frozenset(channels or {
            Channel.MOVE, Channel.HEAD, Channel.MOUTH, Channel.SKILLS,
            Channel.SOUND_BANK, Channel.CAMERA})
        self.calls: list[tuple] = []
        self.lock = threading.Lock()
        self.twist = (0.0, 0.0, 0.0)
        self.upright = True
        self.activity = "standing"
        self.controller = "avatar"
        self.mouth_v = 0.0
        self.heard = []
        self.fail_state = False
        self.closed = False

    def _rec(self, *a):
        with self.lock:
            self.calls.append(a)

    def names(self):
        with self.lock:
            return [x[0] for x in self.calls]

    def channels(self):
        return self._ch

    def state(self):
        if self.fail_state:
            raise BodyError("gone", retryable=True)
        return BodyState(t=c.now(), body=self.name, simulated=True,
                         position_m=(0.0, 0.0, 0.1), yaw_rad=0.0,
                         upright=self.upright, velocity=self.twist,
                         head=(0.0, 0.0, 0.0, 0.0), mouth=self.mouth_v,
                         activity=self.activity, controller=self.controller)

    def move(self, vx, vy=0.0, wz=0.0):
        self._rec("move", vx, vy, wz)
        self.twist = (vx, vy, wz)
        self.activity = "walking" if any(self.twist) else "standing"

    def stop(self):
        self._rec("stop")
        self.twist = (0.0, 0.0, 0.0)
        self.activity = "standing"

    def head(self, *v):
        self._rec("head", *v)

    def mouth(self, v):
        self._rec("mouth", v)
        self.mouth_v = v

    def skills(self):
        return ["sit", "roulade"]

    def do(self, skill):
        if skill not in self.skills():
            raise BodyError(f"no skill {skill}")
        self._rec("do", skill)
        return {"ok": True, "started": True}

    def sound(self, tag):
        self._rec("sound", tag)

    def frame(self, view="head"):
        self._rec("frame", view)
        return Frame(b"\xff\xd8fakejpeg", "image/jpeg", 4, 3, c.now(), view)

    def drain_heard(self):
        out, self.heard = self.heard, []
        return out

    def close(self):
        self.closed = True
