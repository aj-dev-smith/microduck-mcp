"""DuckSimBody: the harness's CPU MuJoCo sim behind the avatar contract.

Talks to `duck-sim` over its unix socket (one JSON line per connection, see
client.py). The sim has no speaker or microphone of its own: speech and
chirps play on the host, so this body reports SPEAKER and SOUND_BANK only
when a host speaker was handed to it, and never claims MIC.
"""

from __future__ import annotations

import io
import os

from ...sim.client import DEFAULT_SOCKET, request
from .. import contract as c
from ..contract import BodyError, BodyState, Channel, Frame

# The sim's one-shot behaviours, named as the robot names them where the two
# share a skill, so an agent's vocabulary survives the move to hardware.
SIM_TRICKS = ("sit", "stand", "ground_pick", "kick_left", "kick_right", "roulade")
# The robot's `sit_toggle` is resolved against the sim's sitting state.


class DuckSimBody:
    name = "duck-sim"

    def __init__(self, sock_path: str | None = None, *, speaker=None,
                 timeout: float = 12.0, transport=None):
        self.sock = sock_path or DEFAULT_SOCKET
        self.timeout = timeout
        self.speaker = speaker
        # transport(req) -> dict; injectable so tests run without a sim.
        self._send = transport or (lambda req: request(req, self.sock, self.timeout))
        self._emotes: list[str] | None = None
        self._closers = []
        pong = self._call({"cmd": "ping"})
        if pong.get("server") != "microduck-sim":
            raise BodyError(f"{self.sock} is not a microduck sim: {pong}")

    # ---------------- plumbing ----------------

    def _call(self, req: dict) -> dict:
        try:
            resp = self._send(req)
        except (OSError, ValueError) as e:
            raise BodyError(f"sim unreachable at {self.sock}: {e}", retryable=True) from e
        if not resp.get("ok", False):
            raise BodyError(str(resp.get("error", resp)))
        return resp

    def on_close(self, fn):
        self._closers.append(fn)

    # ---------------- contract ----------------

    def channels(self) -> frozenset[Channel]:
        ch = {Channel.MOVE, Channel.HEAD, Channel.MOUTH, Channel.SKILLS,
              Channel.CAMERA, Channel.POLICY, Channel.PUSH, Channel.RESET}
        if self.speaker is not None:
            ch.add(Channel.SPEAKER)
            # The duck's calls are wavs from the robot's own `sounds` crate;
            # without a rendered bank there is nothing honest to play.
            if getattr(self.speaker, "bank_dir", None):
                ch.add(Channel.SOUND_BANK)
        return frozenset(ch)

    def state(self) -> BodyState:
        s = self._call({"cmd": "state"})
        return self._to_state(s)

    def _to_state(self, s: dict) -> BodyState:
        import math
        vb = s.get("vel_body_mps", {})
        rpy = s.get("rpy_deg", [0, 0, 0])
        if s.get("sitting"):
            activity = "sitting"
        elif s.get("ground_pick"):
            activity = "trick:ground_pick"
        elif s.get("behavior"):
            activity = f"trick:{s['behavior']}"
        elif any(abs(v) > 1e-3 for v in s.get("vel_cmd", [0, 0, 0])):
            activity = "walking"
        else:
            activity = "standing"
        return BodyState(
            t=c.now(), body=self.name, simulated=True,
            position_m=tuple(s.get("position_m", [0.0, 0.0, 0.0])),
            yaw_rad=math.radians(rpy[2]),
            upright=bool(s.get("upright", True)),
            velocity=(vb.get("forward", 0.0), vb.get("lateral", 0.0),
                      s.get("yaw_rate_rps", 0.0)),
            head=tuple(s.get("head", (0.0, 0.0, 0.0, 0.0))),
            mouth=s.get("mouth"),
            activity=activity,
            controller="avatar",
            extra={k: s[k] for k in ("sim_time_s", "active_policy", "machine",
                                     "ball_seen", "goal") if k in s},
        )

    def move(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self._call({"cmd": "set_velocity", "vx": vx, "vy": vy, "wz": wz})

    def stop(self) -> None:
        self._call({"cmd": "set_velocity", "vx": 0.0, "vy": 0.0, "wz": 0.0})

    def head(self, neck_pitch, head_pitch, head_yaw, head_roll) -> None:
        self._call({"cmd": "look", "neck_pitch": neck_pitch, "head_pitch": head_pitch,
                    "head_yaw": head_yaw, "head_roll": head_roll})

    def mouth(self, opening: float) -> None:
        self._call({"cmd": "mouth", "opening": c.clamp(opening, 0.0, 1.0)})

    def skills(self) -> list[str]:
        if self._emotes is None:
            try:
                listing = self._call({"cmd": "emote", "action": "list"})["emotes"]
                self._emotes = sorted(e["name"] if isinstance(e, dict) else str(e)
                                      for e in listing)
            except BodyError:
                self._emotes = []
        return list(SIM_TRICKS) + [f"emote:{e}" for e in self._emotes]

    def do(self, skill: str) -> dict:
        if skill.startswith("emote:"):
            return self._call({"cmd": "emote", "name": skill[len("emote:"):]})
        if skill == "sit_toggle":
            sitting = self._call({"cmd": "state"}).get("sitting")
            skill = "stand" if sitting else "sit"
        if skill not in SIM_TRICKS:
            # A robot emotion the sim authored as an emote: play that.
            self.skills()                      # fills self._emotes once
            if skill in (self._emotes or []):
                return self._call({"cmd": "emote", "name": skill})
            raise BodyError(f"duck-sim has no skill {skill!r}; it has {self.skills()}")
        return self._call({"cmd": "trick", "name": skill})

    def sound(self, tag: str) -> None:
        c.require(self, Channel.SOUND_BANK)
        self._call({"cmd": "chirp", "tag": tag})   # the sim may veto (wheee)
        self.speaker.play_tag(tag)

    def say_annotate(self, text: str, duration_s: float | None) -> None:
        """Put an utterance on the sim's event feed (the film shows it)."""
        self._call({"cmd": "say", "text": text, "duration_s": duration_s})

    def frame(self, view: str = "head") -> Frame:
        r = self._call({"cmd": "camera", "view": view})
        path = r["frame"]
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
        try:
            os.unlink(path)          # frames are handed over, not hoarded
        except OSError:
            pass
        return Frame(buf.getvalue(), "image/jpeg", w, h, c.now(), view)

    # ---------------- sim-only extras ----------------

    def push(self, magnitude: float = 1.0, angle_deg: float | None = None) -> dict:
        req = {"cmd": "push", "magnitude": magnitude}
        if angle_deg is not None:
            req["angle_deg"] = angle_deg
        return self._call(req)

    def reset(self) -> dict:
        return self._call({"cmd": "reset"})

    def policy(self, **req) -> dict:
        return self._call({"cmd": "policy", **req})

    def close(self) -> None:
        for fn in self._closers:
            try:
                fn()
            except Exception:
                pass
        self._closers.clear()
