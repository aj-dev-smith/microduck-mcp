"""The avatar_* MCP tools: how an agent steps into the duck and out again.

These talk to `duck-avatar` (daemon.py), never to a body directly, so the
same tools drive the sim and the real robot. The MCP server process keeps
the lease it was given at attach, so an agent never has to carry it; one MCP
client is one inhabitant.

The loop an agent runs:

    avatar_attach("claude")                    -> channels, skills, limits
    avatar_observe(wait_s=10, frame=True)      -> what it sees, hears, feels
    avatar_act(move=..., head=..., skill=...)  -> clamped, bounded intents
    avatar_say("hello!")                       -> host voice + moving beak
    ...
    avatar_detach()                            -> body stops, lease released

Every call renews the lease. Stop calling and the duck stops on its own.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .client import AvatarUnavailable, call

_READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_ACT = ToolAnnotations(read_only_hint=False, destructive_hint=False,
                       idempotent_hint=False, open_world_hint=True)

_held: dict = {"lease": None, "seq": 0}


def _inherit() -> None:
    """A process started by duck-mind for one model turn inherits the mind's
    lease (DUCK_AVATAR_LEASE) instead of attaching: the mind keeps holding
    the duck between turns, and the turn acts under the same lease. Its
    observe cursor starts where the mind's was (DUCK_AVATAR_SEQ)."""
    lease = os.environ.get("DUCK_AVATAR_LEASE")
    if lease:
        _held["lease"] = lease
        try:
            _held["seq"] = int(os.environ.get("DUCK_AVATAR_SEQ", "0"))
        except ValueError:
            _held["seq"] = 0


_inherit()


def _call(req: dict) -> dict:
    try:
        r = call(req)
    except AvatarUnavailable as e:
        raise ToolError(str(e)) from e
    if not r.get("ok", False):
        msg = r.get("error", "duck-avatar refused")
        if "not current" in msg or "nobody is attached" in msg:
            _held["lease"] = None
            msg += " (your lease is gone; call avatar_attach)"
        raise ToolError(msg)
    return r


def _lease() -> str:
    if not _held["lease"]:
        raise ToolError("not attached; call avatar_attach first")
    return _held["lease"]


class Move(BaseModel):
    vx: float = Field(0.0, description="forward m/s (-0.15..0.30)")
    vy: float = Field(0.0, description="leftward m/s (-0.15..0.15)")
    wz: float = Field(0.0, description="turn rate rad/s, + is left (-1..1)")
    duration_s: float = Field(1.0, description="how long, then it stops "
                              "by itself (max 5 s); send again to keep going")


class Head(BaseModel):
    neck_pitch: float = 0.0
    head_pitch: float = Field(0.0, description="+ looks down (rad)")
    head_yaw: float = Field(0.0, description="+ looks left (rad)")
    head_roll: float = 0.0


def register(mcp) -> None:
    @mcp.tool(title="Step into the duck", annotations=_ACT)
    def avatar_attach(agent: str = "claude", takeover: bool = False,
                      ttl_s: float | None = None) -> dict:
        """Inhabit Microduck — the sim or the real robot, whichever
        duck-avatar is serving. Returns what this body can do (channels:
        move, head, mouth, skills, sound_bank, camera, speaker, mic, hearing,
        ...), its skill list, the motion limits, and its state. Holding the
        duck is a lease (default 20 s) renewed by every avatar_* call; if you
        go quiet the duck stops by itself. takeover=True evicts another
        agent. Then loop on avatar_observe / avatar_act / avatar_say, and
        avatar_detach when done."""
        r = _call({"cmd": "attach", "agent": agent, "takeover": takeover,
                   "ttl_s": ttl_s})
        _held["lease"] = r.pop("lease")
        _held["seq"] = r.get("seq", 0)
        r.pop("ok", None)
        return r

    @mcp.tool(title="Sense through the duck", annotations=_READ)
    def avatar_observe(wait_s: float = 0.0, frame: bool = False,
                       view: Literal["head", "follow", "front", "side",
                                     "top"] = "head") -> Any:
        """What happened since your last observe: events (heard speech with
        text when a transcriber runs, sounds, petting, falls, a human taking
        the controls, a move finishing, skills, your own speech), plus the
        current body state. wait_s (up to 60) blocks until something happens
        — use it to idle cheaply while staying attached. frame=True adds the
        duck's own camera image ("head"; the sim also renders third-person
        views)."""
        r = _call({"cmd": "observe", "lease": _lease(), "since": _held["seq"],
                   "wait_s": wait_s, "frame": frame, "view": view})
        _held["seq"] = r.get("seq", _held["seq"])
        r.pop("ok", None)
        fr = r.pop("frame", None)
        if fr:
            r["frame"] = {k: fr[k] for k in ("width", "height", "source", "path")}
            return [Image(path=fr["path"]), r]
        return r

    @mcp.tool(title="Move the duck", annotations=_ACT)
    def avatar_act(move: Move | None = None, head: Head | None = None,
                   mouth: float | None = None, skill: str | None = None,
                   sound: str | None = None, stop: bool = False) -> dict:
        """Any mix of intents in one call, applied in order: stop, head,
        mouth, move, skill, sound. Motion always carries a duration and ends
        on its own. Out-of-range values are clamped and reported under
        `clamped`; a channel the body lacks is reported under `errors`
        rather than failing the whole call. skill: one of the names
        avatar_attach listed (tricks like sit, roulade, kick_left, or
        emotes). sound: a call from the duck's bank (greet, inquire, chirp,
        coo, peck, alarm, bwep; wheee only after a goal)."""
        req = {"cmd": "act", "lease": _lease(), "stop": stop,
               "mouth": mouth, "skill": skill, "sound": sound}
        if move is not None:
            req["move"] = move.model_dump()
        if head is not None:
            req["head"] = head.model_dump()
        r = _call(req)
        r.pop("ok", None)
        return r

    @mcp.tool(title="Speak as the duck", annotations=_ACT)
    def avatar_say(text: str, mood: Literal["neutral", "excited", "sad",
                                            "alarmed", "smug"] = "neutral",
                   block: bool = False) -> dict:
        """Say something in the duck's voice, with the beak moving in sync.
        Speech plays on the host machine's speaker (neither the sim nor the
        robot can play arbitrary audio yet). Returns the duration; block=True
        waits until it is finished. Your own speech is not reported back to
        you as heard."""
        r = _call({"cmd": "say", "lease": _lease(), "text": text,
                   "mood": mood, "block": block})
        r.pop("ok", None)
        return r

    @mcp.tool(title="Step out of the duck", annotations=_ACT)
    def avatar_detach() -> dict:
        """Release the duck: motion stops and the lease ends."""
        r = _call({"cmd": "detach", "lease": _lease()})
        _held["lease"] = None
        return {"ok": r.get("ok", True)}

    @mcp.tool(title="Avatar status", annotations=_READ)
    def avatar_status() -> dict:
        """Who holds the duck, which body it is, its channels and state.
        Needs no lease."""
        r = _call({"cmd": "status"})
        r.pop("ok", None)
        r["you_hold_it"] = bool(_held["lease"]) and r.get("held_by") is not None
        return r
