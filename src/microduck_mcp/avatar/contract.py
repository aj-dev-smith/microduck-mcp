"""The avatar contract: one body interface, whatever the body is.

An agent that inhabits the duck never talks to a simulator or a robot daemon
directly. It talks to a `Body`, and a body says up front which *channels* it
has. Everything above this file — the avatar daemon, the MCP tools, the CLI —
is written against these types alone, which is what lets the same session
drive the CPU sim today and the real Microduck the day it arrives.

Conventions, inherited from the robot (microduck `duck-ipc-proto`, API 77) so
that nothing has to be translated twice:

* SI units: metres, radians, seconds, m/s, rad/s.
* Trunk frame: x forward, y left, z up. A positive `wz` turns left.
* Head is four angles in this order: neck_pitch, head_pitch, head_yaw,
  head_roll. Positive pitch looks *down*.
* Mouth is an opening in 0..1 (0 closed, 1 fully open).

Channels are the capability negotiation. A body that lacks one raises
`Unsupported` from the matching method rather than pretending; the daemon
reports the set on attach, so an agent knows on its first call that, say, the
real robot cannot play arbitrary speech on its own speaker yet.
"""

from __future__ import annotations

import dataclasses
import enum
import time
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

CONTRACT_VERSION = 1


class Channel(str, enum.Enum):
    """What a body can do. Strings on the wire."""

    MOVE = "move"            # velocity intents (vx, vy, wz)
    HEAD = "head"            # head angles / look-at
    MOUTH = "mouth"          # beak opening
    SKILLS = "skills"        # named one-shot behaviours (tricks, emotions)
    SOUND_BANK = "sound_bank"  # the duck's own nonverbal calls, played on the body
    CAMERA = "camera"        # head-camera frames
    SPEAKER = "speaker"      # arbitrary audio out (speech) — host or body
    MIC = "mic"              # arbitrary audio in — host or body
    HEARING = "hearing"      # derived audio features only (petting, noises, voices)
    POLICY = "policy"        # inspect / swap the ONNX brains
    PUSH = "push"            # external shove (simulation only)
    RESET = "reset"          # teleport home (simulation only)


class BodyError(RuntimeError):
    """A body refused or failed an action. `reason` is human-readable."""

    def __init__(self, reason: str, *, retryable: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


class Unsupported(BodyError):
    """The body does not have this channel."""

    def __init__(self, channel: Channel | str, body: str):
        name = channel.value if isinstance(channel, Channel) else str(channel)
        super().__init__(f"{body} has no '{name}' channel")
        self.channel = name


@dataclasses.dataclass
class BodyState:
    """What the body knows about itself right now. Every field is sensed."""

    t: float                                   # host wall clock when sampled
    body: str                                  # backend id, e.g. "duck-sim", "robotd"
    simulated: bool
    position_m: tuple[float, float, float]     # odometry / world position
    yaw_rad: float
    upright: bool
    velocity: tuple[float, float, float]       # body-frame vx, vy, wz as applied
    head: tuple[float, float, float, float]    # neck_pitch, head_pitch, head_yaw, head_roll
    mouth: float | None
    activity: str                              # walking | standing | trick:<name> | ...
    controller: str | None = None              # who last moved the body (robotd move.source)
    battery: float | None = None               # 0..1 when known
    healthy: bool | None = None
    extra: dict = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["position_m"] = list(self.position_m)
        d["velocity"] = list(self.velocity)
        d["head"] = list(self.head)
        return d


@dataclasses.dataclass
class Frame:
    """One camera frame, already encoded for an agent (JPEG or PNG bytes)."""

    data: bytes
    mime: str                 # image/jpeg | image/png
    width: int
    height: int
    t: float                  # host clock when captured
    source: str               # "head" for the duck's own eye

    def ext(self) -> str:
        return ".jpg" if self.mime == "image/jpeg" else ".png"


class HeardKind(str, enum.Enum):
    SPEECH = "speech"        # an utterance, with text when a transcriber is present
    SOUND = "sound"          # a loud non-speech event
    PETTING = "petting"      # the robot's pet-detect classifier
    VOICE = "voice"          # robot hearing counter: a voice was heard (no text)


@dataclasses.dataclass
class Heard:
    """Something the duck heard. Raw audio stays on disk; agents get this."""

    kind: HeardKind
    t: float
    duration_s: float = 0.0
    text: str | None = None
    level_db: float | None = None
    source: str = "host-mic"
    audio_path: str | None = None

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["kind"] = self.kind.value
        return d


@runtime_checkable
class Body(Protocol):
    """The one interface every backend implements."""

    name: str

    def channels(self) -> frozenset[Channel]: ...

    def state(self) -> BodyState: ...

    def move(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        """Set the velocity intent. The body keeps it alive (deadman) until
        `stop()` or a new intent; the daemon bounds how long it may last."""

    def stop(self) -> None: ...

    def head(self, neck_pitch: float, head_pitch: float, head_yaw: float,
             head_roll: float) -> None: ...

    def mouth(self, opening: float) -> None: ...

    def skills(self) -> list[str]: ...

    def do(self, skill: str) -> dict:
        """Start a named one-shot behaviour. Returns the body's own reply."""

    def sound(self, tag: str) -> None: ...

    def frame(self) -> Frame: ...

    def close(self) -> None: ...


def require(body: Body, channel: Channel) -> None:
    if channel not in body.channels():
        raise Unsupported(channel, body.name)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# Safety envelope the session enforces on every intent, whatever the body.
# Chosen inside both the sim policy's and the robot's trained command ranges;
# wz matches the robot gamepad's default turn limit (1.0 rad/s), since robotd
# bounds nothing a client sends.
LIMITS = {
    "vx": (-0.15, 0.30),
    "vy": (-0.15, 0.15),
    "wz": (-1.0, 1.0),
    "neck_pitch": (-0.6, 0.6),
    "head_pitch": (-0.8, 0.8),
    "head_yaw": (-1.2, 1.2),
    "head_roll": (-0.5, 0.5),
}


def bound_twist(vx: float, vy: float, wz: float) -> tuple[float, float, float, list[str]]:
    """Clamp a twist to LIMITS; return what was clamped, by name."""
    out, hit = [], []
    for name, v in (("vx", vx), ("vy", vy), ("wz", wz)):
        lo, hi = LIMITS[name]
        c = clamp(float(v), lo, hi)
        if c != v:
            hit.append(name)
        out.append(c)
    return out[0], out[1], out[2], hit


def bound_head(vals: Iterable[float]) -> tuple[tuple[float, float, float, float], list[str]]:
    names = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
    vals = list(vals)
    if len(vals) != 4:
        raise ValueError(f"a head pose is 4 angles {names}, got {len(vals)}")
    out, hit = [], []
    for name, v in zip(names, vals, strict=True):
        lo, hi = LIMITS[name]
        c = clamp(float(v), lo, hi)
        if c != v:
            hit.append(name)
        out.append(c)
    return (out[0], out[1], out[2], out[3]), hit


def now() -> float:
    return time.time()
