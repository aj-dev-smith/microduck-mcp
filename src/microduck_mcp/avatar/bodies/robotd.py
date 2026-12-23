"""RobotdBody: the real Microduck behind the avatar contract.

The robot runs Pollen's `robotd` (github.com/pollen-robotics/microduck),
which owns the motor bus, the policies and the speaker, and serves one API:
JSON-RPC 2.0, one object per line, on the unix socket `/run/robotd.sock`
(mode 0660, group `robot`). This module is a client of that socket and of
`mediad`'s camera socket beside it, and nothing else: no joint commands, no
private channel. Everything here is something `padd` (the gamepad daemon) or
`autod` (the duck's own brain) also does, which is the point -- an agent is
one more unprivileged intent client, and the robot's own safety (the fall
reflex, the joint clamps, the deadman) sits under it unchanged.

Facts this file relies on, with where upstream states them (paths are in
the microduck repo; API_VERSION 79, release 0.25.0):

* Wire format, ids, error codes, every params/result shape:
  `duck-ipc-proto/src/lib.rs`. Params structs deny unknown fields, so a
  member this release doesn't know is refused by name (INVALID_PARAMS).
* Continuous intents -- `robot.move`, `robot.head`, `robot.mouth`,
  `robot.pose` -- travel as *notifications* (no id, no reply) at 20-50 Hz;
  discrete ones (`robot.stop`, `robot.enable`, `robot.do`, `robot.sound`,
  ...) are requests and answer `IntentResult {accepted, reason}`, where a
  refusal is a normal answer, not an error (`lib.rs`, `mod method`).
* The twist slot is stamped on arrival and the control loop zeroes it once
  it is older than `[safety] deadman_ms`, default 500 ms
  (`robotd/src/intents.rs`, `robotd-params/src/lib.rs`). Only the twist:
  a stale head pose is harmless. So the move pacer below resends the held
  twist, and a process that dies simply stops resending.
* `robotd` arbitrates nothing between clients: each slot is last writer
  wins. `hello {client}` names a connection and `robot.state.move.source`
  says whose twist is in the slot; with no `deadman` in
  `move.limited_by` that client is driving now (v60). `autod` yields to
  `padd` on exactly that test and takes back over 1 s after the pad's
  twist goes stale (`docs/design/autonomous.md` section 3). This body
  does the same, but yields to anyone who is not itself.
* `robot.do` is refused unless the policy is driving (`robot.enable
  {on: true}`, the pad's Start) and the robot has reached its home pose
  (`robot.policies.homed`, v30) -- `robotd/src/main.rs`, `dispatch`.
* The idle look-around takes the head 2 s after the last head command
  (`[idle] after_s`, `robotd/src/idle_head.rs`), so a head the agent placed
  is re-sent while it is held.
* Hearing is `robot.state.hearing {petting, noises, voices}`: a level and
  two counters that start at zero with `robotd` and count everything the
  microphone heard, the duck's own voice included (v60, `HearingState`).
* A configured skill whose file will not load is left out alone (v79):
  it is missing from `do_names` and from `robot.subscribe`'s `skills`,
  `robot.skills` lists it with `error` (`SkillParams.error`), and
  `robot.do` refuses it with that reason (`dropped_skill`,
  `robotd/src/main.rs`).
* Roller mode (`[policy] mode = "roller"`, `PoliciesResult.mode`):
  `robot.autonomous {active: true}` is refused (`ROLLER_NOT_AUTONOMOUS`),
  `robot.do sit_toggle` on a standing roller is refused
  (`control::ROLLER_NO_SIT`, `pose_refusal`), and the standing network is
  reserved for getting up after a fall (`reserve_stand_for_getup`,
  `set_standing_disabled`): it never drives otherwise, so on a roller the
  stream's `policy` reads `stand` only while the walking gait is getting the
  robot up -- with the client's twist, head and body withheld and the mouth
  live (`Controller::route`, `robotd/src/control.rs`). `move.applied` is the
  loop's command, not the network's, so it does not show the withholding.
* The camera is `mediad`'s `media.frame` on `/run/mediad/media.sock`: a
  JSON-RPC header (`MediaFrameHeader`), then exactly `bytes` raw UYVY bytes,
  one frame per connection (`mediad/src/frame.rs`). Colour conversion and
  the mount rotation follow `uyvy/src/lib.rs`, `rgb_from_uyvy`. mediad
  exits when its WebRTC sink takes no frame for 10 s (`mediad/src/wedge.rs`)
  and systemd starts it again (`Restart=always`, `RestartSec=5s`), so a
  frame call can fail for a few seconds and then work.

The wire is a transport (`rpc.py`): robotd's own unix socket here, or the
rendezvous control lane (`rendezvous.py`) for a duck that is not on this
machine's network. Everything above is true over both; what differs -- how
often a held twist may be refreshed, how fast state can stream, whether
robotd learns this client's name -- is a fact the transport states and this
body reads (`RpcTransport.min_move_hz`, `max_state_hz`, `names_client`).

What the robot cannot do, and so this body never claims: it has no API to
play arbitrary audio (robotd owns the PCM device and plays only its voice
bank and emotion wavs), so there is no SPEAKER; and the microphone reaches a
client only through the pet-detect classifier's counters, so there is no
MIC, only HEARING. Speech plays on the host until upstream grows a route.
"""

from __future__ import annotations

import collections
import io
import json
import logging
import math
import os
import random
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from .. import contract as c
from ..contract import BodyError, Channel, Heard, HeardKind
from .rpc import RpcTransport, UnixRpcTransport
from .rpc import unix_connect as _unix_connect

log = logging.getLogger(__name__)

# The protocol version this client was written against, sent in `hello`.
API_VERSION = 79
# The oldest robotd this body will drive. v60 added `hello.client` and
# `move.source`; without them a gamepad taking over is invisible, and an
# agent that cannot see a human take over would fight them. (A v59 robotd
# refuses a hello carrying `client` with INVALID_PARAMS anyway.)
MIN_API_VERSION = 60

# PoliciesResult.mode / ModeResult.mode for a robot on wheels.
ROLLER = "roller"

DEFAULT_SOCKET = "/run/robotd.sock"          # duck_ipc_proto::socket::ROBOT
MEDIA_SOCKET = "/run/mediad/media.sock"      # duck_ipc_proto::socket::MEDIA

# duck_ipc_proto::SoundTag, snake_case on the wire. `wheee` is the held ride:
# sent once it starts, and decays through its end segment when no further
# hold arrives, so a one-shot request plays it whole.
SOUND_TAGS = ("alarm", "greet", "inquire", "peck", "chirp", "coo", "wheee",
              "bwep")

# What padd names itself in hello (padd/src/main.rs).
GAMEPAD_CLIENT = "padd"

# robotd's default `[safety] deadman_ms`. Not read from the robot (no API
# exposes it); used only to refuse a pacing rate that could not beat it.
DEADMAN_S = 0.5
# How long another client's twist must have been stale before this body
# drives again -- autod's number for the pad (autonomous.md section 3).
RESUME_AFTER_S = 1.0
# How often a held head target is re-sent: well inside `[idle] after_s`
# (2 s), so the look-around never starts under a head the agent placed.
# The default on robotd's socket; a transport may say otherwise
# (RpcTransport.head_hold_s).
HEAD_HOLD_S = 0.5

# duck_control::model::MOUTH_CLOSED / MOUTH_OPEN: the mouth's travel, which
# `robot.mouth {open}` maps 0..1 onto. Used to read the measured mouth joint
# back as an opening.
MOUTH_CLOSED_RAD = math.radians(-5.0)
MOUTH_OPEN_RAD = math.radians(30.0)
MOUTH_JOINT = 9                              # JOINT_NAMES[9] == "mouth"

# duck_ipc_proto::code
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
BUSY = 1
PROTOCOL_MISMATCH = 3

_HEADER_MAX = 4096       # robotctl/src/frame.rs reads at most this per header
_FRAME_MAX = 16 << 20    # MediaFrameHeader::valid_uyvy's bound
_AUTO = object()


class RobotdBody:
    """The Body protocol over robotd's API, on any JSON-RPC transport.

    One logical connection carries everything: requests (matched to their
    answers by id, in the transport), the continuous intents, and the
    `robot.state` stream it subscribes to. On robotd's own socket that is
    one unix connection -- robotd serves exactly that shape, a subscribed
    connection still answering requests (`handle_connection` in
    robotd/src/main.rs). Over the rendezvous it is one session whose lines
    mediad spreads over a connection per lane (upstream:mediad/src/
    upstream.rs, `Pool`); the body cannot tell, and does not need to.

    Three threads of its own: a pacer that keeps a held twist (and head)
    alive, and, after a drop, a reconnector; the transport adds its reader.

    On a dropped connection the held twist is *discarded*, not resumed:
    robotd's deadman stopped the robot when the twists stopped arriving,
    and moving again after a gap the agent never saw would be motion nobody
    asked for. Calls raise a retryable BodyError until the connection is
    back; then the agent has to ask again.
    """

    name = "robotd"

    def __init__(self, sock_path: str = DEFAULT_SOCKET, *,
                 client: str = "avatar", move_hz: float | None = None,
                 state_hz: int | None = None, connect_timeout: float = 5.0,
                 call_timeout: float = 5.0, camera_sock=_AUTO,
                 camera_http: str | None = None, transport=None,
                 frame_source=None,
                 auto_enable: bool = True, take_autonomy: bool = True,
                 strict_api: bool = False, reconnect: bool = True,
                 health_ttl: float = 2.0, enable_timeout: float = 8.0,
                 frame_retry_s: float = 1.0):
        # `transport`: an RpcTransport, or (as before transports existed) a
        # connect function `(path, timeout) -> socket` for robotd's socket.
        if isinstance(transport, RpcTransport):
            t = transport
        else:
            t = UnixRpcTransport(sock_path, transport)
        if move_hz is None:
            move_hz = t.default_move_hz
        if state_hz is None:
            state_hz = t.default_state_hz
        if move_hz < t.min_move_hz:
            raise ValueError(
                f"move_hz={move_hz} resends a twist every "
                f"{1000 / move_hz:.0f} ms; robotd's deadman is "
                f"{DEADMAN_S * 1000:.0f} ms, so over {t.peer} pace at "
                f"{t.min_move_hz:g} Hz or more (upstream sends 20-50)")
        if move_hz > t.max_move_hz:
            if t.max_move_hz >= 50:
                raise ValueError("move_hz above 50 is faster than robotd's "
                                 "50 Hz control loop reads it")
            raise ValueError(
                f"move_hz above {t.max_move_hz:g} is more than {t.peer} "
                f"can carry (see {type(t).__name__}.max_move_hz)")
        if t.max_state_hz is not None and state_hz > t.max_state_hz:
            raise ValueError(
                f"state_hz={state_hz} is more than {t.peer} can deliver; "
                f"ask for {t.max_state_hz} Hz or less "
                f"(see {type(t).__name__}.max_state_hz)")
        if client == GAMEPAD_CLIENT:
            raise ValueError(f"{client!r} is the gamepad's name; an agent "
                             f"that called itself that would yield to "
                             f"nobody and be yielded to by everyone")
        self._t = t
        self.sock = sock_path
        self.client = client
        self.move_period = 1.0 / move_hz
        self.state_hz = int(state_hz)
        self.head_hold_s = t.head_hold_s
        self.connect_timeout = connect_timeout
        self.call_timeout = call_timeout
        self.auto_enable = auto_enable
        self.take_autonomy = take_autonomy
        self.strict_api = strict_api
        self.reconnect = reconnect
        self.health_ttl = health_ttl
        self.enable_timeout = enable_timeout
        self.frame_retry_s = frame_retry_s
        self.camera_http = camera_http
        if camera_sock is _AUTO:
            camera_sock = (self._default_camera_sock(sock_path)
                           if isinstance(t, UnixRpcTransport) else None)
        self.camera_sock = camera_sock
        self._frame_source = frame_source

        self._lock = threading.RLock()
        self._closers: list = []
        self._closing = False
        self._gen = 0
        self._connected = False      # transport up: requests may flow
        self._ready = False          # hello and subscribe done: intents may
        self._first_state = threading.Event()
        self._wake = threading.Event()

        # What the robot told us.
        self.hello: dict = {}
        self._subscribed: dict = {}
        self._state: dict | None = None
        self._state_t = 0.0
        self._health: dict | None = None
        self._health_t = 0.0
        # robot.policies, cached like health: the mode (walk or roller) and
        # whether the duck is in its seat, neither of which is on the stream.
        self._policies: dict | None = None
        self._policies_t = 0.0
        self.reconnects = 0

        # What we are holding.
        self._intent: tuple[float, float, float] | None = None
        self._head_target: tuple[float, float, float, float] | None = None
        self._head_sent = 0.0
        self._enabled_once = False
        self._autonomy_checked = False
        self._restore_autonomy = False

        # Who else is driving (see _on_state).
        self._yield_to: str | None = None
        self._stale_since: float | None = None

        # Hearing: counters -> events.
        self._hearing_last: dict | None = None
        self._heard: collections.deque[Heard] = collections.deque(maxlen=256)
        self._last_sound_t = 0.0

        self._camera_ok = False

        t.subscribe("robot.state", self._on_state)
        t.on_lost(lambda gen, why: self._lost(gen, why))
        if frame_source is not None:
            frame_source.attach(self._request)
        try:
            self._connect()        # raises BodyError if robotd is not there
        except BaseException:
            t.close()
            raise
        # The channel set depends on the first frame (hearing is absent
        # while pet-detect is off), so give the stream a moment. A robot
        # whose servo power is off never completes a control tick and
        # sends no frames at all; that is reported by state(), not here.
        self._first_state.wait(min(1.0, connect_timeout))
        self._camera_ok = self._probe_camera()

        self._pacer = threading.Thread(target=self._pace, daemon=True,
                                       name="robotd-pacer")
        self._pacer.start()

    @property
    def transport(self) -> RpcTransport:
        return self._t

    @staticmethod
    def _default_camera_sock(sock_path: str) -> str | None:
        """On the robot, mediad's socket; beside a forwarded robotd socket,
        the `media.sock` ssh_forward() puts there; otherwise none."""
        if os.path.abspath(sock_path) == DEFAULT_SOCKET:
            return MEDIA_SOCKET
        sibling = os.path.join(os.path.dirname(os.path.abspath(sock_path)),
                               "media.sock")
        return sibling if os.path.exists(sibling) else None

    # ---------------- connection ----------------

    def _connect(self) -> None:
        gen = self._t.connect(self.connect_timeout)   # raises BodyError
        with self._lock:
            self._gen = gen
            self._connected = True
            self._ready = False
            self._first_state.clear()
            self._hearing_last = None
        try:
            self._handshake()
        except BaseException:
            self._drop(gen, reconnect=False)
            raise
        with self._lock:
            # Only now: a twist sent before hello would sit in the slot
            # with no name on it, and nobody could yield to it.
            self._ready = gen == self._gen and self._connected

    def _handshake(self) -> None:
        # Over robotd's socket robotd answers this and keeps the name for
        # every robot.move on the connection. Over the rendezvous lane mediad
        # routes `hello` to updaterd (`Call::Hello => (Updater, Prompt)`,
        # upstream:duck-ipc-proto/src/lib.rs `destination`) -- the same
        # release's version, so the handshake still checks what it checks,
        # but robotd never hears the name (`names_client` is False there).
        try:
            hello = self._request("hello", {"api_version": API_VERSION,
                                            "client": self.client})
        except BodyError as e:
            code = getattr(e, "code", None)
            if code in (INVALID_PARAMS, PROTOCOL_MISMATCH):
                raise BodyError(
                    f"robotd refused our hello ({e.reason}). A robotd "
                    f"older than API v{MIN_API_VERSION} cannot name its "
                    f"clients, so an agent could not see a gamepad take "
                    f"over; update the robot (robotctl update apply)."
                ) from e
            raise
        theirs = int(hello.get("api_version", 0))
        if theirs < MIN_API_VERSION:
            raise BodyError(
                f"robotd speaks API v{theirs}; RobotdBody needs "
                f"v{MIN_API_VERSION}+ (hello.client and move.source) so "
                f"it can yield to a gamepad. Update the robot.")
        if theirs != API_VERSION:
            # Upstream's rule (duck-ipc-proto API_VERSION doc): a version
            # difference is reported and refused nowhere; a call whose
            # shape moved fails by name (METHOD_NOT_FOUND / INVALID_PARAMS)
            # on that call alone. So: say it once and carry on, unless
            # the caller asked for lockstep.
            msg = (f"robotd speaks API v{theirs}, this client v"
                   f"{API_VERSION}: calls whose shape moved will be "
                   f"refused by name")
            if self.strict_api:
                raise BodyError(msg + " (strict_api=True refuses any skew)")
            log.warning(msg)
        self.hello = hello
        sub = self._request("robot.subscribe", {"hz": self.state_hz})
        with self._lock:
            self._subscribed = sub if isinstance(sub, dict) else {}
        try:
            self.policies()               # the mode, before the first frame
        except BodyError as e:
            log.debug("robot.policies: %s", e.reason)

    def _lost(self, gen: int, why: str) -> None:
        log.debug("%s: %s", self._t.peer, why)
        self._drop(gen)

    def _drop(self, gen: int, *, reconnect: bool = True) -> None:
        with self._lock:
            if gen != self._gen or not self._connected:
                return
            self._connected = False
            self._ready = False
            # Nothing held survives a drop: the deadman has already stopped
            # the robot, and resuming would be motion nobody asked for.
            self._intent = None
            self._head_target = None
            self._enabled_once = False   # robotd may have restarted limp
            self._subscribed = {}
            self._policies = None        # and in another mode
            closing = self._closing
        self._t.disconnect(gen)          # fails every call still waiting
        if reconnect and self.reconnect and not closing:
            log.warning("%s connection lost; reconnecting", self._t.peer)
            threading.Thread(target=self._reconnect, daemon=True,
                             name="robotd-reconnect").start()

    def _reconnect(self) -> None:
        first, cap = self._t.reconnect_backoff
        delay = first
        while not self._closing:
            # With ~10% jitter: a fleet of clients redialling a restarted
            # rendezvous in lockstep is a self-inflicted outage
            # (remote-access-design.md section 3.4).
            if self._wake.wait(delay * (1.0 + 0.1 * random.random())):
                return                    # closing
            try:
                self._connect()
            except BodyError as e:
                log.debug("reconnect failed: %s", e.reason)
                # A refusal no retry fixes (a token the rendezvous does not
                # know, a robotd too old) is asked again at the slowest
                # cadence, not hammered.
                delay = min(delay * 2, cap) if e.retryable else cap
                continue
            with self._lock:
                self.reconnects += 1
            log.warning("%s connection back (reconnect #%d)", self._t.peer,
                        self.reconnects)
            return

    # ---------------- wire ----------------

    def _notify(self, method: str, params: dict) -> None:
        """A continuous intent: no id, no reply (Request::notify)."""
        self._t.notify(method, params)

    def _request(self, method: str, params: dict | None = None,
                 timeout: float | None = None):
        with self._lock:
            if not self._connected:
                raise BodyError(f"{self._t.peer} connection is down; "
                                f"reconnecting", retryable=True)
        reply = self._t.call(method, params, timeout or self.call_timeout)
        err = reply.get("error")
        if err:
            code = err.get("code")
            text = err.get("message", "")
            if code == METHOD_NOT_FOUND:
                text += (f" (this robotd has no {method}; it speaks API "
                         f"v{self.hello.get('api_version', '?')})")
            e = BodyError(f"{method}: [{code}] {text}",
                          retryable=code == BUSY)
            e.code = code
            raise e
        return reply.get("result")

    def _intent_call(self, method: str, params: dict | None = None) -> dict:
        """A discrete intent: IntentResult, where `accepted: false` is the
        robot declining with a reason -- surfaced as a BodyError carrying
        robotd's own words, which are written to be shown to a person."""
        result = self._request(method, params) or {}
        if not result.get("accepted", False):
            raise BodyError(f"robotd refused {method}: "
                            f"{result.get('reason') or 'no reason given'}")
        return result

    # ---------------- the state stream ----------------

    def _on_state(self, frame: dict) -> None:
        now = time.monotonic()
        mv = frame.get("move") or {}
        src = mv.get("source")
        stale = "deadman" in (mv.get("limited_by") or [])
        other_live = bool(src) and src != self.client and not stale
        with self._lock:
            self._state = frame
            self._state_t = now
            if other_live:
                # Someone else's twist is in the slot and fresh: they are
                # driving. Let go of everything we were holding, as autod
                # does for the pad, and send nothing until they stop.
                if self._yield_to != src:
                    log.warning("%s is driving; %s yields", src, self.client)
                self._yield_to = src
                self._stale_since = None
                self._intent = None
                self._head_target = None
            elif self._yield_to is not None:
                if self._stale_since is None:
                    self._stale_since = now
                elif now - self._stale_since >= RESUME_AFTER_S:
                    log.info("%s's twist went stale; %s may drive again",
                             self._yield_to, self.client)
                    self._yield_to = None
                    self._stale_since = None
            self._hear(frame.get("hearing"), now)
        self._first_state.set()

    def _hear(self, hearing: dict | None, now: float) -> None:
        """Counter deltas -> Heard events. Called under the lock."""
        if hearing is None:
            return
        last, self._hearing_last = self._hearing_last, dict(hearing)
        if last is None:
            return                        # first look sets the baseline
        t = c.now()
        # robotd counts its own voice too (HearingState doc); what follows
        # one of our own sounds closely is marked, not dropped.
        source = ("robot-mic/self" if now - self._last_sound_t < 1.5
                  else "robot-mic")
        for key, kind in (("voices", HeardKind.VOICE),
                          ("noises", HeardKind.SOUND)):
            new, old = int(hearing.get(key, 0)), int(last.get(key, 0))
            if new < old:
                continue                  # robotd restarted: new baseline
            for _ in range(min(new - old, 16)):
                self._heard.append(Heard(kind=kind, t=t, source=source))
        if hearing.get("petting") and not last.get("petting"):
            self._heard.append(Heard(kind=HeardKind.PETTING, t=t,
                                     source="robot-mic"))

    def drain_heard(self) -> list[Heard]:
        """Everything heard since the last drain, oldest first."""
        with self._lock:
            out = list(self._heard)
            self._heard.clear()
        return out

    heard = drain_heard

    # ---------------- the pacer ----------------

    def _pace(self) -> None:
        nxt = time.monotonic()
        while not self._closing:
            with self._lock:
                ok = self._ready and self._yield_to is None
                intent = self._intent if ok else None
                head = self._head_target if ok else None
                head_due = (head is not None and
                            time.monotonic() - self._head_sent >=
                            self.head_hold_s)
            try:
                if intent is not None:
                    self._send_twist(intent)
                if head_due:
                    self._send_head(head)
            except BodyError as e:
                # The transport handles a drop. A carrier that had to stop
                # sending (the rendezvous rate-limiting this token) says so
                # with `drop_intent`: the deadman has stopped the robot by
                # the time it may send again, and resuming then would be
                # motion after a gap the agent never saw -- the same rule as
                # a dropped connection.
                if getattr(e, "drop_intent", False):
                    with self._lock:
                        self._intent = None
                        self._head_target = None
            nxt += self.move_period
            delay = nxt - time.monotonic()
            if delay < 0:
                nxt = time.monotonic()    # fell behind: don't burst
                delay = 0
            if self._wake.wait(delay):
                return

    def _send_twist(self, twist) -> None:
        vx, vy, wz = twist
        self._notify("robot.move", {"vx": vx, "vy": vy, "vyaw": wz})

    def _send_head(self, head) -> None:
        n, p, y, r = head
        self._notify("robot.head", {"neck_pitch": n, "head_pitch": p,
                                    "head_yaw": y, "head_roll": r})
        with self._lock:
            self._head_sent = time.monotonic()

    # ---------------- claiming the body ----------------

    def _claim(self, what: str) -> None:
        """Gate every motion channel: connected, not yielding, and the
        duck's own brain switched off while we drive."""
        with self._lock:
            if self._closing:
                raise BodyError("body is closed")
            if not self._ready:
                raise BodyError("robotd connection is down; reconnecting",
                                retryable=True)
            if self._yield_to is not None:
                raise BodyError(
                    f"{self._yield_to} is driving; {what} waits until its "
                    f"twist has been stale for {RESUME_AFTER_S:.0f} s",
                    retryable=True)
            check = self.take_autonomy and not self._autonomy_checked
        if check:
            self._take_autonomy()

    def _take_autonomy(self) -> None:
        # autod yields to padd and to nobody else, so with the duck on its
        # own it would fight us. Switch it off while we drive and put it
        # back on close: it is the owner's setting, not ours. A roller never
        # has it on (robotd refuses it, and a switch to roller turns it
        # off), so there is nothing to take there.
        mode = self._request("robot.mode") or {}
        if mode.get("autonomous"):
            self._intent_call("robot.autonomous", {"active": False})
            with self._lock:
                self._restore_autonomy = True
            log.warning("switched the duck's own brain (autod) off while "
                        "%s drives; close() switches it back on", self.client)
        with self._lock:
            self._autonomy_checked = True

    # ---------------- contract ----------------

    def on_close(self, fn) -> None:
        self._closers.append(fn)

    def channels(self) -> frozenset[Channel]:
        ch = {Channel.MOVE, Channel.HEAD, Channel.MOUTH, Channel.SKILLS,
              Channel.SOUND_BANK, Channel.POLICY}
        with self._lock:
            if self._state is not None and self._state.get("hearing"):
                ch.add(Channel.HEARING)
        if self._camera_ok:
            ch.add(Channel.CAMERA)
        return frozenset(ch)

    def state(self) -> c.BodyState:
        with self._lock:
            if self._closing:
                raise BodyError("body is closed")
            if not self._ready:
                raise BodyError("robotd connection is down; reconnecting",
                                retryable=True)
            s = self._state
            age = time.monotonic() - self._state_t
        if s is None or age > self._t.state_stale_s:
            # No frames: robotd's control loop is not ticking. The usual
            # cause is servo power off, and robot.health names it.
            try:
                why = self.health().get("reason") or "no reason given"
            except BodyError as e:
                why = e.reason
            raise BodyError(f"robotd sends no state frames "
                            f"({'none yet' if s is None else f'{age:.1f} s'}"
                            f"); robot.health says: {why}", retryable=True)
        try:
            health = self.health()
        except BodyError:
            health = {}
        try:
            self._cached_policies()
        except BodyError:
            pass                          # mode unknown: read as walk
        return self._to_state(s, health)

    def _to_state(self, s: dict, health: dict) -> c.BodyState:
        mv = s.get("move") or {}
        safety = s.get("safety") or {}
        odom = s.get("odom") or {}
        applied = list(mv.get("applied") or (0.0, 0.0, 0.0))
        joints = s.get("joints") or []
        policy = s.get("policy", "")
        mouth = None
        if len(joints) > MOUTH_JOINT:
            mouth = c.clamp((joints[MOUTH_JOINT] - MOUTH_CLOSED_RAD) /
                            (MOUTH_OPEN_RAD - MOUTH_CLOSED_RAD), 0.0, 1.0)
        mode = self.mode()
        # A roller reserves its standing network for getting up after a
        # fall, so `stand` on a roller is that get-up and nothing else:
        # robotd is ignoring the client's twist, head and body meanwhile.
        getting_up = (mode == ROLLER and policy == "stand" and
                      not safety.get("picked_up"))
        if getting_up or policy == "limp_pose":
            # limp_pose: the limp-fall sequence posing a landed robot back
            # to standing, before the standing network takes it.
            activity = "getting_up"
        elif safety.get("fallen"):
            activity = "fallen"
        elif policy == "limp_fall":
            # Soft through a fall the predictor saw coming, before the
            # fall verdict: not a trick, or a fall would look like one.
            activity = "falling"
        elif safety.get("picked_up"):
            activity = "picked_up"
        elif policy == "rest":
            activity = "resting"          # the shutdown, seat to rest pose
        elif policy in ("walk", "stand"):
            activity = ("walking" if any(abs(v) > 1e-3 for v in applied)
                        else "standing")
        elif policy in ("held", "homing", ""):
            activity = policy or "held"
        else:
            activity = f"trick:{policy}"       # a skill's name, or name:unwind
        battery = (health.get("battery") or {}).get("percent")
        with self._lock:
            yielding = self._yield_to
        limited = list(mv.get("limited_by") or [])
        extra = {
            "policy": policy,
            "requested": mv.get("requested"),
            "limited_by": limited,
            # Over a transport that cannot name this client to robotd, a
            # twist with no name on it is (most likely) our own, so a fresh
            # nameless twist still counts as a live driver.
            "driver_live": (bool(mv.get("source")) or
                            not self._t.names_client) and
            "deadman" not in limited,
            "yielding_to": yielding,
            "limp": safety.get("limp"),
            "gravity": safety.get("gravity"),
            "autonomous": bool(s.get("autonomous")),
            "mode": mode or None,
            "loop_hz": (s.get("loop") or {}).get("hz"),
            "robot_t": s.get("t"),
            "api_version": self.hello.get("api_version"),
            "daemon_version": self.hello.get("daemon_version"),
            "reconnects": self.reconnects,
            "transport": self._t.kind,
        }
        if getting_up:
            extra["twist_withheld"] = True
        if s.get("hearing") is not None:
            extra["hearing"] = dict(s["hearing"])
        for key in ("degraded", "reason", "cpu_temp_c"):
            if health.get(key) is not None:
                extra[f"health_{key}"] = health[key]
        if health.get("battery"):
            extra["battery_v"] = health["battery"].get("volts")
        return c.BodyState(
            t=c.now(), body=self.name, simulated=False,
            position_m=tuple(odom.get("position") or (0.0, 0.0, 0.0)),
            yaw_rad=float(odom.get("yaw", 0.0)),
            upright=not safety.get("fallen", False),
            velocity=(applied[0], applied[1], applied[2]),
            head=tuple(s.get("head") or (0.0, 0.0, 0.0, 0.0)),
            mouth=mouth,
            activity=activity,
            controller=mv.get("source"),
            battery=None if battery is None else battery / 100.0,
            healthy=health.get("healthy"),
            extra=extra,
        )

    def health(self) -> dict:
        """robot.health, cached for `health_ttl` -- `robotctl monitor`
        polls it every 2 s for the same reason: none of it is on the
        state stream, and none of it changes fast."""
        with self._lock:
            if (self._health is not None and
                    time.monotonic() - self._health_t < self.health_ttl):
                return self._health
        h = self._request("robot.health") or {}
        with self._lock:
            self._health, self._health_t = h, time.monotonic()
        return h

    def _cached_policies(self) -> dict:
        """robot.policies, reused for `health_ttl` like robot.health: the
        mode and the seat are asked on every state() and do(), and change
        only when somebody switches mode or sits the duck."""
        with self._lock:
            if (self._policies is not None and
                    time.monotonic() - self._policies_t < self.health_ttl):
                return self._policies
        return self.policies()

    def _remember_policies(self, p: dict) -> dict:
        with self._lock:
            self._policies, self._policies_t = p, time.monotonic()
        return p

    def mode(self) -> str:
        """`walk` or `roller` (PoliciesResult.mode) as last read, or ""
        before robot.policies has answered. Read from the cache only, so
        it never blocks; state() keeps it fresh."""
        with self._lock:
            return str((self._policies or {}).get("mode") or "")

    def move(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self._claim("move")
        vx, vy, wz, _ = c.bound_twist(vx, vy, wz)
        with self._lock:
            self._intent = (vx, vy, wz)
        # Now, not on the next tick: an intent that waits 40 ms for the
        # pacer reads as lag.
        try:
            self._send_twist((vx, vy, wz))
        except BodyError as e:
            # A carrier that could not send it (rate-limited) must not
            # leave it held for the pacer to start later: the caller was
            # told it failed.
            if getattr(e, "drop_intent", False):
                with self._lock:
                    self._intent = None
            raise

    def stop(self) -> None:
        """Zero the twist and say so: one zero `robot.move` (the way padd
        lets go) and `robot.stop`, which robotd answers once the zero is in
        the slot. Never refused, and allowed while yielding -- it takes
        nothing from whoever is driving that their next frame won't give
        back. With the connection down there is nothing to send, and
        nothing to stop: no twist is arriving, so the deadman has."""
        with self._lock:
            self._intent = None
            connected = self._connected
        if not connected:
            return
        self._send_twist((0.0, 0.0, 0.0))
        self._intent_call("robot.stop")

    def head(self, neck_pitch, head_pitch, head_yaw, head_roll) -> None:
        self._claim("head")
        target, _ = c.bound_head((neck_pitch, head_pitch, head_yaw,
                                  head_roll))
        with self._lock:
            self._head_target = target
        self._send_head(target)

    def look(self, x: float, y: float, z: float,
             neck_pitch: float = 0.0) -> dict:
        """Aim the camera at a trunk-frame point (metres; z is from the
        trunk origin, the floor is ~0.12 m below). robotd solves the IK
        and answers with the joints it chose; those become the held head
        target, so the gaze survives the idle look-around."""
        self._claim("look")
        r = self._request("robot.look", {"x": x, "y": y, "z": z,
                                         "neck_pitch": neck_pitch}) or {}
        h = r.get("head") or {}
        with self._lock:
            self._head_target = (h.get("neck_pitch", 0.0),
                                 h.get("head_pitch", 0.0),
                                 h.get("head_yaw", 0.0),
                                 h.get("head_roll", 0.0))
            self._head_sent = time.monotonic()
        return r

    def release_head(self) -> None:
        """Stop holding the head; robotd's idle look-around resumes."""
        with self._lock:
            self._head_target = None

    def mouth(self, opening: float) -> None:
        self._claim("mouth")
        self._notify("robot.mouth", {"open": c.clamp(float(opening),
                                                     0.0, 1.0)})

    def skills(self) -> list[str]:
        """The names robot.do answers to, in robotd's own order
        (`do_names` in robotd/src/main.rs): ground_pick and sit_toggle
        when their networks are loaded, then the configured one-shots and
        the emotions, as robot.subscribe's acknowledgement lists them.

        A configured skill whose file would not load is not among them
        (v79): see skill_errors(). On a roller standing on its wheels
        `sit_toggle` is left out too, because robotd refuses it there
        (ROLLER_NO_SIT); a roller in its seat may still stand up with it.
        """
        with self._lock:
            sub = dict(self._subscribed)
        if not sub:
            sub = self._request("robot.subscribe",
                                {"hz": self.state_hz}) or {}
            with self._lock:
                self._subscribed = sub
        names = []
        if sub.get("ground_pick"):
            names.append("ground_pick")
        if sub.get("sitstand") and self._can_sit_toggle():
            names.append("sit_toggle")
        names += [n for n in sub.get("skills", []) if n not in names]
        return names

    def _can_sit_toggle(self) -> bool:
        try:
            pol = self._cached_policies()
        except BodyError:
            return True                   # can't tell: let robotd say
        return pol.get("mode") != ROLLER or bool(pol.get("sitting"))

    def skill_errors(self) -> dict[str, str]:
        """Configured skills robotd left out because their file would not
        load, with robotd's reason (robot.skills, `SkillParams.error`, v79).
        Such a skill is missing from skills() and robot.do refuses it; it
        stays out until its entry is fixed or removed (`robotctl policy`).
        Empty from a robotd too old to say."""
        try:
            r = self._request("robot.skills") or {}
        except BodyError as e:
            if getattr(e, "code", None) == METHOD_NOT_FOUND:
                return {}
            raise
        return {str(sk.get("name")): str(sk["error"])
                for sk in r.get("skills") or []
                if isinstance(sk, dict) and sk.get("error")}

    def do(self, skill: str, command=None) -> dict:
        """Run a one-shot skill (or toggle sit/stand).

        robot.do is refused unless the policy is driving, so the first
        do() of a connection sends `robot.enable {on: true}` -- the pad's
        Start, which stands a limp robot up -- and waits for the home pose.
        Once only: if the policy is off again later, somebody turned it
        off, and turning it back on behind their back is the thing autod
        is careful never to do. robotd's refusal is passed on instead.
        `command` is robot.do's per-run twist (API v77), taken only inside
        the range the skill declares on the robot.
        """
        self._claim("do")
        known = self.skills()
        if known and skill not in known:
            # Before enabling anything: a skill that would not load is
            # refused by robotd only once the robot is up and home, and
            # standing a duck up to be told no is motion nobody asked for.
            try:
                broken = self.skill_errors().get(skill)
            except BodyError:
                broken = None
            if broken:
                raise BodyError(f"robotd cannot run {skill!r}: it is "
                                f"configured but its policy would not "
                                f"load: {broken}")
            raise BodyError(f"robotd has no skill {skill!r}; it has "
                            f"{', '.join(known)}")
        enabled_now = False
        with self._lock:
            need = self.auto_enable and not self._enabled_once
        if need:
            self._intent_call("robot.enable", {"on": True})
            with self._lock:
                self._enabled_once = True
            enabled_now = True
            self._wait_homed()
        params: dict = {"skill": skill}
        if command is not None:
            params["command"] = [float(v) for v in command]
        try:
            res = self._intent_call("robot.do", params)
        except BodyError as e:
            if "home pose" not in e.reason:
                raise
            # A refusal that expires on its own (PoliciesResult.homed doc).
            self._wait_homed()
            res = self._intent_call("robot.do", params)
        finally:
            with self._lock:
                self._policies = None     # a sit_toggle moves the seat
        return {"accepted": True, "skill": skill, "enabled": enabled_now,
                **({"reason": res["reason"]} if res.get("reason") else {})}

    def _wait_homed(self) -> None:
        deadline = time.monotonic() + self.enable_timeout
        while True:
            homed = self.policies().get("homed")
            if homed is None or homed:     # None: a robotd too old to say
                return
            if time.monotonic() > deadline:
                raise BodyError(f"robot did not reach its home pose within "
                                f"{self.enable_timeout:.0f} s",
                                retryable=True)
            time.sleep(0.1)

    def sound(self, tag: str) -> None:
        if tag not in SOUND_TAGS:
            raise BodyError(f"robotd has no sound {tag!r}; its voice bank "
                            f"has {', '.join(SOUND_TAGS)}")
        with self._lock:
            if self._closing:
                raise BodyError("body is closed")
            self._last_sound_t = time.monotonic()
        self._intent_call("robot.sound", {"tag": tag})

    def set_autonomous(self, on: bool) -> None:
        """robot.autonomous: the duck's own brain (autod) on or off. A
        roller refuses `on` ("does not run in roller mode yet"), and the
        refusal is passed on."""
        self._intent_call("robot.autonomous", {"active": bool(on)})
        with self._lock:
            self._restore_autonomy = False
            self._autonomy_checked = True

    def policies(self) -> dict:
        """robot.policies: the mode, what each slot runs, the skills,
        homed/sitting."""
        return self._remember_policies(self._request("robot.policies") or {})

    def policy_load(self, slot: str | None, path: str | None) -> dict:
        """robot.loadPolicy: put an .onnx *already on the robot* in a slot
        (walk, stand, sitstand, ground_pick, kick_left, kick_right,
        roulade); path None drops that slot's override; both None puts
        every slot back. The swap happens at the home pose seconds later,
        so read policies() for what came of it. Fetching from the Hub is
        updaterd's job (robotctl policy load <slot> <repo>), not robotd's.
        """
        if path is not None and not os.path.isabs(path):
            raise BodyError(f"policy path must be absolute on the robot "
                            f"(robotd resolves nothing relative): {path!r}")
        if slot is None and path is not None:
            raise BodyError("a path needs a slot: there is no loading one "
                            "file into every slot")
        return self._intent_call("robot.loadPolicy",
                                 {"slot": slot, "path": path})

    def _mode_now(self) -> str:
        """The mode from a fresh read, "" if robotd will not say."""
        try:
            return str(self.policies().get("mode") or "")
        except BodyError:
            return ""

    # ---------------- camera ----------------

    def _probe_camera(self) -> bool:
        if self._frame_source is not None:
            # Configured and its dependencies importable. Whether the robot
            # can reach the receiver is learned on the first frame(), which
            # is also when the stream starts -- not here, where starting it
            # would cost the robot an encoder nobody has asked to watch.
            return self._frame_source.available()
        if self.camera_sock:
            try:
                conn = _unix_connect(self.camera_sock, 1.0)
            except OSError:
                conn = None
            if conn is not None:
                try:
                    conn.settimeout(1.0)
                    f = conn.makefile("rb")
                    _media_hello(conn, f, self.client)
                    return True
                except (OSError, ValueError, BodyError):
                    pass
                finally:
                    conn.close()
        # mediad's /frame costs a capture, so it is trusted, not probed.
        return bool(self.camera_http)

    def frame(self) -> c.Frame:
        """One fresh head-camera frame as a JPEG (mediad media.frame), or
        mediad's own upright PNG from its HTTP console as a fallback.

        Tried twice, `frame_retry_s` apart, when every route fails: mediad
        restarts itself when its WebRTC sink wedges (10 s with no frame
        taken, `mediad/src/wedge.rs`), and a call that lands in the gap
        finds no socket. systemd waits 5 s before starting it again, so a
        failure after the retry stays retryable.

        With a frame source (the rendezvous body's media.stream receiver)
        that is the camera, and it does its own waiting."""
        if self._frame_source is not None:
            with self._lock:
                if self._closing:
                    raise BodyError("body is closed")
            return self._frame_source.frame()
        try:
            return self._frame_once()
        except c.Unsupported:
            raise
        except BodyError as e:
            if not self.frame_retry_s or self._closing:
                raise
            log.info("no camera frame (%s); once more in %.1f s",
                     e.reason, self.frame_retry_s)
        if self._wake.wait(self.frame_retry_s):
            raise BodyError("body is closed")
        return self._frame_once()

    def _frame_once(self) -> c.Frame:
        errors = []
        if self.camera_sock:
            try:
                return media_frame(self.camera_sock, client=self.client)
            except (OSError, ValueError, BodyError) as e:
                errors.append(f"{self.camera_sock}: {e}")
        if self.camera_http:
            try:
                return http_frame(self.camera_http)
            except (OSError, ValueError) as e:
                errors.append(f"{self.camera_http}: {e}")
        if not errors:
            raise c.Unsupported(Channel.CAMERA, self.name)
        raise BodyError("no camera frame: " + "; ".join(errors),
                        retryable=True)

    # ---------------- lifecycle ----------------

    def close(self) -> None:
        with self._lock:
            if self._closing:
                return
            self._intent = None
            self._head_target = None
            restore = self._restore_autonomy
            connected = self._connected
        if connected:
            try:
                self.stop()
            except BodyError:
                pass
            if restore and self._mode_now() == ROLLER:
                # Somebody switched to roller while we drove, which
                # switches the duck's own brain off; robotd would refuse
                # it back on, and it is theirs to turn on in walk mode.
                log.warning("not switching the duck's own brain back on: "
                            "the robot is in roller mode now")
            elif restore:
                try:
                    self._intent_call("robot.autonomous", {"active": True})
                except BodyError:
                    pass
        if self._frame_source is not None:
            # While the transport is still up: stopping the robot's frame
            # stream is a call over it (media.stream {url: null}).
            try:
                self._frame_source.close()
            except Exception:
                log.exception("closing the frame source failed")
        with self._lock:
            self._closing = True
            gen = self._gen
        self._wake.set()
        self._drop(gen, reconnect=False)
        self._t.close()
        pacer = getattr(self, "_pacer", None)
        if pacer is not None and pacer is not threading.current_thread():
            pacer.join(timeout=1.0)
        for fn in self._closers:
            try:
                fn()
            except Exception:
                log.exception("closer failed")
        self._closers.clear()


# ---------------- mediad ----------------

def _media_hello(conn: socket.socket, f, client: str) -> dict:
    hello = {"jsonrpc": "2.0", "id": 1, "method": "hello",
             "params": {"api_version": API_VERSION, "client": client}}
    conn.sendall((json.dumps(hello) + "\n").encode())
    reply = _read_header(f)
    if reply.get("error"):
        raise BodyError(f"mediad refused hello: {reply['error']}")
    return reply.get("result") or {}


def _read_header(f) -> dict:
    line = f.readline(_HEADER_MAX + 1)
    if len(line) > _HEADER_MAX or not line.endswith(b"\n"):
        raise ValueError("invalid header line from mediad")
    return json.loads(line)


def valid_uyvy(h: dict) -> bool:
    """MediaFrameHeader::valid_uyvy, transcribed."""
    w, ht, n = h.get("width", 0), h.get("height", 0), h.get("bytes", -1)
    return (w > 0 and ht > 0 and w % 2 == 0 and h.get("format") == "UYVY"
            and h.get("rotate") in (0, 90, 180, 270) and n <= _FRAME_MAX
            and w * ht * 2 == n)


def uyvy_to_rgb(data: bytes, width: int, height: int, rotate: int = 0):
    """UYVY 4:2:2 -> upright RGB, exactly as `uyvy::rgb_from_uyvy` does it.

    BT.601 limited range in the same fixed point (the ISP's convention),
    chroma shared by each pixel pair, and the mount rotation applied
    (`rotate` is degrees clockwise the camera is mounted; the picture is
    turned that far clockwise to stand it up -- uyvy's `Turn`). Returns an
    (H, W, 3) uint8 array, H and W swapped for a quarter turn.
    """
    import numpy as np
    px = np.frombuffer(data, dtype=np.uint8, count=width * height * 2)
    px = px.reshape(height, width // 2, 4).astype(np.int32)
    u, y0, v, y1 = px[..., 0], px[..., 1], px[..., 2], px[..., 3]
    luma = np.stack((y0, y1), axis=-1).reshape(height, width) - 16
    u = np.repeat(u, 2, axis=1) - 128
    v = np.repeat(v, 2, axis=1) - 128
    r = (298 * luma + 409 * v + 128) >> 8
    g = (298 * luma - 100 * u - 208 * v + 128) >> 8
    b = (298 * luma + 516 * u + 128) >> 8
    rgb = np.clip(np.stack((r, g, b), axis=-1), 0, 255).astype(np.uint8)
    turns = {0: 0, 90: -1, 180: 2, 270: 1}[rotate % 360]
    return np.ascontiguousarray(np.rot90(rgb, k=turns)) if turns else rgb


def media_frame(path: str = MEDIA_SOCKET, *, client: str = "avatar",
                timeout: float = 5.0, quality: int = 85) -> c.Frame:
    """One frame from mediad's local socket, as a JPEG.

    The endpoint's own shape (mediad/src/frame.rs, robotctl/src/frame.rs):
    connect, hello, `media.frame`, read the header line, then exactly
    `bytes` raw bytes, and the connection is done. mediad waits for a fresh
    capture rather than handing back a cached one, bounded by 5 s.
    """
    from PIL import Image
    conn = _unix_connect(path, timeout)
    try:
        conn.settimeout(timeout)
        f = conn.makefile("rb")
        _media_hello(conn, f, client)
        req = {"jsonrpc": "2.0", "id": 2, "method": "media.frame"}
        conn.sendall((json.dumps(req) + "\n").encode())
        reply = _read_header(f)
        if reply.get("id") != 2:
            raise ValueError("media.frame answer does not match the request")
        if reply.get("error"):
            e = reply["error"]
            raise BodyError(f"mediad: [{e.get('code')}] {e.get('message')}",
                            retryable=True)
        h = reply.get("result") or {}
        if not valid_uyvy(h):
            raise ValueError(f"invalid UYVY geometry or size: {h}")
        data = f.read(h["bytes"])
        if len(data) != h["bytes"]:
            raise ValueError(f"short frame: {len(data)} of {h['bytes']} "
                             f"bytes")
    finally:
        conn.close()
    rgb = uyvy_to_rgb(data, h["width"], h["height"], h["rotate"])
    im = Image.fromarray(rgb, "RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return c.Frame(buf.getvalue(), "image/jpeg", im.width, im.height,
                 c.now(), "head")


def http_frame(url: str, timeout: float = 5.0) -> c.Frame:
    """mediad's console snapshot: GET /frame, an upright PNG, uncached.

    Bound to 127.0.0.1:8080 on the robot by default (mediad --host), so
    from a host it needs a forward (ssh_forward(http_port=...)).
    """
    import urllib.request

    from PIL import Image
    with urllib.request.urlopen(url, timeout=timeout) as r:
        if r.status != 200:
            raise OSError(f"HTTP {r.status}")
        data = r.read()
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
    return c.Frame(data, "image/png", w, h, c.now(), "head")


# ---------------- ssh ----------------

def parse_target(target: str) -> tuple[str, int | None]:
    """`user@host`, `user@host:2222` or `user@[v6addr]:2222` ->
    (ssh destination, port or None)."""
    user, at, host = target.rpartition("@")
    port = None
    if host.startswith("["):              # [v6addr] or [v6addr]:port
        addr, _, rest = host[1:].partition("]")
        if rest.startswith(":") and rest[1:].isdigit():
            port = int(rest[1:])
        host = addr
    elif host.count(":") == 1:            # host:port (a bare v6 has more)
        name, _, p = host.partition(":")
        if p.isdigit():
            host, port = name, int(p)
    return f"{user}{at}{host}", port


def ssh_forward_argv(target: str, forwards, *, ssh: str = "ssh",
                     extra_opts=()) -> list[str]:
    """The ssh command line for a set of `-L local:remote` forwards.

    `-N` (no command) and `-T` (no tty): the session exists only to carry
    the forwards. ExitOnForwardFailure makes a forward that cannot be set
    up kill ssh instead of leaving a session that forwards nothing;
    ServerAlive* notices a dead link in ~15 s; BatchMode refuses to sit at
    a password prompt nobody will answer (set up a key: ssh-copy-id);
    StreamLocalBindUnlink replaces a stale local socket file left by an
    earlier run. Unix-socket forwarding needs OpenSSH 6.7+ on both ends
    and sshd's AllowStreamLocalForwarding (default yes); upstream does not
    document this route, so it is unverified against the robot's sshd.
    """
    dest, port = parse_target(target)
    argv = [ssh, "-N", "-T",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes",
            "-o", "StreamLocalBindUnlink=yes"]
    if port is not None:
        argv += ["-p", str(port)]
    for local, remote in forwards:
        argv += ["-L", f"{local}:{remote}"]
    argv += list(extra_opts)
    argv.append(dest)
    return argv


class SshForward:
    """A running `ssh -N -L ...`, Popen-shaped enough for open_body
    (terminate/wait/poll/pid), that also removes the local socket files
    and its temporary directory when it ends."""

    def __init__(self, proc, directory: str, sockets: dict, owns_dir: bool,
                 log_path: str):
        self.proc = proc
        self.directory = directory
        self.sockets = sockets
        self._owns_dir = owns_dir
        self.log_path = log_path

    @property
    def pid(self):
        return self.proc.pid

    def poll(self):
        return self.proc.poll()

    def wait(self, timeout=None):
        return self.proc.wait(timeout)

    def stderr_text(self) -> str:
        try:
            with open(self.log_path, "rb") as f:
                return f.read().decode(errors="replace").strip()
        except OSError:
            return ""

    def terminate(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(3)
        self._cleanup()

    def _cleanup(self) -> None:
        for path in list(self.sockets.values()):
            if path.startswith("/") and os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        if self._owns_dir:
            shutil.rmtree(self.directory, ignore_errors=True)


def _answers_hello(path: str, timeout: float = 2.0) -> bool:
    """Does something on `path` answer a bare hello like robotd does?
    No `client` member, so even a robotd too old to take one answers."""
    try:
        conn = _unix_connect(path, timeout)
    except OSError:
        return False
    try:
        conn.settimeout(timeout)
        hello = {"jsonrpc": "2.0", "id": 1, "method": "hello",
                 "params": {"api_version": API_VERSION}}
        conn.sendall((json.dumps(hello) + "\n").encode())
        line = conn.makefile("rb").readline(_HEADER_MAX)
        return b'"result"' in line
    except OSError:
        return False
    finally:
        conn.close()


def ssh_forward(target: str, remote: str = DEFAULT_SOCKET, *,
                media: bool = True, media_remote: str = MEDIA_SOCKET,
                http_port: int | None = None, local_dir: str | None = None,
                timeout: float = 15.0, ssh: str = "ssh", extra_opts=(),
                popen=subprocess.Popen) -> tuple[str, SshForward]:
    """Forward robotd's unix socket (and mediad's, and optionally mediad's
    HTTP console) from `target` to this machine over ssh.

    Returns (local robotd socket, SshForward). The mediad socket, when
    forwarded, is `media.sock` beside the robotd one -- where RobotdBody
    looks for it -- and `forward.sockets` names every local end. Blocks
    until robotd answers a hello through the forward. A connect alone
    proves nothing: ssh accepts on the local socket first and dials the
    remote one only then, so a missing socket or a user outside the
    `robot` group shows up as a connection that closes unanswered (and a
    "open failed" line in ssh.log, quoted in the error on timeout).

    The remote user must be in the robot's `robot` group: both sockets are
    0660 root:robot. Forwarding a mediad socket that is not there costs
    nothing up front (the remote end is dialled per connection), so it is
    on by default; RobotdBody then simply finds no camera.
    """
    owns = local_dir is None
    directory = local_dir or tempfile.mkdtemp(prefix="duck-ssh-")
    sockets = {"robotd": os.path.join(directory, "robotd.sock")}
    forwards = [(sockets["robotd"], remote)]
    if media:
        sockets["mediad"] = os.path.join(directory, "media.sock")
        forwards.append((sockets["mediad"], media_remote))
    if http_port:
        sockets["http"] = f"http://127.0.0.1:{int(http_port)}/frame"
        forwards.append((str(int(http_port)), "127.0.0.1:8080"))
    argv = ssh_forward_argv(target, forwards, ssh=ssh, extra_opts=extra_opts)
    # ssh's stderr goes to a file, not a pipe: a long session that logs a
    # "channel open failed" per camera probe would fill a pipe nobody
    # drains, and a blocked ssh forwards nothing.
    log_path = os.path.join(directory, "ssh.log")
    with open(log_path, "wb") as errf:
        proc = popen(argv, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=errf)
    fwd = SshForward(proc, directory, sockets, owns, log_path)
    deadline = time.monotonic() + timeout
    while True:
        rc = proc.poll()
        if rc is not None:
            err = fwd.stderr_text()
            fwd.terminate()
            raise BodyError(f"ssh to {target} exited ({rc}): "
                            f"{err or 'no output'}", retryable=True)
        if _answers_hello(sockets["robotd"]):
            return sockets["robotd"], fwd
        if time.monotonic() > deadline:
            err = fwd.stderr_text()
            fwd.terminate()
            raise BodyError(f"robotd socket not reachable through ssh to "
                            f"{target} within {timeout:.0f} s"
                            f"{': ' + err if err else ''}", retryable=True)
        time.sleep(0.05)
