"""robotd over Pollen's rendezvous: an untethered duck, no ssh, no LAN.

Pollen's shipping images answer ssh only over USB-C, so robotd's socket
cannot be forwarded to a duck that is off the cable. What they document for
third parties instead is the rendezvous: the robot holds an outbound
connection to a Hugging Face Space, authenticated with its owner's account,
and a client on the same account reaches it through the same Space
(upstream:docs/faq.md; upstream:docs/design/remote-access-design.md section
3). Everything below is read off upstream's own client and robot code at
release 0.25.0 (API 79), not guessed:

* **The wire** (upstream:spaces/shared/wire.py; robot side
  upstream:mediad/src/relay.rs). Bearer = a Hugging Face token. `GET
  /events` is an SSE stream and it must be open first -- "`POST /send`
  before `GET /events` is a 400 -- identity comes from the bearer token and
  the stream is what binds it". Then `POST /send {"type":
  "setPeerStatus", "roles": ["listener"], ...}` and `POST /send {"type":
  "startSession", "peerId": <robot>}`, whose answer is **in the POST body**
  (`sessionStarted` / `sessionRejected` / `error`); `list` likewise.
  Everything else arrives on the stream.
* **The control lane** (remote-access-design.md section 3.8, relay.rs
  "A control lane that needs no candidate pair"): the rendezvous forwards
  every key of a `peer` envelope except `type` and `sessionId`, so
  `{"type": "peer", "sessionId": S, "rpc": <JSON-RPC object>}` reaches the
  robot, and mediad answers it with the same `session::run` and route table
  its datachannel uses (upstream:mediad/src/session.rs, route.rs). Replies
  and notifications come back as the same envelope on the stream. No WebRTC,
  no ICE, nothing a NAT can refuse.
* **The budget.** The rendezvous allows 1200 requests per 60 s per token,
  sliding, and going over earns a 429 on everything that token does
  (remote-access-design.md section 3.3; wire.py). The robot rations its
  own notifications on the lane to 400 a minute and drops the rest
  (`NOTIFICATIONS_PER_WINDOW`, relay.rs `Budget`) because a 429 on *its*
  token would take its lease -- its place in the owner's listing -- down.
  Replies are not rationed: each answers one of our requests, so our
  request rate is the robot's reply rate, spent from the robot's bucket.

What that means for a body, and what this transport therefore declares:

* `robot.state` at 5 Hz (300 of the lane's 400 notifications a minute,
  leaving room for anything else that streams), not 25.
* A held twist refreshed at 5 Hz (200 ms). robotd's deadman is 500 ms
  (`[safety] deadman_ms`, upstream:robotd-params/src/lib.rs) and nothing in
  API 79 lets a client lengthen it -- `MoveParams` is `{vx, vy, vyaw}` and
  denies unknown fields (upstream:duck-ipc-proto/src/lib.rs) -- so the
  refresh has to beat 500 ms *through an HTTP relay*. Two consecutive late
  posts stop the robot, which is the safe direction. Upstream calls this
  lane "not a teleop lane" (relay.rs) because of 50 Hz joystick streams;
  5 Hz behaviour-rate driving is 300 of our 1200 a minute and costs the
  robot nothing (notifications get no reply). It is bounded driving, with
  latency, not a joystick.
* `hello {client}` reaches updaterd, not robotd (`Call::Hello => (Updater,
  Prompt)`, duck-ipc-proto `destination`), and mediad opens its own robotd
  connections without a hello (upstream:mediad/src/upstream.rs `Pool::open`),
  so robotd never learns our name: while we drive, `move.source` is absent.
  A named client (the gamepad, `padd`) is still seen and yielded to.
* Client-side budgets keep us well under the 1200: at most 1000 posts a
  minute in all, of which robot.move refreshes may use 300 and everything
  else 700, and at most 600 requests a minute that the robot must answer.
  A 429 is a retryable BodyError; the transport then sends nothing until
  `Retry-After` has passed, and the body drops any held twist.

**One token, one peer.** Peers are keyed by token and a second `/events` on
the same token supersedes the first (remote-access-design.md section 3.7).
So the console page or another program signed in with the *same* token
takes turns with this one. Give the avatar a token of its own (same
account): `DUCK_HF_TOKEN` is read before `HF_TOKEN` for that reason.

**One consumer per robot.** The rendezvous answers `sessionRejected` with
`reason: robot_busy` and the `activeApp` holding it, and the robot's own
console counts (wire.py `start`). That is a retryable BodyError naming who.

The token is never logged, never put in an error, and never written
anywhere: it lives in this object for the life of the connection.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import queue
import threading
import time
from typing import Any

from ..contract import BodyError
from .rpc import RpcTransport

log = logging.getLogger(__name__)

# The Space the duck fleet registers with: `mediad::relay::DEFAULT_RENDEZVOUS`
# (upstream:mediad/src/relay.rs), overridable by the same environment
# variable upstream's clients read (upstream:spaces/shared/rendezvous.py).
DEFAULT_CENTRAL_URL = os.environ.get(
    "REACHY_CENTRAL_URL", "https://pollen-robotics-reachy-mini-central.hf.space"
).rstrip("/")

# `meta.kind` of a duck in the listing (rendezvous.py `DUCK`).
DUCK_KIND = "microduck"

# Named, with a link: an unnamed `python-*` client got a 429 from the edge in
# front of the Space before the rendezvous ever saw it (rendezvous.py,
# `USER_AGENT`).
USER_AGENT = ("microduck-mcp-avatar/1 "
              "(+https://github.com/aj-dev-smith/microduck-mcp)")

# The rendezvous's own limit, per token, sliding (remote-access-design.md
# section 3.3).
RATE_LIMIT = 1200
RATE_WINDOW_S = 60.0
# Ours, under it. See the module doc.
CLIENT_POSTS = 1000
CLIENT_MOVE_POSTS = 300
CLIENT_OTHER_POSTS = CLIENT_POSTS - CLIENT_MOVE_POSTS
CLIENT_REQUESTS = 600
# What the robot's lane lets through (relay.rs `NOTIFICATIONS_PER_WINDOW`).
LANE_NOTIFICATIONS = 400

# wire.py: a Space's egress and a cold Space on the other end.
CONNECT_TIMEOUT = 20.0
# The stream pings every 30 s when idle; two missed pings is a dead stream
# (remote-access-design.md section 3.3; wire.py `READ_TIMEOUT`).
READ_TIMEOUT = 90.0
# How long to wait out a 429 that names no Retry-After.
DEFAULT_RETRY_AFTER_S = 5.0


def token_from_env() -> str:
    """The avatar's Hugging Face token: `DUCK_HF_TOKEN`, else `HF_TOKEN`.

    Read from the environment only. A token of its own matters here because
    peers are keyed by token (see the module doc)."""
    token = (os.environ.get("DUCK_HF_TOKEN") or
             os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise BodyError(
            "no Hugging Face token: set DUCK_HF_TOKEN (a token of the duck "
            "owner's account kept for the avatar) or HF_TOKEN")
    return token


class Secret:
    """A value that prints as `<redacted>`: in a repr, a vars() dump, an
    f-string or a traceback's locals, it is never the token."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "<redacted>"

    __str__ = __repr__


class Window:
    """A sliding allowance: at most `allowance` takes per `seconds`."""

    def __init__(self, allowance: int, seconds: float = RATE_WINDOW_S,
                 clock=time.monotonic):
        self.allowance = allowance
        self.seconds = seconds
        self._clock = clock
        self._taken: collections.deque[float] = collections.deque()

    def _trim(self, now: float) -> None:
        while self._taken and now - self._taken[0] >= self.seconds:
            self._taken.popleft()

    def room(self) -> int:
        self._trim(self._clock())
        return self.allowance - len(self._taken)

    def take(self) -> bool:
        now = self._clock()
        self._trim(now)
        if len(self._taken) >= self.allowance:
            return False
        self._taken.append(now)
        return True

    def give_back(self) -> None:
        if self._taken:
            self._taken.pop()


class Duck:
    """One producer as `/api/robot-status` lists it (rendezvous.py `Robot`)."""

    def __init__(self, entry: dict[str, Any]):
        meta = entry.get("meta") or {}
        self.peer_id: str = entry.get("peerId") or entry.get("id") or ""
        self.name: str = (meta.get("name") or entry.get("robotName") or
                          "a robot with no name")
        self.kind: str | None = meta.get("kind")
        self.release: str = meta.get("release") or "release unknown"
        flag = meta.get("simulated")
        # A bool, or the string a GstStructure makes of it (rendezvous.py).
        self.simulated: bool = flag is True or str(flag).lower() == "true"
        self.busy: bool = bool(entry.get("busy"))
        self.active_app: str | None = entry.get("activeApp")
        self.age: float | None = entry.get("last_seen_age_seconds")

    def label(self) -> str:
        bits = [self.name]
        if self.simulated:
            bits.append("simulated")
        bits.append(self.release)
        if self.busy:
            bits.append(f"busy with {self.active_app or 'something'}")
        if self.age is not None and self.age > 60:
            bits.append(f"last heard from {self.age / 60:.0f} min ago")
        return " -- ".join(bits)

    def as_dict(self) -> dict:
        return {"name": self.name, "peer_id": self.peer_id,
                "release": self.release, "simulated": self.simulated,
                "busy": self.busy, "active_app": self.active_app}


def _httpx():
    try:
        import httpx
    except ImportError as e:              # a dependency of the package
        raise BodyError("the rendezvous transport needs httpx "
                        "(pip install httpx)") from e
    return httpx


def _who_answered(answer) -> str:
    """Which hop wrote a status the application could not have (rendezvous.py
    `_who_answered`). The token is never part of this."""
    names = ("retry-after", "server", "via", "x-request-id", "cf-ray",
             "content-type")
    bits = [f"{n}={answer.headers[n]}" for n in names if n in answer.headers]
    body = " ".join((answer.text or "").split())[:160]
    if body:
        bits.append(f"body={body!r}")
    return ", ".join(bits) or "no telltale headers"


def list_ducks(token: str, base: str = DEFAULT_CENTRAL_URL, *,
               timeout: float = CONNECT_TIMEOUT,
               client=None) -> tuple[list[Duck], list[str]]:
    """This account's ducks, and the names of whatever else it lists.

    `GET /api/robot-status`: one `whoami-v2` on the server, filtered to the
    token's account, and it opens no stream -- so it never supersedes a
    session this token is holding (upstream:spaces/shared/rendezvous.py
    module doc). It raises 401 and nothing else; a 429 here was written by
    an edge in front of the Space."""
    httpx = _httpx()
    own = client is None
    if own:
        client = httpx.Client(timeout=timeout)
    try:
        answer = client.get(f"{base}/api/robot-status", headers={
            "authorization": f"Bearer {token}", "user-agent": USER_AGENT})
    except httpx.HTTPError as e:
        raise BodyError(f"the rendezvous at {base} could not be reached: "
                        f"{type(e).__name__}: {e}", retryable=True) from None
    finally:
        if own:
            client.close()
    if answer.status_code == 401:
        raise BodyError("the rendezvous refused this Hugging Face token "
                        "(whoami-v2 did not recognise it); check "
                        "DUCK_HF_TOKEN / HF_TOKEN")
    if answer.status_code == 429:
        raise BodyError("something in front of the rendezvous answered 429 "
                        f"to the robot listing: {_who_answered(answer)}",
                        retryable=True)
    if answer.status_code != 200:
        raise BodyError(f"the rendezvous answered HTTP {answer.status_code} "
                        f"to the robot listing: {_who_answered(answer)}",
                        retryable=answer.status_code >= 500)
    try:
        listed = answer.json().get("robots") or []
    except (ValueError, AttributeError):
        raise BodyError("the rendezvous listing is not JSON",
                        retryable=True) from None
    ours, theirs = [], []
    for entry in listed:
        if not isinstance(entry, dict):
            continue
        duck = Duck(entry)
        if not duck.peer_id:
            continue
        if duck.kind == DUCK_KIND:
            ours.append(duck)
        else:
            theirs.append(f"{duck.name} ({duck.kind or 'no kind declared'})")
    return ours, theirs


def pick_duck(ducks: list[Duck], others: list[str], wanted: str) -> Duck:
    """`wanted` is a duck's name or its peer id; empty takes the only one."""
    if not ducks:
        also = f"; also listed: {', '.join(others)}" if others else ""
        raise BodyError(
            "no duck is online for this Hugging Face account -- a duck "
            "registers once it has been signed in (`robotctl account "
            f"login`) and is on a network{also}", retryable=True)
    if not wanted:
        if len(ducks) == 1:
            return ducks[0]
        raise BodyError("this account has several ducks; name one: " +
                        ", ".join(d.name for d in ducks))
    for duck in ducks:
        if wanted in (duck.name, duck.peer_id):
            return duck
    raise BodyError(f"no duck called {wanted!r} is online for this account; "
                    f"online: {', '.join(d.name for d in ducks)}",
                    retryable=True)


class RendezvousTransport(RpcTransport):
    """JSON-RPC to one duck as `peer` envelopes through the rendezvous."""

    kind = "rendezvous"
    peer = "robotd via the rendezvous"

    names_client = False
    min_move_hz = 4.0          # twice per deadman: one late post tolerated
    max_move_hz = 6.0          # CLIENT_MOVE_POSTS a minute
    default_move_hz = 5.0
    max_state_hz = 6           # LANE_NOTIFICATIONS / 60 s, rounded down
    default_state_hz = 5
    head_hold_s = 1.5          # inside robotd's 2 s idle look-around
    state_stale_s = 2.5        # a few frames' worth at 5 Hz, plus the relay
    reconnect_backoff = (1.0, 30.0)

    def __init__(self, robot: str, token: str, *,
                 base: str = DEFAULT_CENTRAL_URL,
                 label: str = "microduck-avatar",
                 posts_per_minute: int = CLIENT_POSTS,
                 move_posts_per_minute: int = CLIENT_MOVE_POSTS,
                 requests_per_minute: int = CLIENT_REQUESTS,
                 read_timeout: float = READ_TIMEOUT,
                 clock=time.monotonic):
        super().__init__()
        if not token:
            raise BodyError("no Hugging Face token for the rendezvous")
        self.robot = robot
        self.base = base.rstrip("/")
        self.label = label
        self.read_timeout = read_timeout
        self._token = Secret(token)
        self._clock = clock
        self._posts = Window(posts_per_minute, clock=clock)
        self._moves = Window(move_posts_per_minute, clock=clock)
        self._others = Window(posts_per_minute - move_posts_per_minute,
                              clock=clock)
        self._requests = Window(requests_per_minute, clock=clock)
        self._throttled_until = 0.0
        self._plock = threading.Lock()    # one POST at a time, in order
        self._stream = None
        self._streaming = None            # httpx clients: one per role,
        self._posting = None              # as wire.py learned to
        self._session_id: str | None = None
        self._ended_by_server = False
        self.duck: Duck | None = None
        self.account: str | None = None
        self.peer_id: str | None = None
        self.throttled = 0                # 429s seen

    def __repr__(self) -> str:
        return (f"RendezvousTransport(robot={self.robot!r}, "
                f"base={self.base!r})")

    @property
    def where(self) -> str:
        return f"{self.robot or 'the only duck'} via {self.base}"

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _auth(self) -> dict:
        return {"authorization": f"Bearer {self._token.reveal()}",
                "user-agent": USER_AGENT}

    # ---------------- opening ----------------

    def _open(self, gen: int, timeout: float) -> None:
        httpx = _httpx()
        self._shutdown()                  # whatever the last one left
        self._streaming = httpx.Client(timeout=httpx.Timeout(
            CONNECT_TIMEOUT, read=self.read_timeout))
        self._posting = httpx.Client(timeout=CONNECT_TIMEOUT)
        try:
            ducks, others = list_ducks(self._token.reveal(), self.base,
                                       client=self._posting)
            self.duck = pick_duck(ducks, others, self.robot)
            welcomed: queue.Queue = queue.Queue(maxsize=1)
            self._open_stream(gen, welcomed)
            try:
                welcome = welcomed.get(timeout=max(timeout, 1.0))
            except queue.Empty:
                raise BodyError("the rendezvous accepted the event stream "
                                "and never said welcome",
                                retryable=True) from None
            if isinstance(welcome, BodyError):
                raise welcome
            self.peer_id = welcome.get("peerId")
            self.account = welcome.get("username")
            log.info("rendezvous: welcome, account %s",
                     self.account or "unknown")
            # A name in the listing: the service reports a consumer's
            # `meta.name` back as `activeApp` (remote-access-design.md 3.7).
            self._post({"type": "setPeerStatus", "roles": ["listener"],
                        "meta": {"name": self.label}}, gen=gen)
            answer = self._post({"type": "startSession",
                                 "peerId": self.duck.peer_id}, gen=gen) or {}
            kind = answer.get("type")
            if kind == "sessionRejected":
                raise BodyError(
                    f"{self.duck.name} is busy with "
                    f"{answer.get('activeApp') or 'something else'} -- one "
                    f"consumer at a time, and the robot's own console "
                    f"counts", retryable=True)
            if kind == "error":
                raise BodyError("the rendezvous refused the session: "
                                f"{answer.get('details') or answer}",
                                retryable=True)
            if kind != "sessionStarted" or not answer.get("sessionId"):
                raise BodyError(f"startSession answered {kind or answer!r} "
                                f"rather than a session", retryable=True)
            with self._lock:
                self._session_id = answer["sessionId"]
                self._ended_by_server = False
            log.info("rendezvous: session open with %s (%s)",
                     self.duck.name, self.duck.release)
        except BaseException:
            self._shutdown()
            raise

    def _open_stream(self, gen: int, welcomed: queue.Queue) -> None:
        httpx = _httpx()
        request = self._streaming.build_request(
            "GET", f"{self.base}/events",
            headers={**self._auth(), "accept": "text/event-stream"})
        try:
            stream = self._streaming.send(request, stream=True)
        except httpx.HTTPError as e:
            raise BodyError(f"the rendezvous at {self.base} could not be "
                            f"reached: {type(e).__name__}: {e}",
                            retryable=True) from None
        if stream.status_code != 200:
            status = stream.status_code
            try:
                stream.read()
                said = _who_answered(stream)
            except httpx.HTTPError:
                said = "unreadable"
            stream.close()
            if status == 401:
                raise BodyError("the rendezvous refused this Hugging Face "
                                "token (whoami-v2 did not recognise it)")
            if status == 429:
                self._throttle(stream)
                raise BodyError("the rendezvous is rate-limiting this token "
                                f"({said})", retryable=True)
            raise BodyError(f"the event stream answered HTTP {status} "
                            f"({said})", retryable=True)
        with self._lock:
            self._stream = stream
        threading.Thread(target=self._pump, args=(stream, gen, welcomed),
                         daemon=True, name=f"rendezvous-sse-{gen}").start()

    # ---------------- the stream ----------------

    def _pump(self, stream, gen: int, welcomed: queue.Queue) -> None:
        """Read SSE frames: CRLF normalised (a proxy may rewrite line ends,
        wire.py `_pump`), `data:` lines joined, comments and `event: ping`
        ignored."""
        why = "the rendezvous closed the event stream"
        data: list[str] = []
        try:
            for line in stream.iter_lines():
                line = line.rstrip("\r")
                if line == "":
                    if data:
                        self._handle("\n".join(data), gen, welcomed)
                        data = []
                    continue
                if line.startswith(":"):
                    continue
                field, _, value = line.partition(":")
                if field == "data":
                    data.append(value[1:] if value.startswith(" ")
                                else value)
        except Exception as e:  # noqa: BLE001 - see below
            # Broad on purpose (wire.py `_pump`): closing the response from
            # another thread surfaces as whatever the reader was in the
            # middle of, and every one of those means the same thing here.
            why = f"the event stream failed: {type(e).__name__}"
        finally:
            with self._lock:
                mine = self._stream is stream
            if mine:
                try:
                    welcomed.put_nowait(BodyError(why, retryable=True))
                except queue.Full:
                    pass
                self._carrier_lost(gen, why)

    def _handle(self, raw: str, gen: int, welcomed: queue.Queue) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            log.warning("rendezvous: an event that is not JSON (%d bytes)",
                        len(raw))
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        if kind == "welcome":
            try:
                welcomed.put_nowait(msg)
            except queue.Full:
                pass                      # a second welcome supersedes nothing
            return
        if kind == "peer":
            rpc = msg.get("rpc")
            if rpc is None:
                # An `sdp` or `ice` for a negotiation this transport never
                # started (wire.py `_handle`): not ours, not an error.
                return
            with self._lock:
                ours = msg.get("sessionId") in (None, self._session_id)
            if ours and isinstance(rpc, dict):
                self._deliver(gen, rpc)
            return
        if kind in ("endSession", "sessionRejected"):
            with self._lock:
                sid = msg.get("sessionId")
                if sid is not None and sid != self._session_id:
                    return
                self._ended_by_server = True
            self._carrier_lost(gen, "the rendezvous ended the session: "
                               f"{msg.get('reason') or 'no reason given'}")
            return
        log.debug("rendezvous: %s", kind)

    # ---------------- sending ----------------

    def _throttle(self, answer) -> float:
        try:
            wait = float(answer.headers.get("retry-after", ""))
        except ValueError:
            wait = DEFAULT_RETRY_AFTER_S
        wait = min(max(wait, 1.0), RATE_WINDOW_S)
        with self._lock:
            self._throttled_until = max(self._throttled_until,
                                        self._clock() + wait)
            self.throttled += 1
        return wait

    def _budget(self, msg: dict) -> None:
        """Spend from the client-side windows, or refuse before posting."""
        now = self._clock()
        with self._lock:
            wait = self._throttled_until - now
        if wait > 0:
            e = BodyError(f"the rendezvous is rate-limiting this token; "
                          f"sending again in {math.ceil(wait)} s",
                          retryable=True)
            e.drop_intent = True
            raise e
        is_request = msg.get("id") is not None
        is_move = msg.get("method") == "robot.move" and not is_request
        with self._lock:
            lanes = ([self._moves] if is_move else [self._others]) + (
                [self._requests] if is_request else []) + [self._posts]
            spent = []
            for w in lanes:
                if not w.take():
                    for s in spent:
                        s.give_back()
                    which = ("robot.move refreshes" if w is self._moves else
                             "requests the robot must answer"
                             if w is self._requests else "posts")
                    e = BodyError(
                        f"client-side rendezvous budget: {w.allowance} "
                        f"{which} a minute, spent (the rendezvous allows "
                        f"{RATE_LIMIT} a minute per token and a 429 costs "
                        f"everything)", retryable=True)
                    e.drop_intent = is_move
                    raise e
                spent.append(w)

    def _send(self, msg: dict) -> None:
        with self._lock:
            sid, gen = self._session_id, self._gen
        if sid is None:
            raise BodyError(f"{self.peer} connection is down; reconnecting",
                            retryable=True)
        self._budget(msg)
        self._post({"type": "peer", "sessionId": sid, "rpc": msg}, gen=gen,
                   counted=True)

    def _post(self, message: dict, *, gen: int,
              counted: bool = False) -> dict | None:
        """`POST /send`; the body when the service answers in it
        (`startSession`, `list`), else None."""
        httpx = _httpx()
        if not counted:
            with self._lock:
                ok = self._posts.take()
            if not ok:
                    raise BodyError("client-side rendezvous budget spent",
                                retryable=True)
        client = self._posting
        if client is None:
            raise BodyError(f"{self.peer} connection is down; reconnecting",
                            retryable=True)
        try:
            with self._plock:
                answer = client.post(f"{self.base}/send", json=message,
                                     headers=self._auth())
        except httpx.HTTPError as e:
            raise BodyError(f"POST /send failed: {type(e).__name__}: {e}",
                            retryable=True) from None
        status = answer.status_code
        if status == 429:
            wait = self._throttle(answer)
            e = BodyError(f"the rendezvous is rate-limiting this token "
                          f"({RATE_LIMIT} requests a minute); waiting "
                          f"{wait:.0f} s before sending again",
                          retryable=True)
            e.drop_intent = True
            raise e
        if status == 400:
            # "this peer does not exist -- its event stream is gone"
            # (wire.py `_post`): reconnecting is the only remedy.
            self._carrier_lost(gen, "the rendezvous no longer knows this "
                               "peer (400): its event stream is gone")
            raise BodyError("the rendezvous lost this peer's event stream; "
                            "reconnecting", retryable=True)
        if status == 401:
            raise BodyError("the rendezvous refused this Hugging Face token")
        if status != 200:
            raise BodyError(f"POST /send answered HTTP {status}: "
                            f"{_who_answered(answer)}",
                            retryable=status >= 500)
        try:
            body = answer.json()
        except ValueError:
            return None
        if isinstance(body, dict) and body.get("type"):
            return body
        return None

    # ---------------- closing ----------------

    def _shutdown(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
            sid, self._session_id = self._session_id, None
            ended = self._ended_by_server
            streaming, self._streaming = self._streaming, None
            posting = self._posting
            gen = self._gen
        if sid is not None and not ended and posting is not None:
            # A teardown that cannot be delivered still ends this side: the
            # service's own endSession broadcast drops the robot's lane when
            # the stream goes (wire.py `stop`).
            try:
                self._post({"type": "endSession", "sessionId": sid},
                           gen=gen)
            except BodyError:
                pass
        if stream is not None:
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - the reader may hold it
                pass
        with self._lock:
            if self._posting is posting:
                self._posting = None
        for client in (streaming, posting):
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass

    def budget(self) -> dict:
        """What is left of each client-side window, for a status line."""
        with self._lock:
            wait = max(0.0, self._throttled_until - self._clock())
            return {"posts": self._posts.room(),
                    "move_posts": self._moves.room(),
                    "other_posts": self._others.room(),
                    "requests": self._requests.room(),
                    "throttled_for_s": math.ceil(wait * 10) / 10,
                    "throttled": self.throttled}


def main(argv=None) -> int:
    """`python -m microduck_mcp.avatar.bodies.rendezvous` -- the ducks this
    token's account can reach, by the names `robot+rendezvous://` takes. Opens
    no stream, so it never takes a session from anyone."""
    import sys
    try:
        ducks, others = list_ducks(token_from_env())
    except BodyError as e:
        print(e.reason, file=sys.stderr)
        return 1
    for duck in ducks:
        print(f"  {duck.name:<24} {duck.peer_id}  {duck.label()}")
    print(f"{len(ducks)} duck(s)" +
          (f"; also listed: {', '.join(others)}" if others else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
