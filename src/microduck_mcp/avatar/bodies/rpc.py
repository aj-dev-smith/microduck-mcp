"""JSON-RPC transports for RobotdBody: the wire, separated from the body.

RobotdBody speaks robotd's API -- `hello`, `robot.subscribe`, the
continuous intents, the discrete ones -- and none of that depends on how a
line reaches the robot. Upstream says the same of its own stack: the console's
datachannel, the LAN datachannel and the rendezvous control lane all carry
the same JSON-RPC lines, and `mediad`'s `session::run` serves every one of
them unchanged (upstream:mediad/src/session.rs, module doc;
upstream:spaces/shared/control.py, "Transport-agnostic, and that is now
load-bearing rather than tidy").

So a transport owns exactly three things:

* the carrier (a unix socket, or HTTP to the rendezvous) and its reader;
* the id space and the table of calls waiting for an answer, so a request
  blocks until its reply and a dropped carrier fails every waiter at once;
* the facts about the carrier a body has to respect -- how often it may
  refresh a held twist, how fast it may ask for state, whether robotd ever
  learns the client's `hello` name -- as class attributes a body reads.

It does not own the handshake, the subscription, reconnecting, or any
safety: those are the body's, and they are the same on every carrier.

Two implementations: `UnixRpcTransport` here (robotd's own socket, local or
ssh-forwarded) and `RendezvousTransport` in `rendezvous.py`.
"""

from __future__ import annotations

import itertools
import json
import logging
import socket
import threading
from collections.abc import Callable

from ..contract import BodyError

log = logging.getLogger(__name__)


class _Waiter:
    __slots__ = ("event", "reply")

    def __init__(self):
        self.event = threading.Event()
        self.reply: dict | None = None


class RpcTransport:
    """Requests out, answers and notifications in, over some carrier.

    Subclasses implement `_open`, `_send` and `_shutdown`, and their reader
    calls `_deliver(gen, msg)` for every object that arrives and
    `_carrier_lost(gen, why)` once when the carrier dies. Everything else --
    ids, waiting, notification dispatch, generations -- is here.

    A *generation* is one carrier connection. Every callback names the
    generation it is about, so a late line from a connection that has since
    been replaced cannot answer a call made on the new one, and a loss
    reported twice is acted on once.
    """

    #: A short name for the carrier, reported in BodyState.extra.
    kind = "rpc"
    #: What the far end is called in messages ("robotd", "robotd via the
    #: rendezvous"). Always contains "robotd": the body's errors are about
    #: robotd whatever carried them.
    peer = "robotd"

    # ---- what a body must respect on this carrier ----
    #: Does `hello {client}` reach robotd, so that `robot.state.move.source`
    #: carries this client's name while it drives?
    names_client = True
    #: Bounds on how often a held twist is re-sent. robotd zeroes a twist
    #: older than `[safety] deadman_ms` (500 ms by default), so the lower
    #: bound is what keeps a held twist alive with margin for this carrier's
    #: jitter; the upper bound is what the carrier can afford.
    min_move_hz = 8.0
    max_move_hz = 50.0
    default_move_hz = 25.0
    #: The fastest `robot.subscribe {hz}` the carrier can deliver, or None.
    max_state_hz: int | None = None
    default_state_hz = 25
    #: How often a held head pose is re-sent, inside robotd's 2 s idle
    #: look-around (`[idle] after_s`).
    head_hold_s = 0.5
    #: A state frame older than this means the stream has stopped.
    state_stale_s = 1.0
    #: (first, cap) seconds between reconnect attempts.
    reconnect_backoff = (0.1, 2.0)

    def __init__(self):
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._waiting: dict[int, _Waiter] = {}
        self._gen = 0
        self._up = False
        self._closed = False
        self._handlers: dict[str, Callable[[dict], None]] = {}
        self._on_lost: list[Callable[[int, str], None]] = []
        self._on_error_line: Callable[[dict], None] | None = None

    # ---------------- what a body uses ----------------

    @property
    def where(self) -> str:
        """Where the carrier goes, for an error message. Never a secret."""
        return "?"

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._up

    @property
    def generation(self) -> int:
        with self._lock:
            return self._gen

    def subscribe(self, method: str, fn: Callable[[dict], None]) -> None:
        """Call `fn(params)` for every notification named `method`."""
        self._handlers[method] = fn

    def on_lost(self, fn: Callable[[int, str], None]) -> None:
        """Call `fn(generation, why)` once when a carrier dies on its own
        (not when `disconnect` or `close` drops it)."""
        self._on_lost.append(fn)

    def connect(self, timeout: float) -> int:
        """Open a new carrier and return its generation. Raises BodyError
        (retryable when trying again could help)."""
        if self._closed:
            raise BodyError("transport is closed")
        with self._lock:
            self._gen += 1
            gen = self._gen
        self._open(gen, timeout)
        with self._lock:
            if gen == self._gen and not self._closed:
                self._up = True
        return gen

    def call(self, method: str, params: dict | None, timeout: float) -> dict:
        """One request; the whole reply object (`result` or `error`).

        Raises BodyError(retryable) when the carrier is down, drops while
        waiting, or nothing answers within `timeout`."""
        mid = next(self._ids)
        waiter = _Waiter()
        with self._lock:
            if not self._up:
                raise BodyError(f"{self.peer} connection is down; "
                                f"reconnecting", retryable=True)
            self._waiting[mid] = waiter
        # Every params struct robotd decodes is a JSON object; a unit call
        # (robot.stop, robot.health, ...) ignores what it is sent.
        msg = {"jsonrpc": "2.0", "id": mid, "method": method,
               "params": params if params is not None else {}}
        try:
            self._send(msg)
        except BodyError:
            with self._lock:
                self._waiting.pop(mid, None)
            raise
        if not waiter.event.wait(timeout):
            with self._lock:
                self._waiting.pop(mid, None)
            raise BodyError(f"{self.peer} did not answer {method} within "
                            f"{timeout:.1f} s", retryable=True)
        if waiter.reply is None:
            raise BodyError(f"{self.peer} connection lost during {method}",
                            retryable=True)
        return waiter.reply

    def notify(self, method: str, params: dict) -> None:
        """A notification: no id, no reply (`Request::notify`)."""
        with self._lock:
            up = self._up
        if not up:
            raise BodyError(f"{self.peer} connection is down; reconnecting",
                            retryable=True)
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def disconnect(self, gen: int | None = None) -> bool:
        """Drop the carrier of `gen` (or the current one) and fail every
        call waiting on it. Returns whether there was one to drop."""
        with self._lock:
            if gen is not None and gen != self._gen:
                return False
            was_up = self._up
            self._up = False
            waiting, self._waiting = self._waiting, {}
        for w in waiting.values():
            w.event.set()                 # reply None -> connection lost
        try:
            self._shutdown()
        except Exception:                 # a teardown that fails still ends
            log.debug("carrier shutdown failed", exc_info=True)
        return was_up

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.disconnect()

    # ---------------- what a carrier calls ----------------

    def _deliver(self, gen: int, msg: dict) -> None:
        with self._lock:
            if gen != self._gen:
                return                    # a replaced carrier's late line
        if "method" in msg and msg.get("id") is None:
            fn = self._handlers.get(msg["method"])
            if fn is not None:
                fn(msg.get("params") or {})
            return
        mid = msg.get("id")
        with self._lock:
            waiter = self._waiting.pop(mid, None) if mid is not None else None
        if waiter is not None:
            waiter.reply = msg
            waiter.event.set()
        elif "error" in msg:
            # An id-less error: a line the far end could not parse, or a
            # refusal of a notification (mediad answers one with id null:
            # "a refusal to a notification is still worth sending, because
            # silence would look like acceptance", upstream:mediad/src/
            # session.rs, `handle`).
            log.warning("%s: %s", self.peer, msg["error"])

    def _carrier_lost(self, gen: int, why: str) -> None:
        with self._lock:
            if gen != self._gen or not self._up or self._closed:
                return
        self.disconnect(gen)
        for fn in list(self._on_lost):
            try:
                fn(gen, why)
            except Exception:
                log.exception("on_lost handler failed")

    # ---------------- the carrier ----------------

    def _open(self, gen: int, timeout: float) -> None:
        raise NotImplementedError

    def _send(self, msg: dict) -> None:
        raise NotImplementedError

    def _shutdown(self) -> None:
        raise NotImplementedError


# ---------------- robotd's own socket ----------------

def unix_connect(path: str, timeout: float) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(path)
    except BaseException:
        s.close()
        raise
    s.settimeout(None)
    return s


def unreachable(what: str, path: str, err: OSError) -> BodyError:
    hint = ""
    if isinstance(err, PermissionError):
        hint = (" -- this user is not in the `robot` group (sudo usermod "
                "-aG robot $USER, then log in again)")
    elif isinstance(err, (FileNotFoundError, ConnectionRefusedError)):
        hint = f" -- is {what} running, and is {path} the right socket?"
    return BodyError(f"{what} unreachable at {path}: {err}{hint}",
                     retryable=True)


class UnixRpcTransport(RpcTransport):
    """robotd's socket: JSON-RPC 2.0, one object per line, on
    `/run/robotd.sock` (or a local end ssh forwards to it).

    One persistent connection carries everything -- requests, the continuous
    intents, and the `robot.state` stream it subscribes to: a subscribed
    connection still answers requests (`handle_connection`,
    upstream:robotd/src/main.rs). `hello {client}` on it names it, and robotd
    stamps every `robot.move` on that connection with the name
    (`set_twist_from`, upstream:robotd/src/main.rs), so `names_client`.
    """

    kind = "unix"
    peer = "robotd"

    def __init__(self, path: str, connect_fn=None):
        super().__init__()
        self.path = path
        self._connect_fn = connect_fn or unix_connect
        self._conn: socket.socket | None = None
        self._wlock = threading.Lock()

    @property
    def where(self) -> str:
        return self.path

    def _open(self, gen: int, timeout: float) -> None:
        try:
            conn = self._connect_fn(self.path, timeout)
        except OSError as e:
            raise unreachable("robotd", self.path, e) from e
        with self._lock:
            old, self._conn = self._conn, conn
        if old is not None:
            _close_sock(old)
        threading.Thread(target=self._read, args=(conn, gen), daemon=True,
                         name=f"robotd-reader-{gen}").start()

    def _read(self, conn: socket.socket, gen: int) -> None:
        f = conn.makefile("rb")
        why = "robotd closed the connection"
        try:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    log.warning("robotd sent a line that is not JSON: %r",
                                raw[:200])
                    continue
                if isinstance(msg, dict):
                    self._deliver(gen, msg)
        except (OSError, ValueError) as e:
            why = f"robotd connection failed: {e}"
        finally:
            try:
                f.close()
            except OSError:
                pass
            self._carrier_lost(gen, why)

    def _send(self, msg: dict) -> None:
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        with self._lock:
            conn, gen = self._conn, self._gen
        if conn is None:
            raise BodyError("robotd connection is down; reconnecting",
                            retryable=True)
        try:
            with self._wlock:
                conn.sendall(line)
        except OSError as e:
            self._carrier_lost(gen, f"write failed: {e}")
            raise BodyError(f"robotd connection lost: {e}",
                            retryable=True) from e

    def _shutdown(self) -> None:
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            _close_sock(conn)


def _close_sock(conn: socket.socket) -> None:
    try:
        conn.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    conn.close()
