"""A fake rendezvous, with a fake duck's control lane behind it.

Two halves, each transcribed from upstream (github.com/pollen-robotics/
microduck at release 0.25.0) rather than guessed:

* **The service** -- Pollen's rendezvous Space as its clients see it:
  `GET /api/robot-status` (bearer token, `{"robots": [...]}`, 401 only;
  upstream:spaces/shared/rendezvous.py), `GET /events` (SSE; a `welcome`
  carrying `peerId`, `username` and `recommended_heartbeat_interval_seconds`;
  a ping when idle; a second stream on the same token supersedes the first;
  remote-access-design.md sections 3.3, 3.7), `POST /send` (400 before the
  stream exists; 429 past 1200 requests per 60 s per token, sliding;
  `startSession` and `list` answered in the body, `sessionRejected` with
  `robot_busy` and `activeApp` when the robot is held; every key of a `peer`
  envelope but `type` and `sessionId` forwarded verbatim; wire.py,
  remote-access-design.md 3.2-3.4).
* **The robot's lane** -- `mediad::relay::Control` and `session::run`
  (upstream:mediad/src/relay.rs, session.rs, route.rs, upstream.rs): an
  `rpc` envelope opens the lane; `hello` goes to updaterd (`Call::Hello =>
  (Updater, Prompt)`), `robot.subscribe` to robotd on its Stream lane and
  every other `robot.*` call to robotd on its Prompt lane -- each a robotd
  connection mediad opens *without a hello* (`Pool::open`); calls route.rs
  refuses get METHOD_NOT_FOUND "<method> is not available over WebRTC";
  `media.stream` and `media.video` are mediad's own; notifications back to
  the consumer are rationed to 400 a minute and replies are not
  (`NOTIFICATIONS_PER_WINDOW`, `Budget`).

The robotd behind it is tests/avatar/fake_robotd.py's FakeRobotd, so body
behaviour is the same fake whichever transport carries it.
"""

from __future__ import annotations

import collections
import http.server
import json
import logging
import queue
import socket
import socketserver
import threading
import time

API_VERSION = 79
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# A few of route.rs's `false` arms, by wire name.
REFUSED = {"robot.setMode", "system.pairingPin", "system.setPairingPin",
           "robot.vetbookNote", "robot.chorale", "net.connect"}

TOKEN = "hf_FAKEtokenFORtestsDoNotLog0123456789"
ROBOT_TOKEN = "hf_FAKErobotDEVICEtoken9876543210"
USERNAME = "aj-dev-smith"

_END = object()


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _Peer:
    def __init__(self, token: str, peer_id: str):
        self.token = token
        self.peer_id = peer_id
        self.q: queue.Queue | None = None     # the live stream's, if any


class FakeLane:
    """The robot's half: one consumer session's control lane."""

    def __init__(self, svc: FakeRendezvous, session_id: str, peer: _Peer):
        self.svc = svc
        self.session_id = session_id
        self.peer = peer
        self.conns: dict[str, socket.socket] = {}
        self.lock = threading.Lock()
        self.spent = 0
        self.since = time.monotonic()
        self.dropped = 0
        self.closed = False

    # consumer -> robot
    def receive(self, rpc: dict) -> None:
        method = rpc.get("method", "")
        rid = rpc.get("id")
        self.svc.lane_calls.append(method)
        if method == "hello":
            params = rpc.get("params") or {}
            extra = set(params) - {"api_version", "client"}
            if extra:
                self._reply(rid, error=(INVALID_PARAMS,
                                        f"unknown field `{extra.pop()}`"))
            else:
                self.svc.hellos.append(params)
                self._reply(rid, result={"api_version": API_VERSION,
                                         "daemon_version": "0.25.0"})
            return
        if method == "media.video":
            self._reply(rid, error=(INTERNAL_ERROR, "this robot is not "
                                    "publishing video, so there is no "
                                    "geometry to describe"))
            return
        if method == "media.stream":
            try:
                answer = self.svc.streamer.ask(rpc.get("params"))
            except ValueError as e:
                self._reply(rid, error=(INVALID_PARAMS, str(e)))
            else:
                self._reply(rid, result=answer)
            return
        if method in REFUSED:
            self._reply(rid, error=(METHOD_NOT_FOUND,
                                    f"{method} is not available over "
                                    f"WebRTC"))
            return
        if not method.startswith("robot."):
            self._reply(rid, error=(METHOD_NOT_FOUND,
                                    f"unknown method {method}"))
            return
        lane = "stream" if method == "robot.subscribe" else "prompt"
        try:
            self._write(lane, rpc)
        except OSError as e:
            self._reply(rid, error=(INTERNAL_ERROR,
                                    f"Robot is not answering: {e}"))

    def _write(self, lane: str, rpc: dict) -> None:
        with self.lock:
            conn = self.conns.get(lane)
            if conn is None:
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                conn.connect(self.svc.robotd_path)
                self.conns[lane] = conn
                threading.Thread(target=self._pump, args=(conn,),
                                 daemon=True).start()
        conn.sendall((json.dumps(rpc) + "\n").encode())

    def _pump(self, conn: socket.socket) -> None:
        f = conn.makefile("rb")
        try:
            for raw in f:
                if self.closed:
                    return
                try:
                    self._out(json.loads(raw))
                except ValueError:
                    continue
        except OSError:
            pass

    # robot -> consumer
    def _reply(self, rid, *, result=None, error=None) -> None:
        if rid is None and error is None:
            return
        msg = {"jsonrpc": "2.0", "id": rid}
        if error is not None:
            msg["error"] = {"code": error[0], "message": error[1]}
        else:
            msg["result"] = result
        self._out(msg)

    def _out(self, payload: dict) -> None:
        if self.closed:
            return
        if payload.get("id") is None:
            now = time.monotonic()
            if now - self.since >= self.svc.lane_window_s:
                self.spent, self.since = 0, now
            if self.spent >= self.svc.lane_notifications:
                self.dropped += 1
                return
            self.spent += 1
        self.svc.robot_posts += 1
        self.svc.push(self.peer, {"type": "peer",
                                  "sessionId": self.session_id,
                                  "rpc": payload})

    def close(self) -> None:
        self.closed = True
        with self.lock:
            conns, self.conns = list(self.conns.values()), {}
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()


class FakeStreamer:
    """mediad's `Streamer` as `media.stream` drives it (stream.rs): start
    replaces, `url: null` stops, no `url` asks. Dialling is delegated to a
    `sender(url, params, token, stop_event)` the test supplies."""

    def __init__(self, svc: FakeRendezvous):
        self.svc = svc
        self.sender = None
        self.asked: list = []
        self.url: str | None = None
        self._stop: threading.Event | None = None

    def ask(self, params):
        self.asked.append(params)
        params = params or {}
        if "url" not in params:
            return {"streaming": self.url is not None, "url": self.url}
        if params["url"] is None:
            was = self.url
            self.stop()
            return {"streaming": False, "was": was}
        url = params["url"]
        if not str(url).startswith(("ws://", "wss://")):
            raise ValueError(f"{url} is not a ws:// or wss:// url")
        self.stop()
        self.url = url
        self._stop = threading.Event()
        if self.sender is not None:
            threading.Thread(target=self.sender,
                             args=(url, params, self.svc.robot_token,
                                   self._stop), daemon=True).start()
        return {"streaming": True, "url": url, "sent": 0}

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        self._stop = None
        self.url = None


class FakeRendezvous:
    def __init__(self, robotd_path: str, *, token: str = TOKEN,
                 username: str = USERNAME, robot_token: str = ROBOT_TOKEN,
                 duck_name: str = "quack", rate_limit: int = 1200,
                 rate_window_s: float = 60.0, lane_notifications: int = 400,
                 lane_window_s: float = 60.0, ping_s: float = 30.0,
                 crlf: bool = False):
        self.robotd_path = robotd_path
        self.token = token
        self.username = username
        self.robot_token = robot_token
        self.duck_name = duck_name
        self.duck_peer = "p-duck-0001"
        self.rate_limit = rate_limit
        self.rate_window_s = rate_window_s
        self.lane_notifications = lane_notifications
        self.lane_window_s = lane_window_s
        self.ping_s = ping_s
        self.crlf = crlf

        self.busy_with: str | None = None
        self.force_429 = 0               # answer the next N posts with 429
        self.retry_after = "1"
        self.peers: dict[str, _Peer] = {}
        self.sessions: dict[str, FakeLane] = {}
        self.posts: list[tuple] = []     # (type, method or None)
        self.lane_calls: list[str] = []
        self.hellos: list[dict] = []
        self.robot_posts = 0
        self.streams_opened = 0
        self.statuses: list[int] = []
        self.seen_headers: list[dict] = []
        self.streamer = FakeStreamer(self)
        self._hits: dict[str, collections.deque] = {}
        self._ids = iter(range(1, 1 << 30))
        self.lock = threading.Lock()

        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                fake._get(self)

            def do_POST(self):
                fake._post(self)

        self.server = _Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()

    # ---------------- test hooks ----------------

    def kill_streams(self) -> None:
        """Every event stream drops, as a network blip would."""
        with self.lock:
            peers = list(self.peers.values())
        for p in peers:
            if p.q is not None:
                p.q.put(_END)
                p.q = None
        self._end_lanes()

    def end_session(self, reason: str = "robot_disconnected") -> None:
        with self.lock:
            lanes = list(self.sessions.items())
        for sid, lane in lanes:
            self.push(lane.peer, {"type": "endSession", "sessionId": sid,
                                  "reason": reason})
        self._end_lanes()

    def _end_lanes(self) -> None:
        with self.lock:
            lanes, self.sessions = list(self.sessions.values()), {}
        for lane in lanes:
            lane.close()

    def rpc_posts(self, method=None) -> list:
        return [m for (t, m) in self.posts if t == "peer" and
                (method is None or m == method)]

    def close(self) -> None:
        self.kill_streams()
        self.streamer.stop()
        self.server.shutdown()
        self.server.server_close()

    # ---------------- the service ----------------

    def push(self, peer: _Peer, msg: dict) -> None:
        q = peer.q
        if q is not None:
            q.put(msg)

    def _token(self, h) -> str | None:
        auth = h.headers.get("authorization") or ""
        if not auth.lower().startswith("bearer "):
            return None
        token = auth[7:].strip()
        return token if token in (self.token, self.robot_token) else None

    def _json(self, h, status: int, body, headers=None) -> None:
        data = json.dumps(body).encode()
        h.send_response(status)
        h.send_header("content-type", "application/json")
        h.send_header("content-length", str(len(data)))
        for k, v in (headers or {}).items():
            h.send_header(k, v)
        h.end_headers()
        h.wfile.write(data)
        self.statuses.append(status)

    def _get(self, h) -> None:
        self.seen_headers.append(dict(h.headers))
        token = self._token(h)
        if token is None:
            self._json(h, 401, {"detail": "Invalid token"})
            return
        if h.path == "/api/robot-status":
            robots = [
                {"peerId": self.duck_peer, "busy": bool(self.busy_with),
                 "activeApp": self.busy_with,
                 "meta": {"name": self.duck_name, "kind": "microduck",
                          "release": "0.25.0", "hardware_id": "serial"}},
                {"peerId": "p-mini-0002", "busy": False,
                 "meta": {"name": "mini", "kind": "reachy_mini"}},
            ]
            self._json(h, 200, {"robots": robots})
            return
        if h.path == "/events":
            self._events(h, token)
            return
        self._json(h, 404, {"detail": "not found"})

    def _events(self, h, token: str) -> None:
        q: queue.Queue = queue.Queue()
        with self.lock:
            peer = self.peers.get(token)
            if peer is None:
                peer = _Peer(token, f"p-consumer-{next(self._ids)}")
                self.peers[token] = peer
            old, peer.q = peer.q, q       # a second stream supersedes
            self.streams_opened += 1
        if old is not None:
            old.put(_END)
        h.send_response(200)
        h.send_header("content-type", "text/event-stream")
        h.send_header("cache-control", "no-cache")
        h.end_headers()
        nl = "\r\n" if self.crlf else "\n"

        def frame(text: str) -> None:
            h.wfile.write(text.replace("\n", nl).encode())
            h.wfile.flush()

        q.put({"type": "welcome", "peerId": peer.peer_id,
               "username": self.username,
               "recommended_heartbeat_interval_seconds": 10.0})
        try:
            while True:
                try:
                    msg = q.get(timeout=self.ping_s)
                except queue.Empty:
                    frame("event: ping\ndata: \n\n")
                    continue
                if msg is _END:
                    return
                frame(f"data: {json.dumps(msg)}\n\n")
        except OSError:
            return
        finally:
            with self.lock:
                if peer.q is q:
                    peer.q = None

    def _limited(self, token: str) -> bool:
        now = time.monotonic()
        with self.lock:
            hits = self._hits.setdefault(token, collections.deque())
            while hits and now - hits[0] >= self.rate_window_s:
                hits.popleft()
            if len(hits) >= self.rate_limit:
                return True
            hits.append(now)
            return False

    def _post(self, h) -> None:
        self.seen_headers.append(dict(h.headers))
        length = int(h.headers.get("content-length") or 0)
        raw = h.rfile.read(length)
        token = self._token(h)
        if token is None:
            self._json(h, 401, {"detail": "Invalid token"})
            return
        if h.path != "/send":
            self._json(h, 404, {"detail": "not found"})
            return
        try:
            msg = json.loads(raw)
        except ValueError:
            self._json(h, 400, {"detail": "not json"})
            return
        rpc = msg.get("rpc") if isinstance(msg.get("rpc"), dict) else {}
        self.posts.append((msg.get("type"), rpc.get("method")))
        if self.force_429 > 0:
            self.force_429 -= 1
            self._json(h, 429, {"detail": "Rate limit exceeded"},
                       {"retry-after": self.retry_after})
            return
        if self._limited(token):
            self._json(h, 429, {"detail": "Rate limit exceeded"},
                       {"retry-after": self.retry_after})
            return
        with self.lock:
            peer = self.peers.get(token)
            live = peer is not None and peer.q is not None
        if not live:
            self._json(h, 400, {"detail": "peer not found; open /events "
                                          "first"})
            return
        kind = msg.get("type")
        if kind == "setPeerStatus":
            self._json(h, 200, {"status": "ok"})
        elif kind == "startSession":
            if msg.get("peerId") != self.duck_peer:
                self._json(h, 200, {"type": "error",
                                    "details": "no such producer"})
            elif self.busy_with:
                self._json(h, 200, {"type": "sessionRejected",
                                    "reason": "robot_busy",
                                    "activeApp": self.busy_with})
            else:
                sid = f"s-{next(self._ids)}"
                with self.lock:
                    self.sessions[sid] = FakeLane(self, sid, peer)
                self._json(h, 200, {"type": "sessionStarted",
                                    "sessionId": sid})
        elif kind == "peer":
            with self.lock:
                lane = self.sessions.get(msg.get("sessionId"))
            # handle_peer_message drops an envelope naming a session it does
            # not know; everything but `type` and `sessionId` is forwarded.
            if lane is not None and lane.peer is peer and rpc:
                lane.receive(rpc)
            self._json(h, 200, {"status": "ok"})
        elif kind == "endSession":
            with self.lock:
                lane = self.sessions.pop(msg.get("sessionId"), None)
            if lane is not None:
                lane.close()
            self._json(h, 200, {"status": "ok"})
        else:
            self._json(h, 200, {"status": "ok"})


# ---------------- a robot dialling a frame receiver ----------------

def jpeg_units(n: int = 3, size=(64, 48)) -> list[bytes]:
    import io

    from PIL import Image
    out = []
    for i in range(n):
        im = Image.new("RGB", size, (200, 40 + 60 * i % 200, 30))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        out.append(buf.getvalue())
    return out


def h264_units(n: int = 10, size=(64, 48)) -> list[bytes]:
    """Annex-B access units from libx264, SPS/PPS in front of the keyframe,
    the way mediad's `h264parse config-interval=-1` sends them."""
    import fractions

    import av
    import numpy as np
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height = size
    codec.pix_fmt = "yuv420p"
    codec.time_base = fractions.Fraction(1, 5)
    codec.options = {"tune": "zerolatency", "preset": "ultrafast",
                     "x264-params": "repeat-headers=1:bframes=0"}
    units = []
    for i in range(n):
        rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        rgb[..., 0] = 30
        rgb[..., 1] = 180
        rgb[..., 2] = 60 + i
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame = frame.reformat(format="yuv420p")
        frame.pts = i
        for packet in codec.encode(frame):
            units.append(bytes(packet))
    for packet in codec.encode(None):
        units.append(bytes(packet))
    return units


# The fake robot's own websockets client logs its handshake headers -- its
# token included -- at DEBUG. That is the fake robot's log, not ours; keep it
# out of the logs a test inspects for our leaks.
_ROBOT_WS_LOG = logging.getLogger("tests.fake_robot.ws")
_ROBOT_WS_LOG.disabled = True
_ROBOT_WS_LOG.addHandler(logging.NullHandler())


def make_sender(units: list[bytes], encoding: str, *, interval: float = 0.05,
                name: str = "quack", refusals: list | None = None,
                token_override: str | None = None):
    """A `FakeStreamer.sender`: dial like stream.rs (`Authorization: Bearer
    <the robot's token>`), send the hello, then the units, looping, and
    redial on failure until stopped."""
    def sender(url, params, token, stop):
        from websockets.sync.client import connect
        hello = {"type": "hello",
                 "robot": {"name": name, "serial": "serial",
                           "release": "0.25.0", "api_version": API_VERSION,
                           "kind": "microduck"},
                 "frames": {"encoding": encoding,
                            "longest": params.get("longest", 640),
                            "fps": params.get("fps", 5.0),
                            "quality": params.get("quality", 70),
                            "rotate": 0, "mount_rotate": 90,
                            "annexb": encoding == "h264"}}
        while not stop.is_set():
            try:
                with connect(url, additional_headers={
                        "Authorization":
                        f"Bearer {token_override or token}"},
                        proxy=None, open_timeout=2,
                        logger=_ROBOT_WS_LOG) as ws:
                    ws.send(json.dumps(hello))
                    i = 0
                    while not stop.is_set():
                        ws.send(units[i % len(units)])
                        i += 1
                        stop.wait(interval)
            except Exception as e:  # noqa: BLE001 - a robot redials
                if refusals is not None:
                    refusals.append(repr(e))
                stop.wait(0.1)
    return sender
