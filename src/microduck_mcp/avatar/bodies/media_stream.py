"""The duck's camera, for a body that reaches it through the rendezvous.

The rendezvous control lane carries no pixels -- "video over this would be
base64 inside JSON at the rate below" (upstream:docs/design/
remote-access-design.md section 3.8). Upstream's answer for a *program*
that wants frames (upstream:docs/faq.md, "My consumer is a program") is
`media.stream`: a call, answered by mediad itself, that makes **the robot
dial our WebSocket** and push frames outward, so no relay and no hole-punch
is involved (upstream:mediad/src/session.rs `stream_request`,
upstream:mediad/src/stream.rs). This module is the consumer half, modelled
on upstream's reference receiver (upstream:spaces/vision-demo/receiver.py).

What the robot does, from stream.rs:

* `media.stream {url, fps, longest, quality, encoding}` starts a stream
  (replacing any other -- one at a time, robot-wide, not per session);
  `{url: null}` stops it; no `url` asks what is streaming. `url` must be
  `ws://` or `wss://`. Defaults: 5 fps, 640 px longest side, quality 70,
  H.264.
* It dials `url` with `Authorization: Bearer <the robot's own account
  token>` on the handshake, so a receiver can check whose camera this is
  (`connect`). Then one text **hello** --
  `{"type": "hello", "robot": {name, serial, release, api_version, kind},
  "frames": {encoding, longest, fps, quality, rotate: 0, mount_rotate,
  annexb}}` -- then one binary message per frame: a JPEG, or one H.264
  Annex-B access unit with SPS/PPS repeated before every keyframe, and a
  keyframe forced when the stream opens (`hello`, `carry`).
* Frames arrive upright (`rotate: 0`).
* It reconnects with backoff (2 s doubling to 30 s) for as long as the
  stream is on, and **it stays on after our session ends** -- the streamer
  belongs to mediad, not to the lane. So `close()` stops it explicitly.

Who may push frames here: the robot's token is resolved through Hugging
Face's `whoami-v2`, exactly as the reference receiver and the rendezvous do,
and only a token of the *same account* as ours is accepted; the endpoint's
path also carries a random secret that only the robot is told (over the
authenticated lane). The robot's token is never logged or kept.

Heavy dependencies are optional: `websockets` for the endpoint and PyAV for
H.264 (`pip install 'microduck-mcp[remote-video]'`). JPEG streams need only
`websockets` and Pillow.
"""

from __future__ import annotations

import http
import io
import json
import logging
import re
import secrets
import socket
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .. import contract as c
from ..contract import BodyError, Channel

log = logging.getLogger(__name__)

EXTRA = "remote-video"
WHOAMI = "https://huggingface.co/api/whoami-v2"

# A picture older than this is not what the robot is looking at any more
# (receiver.py `STALE_AFTER`).
STALE_AFTER_S = 5.0
# What the robot does when asked for nothing more (stream.rs `Config`).
DEFAULT_FPS = 5.0
DEFAULT_LONGEST = 640
DEFAULT_QUALITY = 70
# One H.264 access unit at 640 px is small, but a JPEG keyframe of a busy
# scene at quality 100 may not be; the robot sends whole frames as single
# messages, so this is the frame-size ceiling.
MAX_MESSAGE = 8 << 20


class _RedactBearer(logging.Filter):
    """websockets logs every handshake header at DEBUG, the robot's
    `Authorization: Bearer <token>` included. Its logger here carries this
    filter, so the token never reaches a log whatever level is set."""

    _BEARER = re.compile(r"(?i)(bearer\s+)\S+")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad record is not ours to fix
            return True
        if "bearer" in msg.lower():
            record.msg = self._BEARER.sub(r"\1<redacted>", msg)
            record.args = ()
        return True


_ws_log = logging.getLogger(__name__ + ".ws")
_ws_log.addFilter(_RedactBearer())


def _need(module: str, why: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise BodyError(
            f"the duck's camera over the rendezvous needs {module} for "
            f"{why}: pip install 'microduck-mcp[{EXTRA}]' (or `uv sync "
            f"--extra {EXTRA}`)") from e


def deps_missing(encoding: str) -> list[str]:
    """The optional modules this encoding needs that are not importable."""
    wanted = ["websockets"] + (["av"] if encoding == "h264" else [])
    missing = []
    for name in wanted:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return missing


def whoami(token: str, timeout: float = 10.0) -> str | None:
    """The account a token belongs to, or None (receiver.py `whoami`):
    one `whoami-v2` call, no scope or token-type check."""
    req = urllib.request.Request(
        WHOAMI, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status != 200:
                return None
            return json.loads(r.read()).get("name")
    except (OSError, ValueError):
        return None


def same_account(account: Callable[[], str | None],
                 resolve: Callable[[str], str | None] = whoami):
    """A verifier: a robot token is accepted when it resolves to the account
    `account()` names (the rendezvous welcome's `username`)."""
    def verify(token: str) -> bool:
        expected = account()
        if not expected:
            log.info("a frame stream was refused: our own account is not "
                     "known yet")
            return False
        who = resolve(token)
        if who != expected:
            log.info("a frame stream was refused: its token is %s",
                     "not one Hugging Face knows" if who is None
                     else "another account's")
            return False
        return True
    return verify


def lan_address() -> str:
    """This host's address on its default route. A UDP connect sends no
    packet; it only asks the kernel which interface it would use."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))   # TEST-NET-1: never routed to
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


# ---------------- decoding ----------------

def decoder_for(hello: dict) -> Callable[[bytes], list]:
    """A callable turning one unit into zero or more pictures, chosen from
    `frames.encoding` in the hello rather than sniffed (receiver.py
    `decoder_for`). A picture is either JPEG bytes (passed through: the
    robot already encoded it) or an RGB ndarray (decoded H.264)."""
    encoding = ((hello.get("frames") or {}).get("encoding")
                or "h264").lower()
    if encoding in ("jpeg", "jpg", "mjpeg"):
        return lambda unit: [bytes(unit)]
    if encoding in ("h264", "avc"):
        return h264_decoder()
    raise ValueError(f"the robot offered frames as {encoding!r}, which "
                     f"this receiver cannot decode")


def h264_decoder() -> Callable[[bytes], list]:
    """Annex-B access units in, RGB pictures out, with the first few
    producing nothing until a keyframe and its parameter sets have arrived
    (receiver.py `h264_decoder`). `parse` before `decode`: the parser splits
    a unit that arrived with SPS/PPS glued in front."""
    av = _need("av", "decoding H.264")
    codec = av.CodecContext.create("h264", "r")

    def decode(unit: bytes) -> list:
        pictures = []
        for packet in codec.parse(unit):
            for frame in codec.decode(packet):
                pictures.append(frame.to_ndarray(format="rgb24"))
        return pictures

    return decode


def to_jpeg(picture, quality: int = 85) -> tuple[bytes, int, int]:
    """JPEG bytes and size for a picture (bytes pass through)."""
    from PIL import Image
    if isinstance(picture, (bytes, bytearray)):
        with Image.open(io.BytesIO(picture)) as im:
            return bytes(picture), im.width, im.height
    im = Image.fromarray(picture, "RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), im.width, im.height


# ---------------- the endpoint ----------------

@dataclass
class StreamStats:
    robot: str = ""
    hello: dict = field(default_factory=dict)
    frames: int = 0
    undecoded: int = 0
    bytes_in: int = 0
    connections: int = 0
    refused: int = 0
    last_error: str | None = None
    connected: bool = False


class FrameReceiver:
    """The WebSocket a duck dials, and the newest picture it left.

    Binds `host:port` (port 0 picks one), serves exactly one path --
    `/frames/<random secret>` -- and refuses everything else before the
    upgrade. `verify(token)` decides whose robot may push; with no verifier
    every bearer is refused, so the default is closed.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 0, *,
                 advertise: str | None = None,
                 verify: Callable[[str], bool] | None = None,
                 clock=time.monotonic):
        self.host = host
        self.port = port
        self._advertise = advertise
        self._verify = verify
        self._clock = clock
        self.path = f"/frames/{secrets.token_urlsafe(18)}"
        self.stats = StreamStats()
        self._lock = threading.Condition()
        self._picture: Any = None
        self._picture_t = 0.0
        self._seq = 0
        self._jpeg_cache: tuple[int, bytes, int, int] | None = None
        self._server = None
        self._thread: threading.Thread | None = None

    # -- lifecycle --

    def start(self) -> FrameReceiver:
        if self._server is not None:
            return self
        _need("websockets", "the endpoint the robot dials")
        from websockets.sync.server import serve
        self._server = serve(self._handle, self.host, self.port,
                             process_request=self._admit,
                             max_size=MAX_MESSAGE, compression=None,
                             logger=_ws_log)
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True, name="frame-receiver")
        self._thread.start()
        log.info("frame receiver listening on %s:%d", self.host, self.port)
        return self

    @property
    def url(self) -> str:
        """What the robot is told to dial: the advertised base (a tunnel's
        wss:// URL) or this host's LAN address, plus the secret path."""
        if self._advertise:
            return self._advertise.rstrip("/") + self.path
        host = self.host
        if host in ("0.0.0.0", "", "::"):
            host = lan_address()
        return f"ws://{host}:{self.port}{self.path}"

    def close(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # -- the newest picture --

    def latest(self) -> tuple[Any, float, int]:
        with self._lock:
            return self._picture, self._picture_t, self._seq

    def wait_picture(self, after_seq: int, timeout: float) -> bool:
        deadline = self._clock() + timeout
        with self._lock:
            while self._seq <= after_seq:
                left = deadline - self._clock()
                if left <= 0:
                    return False
                self._lock.wait(min(left, 0.25))
            return True

    def jpeg(self, quality: int = 85) -> tuple[bytes, int, int, float]:
        """The newest picture as (JPEG, width, height, received at)."""
        with self._lock:
            picture, t, seq = self._picture, self._picture_t, self._seq
            cached = self._jpeg_cache
        if picture is None:
            raise BodyError("no frame from the robot yet", retryable=True)
        if cached is not None and cached[0] == seq:
            return cached[1], cached[2], cached[3], t
        data, w, h = to_jpeg(picture, quality)
        with self._lock:
            self._jpeg_cache = (seq, data, w, h)
        return data, w, h, t

    # -- the socket --

    def _admit(self, connection, request):
        """Refuse before the upgrade, and say why in our log: a refusal
        reads to the robot as an HTTP status and nothing else
        (receiver.py `mount`)."""
        if request.path != self.path:
            self.stats.refused += 1
            log.info("a frame stream was refused: wrong path")
            return connection.respond(http.HTTPStatus.NOT_FOUND, "no\n")
        header = request.headers.get("authorization") or ""
        token = (header[7:].strip() if header.lower().startswith("bearer ")
                 else "")
        if not token:
            self.stats.refused += 1
            log.info("a frame stream was refused: no bearer token")
            return connection.respond(http.HTTPStatus.UNAUTHORIZED,
                                      "no bearer token\n")
        ok = False
        if self._verify is not None:
            try:
                ok = bool(self._verify(token))
            except Exception:
                log.exception("the frame-stream verifier failed")
        if not ok:
            self.stats.refused += 1
            return connection.respond(http.HTTPStatus.FORBIDDEN,
                                      "not this account's robot\n")
        return None

    def _handle(self, connection) -> None:
        self.stats.connections += 1
        self.stats.connected = True
        decode = None
        try:
            for message in connection:
                if isinstance(message, str):
                    # The hello: one per connection, a new one per redial.
                    try:
                        hello = json.loads(message)
                    except ValueError:
                        continue
                    if hello.get("type") not in (None, "hello"):
                        continue
                    self.stats.hello = hello
                    self.stats.robot = ((hello.get("robot") or {})
                                        .get("name") or "a duck")
                    try:
                        decode = decoder_for(hello)
                    except (ValueError, BodyError) as e:
                        self.stats.last_error = str(e)
                        log.warning("%s", e)
                        connection.close(1003, "unsupported encoding")
                        return
                    log.info("frames from %s: %s", self.stats.robot,
                             json.dumps(hello.get("frames") or {}))
                    continue
                self.stats.bytes_in += len(message)
                if decode is None:
                    # Frames before a hello: upstream sends the hello first,
                    # always; with none, assume its default (H.264).
                    try:
                        decode = decoder_for({})
                    except BodyError as e:
                        self.stats.last_error = str(e)
                        connection.close(1003, "cannot decode")
                        return
                try:
                    pictures = decode(message)
                except Exception as e:  # noqa: BLE001 - a bad unit is not a bad stream
                    self.stats.last_error = f"{type(e).__name__}: {e}"
                    continue
                if not pictures:
                    self.stats.undecoded += 1
                    continue
                with self._lock:
                    for picture in pictures:
                        self.stats.frames += 1
                        self._picture = picture
                        self._seq += 1
                    self._picture_t = self._clock()
                    self._lock.notify_all()
        except Exception as e:  # noqa: BLE001 - one bad socket is not a bad receiver
            self.stats.last_error = f"{type(e).__name__}: {e}"
        finally:
            self.stats.connected = False


# ---------------- the body's camera ----------------

class MediaStreamCamera:
    """A RobotdBody frame source: `media.stream` over the body's own RPC,
    into a FrameReceiver on this host.

    Lazy: nothing is asked of the robot until the first `frame()`, because
    an open stream costs the robot a second encoder (stream.rs: the branch
    is valved so it "costs nothing when nobody is streaming"). After
    `idle_stop_s` with no `frame()` the stream is stopped again, and the
    next `frame()` restarts it.
    """

    def __init__(self, *, host: str = "0.0.0.0", port: int = 0,
                 advertise: str | None = None, encoding: str = "h264",
                 fps: float = DEFAULT_FPS, longest: int = DEFAULT_LONGEST,
                 quality: int = DEFAULT_QUALITY, first_frame_s: float = 10.0,
                 stale_s: float = STALE_AFTER_S, idle_stop_s: float = 120.0,
                 restart_after_s: float = 8.0,
                 verify: Callable[[str], bool] | None = None,
                 account: Callable[[], str | None] | None = None,
                 clock=time.monotonic):
        if encoding not in ("h264", "jpeg"):
            raise ValueError("encoding is h264 or jpeg")
        if advertise and not advertise.startswith(("ws://", "wss://")):
            raise ValueError(f"{advertise!r} is not a ws:// or wss:// URL; "
                             f"the robot refuses anything else")
        self.host, self.port, self.advertise = host, port, advertise
        self.encoding = encoding
        self.fps, self.longest, self.quality = fps, longest, quality
        self.first_frame_s = first_frame_s
        self.stale_s = stale_s
        self.idle_stop_s = idle_stop_s
        self.restart_after_s = restart_after_s
        if verify is None and account is not None:
            verify = same_account(account)
        self._verify = verify
        self._clock = clock
        self._request: Callable | None = None
        self._receiver: FrameReceiver | None = None
        self._lock = threading.Lock()
        self._streaming = False
        self._started_at = 0.0
        self._last_frame_call = 0.0
        self._closed = threading.Event()
        self._idle: threading.Thread | None = None
        self.last_answer: dict | None = None

    def attach(self, request: Callable) -> None:
        """The body's `_request(method, params)`."""
        self._request = request

    def available(self) -> bool:
        return not deps_missing(self.encoding)

    @property
    def receiver(self) -> FrameReceiver | None:
        return self._receiver

    def frame(self) -> c.Frame:
        missing = deps_missing(self.encoding)
        if missing:
            raise BodyError(
                f"the duck's camera over the rendezvous needs "
                f"{' and '.join(missing)}: pip install "
                f"'microduck-mcp[{EXTRA}]' (or `uv sync --extra {EXTRA}`)")
        if self._request is None:
            raise c.Unsupported(Channel.CAMERA, "robotd")
        now = self._clock()
        with self._lock:
            self._last_frame_call = now
        receiver = self._ensure_receiver()
        picture, t, seq = receiver.latest()
        fresh = picture is not None and now - t <= self.stale_s
        if not fresh:
            self._ensure_streaming(receiver)
            if not receiver.wait_picture(seq, self.first_frame_s):
                raise BodyError(self._why_no_frame(receiver),
                                retryable=True)
        data, w, h, t = receiver.jpeg()
        return c.Frame(data, "image/jpeg", w, h, c.now(), "head")

    def _ensure_receiver(self) -> FrameReceiver:
        with self._lock:
            if self._receiver is None:
                self._receiver = FrameReceiver(
                    self.host, self.port, advertise=self.advertise,
                    verify=self._verify, clock=self._clock).start()
                self._idle = threading.Thread(target=self._watch_idle,
                                              daemon=True,
                                              name="frame-idle")
                self._idle.start()
            return self._receiver

    def _ensure_streaming(self, receiver: FrameReceiver) -> None:
        """Ask the robot to stream, unless it was asked recently and may
        still be dialling. Asked again after `restart_after_s` with nothing
        connected: mediad may have restarted and lost the streamer."""
        now = self._clock()
        with self._lock:
            recent = (self._streaming and
                      now - self._started_at < self.restart_after_s)
        if recent or (self._streaming and receiver.stats.connected):
            return
        params = {"url": receiver.url, "fps": float(self.fps),
                  "longest": int(self.longest),
                  "quality": int(self.quality), "encoding": self.encoding}
        log.info("asking the robot to stream %s frames to %s",
                 self.encoding, receiver.url.split("/frames/")[0])
        answer = self._request("media.stream", params)
        with self._lock:
            self._streaming = True
            self._started_at = self._clock()
            self.last_answer = answer if isinstance(answer, dict) else None

    def _why_no_frame(self, receiver: FrameReceiver) -> str:
        st = receiver.stats
        base = receiver.url.split("/frames/")[0]
        if st.refused and not st.connections:
            return (f"the robot dialled {base} and was refused "
                    f"{st.refused} time(s): its token is not this account's, "
                    f"or Hugging Face could not be asked (whoami-v2)")
        if not st.connections:
            return (f"no frame within {self.first_frame_s:g} s: the robot "
                    f"has not reached {base} -- it must be an address the "
                    f"robot itself can reach (this host's LAN address, or a "
                    f"tunnel's wss:// URL), and nothing may firewall port "
                    f"{receiver.port}")
        if st.undecoded and not st.frames:
            return (f"the robot connected but no picture decoded yet "
                    f"({st.undecoded} units, no keyframe); "
                    f"{st.last_error or 'try again'}")
        return (f"no new frame within {self.first_frame_s:.0f} s "
                f"({st.frames} so far; {st.last_error or 'stream stalled'})")

    def _watch_idle(self) -> None:
        while not self._closed.wait(1.0):
            with self._lock:
                idle = (self._streaming and self._clock() -
                        self._last_frame_call > self.idle_stop_s)
            if idle:
                log.info("no frame asked for in %.0f s; stopping the "
                         "robot's stream", self.idle_stop_s)
                self._stop_stream()

    def _stop_stream(self) -> None:
        with self._lock:
            was, self._streaming = self._streaming, False
        if was and self._request is not None:
            try:
                self._request("media.stream", {"url": None})
            except BodyError as e:
                log.info("could not stop the robot's frame stream: %s",
                         e.reason)

    def status(self) -> dict:
        r = self._receiver
        out = {"encoding": self.encoding, "streaming": self._streaming,
               "fps": self.fps, "longest": self.longest}
        if r is not None:
            st = r.stats
            out.update(url_base=r.url.split("/frames/")[0], port=r.port,
                       robot=st.robot, frames=st.frames,
                       connections=st.connections, refused=st.refused,
                       connected=st.connected, last_error=st.last_error)
        return out

    def close(self) -> None:
        self._closed.set()
        self._stop_stream()
        with self._lock:
            receiver, self._receiver = self._receiver, None
        if receiver is not None:
            receiver.close()
