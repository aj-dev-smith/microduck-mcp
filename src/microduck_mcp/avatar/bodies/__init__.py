"""Body backends. `open_body(spec)` picks one from a short string:

    sim[:/path/to.sock]            the harness sim (duck-sim)
    robot[:/run/robotd.sock]       robotd on the duck itself, or a forwarded socket
    robot+ssh://microduck@host     robotd reached by forwarding its socket over ssh
    robot+rendezvous://[duck][?k=v&...]
                                   robotd through Pollen's rendezvous: an untethered
                                   duck, authenticated with DUCK_HF_TOKEN or HF_TOKEN

`robot+rendezvous` options (docs/avatar/robot-remote.md):

    video=lan | off | wss://tunnel.example   where the robot sends its camera:
                                   this host's LAN address (default), nowhere,
                                   or a tunnel's public base URL
    listen=HOST:PORT               where the frame receiver binds (default
                                   0.0.0.0, any free port; a tunnel needs a fixed one)
    encoding=h264 | jpeg           what the robot sends (default h264)
    fps=5 longest=640              the stream's rate and size
    base=https://...               another rendezvous (default: Pollen's)

`DUCK_RECEIVER_URL` and `DUCK_RECEIVER_LISTEN` set `video` and `listen`
when the spec does not. The duck is named by its name or peer id; with
none, the account's only duck.
"""

from __future__ import annotations

import os

_RENDEZVOUS_KEYS = {"video", "listen", "encoding", "fps", "longest", "base"}


def open_body(spec: str, **kw):
    if spec.startswith("robot+rendezvous://"):
        return _open_rendezvous(spec[len("robot+rendezvous://"):], **kw)
    kind, _, rest = spec.partition(":")
    if kind == "sim":
        from .duck_sim import DuckSimBody
        return DuckSimBody(rest or None, **kw)
    if kind == "robot":
        from .robotd import RobotdBody
        return RobotdBody(rest or "/run/robotd.sock", **kw)
    if spec.startswith("robot+ssh://"):
        from .robotd import RobotdBody, ssh_forward
        target = spec[len("robot+ssh://"):]
        local, proc = ssh_forward(target)
        try:
            body = RobotdBody(local, **kw)
        except BaseException:
            proc.terminate()       # never leave a forward running for nobody
            raise
        body.on_close(proc.terminate)
        return body
    raise ValueError(f"unknown body {spec!r} (sim[:sock] | robot[:sock] | "
                     f"robot+ssh://user@host | robot+rendezvous://duck)")


def parse_rendezvous(rest: str) -> tuple[str, dict]:
    """`duck?k=v&...` -> (duck name or peer id, options)."""
    from urllib.parse import parse_qs, unquote
    name, _, query = rest.partition("?")
    opts = {k: v[-1] for k, v in
            parse_qs(query, keep_blank_values=True).items()}
    unknown = set(opts) - _RENDEZVOUS_KEYS
    if unknown:
        raise ValueError(f"unknown robot+rendezvous option(s) "
                         f"{', '.join(sorted(unknown))}; known: "
                         f"{', '.join(sorted(_RENDEZVOUS_KEYS))}")
    return unquote(name).strip("/"), opts


def _listen(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    if not port.isdigit():
        raise ValueError(f"listen={value!r} is not HOST:PORT")
    return host or "0.0.0.0", int(port)


def _open_rendezvous(rest: str, **kw):
    from .media_stream import MediaStreamCamera
    from .rendezvous import (
        DEFAULT_CENTRAL_URL,
        RendezvousTransport,
        token_from_env,
    )
    from .robotd import RobotdBody

    duck, opts = parse_rendezvous(rest)
    video = opts.get("video") or os.environ.get("DUCK_RECEIVER_URL") or "lan"
    listen = opts.get("listen") or os.environ.get("DUCK_RECEIVER_LISTEN") or ""
    host, port = _listen(listen) if listen else ("0.0.0.0", 0)
    advertise = None
    if video not in ("lan", "off"):
        if not video.startswith(("ws://", "wss://")):
            raise ValueError(f"video={video!r}: lan, off, or the ws:// or "
                             f"wss:// base URL of a tunnel")
        if port == 0:
            raise ValueError("video through a tunnel needs a fixed "
                             "listen=HOST:PORT for the tunnel to point at")
        advertise = video
    encoding = opts.get("encoding", "h264")
    if encoding not in ("h264", "jpeg"):
        raise ValueError(f"encoding={encoding!r}: h264 or jpeg")

    token = kw.pop("token", None) or token_from_env()
    client = kw.get("client", "avatar")
    transport = RendezvousTransport(
        duck, token, base=opts.get("base") or DEFAULT_CENTRAL_URL,
        label=f"microduck-avatar/{client}")
    camera = None
    if video != "off":
        # Only a robot of our own account may push frames here, and our
        # account is what the rendezvous welcome names.
        camera = MediaStreamCamera(
            host=host, port=port, advertise=advertise, encoding=encoding,
            fps=float(opts.get("fps", 5)),
            longest=int(opts.get("longest", 640)),
            account=lambda: transport.account)
    kw.setdefault("connect_timeout", 20.0)
    kw.setdefault("call_timeout", 10.0)
    try:
        return RobotdBody("", transport=transport, frame_source=camera, **kw)
    except BaseException:
        if camera is not None:
            camera.close()
        raise
