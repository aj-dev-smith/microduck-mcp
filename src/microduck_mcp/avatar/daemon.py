"""`duck-avatar`: the long-running process an agent attaches to.

It owns one body, the host speaker and an ear, wraps them in an
AvatarSession, and serves the session on a unix socket with the same wire
shape as the sim (one JSON request line, one JSON reply line, per
connection), so `observe` can long-poll on its own connection while acts
go through others.

    duck-avatar --body sim                     # the harness sim (duck-sim first)
    duck-avatar --body robot+ssh://microduck@duck.local
    duck-avatar --body sim --speaker silent    # headless: CI, the GPU box

Requests: {"cmd": "attach", "agent": "claude"} -> {"ok": true, "lease": ...};
then act / say / observe / frame / detach with that lease; status and hear
need none. Errors come back as {"ok": false, "error": "...", "retryable": b}.

The daemon is deliberately separate from the MCP server: an MCP server lives
and dies with one agent's client, but the body must stay safe across agent
restarts. If the agent vanishes, the lease runs out here and the duck stops.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import socketserver
import sys
import threading

from .contract import BodyError

DEFAULT_SOCKET = os.environ.get(
    "DUCK_AVATAR_SOCKET", os.path.expanduser("~/.microduck/avatar.sock"))
HOME = os.path.expanduser("~/.microduck/avatar")


def dispatch(session, req: dict) -> dict:
    cmd = req.get("cmd")
    lease = req.get("lease")
    if cmd == "ping":
        return {"ok": True, "server": "duck-avatar", "body": session.body.name}
    if cmd == "status":
        return {"ok": True, **session.status()}
    if cmd == "attach":
        return {"ok": True, **session.attach(req.get("agent", "agent"),
                                             ttl_s=req.get("ttl_s"),
                                             takeover=bool(req.get("takeover")))}
    if cmd == "detach":
        return session.detach(lease)
    if cmd == "act":
        return {"ok": True, **session.act(
            lease, move=req.get("move"), stop=bool(req.get("stop")),
            head=req.get("head"), look=req.get("look"),
            mouth=req.get("mouth"), skill=req.get("skill"),
            sound=req.get("sound"))}
    if cmd == "say":
        return {"ok": True, **session.say(lease, str(req.get("text", "")),
                                          mood=req.get("mood", "neutral"),
                                          block=bool(req.get("block")))}
    if cmd == "observe":
        return {"ok": True, **session.observe(
            lease, since=int(req.get("since", 0)),
            wait_s=float(req.get("wait_s", 0.0)),
            frame=bool(req.get("frame")), view=req.get("view", "head"))}
    if cmd == "frame":
        return {"ok": True, **session.frame(lease, view=req.get("view", "head"))}
    if cmd == "hear":
        return {"ok": True, **session.hear(path=req.get("path"),
                                           text=req.get("text"))}
    return {"ok": False, "error": f"unknown cmd {cmd!r}"}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        if not line:
            return
        try:
            req = json.loads(line)
            resp = dispatch(self.server.session, req)
        except BodyError as e:
            resp = {"ok": False, "error": e.reason, "retryable": e.retryable}
        except Exception as e:      # every request gets an answer
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self.wfile.write((json.dumps(resp, default=str) + "\n").encode())


class AvatarServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, session):
        self.session = session
        if os.path.exists(path):
            if _alive(path):
                raise SystemExit(f"duck-avatar is already running on {path}")
            os.unlink(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        super().__init__(path, _Handler)
        os.chmod(path, 0o600)


def _alive(path: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(path)
        return True
    except OSError:
        return False


def build_session(args):
    from .bodies import open_body
    from .media import (
        HostMicEar,
        InjectEar,
        NullEar,
        Speaker,
        default_transcriber,
    )
    from .session import AvatarSession

    speaker = None
    if args.speaker != "none":
        ok, why = Speaker.available()
        if ok:
            speaker = Speaker(bank_dir=args.voice_bank, play=args.speaker == "play")
        else:
            print(f"duck-avatar: no speech ({why})", file=sys.stderr)
    body_kw = {}
    if args.body.startswith("sim") and speaker is not None:
        body_kw["speaker"] = speaker
    body = open_body(args.body, **body_kw)
    transcriber = default_transcriber() if args.transcribe else None
    ear = {"inject": lambda: InjectEar(transcriber=transcriber),
           "mic": lambda: HostMicEar(transcriber=transcriber),
           "none": NullEar}[args.ear]()
    os.makedirs(HOME, exist_ok=True)
    return AvatarSession(body, speaker=speaker, ear=ear,
                         lease_ttl_s=args.lease_ttl,
                         journal_path=os.path.join(HOME, "journal.jsonl"),
                         frames_dir=os.path.join(HOME, "frames"))


def add_arguments(p: argparse.ArgumentParser):
    p.add_argument("--body", default=os.environ.get("DUCK_AVATAR_BODY", "sim"),
                   help="sim[:SOCK] | robot[:SOCK] | robot+ssh://user@host "
                   "| robot+rendezvous://DUCK[?video=lan|off|wss://...] "
                   "(default: sim)")
    p.add_argument("--socket", default=DEFAULT_SOCKET,
                   help=f"where to listen (default {DEFAULT_SOCKET})")
    p.add_argument("--speaker", choices=("play", "silent", "none"), default="play",
                   help="play speech on this host, render it silently (the "
                   "beak still moves), or have no voice")
    p.add_argument("--ear", choices=("inject", "mic", "none"), default="inject",
                   help="inject: hear wavs sent with `hear`; mic: the host "
                   "microphone; none")
    p.add_argument("--transcribe", action="store_true",
                   help="transcribe speech with faster-whisper if installed")
    p.add_argument("--voice-bank", default=os.environ.get("DUCK_VOICE_BANK"),
                   help="voice bank directory for chirps")
    p.add_argument("--lease-ttl", type=float, default=20.0,
                   help="seconds an unrenewed lease lives (default 20)")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="duck-avatar",
        description="Serve one Microduck body (sim or robot) for an agent to "
        "inhabit: leases, bounded motion, voice, ears, one event stream.")
    add_arguments(p)
    args = p.parse_args(argv)
    try:
        session = build_session(args)
    except BodyError as e:
        print(f"duck-avatar: {e.reason}", file=sys.stderr)
        return 2
    server = AvatarServer(args.socket, session)
    print(f"duck-avatar: {session.body.name} on {args.socket} "
          f"({', '.join(session.channels())})", file=sys.stderr)

    def shutdown(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        session.close()
        server.server_close()
        try:
            os.unlink(args.socket)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
