"""`duck avatar ...`: a human's view of the avatar daemon.

    duck avatar status                     who holds the duck, its state
    duck avatar hear --text "hey duck"     speak into its ear (synthesized)
    duck avatar hear --file clip.wav       ... or with a recording
    duck avatar watch                      print events as they happen

None of these takes the lease, so they never fight an agent for the duck.
`watch` reads the journal the session writes, the same record an agent's
`avatar_observe` is cut from.
"""

from __future__ import annotations

import json
import os
import sys
import time

from . import client, daemon


def add_arguments(p) -> None:
    p.add_argument("--socket", default=daemon.DEFAULT_SOCKET,
                   help=f"duck-avatar's socket (default {daemon.DEFAULT_SOCKET})")
    sub = p.add_subparsers(dest="avatar_action", required=True)
    sub.add_parser("status", help="who holds the duck, body, channels, state")
    h = sub.add_parser("hear", help="speak into the duck's ear (--ear inject)")
    g = h.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="words to synthesize and say to the duck")
    g.add_argument("--file", help="an audio file to play into its ear")
    h.add_argument("--transcript", help="with --file: the words, if known")
    w = sub.add_parser("watch", help="follow the event journal")
    w.add_argument("--journal", default=os.path.join(daemon.HOME, "journal.jsonl"))
    w.add_argument("--all", action="store_true", help="replay from the start")


def run(args) -> int:
    if args.avatar_action == "watch":
        return _watch(args.journal, args.all)
    if args.avatar_action == "status":
        req = {"cmd": "status"}
    else:
        req = ({"cmd": "hear", "text": args.text} if args.text else
               {"cmd": "hear", "path": os.path.abspath(args.file),
                "text": args.transcript})
    try:
        r = client.call(req, args.socket, timeout=60)
    except client.AvatarUnavailable as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps(r, indent=2, default=str))
    return 0 if r.get("ok") else 1


def _watch(path: str, replay: bool) -> int:
    try:
        f = open(path)
    except FileNotFoundError:
        print(f"no journal at {path} (is duck-avatar running?)", file=sys.stderr)
        return 1
    with f:
        if not replay:
            f.seek(0, os.SEEK_END)
        try:
            while True:
                line = f.readline()
                if not line:
                    time.sleep(0.2)
                    continue
                print(line.rstrip(), flush=True)
        except KeyboardInterrupt:
            return 0
