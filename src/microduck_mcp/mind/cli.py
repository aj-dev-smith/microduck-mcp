"""`duck mind ...` and the `duck-mind` entry point.

    duck-mind                          run in the foreground (what a service runs)
    duck mind start [--brain claude]   same thing, from the duck CLI
    duck mind status                   mode, turns, money spent, from status.json
    duck mind stop                     ask a running mind to detach and exit
    duck mind tail                     follow the mind's journal

`--brain echo` runs the whole loop with a brain that only says what woke
it: for trying the gate, idle life and safety on the sim with no model
calls and no cost.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from ..avatar import daemon as avatar_daemon
from . import config as mind_config
from .brain import ClaudeCodeBrain, TurnResult


class EchoBrain:
    """No model: says why it woke, through the same lease, then ends."""

    def __init__(self, sock: str | None):
        self.sock = sock

    def turn(self, prompt: str, env: dict) -> TurnResult:
        from ..avatar import client
        why = next((ln for ln in prompt.splitlines() if ln.startswith("Why you were woken")), "")
        text = why.replace("Why you were woken:", "I woke up because of").strip() or "Hello."
        r = client.call({"cmd": "say", "lease": env["DUCK_AVATAR_LEASE"], "text": text},
                        self.sock)
        return TurnResult(ok=bool(r.get("ok")), text=text, cost_usd=0.0, steps=1,
                          error=None if r.get("ok") else r.get("error"))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help=f"TOML (default {mind_config.DEFAULT_PATH})")
    p.add_argument("--socket", default=avatar_daemon.DEFAULT_SOCKET,
                   help="duck-avatar's socket")
    sub = p.add_subparsers(dest="mind_action", required=True)
    s = sub.add_parser("start", help="run the mind in the foreground")
    _start_args(s)
    sub.add_parser("status", help="what the mind is doing")
    st = sub.add_parser("stop", help="ask a running mind to detach, and wait for it to exit")
    st.add_argument("--timeout", type=float, default=15.0,
                    help="seconds to wait for the process to exit (0: don't wait)")
    sub.add_parser("tail", help="follow the mind's journal")


def _start_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--brain", choices=("claude", "echo"), default="claude",
                   help="claude: Claude Code headless; echo: no model, for trials")
    p.add_argument("--model", default=None, help="override the config's model")


def _pidfile(cfg) -> str:
    return os.path.join(cfg.home, "mind.pid")


def start(args) -> int:
    from .runner import Mind
    cfg = mind_config.load(args.config)
    if args.model:
        cfg.model = args.model
    os.makedirs(cfg.home, exist_ok=True)
    pid = _pidfile(cfg)
    if os.path.exists(pid):
        try:
            other = int(open(pid).read().strip())
            os.kill(other, 0)
            print(f"duck-mind is already running (pid {other})", file=sys.stderr)
            return 1
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    with open(pid, "w") as f:
        f.write(str(os.getpid()))
    brain = (EchoBrain(args.socket) if args.brain == "echo" else
             ClaudeCodeBrain(model=cfg.model, max_tool_calls=cfg.max_tool_calls_per_turn,
                             max_budget_usd=cfg.max_budget_usd_per_turn,
                             timeout_s=cfg.max_turn_s))
    mind = Mind(cfg, brain, sock=args.socket)
    signal.signal(signal.SIGTERM, lambda *_: mind.stop())
    signal.signal(signal.SIGINT, lambda *_: mind.stop())
    print(f"duck-mind: {args.brain} brain, journal {mind.journal_path}", file=sys.stderr)
    try:
        return mind.run()
    finally:
        try:
            os.unlink(pid)
        except OSError:
            pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:    # a zombie child of ours has exited; reap it
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def _wait_exit(pid: int, timeout: float, poll: float = 0.05) -> bool:
    """True once `pid` has exited, False if it outlives `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while _alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll)
    return True


def run(args) -> int:
    cfg = mind_config.load(args.config)
    if args.mind_action == "start":
        return start(args)
    if args.mind_action == "status":
        path = os.path.join(cfg.home, "status.json")
        if not os.path.exists(path):
            print(json.dumps({"ok": False, "error": "duck-mind has not run here"}))
            return 1
        print(open(path).read())
        return 0
    if args.mind_action == "stop":
        try:
            pid = int(open(_pidfile(cfg)).read().strip())
            os.kill(pid, signal.SIGTERM)
        except (OSError, ValueError):
            print(json.dumps({"ok": False, "error": "no running duck-mind"}))
            return 1
        if args.timeout <= 0:
            print(json.dumps({"ok": True, "stopping": pid}))
            return 0
        if _wait_exit(pid, args.timeout):
            print(json.dumps({"ok": True, "stopped": pid}))
            return 0
        print(json.dumps({"ok": False, "stopping": pid,
                          "error": f"still running after {args.timeout:g} s"}))
        return 1
    if args.mind_action == "tail":
        path = os.path.join(cfg.home, "journal.jsonl")
        if not os.path.exists(path):
            print(f"no journal at {path}", file=sys.stderr)
            return 1
        with open(path) as f:
            f.seek(0, os.SEEK_END)
            try:
                while True:
                    line = f.readline()
                    if line:
                        print(line.rstrip(), flush=True)
                    else:
                        time.sleep(0.3)
            except KeyboardInterrupt:
                return 0
    return 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="duck-mind",
                                description="Claude living in the duck on its own.")
    p.add_argument("--config", default=None)
    p.add_argument("--socket", default=avatar_daemon.DEFAULT_SOCKET)
    _start_args(p)
    args = p.parse_args(argv)
    args.mind_action = "start"
    return start(args)


if __name__ == "__main__":
    sys.exit(main())
