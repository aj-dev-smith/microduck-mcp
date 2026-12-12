"""duck-avatar over its socket: dispatch, errors, concurrent long-polls."""

import json
import os
import shutil
import socket
import tempfile
import threading
import time
import unittest

from microduck_mcp.avatar import client, daemon
from microduck_mcp.avatar.session import AvatarSession

from .fake_body import FakeBody


class TestDaemon(unittest.TestCase):
    def setUp(self):
        # AF_UNIX paths are short; keep the socket near /tmp
        self.tmp = tempfile.mkdtemp(prefix="dav-", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sock = os.path.join(self.tmp, "a.sock")
        self.body = FakeBody()
        self.session = AvatarSession(
            self.body, lease_ttl_s=10, tick_s=0.02,
            journal_path=os.path.join(self.tmp, "j.jsonl"),
            frames_dir=os.path.join(self.tmp, "frames"))
        self.server = daemon.AvatarServer(self.sock, self.session)
        threading.Thread(target=self.server.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.session.close()

    def call(self, **req):
        return client.call(req, self.sock, timeout=5)

    def test_socket_is_private(self):
        self.assertEqual(os.stat(self.sock).st_mode & 0o777, 0o600)

    def test_a_whole_visit(self):
        self.assertEqual(self.call(cmd="ping")["body"], "fake")
        a = self.call(cmd="attach", agent="claude")
        self.assertTrue(a["ok"])
        r = self.call(cmd="act", lease=a["lease"], move={"vx": 1.0}, skill="sit")
        self.assertEqual(r["applied"], ["move", "skill"])
        self.assertIn("vx", r["clamped"]["move"])
        o = self.call(cmd="observe", lease=a["lease"], since=0)
        self.assertIn("skill", [e["type"] for e in o["events"]])
        self.assertEqual(self.call(cmd="status")["held_by"], "claude")
        self.assertTrue(self.call(cmd="detach", lease=a["lease"])["ok"])
        self.assertIsNone(self.call(cmd="status")["held_by"])

    def test_errors_are_replies(self):
        r = self.call(cmd="act", lease="bogus", stop=True)
        self.assertFalse(r["ok"])
        self.assertIn("error", r)
        self.assertFalse(self.call(cmd="frobnicate")["ok"])
        # a say with no speaker is an error, not a dead connection
        a = self.call(cmd="attach", agent="claude")
        r = self.call(cmd="say", lease=a["lease"], text="hi")
        self.assertFalse(r["ok"])

    def test_garbage_gets_an_answer(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5)
            s.connect(self.sock)
            s.sendall(b"{not json\n")
            reply = json.loads(s.makefile().readline())
        self.assertFalse(reply["ok"])

    def test_observe_long_poll_does_not_block_acts(self):
        a = self.call(cmd="attach", agent="claude")
        seq = self.call(cmd="status")["seq"]
        got = {}

        def poll():
            got["r"] = client.call({"cmd": "observe", "lease": a["lease"],
                                    "since": seq, "wait_s": 5}, self.sock)
        t = threading.Thread(target=poll)
        t0 = time.monotonic()
        t.start()
        time.sleep(0.2)
        self.call(cmd="act", lease=a["lease"], skill="roulade")
        t.join(5)
        self.assertLess(time.monotonic() - t0, 3)
        self.assertIn("skill", [e["type"] for e in got["r"]["events"]])

    def test_second_daemon_refuses_a_live_socket(self):
        with self.assertRaises(SystemExit):
            daemon.AvatarServer(self.sock, self.session)

    def test_unavailable_daemon(self):
        with self.assertRaises(client.AvatarUnavailable):
            client.call({"cmd": "ping"}, os.path.join(self.tmp, "nope.sock"))

    def test_cli_arguments(self):
        import argparse
        p = argparse.ArgumentParser()
        daemon.add_arguments(p)
        a = p.parse_args(["--body", "robot+ssh://microduck@duck.local",
                          "--speaker", "silent", "--ear", "none"])
        self.assertEqual(a.body, "robot+ssh://microduck@duck.local")
        self.assertEqual(a.lease_ttl, 20.0)


if __name__ == "__main__":
    unittest.main()


class TestHumanCli(unittest.TestCase):
    def test_status_when_down(self):
        import argparse
        import io
        from contextlib import redirect_stdout

        from microduck_mcp.avatar import cli
        p = argparse.ArgumentParser()
        cli.add_arguments(p)
        args = p.parse_args(["--socket", "/tmp/definitely-not-here.sock", "status"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.run(args), 1)
        self.assertIn("not running", buf.getvalue())

    def test_watch_without_a_journal(self):
        from microduck_mcp.avatar import cli
        self.assertEqual(cli._watch("/tmp/no/such/journal.jsonl", True), 1)
