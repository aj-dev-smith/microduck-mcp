"""`duck mind stop` waits for the mind process to exit, so a restart right after it works."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO

from microduck_mcp.mind import cli

# A stand-in mind: exits a moment after SIGTERM, like the real one finishing its
# detach, or ignores SIGTERM entirely.
_CHILD = """
import signal, sys, time
mode = sys.argv[1]
if mode == "slow":
    signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.4), sys.exit(0)))
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
while True:
    time.sleep(0.05)
"""


class TestStop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dms-", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = os.path.join(self.tmp, "mind")
        os.makedirs(self.home)
        self.config = os.path.join(self.tmp, "mind.toml")
        with open(self.config, "w") as f:
            f.write(f'home = "{self.home}"\n')

    def spawn(self, mode):
        p = subprocess.Popen([sys.executable, "-c", _CHILD, mode], stdout=subprocess.PIPE)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        self.assertEqual(p.stdout.readline().strip(), b"ready")
        with open(os.path.join(self.home, "mind.pid"), "w") as f:
            f.write(str(p.pid))
        return p

    def stop(self, timeout):
        args = argparse.Namespace(config=self.config, mind_action="stop", timeout=timeout)
        out = StringIO()
        with redirect_stdout(out):
            rc = cli.run(args)
        return rc, json.loads(out.getvalue())

    def test_it_returns_only_once_the_process_is_gone(self):
        p = self.spawn("slow")
        t0 = time.monotonic()
        rc, out = self.stop(timeout=5)
        self.assertEqual(rc, 0)
        self.assertEqual(out, {"ok": True, "stopped": p.pid})
        self.assertGreaterEqual(time.monotonic() - t0, 0.3)
        self.assertIsNotNone(p.poll())

    def test_a_mind_that_will_not_exit_is_reported(self):
        p = self.spawn("stubborn")
        rc, out = self.stop(timeout=0.5)
        self.assertEqual(rc, 1)
        self.assertFalse(out["ok"])
        self.assertEqual(out["stopping"], p.pid)
        self.assertIn("still running", out["error"])
        self.assertIsNone(p.poll())

    def test_timeout_zero_keeps_the_old_fire_and_forget(self):
        p = self.spawn("slow")
        rc, out = self.stop(timeout=0)
        self.assertEqual((rc, out), (0, {"ok": True, "stopping": p.pid}))

    def test_no_running_mind(self):
        rc, out = self.stop(timeout=1)
        self.assertEqual(rc, 1)
        self.assertFalse(out["ok"])


if __name__ == "__main__":
    unittest.main()
