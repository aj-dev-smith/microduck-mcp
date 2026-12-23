"""duck-mind end to end against a real duck-avatar (session + socket) and a fake body."""

import datetime as dt
import json
import os
import shutil
import tempfile
import threading
import time
import unittest

from microduck_mcp.avatar import client, daemon
from microduck_mcp.avatar.contract import Heard, HeardKind, now
from microduck_mcp.avatar.session import AvatarSession
from microduck_mcp.mind.brain import TurnResult
from microduck_mcp.mind.config import MindConfig, parse_quiet
from microduck_mcp.mind.runner import Mind
from tests.avatar.fake_body import FakeBody


class ScriptedBrain:
    """Acts like a model turn: uses the inherited lease to do a skill."""

    def __init__(self, sock, action=None, fail=False):
        self.sock, self.action, self.fail = sock, action or {"skill": "sit"}, fail
        self.prompts = []

    def turn(self, prompt, env):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("brain fell over")
        r = client.call({"cmd": "act", "lease": env["DUCK_AVATAR_LEASE"], **self.action},
                        self.sock)
        return TurnResult(ok=r.get("ok", False), text="Done.\nREMEMBER: the floor is wood",
                          cost_usd=0.01, steps=2)


class Rig(unittest.TestCase):
    wall = dt.datetime(2026, 12, 20, 12, 0)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dm-", dir="/tmp")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sock = os.path.join(self.tmp, "a.sock")
        self.body = FakeBody()
        self.session = AvatarSession(self.body, lease_ttl_s=10, tick_s=0.02,
                                     journal_path=os.path.join(self.tmp, "j.jsonl"),
                                     frames_dir=os.path.join(self.tmp, "frames"))
        self.server = daemon.AvatarServer(self.sock, self.session)
        threading.Thread(target=self.server.serve_forever,
                         kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(self._down)
        self.mind = None

    def _down(self):
        if self.mind:
            self.mind.stop()
            if self.thread:
                self.thread.join(10)
        self.server.shutdown()
        self.server.server_close()
        self.session.close()

    def start(self, brain=None, **cfg_kw):
        kw = dict(home=os.path.join(self.tmp, "mind"), idle_every_s=0.3, batch_s=0.1,
                  min_gap_s=0, curiosity_every_s=0)
        kw.update(cfg_kw)
        self.cfg = MindConfig(**kw)
        self.brain = brain or ScriptedBrain(self.sock)
        self.mind = Mind(self.cfg, self.brain, sock=self.sock, wall=lambda: self.wall,
                         sleep=lambda s: time.sleep(min(s, 0.2)))
        self.thread = threading.Thread(target=self.mind.run, daemon=True)
        self.thread.start()
        self.until(lambda: self.mind.lease is not None, "the mind never attached")

    def until(self, cond, msg, timeout=8.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.05)
        self.fail(msg)

    def journal(self):
        with open(os.path.join(self.cfg.home, "journal.jsonl")) as f:
            return [json.loads(ln) for ln in f]

    def hear_speech(self):
        self.body.heard.append(Heard(kind=HeardKind.SPEECH, t=now(), text="hey duck",
                                     source="inject"))


class TestMind(Rig):
    def test_it_holds_the_duck_and_idles_in_place(self):
        self.start()
        self.assertEqual(self.session.status()["held_by"], "duck-mind")
        self.until(lambda: "head" in self.body.names() or "mouth" in self.body.names(),
                   "no idle gesture")
        self.assertNotIn("move", self.body.names())
        self.assertNotIn("sound", self.body.names())

    def test_speech_wakes_a_turn_that_acts_under_the_mind_lease(self):
        self.start(idle_every_s=60)
        self.hear_speech()
        self.until(lambda: ("do", "sit") in self.body.calls, "the turn never acted")
        self.until(lambda: any(j["kind"] == "turn" for j in self.journal()), "no turn logged")
        turn = [j for j in self.journal() if j["kind"] == "turn"][0]
        self.assertEqual(turn["reasons"], ["speech"])
        self.assertIn("hey duck", self.brain.prompts[0])
        self.assertEqual(self.session.status()["held_by"], "duck-mind")
        self.until(lambda: os.path.exists(self.mind.memory_path), "nothing remembered")
        with open(self.mind.memory_path) as f:
            self.assertIn("the floor is wood", f.read())

    def test_a_human_takeover_is_respected(self):
        self.start(idle_every_s=60)
        other = client.call({"cmd": "attach", "agent": "AJ", "takeover": True}, self.sock)
        self.until(lambda: self.mind.lease is None, "the mind kept acting")
        time.sleep(1.0)
        self.assertEqual(self.session.status()["held_by"], "AJ")   # never grabbed back
        client.call({"cmd": "detach", "lease": other["lease"]}, self.sock)
        self.until(lambda: self.session.status()["held_by"] == "duck-mind",
                   "the mind did not come back once the duck was free", timeout=12)

    def test_a_crashing_brain_stops_the_body(self):
        self.start(idle_every_s=60, brain=ScriptedBrain(self.sock, fail=True))
        self.body.calls.clear()
        self.hear_speech()
        self.until(lambda: "stop" in self.body.names(), "no stop after a failed turn")
        turn = [j for j in self.journal() if j["kind"] == "turn"][0]
        self.assertFalse(turn["ok"])
        self.assertIn("brain fell over", turn["error"])

    def test_the_journal_keeps_a_long_turn_whole(self):
        from microduck_mcp.mind.runner import JOURNAL_TEXT_MAX

        class Wordy(ScriptedBrain):
            def turn(self, prompt, env):
                r = super().turn(prompt, env)
                r.text = "FIRST LINE\n" + "x" * 3000 + "\nLAST LINE"
                return r

        self.start(idle_every_s=60, brain=Wordy(self.sock))
        self.hear_speech()
        self.until(lambda: any(j["kind"] == "turn" for j in self.journal()), "no turn logged")
        turn = [j for j in self.journal() if j["kind"] == "turn"][0]
        self.assertTrue(turn["text"].startswith("FIRST LINE"))
        self.assertTrue(turn["text"].endswith("LAST LINE"))
        self.assertFalse(turn["text_truncated"])
        self.assertGreater(JOURNAL_TEXT_MAX, 3000)

    def test_quiet_hours_mean_no_turns_and_no_idle(self):
        self.wall = dt.datetime(2026, 12, 20, 23, 30)
        self.start(quiet_hours=parse_quiet("23:00-07:00"))
        self.body.calls.clear()
        self.hear_speech()
        self.until(lambda: any(j["kind"] == "skipped" for j in self.journal()),
                   "speech in quiet hours was not skipped")
        time.sleep(0.8)
        self.assertNotIn(("do", "sit"), self.body.calls)
        self.assertFalse({"head", "mouth"} & set(self.body.names()))

    def test_stop_detaches(self):
        self.start()
        self.mind.stop()
        self.thread.join(10)
        self.assertIsNone(self.session.status()["held_by"])
        with open(os.path.join(self.cfg.home, "status.json")) as f:
            self.assertEqual(json.load(f)["mode"], "stopped")

    def test_low_battery_stops_and_wakes_once(self):
        self.start(idle_every_s=60)

        def low_state(orig=self.body.state):
            s = orig()
            s.battery = 0.05
            return s
        self.body.state = low_state
        self.until(lambda: any(j["kind"] == "low_battery" for j in self.journal()),
                   "low battery not noticed")
        self.until(lambda: any(j["kind"] == "turn" and "low_battery" in j["reasons"]
                               for j in self.journal()), "no turn to say so")
        time.sleep(0.5)
        self.assertEqual(sum(j["kind"] == "low_battery" for j in self.journal()), 1)


if __name__ == "__main__":
    unittest.main()
