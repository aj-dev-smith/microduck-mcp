"""ClaudeCodeBrain: the exact claude command, its output, and failures."""

import json
import os
import stat
import tempfile
import unittest

from microduck_mcp.mind.brain import ClaudeCodeBrain, TurnResult, parse_output


def fake_claude(body: str) -> str:
    d = tempfile.mkdtemp()
    p = os.path.join(d, "claude")
    with open(p, "w") as f:
        f.write("#!/bin/sh\n" + body)
    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    return p


class TestBrain(unittest.TestCase):
    def test_argv_is_locked_down(self):
        b = ClaudeCodeBrain(model="m", max_tool_calls=7, max_budget_usd=0.3,
                            claude="claude", workdir=tempfile.mkdtemp())
        a = b.argv("hi", "/x/mcp.json")
        self.assertEqual(a[a.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", a)
        allowed = a[a.index("--allowedTools") + 1].split(",")
        self.assertEqual(sorted(allowed), sorted(
            ["mcp__duck__avatar_observe", "mcp__duck__avatar_act",
             "mcp__duck__avatar_say", "mcp__duck__avatar_status"]))
        self.assertNotIn("mcp__duck__avatar_attach", allowed)
        self.assertNotIn("mcp__duck__avatar_detach", allowed)
        self.assertEqual(a[a.index("--max-turns") + 1], "7")
        self.assertEqual(a[a.index("--max-budget-usd") + 1], "0.30")
        self.assertEqual(a[a.index("--model") + 1], "m")

    def test_mcp_config_carries_the_lease(self):
        b = ClaudeCodeBrain(workdir=tempfile.mkdtemp())
        cfg = b.mcp_config({"DUCK_AVATAR_LEASE": "L"})
        self.assertEqual(cfg["mcpServers"]["duck"]["env"]["DUCK_AVATAR_LEASE"], "L")

    def test_a_good_turn(self):
        out = {"type": "result", "subtype": "success", "is_error": False,
               "result": "Said hi.\nREMEMBER: Shana likes the roulade", "num_turns": 3,
               "total_cost_usd": 0.04, "duration_ms": 5200}
        claude = fake_claude(f"cat <<'X'\n{json.dumps(out)}\nX\n")
        b = ClaudeCodeBrain(claude=claude, workdir=tempfile.mkdtemp())
        r = b.turn("hello", {"DUCK_AVATAR_LEASE": "L"})
        self.assertTrue(r.ok)
        self.assertEqual((r.cost_usd, r.steps, r.duration_s), (0.04, 3, 5.2))
        self.assertEqual(r.remembered(), ["Shana likes the roulade"])
        with open(os.path.join(b.workdir, "mcp.json")) as f:
            self.assertEqual(json.load(f)["mcpServers"]["duck"]["env"]["DUCK_AVATAR_LEASE"], "L")

    def test_budget_or_turn_limit_is_an_error(self):
        r = parse_output(0, json.dumps({"is_error": True, "subtype": "error_max_turns",
                                        "result": ""}), "")
        self.assertFalse(r.ok)
        self.assertEqual(r.error, "error_max_turns")

    def test_garbage_and_missing_binary(self):
        self.assertFalse(parse_output(1, "", "auth failed").ok)

    def test_an_array_of_events_gives_its_result(self):
        # newer Claude Code prints the run as one JSON array, result last
        out = json.dumps([
            {"type": "system", "subtype": "init", "tools": []},
            {"type": "assistant", "message": {"content": []}},
            {"type": "result", "subtype": "success", "is_error": False,
             "result": "I see a ball.", "total_cost_usd": 0.031,
             "num_turns": 3, "duration_ms": 9000}])
        r = parse_output(0, out, "")
        self.assertTrue(r.ok)
        self.assertEqual((r.text, r.cost_usd, r.steps), ("I see a ball.", 0.031, 3))

    def test_stream_json_lines_give_the_last_result(self):
        out = "\n".join(json.dumps(e) for e in (
            {"type": "system"}, {"type": "result", "is_error": False,
                                  "result": "hi", "num_turns": 1}))
        self.assertEqual(parse_output(0, out, "").text, "hi")

    def test_an_array_without_a_result_is_not_a_crash(self):
        r = parse_output(1, json.dumps([1, 2]), "boom")
        self.assertFalse(r.ok)
        self.assertIn("boom", r.error)
        self.assertIn("auth failed", parse_output(1, "", "auth failed").error)
        b = ClaudeCodeBrain(claude="/nonexistent/claude", workdir=tempfile.mkdtemp())
        self.assertIn("no claude binary", b.turn("x", {}).error)

    def test_timeout(self):
        claude = fake_claude("sleep 5\n")
        b = ClaudeCodeBrain(claude=claude, timeout_s=0.5, workdir=tempfile.mkdtemp())
        r = b.turn("x", {})
        self.assertFalse(r.ok)
        self.assertIn("killed", r.error)

    def test_remember_is_bounded(self):
        text = "\n".join(f"REMEMBER: note {i}" for i in range(10)) + "\nREMEMBER:   "
        self.assertEqual(len(TurnResult(ok=True, text=text).remembered()), 5)


if __name__ == "__main__":
    unittest.main()
