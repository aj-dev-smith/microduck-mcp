"""The avatar_* MCP tools: lease bookkeeping and error mapping."""

import unittest
from unittest import mock

from mcp.server.mcpserver.exceptions import ToolError

from microduck_mcp.avatar import mcp_tools
from microduck_mcp.avatar.client import AvatarUnavailable


class FakeMCP:
    def __init__(self):
        self.tools = {}

    def tool(self, **kw):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn
        return deco


class TestTools(unittest.TestCase):
    def setUp(self):
        self.mcp = FakeMCP()
        mcp_tools.register(self.mcp)
        mcp_tools._held.update(lease=None, seq=0)
        self.sent = []
        self.replies = []
        p = mock.patch.object(mcp_tools, "call", side_effect=self.fake_call)
        p.start()
        self.addCleanup(p.stop)

    def fake_call(self, req):
        self.sent.append(req)
        return self.replies.pop(0)

    def t(self, name):
        return self.mcp.tools[name]

    def test_registers_six_tools(self):
        self.assertEqual(sorted(self.mcp.tools), sorted(
            ["avatar_attach", "avatar_observe", "avatar_act", "avatar_say",
             "avatar_detach", "avatar_status"]))

    def test_needs_attach_first(self):
        with self.assertRaises(ToolError):
            self.t("avatar_act")(stop=True)
        self.assertEqual(self.sent, [])

    def test_lease_is_held_and_seq_advances(self):
        self.replies = [{"ok": True, "lease": "L1", "seq": 4, "body": "sim"},
                        {"ok": True, "seq": 9, "events": []},
                        {"ok": True, "seq": 9, "events": []}]
        r = self.t("avatar_attach")()
        self.assertNotIn("lease", r)
        self.t("avatar_observe")(wait_s=1)
        self.t("avatar_observe")()
        self.assertEqual(self.sent[1]["lease"], "L1")
        self.assertEqual(self.sent[1]["since"], 4)
        self.assertEqual(self.sent[2]["since"], 9)

    def test_act_serializes_models(self):
        self.replies = [{"ok": True, "lease": "L", "seq": 0},
                        {"ok": True, "applied": ["head", "move"]}]
        self.t("avatar_attach")()
        self.t("avatar_act")(move=mcp_tools.Move(vx=0.2, duration_s=2),
                             head=mcp_tools.Head(head_yaw=0.3))
        req = self.sent[1]
        self.assertEqual(req["move"]["vx"], 0.2)
        self.assertEqual(req["head"]["head_yaw"], 0.3)

    def test_observe_with_frame_returns_an_image(self):
        self.replies = [{"ok": True, "lease": "L", "seq": 0},
                        {"ok": True, "seq": 1, "events": [],
                         "frame": {"width": 4, "height": 3, "source": "head",
                                   "path": "/tmp/f.jpg", "t": 1}}]
        self.t("avatar_attach")()
        out = self.t("avatar_observe")(frame=True)
        self.assertIsInstance(out, list)
        self.assertEqual(out[1]["frame"]["path"], "/tmp/f.jpg")

    def test_lost_lease_is_forgotten(self):
        self.replies = [{"ok": True, "lease": "L", "seq": 0},
                        {"ok": False, "error": "lease is not current"}]
        self.t("avatar_attach")()
        with self.assertRaises(ToolError) as cm:
            self.t("avatar_act")(stop=True)
        self.assertIn("avatar_attach", str(cm.exception))
        self.assertIsNone(mcp_tools._held["lease"])

    def test_daemon_down_is_a_tool_error(self):
        mock.patch.stopall()
        with mock.patch.object(mcp_tools, "call",
                               side_effect=AvatarUnavailable("duck-avatar is not running")):
            with self.assertRaises(ToolError):
                self.t("avatar_status")()

    def test_detach_clears(self):
        self.replies = [{"ok": True, "lease": "L", "seq": 0}, {"ok": True}]
        self.t("avatar_attach")()
        self.assertEqual(self.t("avatar_detach")(), {"ok": True})
        self.assertIsNone(mcp_tools._held["lease"])


if __name__ == "__main__":
    unittest.main()


class TestInheritedLease(unittest.TestCase):
    def test_a_turn_process_inherits_the_mind_lease(self):
        import os
        with mock.patch.dict(os.environ, {"DUCK_AVATAR_LEASE": "MIND", "DUCK_AVATAR_SEQ": "42"}):
            mcp_tools._held.update(lease=None, seq=0)
            mcp_tools._inherit()
            self.assertEqual(mcp_tools._held, {"lease": "MIND", "seq": 42})
        with mock.patch.dict(os.environ, {"DUCK_AVATAR_LEASE": "M", "DUCK_AVATAR_SEQ": "x"}):
            mcp_tools._inherit()
            self.assertEqual(mcp_tools._held["seq"], 0)
        mcp_tools._held.update(lease=None, seq=0)
