"""One model turn. The default brain is Claude Code, headless.

A turn is `claude -p` with:

* only the avatar tools (observe, act, say, status), from a `duck-mcp` that
  inherits the mind's lease, so the turn acts under it and never attaches
  or detaches on its own;
* no built-in tools at all (`--tools ""`): no shell, no files, no web;
* a cap on tool calls (`--max-turns`), money (`--max-budget-usd`) and wall
  time (the runner kills it);
* no saved session: continuity lives in the mind's memory file, which the
  turn extends by ending its answer with `REMEMBER:` lines.

Any object with `turn(prompt, env) -> TurnResult` is a brain; tests use a
scripted one.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile

AVATAR_TOOLS = ("avatar_observe", "avatar_act", "avatar_say", "avatar_status")
SERVER = "duck"


@dataclasses.dataclass
class TurnResult:
    ok: bool
    text: str = ""
    cost_usd: float | None = None
    steps: int | None = None          # claude's num_turns: model round trips
    duration_s: float | None = None
    error: str | None = None

    def remembered(self) -> list[str]:
        out = []
        for line in self.text.splitlines():
            s = line.strip().lstrip("-* ").strip()
            if s.upper().startswith("REMEMBER:"):
                note = s.split(":", 1)[1].strip()
                if note:
                    out.append(note[:300])
        return out[:5]


class ClaudeCodeBrain:
    """`claude -p`, restricted to the avatar tools."""

    def __init__(self, *, model: str | None = None, max_tool_calls: int = 12,
                 max_budget_usd: float = 0.5, timeout_s: float = 120.0,
                 claude: str | None = None, mcp_command: list[str] | None = None,
                 workdir: str | None = None):
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_budget_usd = max_budget_usd
        self.timeout_s = timeout_s
        self.claude = claude or os.environ.get("DUCK_MIND_CLAUDE") or shutil.which("claude") or "claude"
        # the avatar tools, served by this package's MCP server in this Python
        self.mcp_command = mcp_command or [sys.executable, "-m", "microduck_mcp.mcp_server"]
        self.workdir = workdir or tempfile.mkdtemp(prefix="duck-mind-turn-")

    def allowed_tools(self) -> list[str]:
        return [f"mcp__{SERVER}__{t}" for t in AVATAR_TOOLS]

    def mcp_config(self, env: dict) -> dict:
        return {"mcpServers": {SERVER: {"type": "stdio", "command": self.mcp_command[0],
                                        "args": self.mcp_command[1:], "env": env}}}

    def argv(self, prompt: str, config_path: str) -> list[str]:
        a = [self.claude, "-p", prompt,
             "--output-format", "json",
             "--mcp-config", config_path, "--strict-mcp-config",
             "--tools", "",
             "--allowedTools", ",".join(self.allowed_tools()),
             "--max-turns", str(self.max_tool_calls),
             "--max-budget-usd", f"{self.max_budget_usd:.2f}",
             "--no-session-persistence"]
        if self.model:
            a += ["--model", self.model]
        return a

    def turn(self, prompt: str, env: dict) -> TurnResult:
        cfg = os.path.join(self.workdir, "mcp.json")
        with open(cfg, "w") as f:
            json.dump(self.mcp_config(env), f)
        try:
            p = subprocess.run(self.argv(prompt, cfg), cwd=self.workdir,
                               capture_output=True, text=True,
                               timeout=self.timeout_s, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return TurnResult(ok=False, error=f"turn killed after {self.timeout_s:.0f} s")
        except FileNotFoundError:
            return TurnResult(ok=False, error=f"no claude binary at {self.claude!r}")
        # the last turn's raw output, for when parsing it goes wrong
        with open(os.path.join(self.workdir, "last_output.txt"), "w") as f:
            f.write(f"rc={p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
        return parse_output(p.returncode, p.stdout, p.stderr)


def _result_object(stdout: str) -> dict:
    """The `type: result` object from claude -p's JSON output.

    Older Claude Code printed that one object; newer ones print the whole
    run as a JSON array of events (and stream-json prints one per line), the
    result last. Any of these shapes gives the result; anything else, {}.
    """
    text = stdout.strip()
    if not text:
        return {}
    candidates = []
    for chunk in (text, text.splitlines()[-1]):
        try:
            candidates.append(json.loads(chunk))
        except json.JSONDecodeError:
            continue
    for r in candidates:
        if isinstance(r, dict):
            return r
        if isinstance(r, list):
            results = [e for e in r if isinstance(e, dict)
                       and e.get("type") == "result"]
            if results:
                return results[-1]
            dicts = [e for e in r if isinstance(e, dict)]
            return dicts[-1] if dicts else {}
    return {}


def parse_output(code: int, stdout: str, stderr: str) -> TurnResult:
    """claude -p --output-format json: the result object, in any shape."""
    r = _result_object(stdout)
    if not r:
        return TurnResult(ok=False, error=(stderr.strip() or stdout.strip() or
                                           f"claude exited {code}")[-500:])
    is_err = bool(r.get("is_error")) or code != 0
    return TurnResult(ok=not is_err, text=r.get("result") or "",
                      cost_usd=r.get("total_cost_usd"), steps=r.get("num_turns"),
                      duration_s=(r.get("duration_ms") or 0) / 1000 or None,
                      error=(r.get("subtype") if is_err else None))
