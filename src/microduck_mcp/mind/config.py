"""What duck-mind may do, and how often. Loaded from TOML; all optional.

    # ~/.microduck/mind.toml
    agent = "duck-mind"
    model = "claude-opus-5-5"          # passed to `claude --model`
    persona_file = "~/.microduck/persona.md"

    [wake]
    on = ["speech", "voice", "petting", "fell", "picked_up", "person", "low_battery"]
    batch_s = 1.5                      # gather what follows a wake for this long
    max_turns_per_hour = 30
    min_gap_s = 20                     # between the end of one turn and the next
    curiosity_every_s = 900            # an unprompted look around; 0 = never

    [limits]
    max_turn_s = 120                   # a turn is killed after this
    max_budget_usd_per_turn = 0.50     # `claude --max-budget-usd`
    max_tool_calls_per_turn = 12       # `claude --max-turns`
    session_max_h = 8                  # then the mind detaches and stops
    battery_floor = 0.15               # below this: say so once, stop moving, stop waking
    quiet_hours = "23:00-07:00"        # local time: no waking, no idle motion

    [idle]
    every_s = 25                       # a small gesture this often, when nothing else happens
    enabled = true
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field

import tomllib

DEFAULT_PATH = os.path.expanduser(os.environ.get("DUCK_MIND_CONFIG", "~/.microduck/mind.toml"))
HOME = os.path.expanduser("~/.microduck/mind")

DEFAULT_WAKE_ON = ("speech", "voice", "petting", "fell", "picked_up", "person",
                   "low_battery", "controller_returned")


@dataclass
class MindConfig:
    agent: str = "duck-mind"
    model: str | None = None
    persona_file: str | None = None
    wake_on: tuple[str, ...] = DEFAULT_WAKE_ON
    batch_s: float = 1.5
    max_turns_per_hour: int = 30
    min_gap_s: float = 20.0
    curiosity_every_s: float = 900.0
    max_turn_s: float = 120.0
    max_budget_usd_per_turn: float = 0.50
    max_tool_calls_per_turn: int = 12
    session_max_h: float = 8.0
    battery_floor: float = 0.15
    quiet_hours: tuple[dt.time, dt.time] | None = None
    idle_every_s: float = 25.0
    idle_enabled: bool = True
    home: str = HOME
    extra: dict = field(default_factory=dict)

    def in_quiet_hours(self, when: dt.datetime) -> bool:
        if self.quiet_hours is None:
            return False
        start, end = self.quiet_hours
        t = when.time()
        return (start <= t < end) if start <= end else (t >= start or t < end)


def parse_quiet(text: str | None) -> tuple[dt.time, dt.time] | None:
    if not text:
        return None
    try:
        a, b = (dt.time.fromisoformat(x.strip()) for x in text.split("-"))
    except ValueError as e:
        raise ValueError(f"quiet_hours must look like 23:00-07:00, got {text!r}") from e
    return a, b


def load(path: str | None = None) -> MindConfig:
    path = os.path.expanduser(path or DEFAULT_PATH)
    raw: dict = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    wake, lim, idle = raw.get("wake", {}), raw.get("limits", {}), raw.get("idle", {})
    known_top = {"agent", "model", "persona_file", "wake", "limits", "idle", "home"}
    cfg = MindConfig(
        agent=raw.get("agent", "duck-mind"),
        model=raw.get("model"),
        persona_file=raw.get("persona_file"),
        wake_on=tuple(wake.get("on", DEFAULT_WAKE_ON)),
        batch_s=float(wake.get("batch_s", 1.5)),
        max_turns_per_hour=int(wake.get("max_turns_per_hour", 30)),
        min_gap_s=float(wake.get("min_gap_s", 20.0)),
        curiosity_every_s=float(wake.get("curiosity_every_s", 900.0)),
        max_turn_s=float(lim.get("max_turn_s", 120.0)),
        max_budget_usd_per_turn=float(lim.get("max_budget_usd_per_turn", 0.50)),
        max_tool_calls_per_turn=int(lim.get("max_tool_calls_per_turn", 12)),
        session_max_h=float(lim.get("session_max_h", 8.0)),
        battery_floor=float(lim.get("battery_floor", 0.15)),
        quiet_hours=parse_quiet(lim.get("quiet_hours")),
        idle_every_s=float(idle.get("every_s", 25.0)),
        idle_enabled=bool(idle.get("enabled", True)),
        home=os.path.expanduser(raw.get("home", HOME)),
        extra={k: v for k, v in raw.items() if k not in known_top},
    )
    if cfg.extra:
        raise ValueError(f"unknown keys in {path}: {sorted(cfg.extra)}")
    return cfg
