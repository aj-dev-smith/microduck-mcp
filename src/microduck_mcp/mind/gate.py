"""The wake gate: the only thing between an event and a model call.

Pure and clock-injected, so every rule is a unit test. The runner feeds it
every event from the avatar stream; `wake_reasons` says which ones matter,
`ready` says whether a turn may start now (rate limits, quiet hours, a
battery floor, a human at the controls), and `curiosity_due` says whether an
unprompted look around is owed.
"""

from __future__ import annotations

import collections
import datetime as dt

from .config import MindConfig


def classify(ev: dict, battery_floor: float) -> str | None:
    """The wake reason an event carries, or None. Names match MindConfig.wake_on."""
    t = ev.get("type")
    if t == "heard":
        kind = ev.get("kind")
        if kind == "speech":
            return "speech"
        if kind in ("voice", "petting"):
            return kind
        return None                      # a clap or a bang is not worth a turn
    if t == "fell":
        return "fell"
    if t == "activity" and ev.get("activity") in ("held", "picked_up"):
        return "picked_up"
    if t == "seen" and ev.get("what") in ("person", "face"):
        return "person"
    if t == "battery" and ev.get("level") is not None and ev["level"] < battery_floor:
        return "low_battery"
    if t == "controller" and ev.get("controller") in ("avatar", None):
        return "controller_returned"
    return None


class Gate:
    def __init__(self, cfg: MindConfig, clock):
        self.cfg = cfg
        self.clock = clock                # () -> float seconds (monotonic-like)
        self.turns: collections.deque[float] = collections.deque()
        self.last_turn_end = -1e9
        self.last_curiosity = clock()
        self.human_has_it = False
        self.battery_low = False

    # ---- what the stream says about the world
    def observe(self, ev: dict) -> None:
        if ev.get("type") == "controller":
            self.human_has_it = ev.get("controller") not in ("avatar", None)
        if ev.get("type") in ("lease_expired", "taken_over"):
            self.human_has_it = True

    def note_state(self, state: dict | None) -> None:
        if not state:
            return
        b = state.get("battery")
        if b is not None:
            self.battery_low = b < self.cfg.battery_floor
        ctl = state.get("controller")
        if ctl is not None:
            self.human_has_it = ctl != "avatar"

    def wake_reasons(self, events: list[dict]) -> list[str]:
        out = []
        for ev in events:
            r = classify(ev, self.cfg.battery_floor)
            if r and r in self.cfg.wake_on and r not in out:
                out.append(r)
        return out

    # ---- may a turn start now?
    def blocked_by(self, now_wall: dt.datetime, reasons: list[str]) -> str | None:
        t = self.clock()
        while self.turns and t - self.turns[0] > 3600:
            self.turns.popleft()
        urgent = {"fell", "picked_up", "low_battery"} & set(reasons)
        if self.human_has_it:
            return "a human has the controls"
        if self.cfg.in_quiet_hours(now_wall) and not urgent:
            return "quiet hours"
        if self.battery_low and not urgent:
            return "battery below the floor"
        if len(self.turns) >= self.cfg.max_turns_per_hour:
            return f"{self.cfg.max_turns_per_hour} turns this hour already"
        if t - self.last_turn_end < self.cfg.min_gap_s and not urgent:
            return "too soon after the last turn"
        return None

    def curiosity_due(self) -> bool:
        every = self.cfg.curiosity_every_s
        return every > 0 and self.clock() - self.last_curiosity >= every

    # ---- bookkeeping
    def turn_started(self, curiosity: bool = False) -> None:
        t = self.clock()
        self.turns.append(t)
        if curiosity:
            self.last_curiosity = t

    def turn_ended(self) -> None:
        self.last_turn_end = self.clock()
        self.last_curiosity = max(self.last_curiosity, self.last_turn_end)
