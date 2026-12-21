"""The duck-mind loop.

    attach ─► watch (long-poll observe) ─┬─► idle gesture (no model)
                ▲                         ├─► wake gate says yes ─► one model turn
                │                         └─► safety: human, quiet hours, battery,
                └─────────────────────────────── session length, lost lease

The mind holds the avatar lease the whole time and renews it by observing,
also while a turn runs (a heartbeat thread), so the body never sits leased
to nobody. A turn acts under the same lease through its own MCP server.

When a human takes the duck (gamepad, or `takeover` from another agent), the
mind stops acting at once, keeps watching through `status`, and re-attaches
only once nobody holds it. It never takes the duck back by force.

Every decision is a line in ~/.microduck/mind/journal.jsonl: wakes, skips
and why, turns with their cost, memory notes, stand-downs.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time

from ..avatar import client as avatar_client
from .brain import TurnResult
from .config import MindConfig
from .gate import Gate
from .idle import IdleLife

DEFAULT_PERSONA = """\
You are Claude, living in Microduck: a small two-legged robot duck about \
30 cm tall, with a camera in its head, a beak that moves when you speak, \
and a voice that plays on a nearby computer. You are not role-playing a \
duck's mind; you are yourself, embodied, curious about the room and the \
people in it. Be warm, brief and playful.

How a turn works: something happened (listed below). Look with \
avatar_observe(frame=True) if seeing would help, then act with avatar_act \
and avatar_say, and end the turn. Keep it short: a few tool calls, a \
sentence or two of speech. Moves last at most 5 s and stop on their own. \
Walk only where you can see clear floor; never toward an edge, stairs or \
anything you could knock over. If you were picked up or fell, stay still \
and say so kindly. Never pretend to have seen or heard something you did \
not.

To keep something for later turns (a name, a preference, where things \
are), end your final answer with lines starting `REMEMBER:`. Keep them \
short and only about the room, people's stated preferences, and what \
worked; nothing sensitive."""


# A turn's own words go into the journal whole up to this size, so `duck mind
# tail` shows what the duck said and decided, not just its last sentence.
JOURNAL_TEXT_MAX = 16_000


class Mind:
    def __init__(self, cfg: MindConfig, brain, *, sock: str | None = None,
                 call=None, clock=time.monotonic, wall=None, sleep=time.sleep,
                 persona: str | None = None):
        self.cfg = cfg
        self.brain = brain
        self.sock = sock
        self._call = call or (lambda req, timeout=15.0:
                              avatar_client.call(req, self.sock, timeout=timeout))
        self.clock = clock
        self.wall = wall or dt.datetime.now
        self.sleep = sleep
        self.gate = Gate(cfg, clock)
        self.idle = IdleLife(cfg.idle_every_s if cfg.idle_enabled else 0, clock)
        self.persona = persona or self._load_persona()
        os.makedirs(cfg.home, exist_ok=True)
        self.journal_path = os.path.join(cfg.home, "journal.jsonl")
        self.memory_path = os.path.join(cfg.home, "memory.md")
        self.status_path = os.path.join(cfg.home, "status.json")
        self.lease: str | None = None
        self.seq = 0
        self.state: dict | None = None
        self.started = clock()
        self.turns_run = 0
        self.spent_usd = 0.0
        self.mode = "starting"
        self._stop = threading.Event()
        self._in_turn = threading.Event()
        self._low_battery_said = False

    # ------------------------------------------------------------ plumbing

    def _load_persona(self) -> str:
        p = self.cfg.persona_file
        if p and os.path.exists(os.path.expanduser(p)):
            with open(os.path.expanduser(p)) as f:
                return f.read().strip()
        return DEFAULT_PERSONA

    def log(self, kind: str, **data) -> None:
        rec = {"t": round(time.time(), 3), "kind": kind, **data}
        with open(self.journal_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def _write_status(self) -> None:
        st = {"mode": self.mode, "pid": os.getpid(), "lease_held": bool(self.lease),
              "turns": self.turns_run, "spent_usd": round(self.spent_usd, 4),
              "uptime_s": round(self.clock() - self.started),
              "updated": dt.datetime.now().isoformat(timespec="seconds")}
        tmp = self.status_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, self.status_path)

    def req(self, **r) -> dict:
        timeout = 15.0 + float(r.get("wait_s", 0) or 0)
        return self._call(r, timeout=timeout)

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------ memory

    def memory(self, max_chars: int = 4000) -> str:
        if not os.path.exists(self.memory_path):
            return ""
        with open(self.memory_path) as f:
            text = f.read()
        return text[-max_chars:]

    def remember(self, notes: list[str]) -> None:
        if not notes:
            return
        stamp = self.wall().strftime("%Y-%m-%d %H:%M")
        with open(self.memory_path, "a") as f:
            for n in notes:
                f.write(f"- {stamp} {n}\n")
        self.log("remembered", notes=notes)

    # ------------------------------------------------------------ lease

    def attach(self) -> bool:
        r = self.req(cmd="attach", agent=self.cfg.agent)
        if not r.get("ok"):
            self.lease = None
            self.log("attach_refused", error=r.get("error"))
            return False
        self.lease = r["lease"]
        self.seq = int(r.get("seq", 0))
        self.state = r.get("state")
        self.skills = r.get("skills", [])
        self.channels = r.get("channels", [])
        self.log("attached", body=r.get("body"), channels=self.channels)
        return True

    def _heartbeat(self) -> None:
        """Renew the lease while a turn runs (the turn may think for a while)."""
        while self._in_turn.is_set() and not self._stop.is_set():
            if self.lease:
                try:
                    self.req(cmd="observe", lease=self.lease, since=self.seq, wait_s=0)
                except avatar_client.AvatarUnavailable:
                    pass
            self._stop.wait(4.0)

    # ------------------------------------------------------------ turns

    def prompt(self, reasons: list[str], events: list[dict]) -> str:
        now = self.wall()
        lines = [self.persona, "",
                 f"Local time: {now.strftime('%A %H:%M')}.",
                 f"Why you were woken: {', '.join(reasons)}.",
                 "What happened (newest last):"]
        for ev in events[-20:]:
            e = {k: v for k, v in ev.items() if k not in ("audio_path",)}
            lines.append("  " + json.dumps(e, default=str))
        if self.state:
            s = {k: self.state.get(k) for k in ("activity", "upright", "battery",
                                                 "controller", "head", "velocity")
                 if k in self.state}
            lines.append(f"Body now: {json.dumps(s, default=str)}")
        if getattr(self, "skills", None):
            lines.append(f"Skills you can do: {', '.join(self.skills)}")
        mem = self.memory()
        if mem:
            lines += ["", "Your notes from earlier:", mem]
        return "\n".join(lines)

    def run_turn(self, reasons: list[str], events: list[dict],
                 curiosity: bool = False) -> TurnResult:
        self.gate.turn_started(curiosity=curiosity)
        self.mode = "thinking"
        self._write_status()
        env = {"DUCK_AVATAR_LEASE": self.lease or "", "DUCK_AVATAR_SEQ": str(self.seq)}
        if self.sock:
            env["DUCK_AVATAR_SOCKET"] = self.sock
        self._in_turn.set()
        hb = threading.Thread(target=self._heartbeat, daemon=True, name="mind-heartbeat")
        hb.start()
        t0 = self.clock()
        try:
            res = self.brain.turn(self.prompt(reasons, events), env)
        except Exception as e:      # a brain bug must not leave the duck moving
            res = TurnResult(ok=False, error=f"{type(e).__name__}: {e}")
        finally:
            self._in_turn.clear()
        self.turns_run += 1
        self.spent_usd += res.cost_usd or 0.0
        self.log("turn", reasons=reasons, ok=res.ok, error=res.error,
                 cost_usd=res.cost_usd, steps=res.steps,
                 wall_s=round(self.clock() - t0, 2),
                 text=res.text[:JOURNAL_TEXT_MAX],
                 text_truncated=len(res.text) > JOURNAL_TEXT_MAX)
        if not res.ok and self.lease:
            # whatever the turn left running, stop it
            try:
                self.req(cmd="act", lease=self.lease, stop=True)
            except avatar_client.AvatarUnavailable:
                pass
        self.remember(res.remembered())
        self.gate.turn_ended()
        self.idle.postpone()
        self.mode = "watching"
        self._write_status()
        return res

    # ------------------------------------------------------------ the loop

    def step(self) -> None:
        """One pass: observe (long-poll), then idle, wake, or stand down."""
        if self.clock() - self.started > self.cfg.session_max_h * 3600:
            self.log("session_over", hours=self.cfg.session_max_h)
            self.stop()
            return
        if not self.lease:
            st = self.req(cmd="status")
            if st.get("ok") and st.get("held_by") is None:
                self.attach()
            else:
                self.mode = f"waiting (held by {st.get('held_by')})"
                self._write_status()
                self.sleep(5.0)
            return
        wait = min(5.0, max(0.5, self.idle.next_at - self.clock()))
        r = self.req(cmd="observe", lease=self.lease, since=self.seq, wait_s=wait)
        if not r.get("ok"):
            self.log("lease_lost", error=r.get("error"))
            self.lease = None
            self.mode = "lost the lease"
            return
        events = r.get("events", [])
        self.seq = int(r.get("seq", self.seq))
        self.state = r.get("state") or self.state
        for ev in events:
            self.gate.observe(ev)
            if ev.get("type") in ("lease_expired", "taken_over"):
                self.lease = None
        self.gate.note_state(self.state)
        if not self.lease:
            self.log("stood_down", reason="lease ended")
            return

        if self.gate.battery_low and not self._low_battery_said:
            self._low_battery_said = True
            self.req(cmd="act", lease=self.lease, stop=True)
            self.log("low_battery", level=(self.state or {}).get("battery"))
            events = events + [{"type": "battery",
                                "level": (self.state or {}).get("battery")}]

        reasons = self.gate.wake_reasons(events)
        now_wall = self.wall()
        if reasons:
            # gather what follows the wake, so one turn sees a whole moment
            more = self.req(cmd="observe", lease=self.lease, since=self.seq,
                            wait_s=self.cfg.batch_s)
            if more.get("ok"):
                events += more.get("events", [])
                self.seq = int(more.get("seq", self.seq))
                self.state = more.get("state") or self.state
            why_not = self.gate.blocked_by(now_wall, reasons)
            if why_not:
                self.log("skipped", reasons=reasons, because=why_not)
                return
            self.run_turn(reasons, events)
            return

        if self.gate.curiosity_due():
            why_not = self.gate.blocked_by(now_wall, ["curiosity"])
            if why_not is None:
                self.run_turn(["curiosity: nothing has happened for a while; "
                               "look around and decide whether anything is "
                               "worth doing"], events, curiosity=True)
                return
            self.gate.last_curiosity = self.clock()

        quiet = self.cfg.in_quiet_hours(now_wall)
        if (not quiet and not self.gate.human_has_it and not self.gate.battery_low
                and self.idle.due(self.state)):
            name, act = self.idle.next_act()
            self.req(cmd="act", lease=self.lease, **act)

    def run(self) -> int:
        self.log("started", agent=self.cfg.agent)
        self.mode = "watching"
        self._write_status()
        try:
            while not self._stop.is_set():
                try:
                    self.step()
                except avatar_client.AvatarUnavailable as e:
                    self.mode = "duck-avatar unreachable"
                    self.log("avatar_unreachable", error=str(e))
                    self.lease = None
                    self._write_status()
                    self.sleep(5.0)
        finally:
            if self.lease:
                try:
                    self.req(cmd="detach", lease=self.lease)
                except avatar_client.AvatarUnavailable:
                    pass
                self.lease = None
            self.mode = "stopped"
            self._write_status()
            self.log("stopped", turns=self.turns_run, spent_usd=round(self.spent_usd, 4))
        return 0
