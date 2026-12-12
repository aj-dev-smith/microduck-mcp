"""The avatar session: who is in the duck, and what keeps it safe.

One agent at a time inhabits the body, by holding a *lease*. Every call made
with the lease renews it; a lease that is not renewed within its TTL expires,
and expiry stops the body. That is the whole safety story in one sentence,
and everything else here is bookkeeping around it:

* Motion is always bounded. A move carries a duration (default 1 s, at most
  `max_move_s`); when it runs out the body stops, whether or not the agent
  is still there. An agent that wants to keep walking sends another move,
  which is also how it proves it is still looking.
* Every intent is clamped to the contract's LIMITS, and the reply says what
  was clamped, so a policy-less agent learns the envelope instead of
  guessing at it.
* A fall stops motion and is an event. A human taking the controls (the
  robot's gamepad) is an event; the body itself refuses to fight them.
* Everything the duck senses or does lands in one ordered event stream with
  sequence numbers. `observe(since=seq, wait_s=…)` long-polls it, so an agent
  can sit idle until something happens (it is spoken to, it falls, a move
  finishes) instead of spinning.
* The stream is journaled to JSONL, so a session can be replayed and read
  after the fact.

The session is transport-free; daemon.py serves it over a unix socket and
the MCP tools call the daemon.
"""

from __future__ import annotations

import collections
import json
import os
import secrets
import threading
import time

from . import contract as c
from .contract import BodyError, Channel, Unsupported

DEFAULT_LEASE_TTL_S = 20.0
DEFAULT_MOVE_S = 1.0
MAX_MOVE_S = 5.0
EVENT_RING = 2000
STATE_POLL_S = 0.5


class LeaseError(BodyError):
    pass


def in_trick_now(s) -> bool:
    return s.activity.startswith("trick:")


class AvatarSession:
    def __init__(self, body, *, speaker=None, ear=None,
                 lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
                 max_move_s: float = MAX_MOVE_S,
                 journal_path: str | None = None,
                 frames_dir: str | None = None,
                 tick_s: float = 0.05, clock=time.monotonic):
        self.body = body
        self.speaker = speaker
        self.ear = ear
        self.lease_ttl_s = lease_ttl_s
        self.max_move_s = max_move_s
        self.clock = clock
        self.frames_dir = frames_dir or os.path.expanduser(
            "~/.microduck/avatar/frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.journal_path = journal_path
        if journal_path:
            os.makedirs(os.path.dirname(journal_path) or ".", exist_ok=True)

        self._lock = threading.RLock()          # body calls + session state
        self._cv = threading.Condition()        # event stream
        self._events: collections.deque = collections.deque(maxlen=EVENT_RING)
        self._seq = 0
        self._unreachable = False
        self._lease: dict | None = None
        self._move_until: float | None = None
        self._last_state = None
        self._last_poll = 0.0
        self._frame_n = 0
        self._stop = threading.Event()
        self._tick_s = tick_s
        self._watch = threading.Thread(target=self._watchdog, daemon=True,
                                       name="avatar-watchdog")
        self._watch.start()
        self._event("session_started", body=body.name,
                    channels=sorted(ch.value for ch in body.channels()))

    # ------------------------------------------------------------ events

    def _event(self, type_: str, **data) -> dict:
        with self._cv:
            self._seq += 1
            ev = {"seq": self._seq, "t": round(c.now(), 3), "type": type_, **data}
            self._events.append(ev)
            self._cv.notify_all()
        if self.journal_path:
            try:
                with open(self.journal_path, "a") as f:
                    f.write(json.dumps(ev) + "\n")
            except OSError:
                pass
        return ev

    def events_since(self, since: int, wait_s: float = 0.0,
                     types: set[str] | None = None) -> list[dict]:
        deadline = time.monotonic() + max(0.0, wait_s)
        with self._cv:
            while True:
                evs = [e for e in self._events if e["seq"] > since
                       and (types is None or e["type"] in types)]
                left = deadline - time.monotonic()
                if evs or left <= 0 or self._stop.is_set():
                    return evs
                self._cv.wait(timeout=min(left, 0.5))

    @property
    def seq(self) -> int:
        return self._seq

    # ------------------------------------------------------------ lease

    def _check(self, lease: str | None) -> dict:
        with self._lock:
            L = self._lease
            if L is None:
                raise LeaseError("nobody is attached; call attach first")
            if lease != L["id"]:
                raise LeaseError(f"the duck is held by {L['agent']!r}; "
                                 "this lease is not current (attach again)")
            L["expires"] = self.clock() + L["ttl"]
            return L

    def attach(self, agent: str, *, ttl_s: float | None = None,
               takeover: bool = False) -> dict:
        with self._lock:
            L = self._lease
            if L is not None and not takeover:
                raise LeaseError(
                    f"the duck is already held by {L['agent']!r} (lease expires "
                    f"in {max(0.0, L['expires'] - self.clock()):.0f} s); pass "
                    "takeover=true to take it")
            if L is not None:
                self._end_lease("taken_over", by=agent)
            ttl = float(ttl_s or self.lease_ttl_s)
            ttl = c.clamp(ttl, 3.0, 600.0)
            lease = {"id": secrets.token_hex(8), "agent": str(agent)[:64],
                     "ttl": ttl, "since": c.now(),
                     "expires": self.clock() + ttl}
            self._lease = lease
            self._event("attached", agent=lease["agent"], ttl_s=ttl)
            try:
                skills = self.body.skills()
            except BodyError:
                skills = []
            return {"lease": lease["id"], "agent": lease["agent"],
                    "ttl_s": ttl, "contract_version": c.CONTRACT_VERSION,
                    "body": self.body.name, "channels": self.channels(),
                    "skills": skills, "limits": c.LIMITS,
                    "max_move_s": self.max_move_s, "seq": self._seq,
                    "state": self.state_dict()}

    def detach(self, lease: str) -> dict:
        self._check(lease)
        with self._lock:
            self._end_lease("detached")
        return {"ok": True}

    def _end_lease(self, why: str, **extra):
        L = self._lease
        self._lease = None
        self._move_until = None
        try:
            self.body.stop()
        except BodyError:
            pass
        self._event(why, agent=L["agent"] if L else None, **extra)

    # ------------------------------------------------------------ reads

    def channels(self) -> list[str]:
        ch = set(self.body.channels())
        if self.speaker is not None:
            ch.add(Channel.SPEAKER)
        if self.ear is not None and not isinstance(self.ear, _NullEarTypes):
            ch.add(Channel.MIC)
        return sorted(x.value for x in ch)

    def state_dict(self) -> dict | None:
        try:
            with self._lock:
                s = self.body.state()
        except BodyError as e:
            return {"error": e.reason}
        self._last_state = s
        return s.to_dict()

    def status(self) -> dict:
        L = self._lease
        return {"body": self.body.name, "channels": self.channels(),
                "held_by": L["agent"] if L else None,
                "lease_expires_in_s": (round(L["expires"] - self.clock(), 1)
                                       if L else None),
                "moving": self._move_until is not None,
                "speaking": bool(self.speaker and self.speaker.busy),
                "seq": self._seq, "state": self.state_dict()}

    def observe(self, lease: str, *, since: int = 0, wait_s: float = 0.0,
                frame: bool = False, view: str = "head") -> dict:
        self._check(lease)
        wait_s = c.clamp(float(wait_s), 0.0, 60.0)
        evs = self.events_since(since, wait_s)
        self._check(lease)              # waiting counts as being present
        out = {"seq": self._seq, "events": evs, "state": self.state_dict()}
        if frame:
            out["frame"] = self.frame(lease, view=view)
        return out

    def frame(self, lease: str, view: str = "head") -> dict:
        self._check(lease)
        with self._lock:
            if view != "head" and hasattr(self.body, "frame"):
                try:
                    f = self.body.frame(view=view)      # sim extra views
                except TypeError:
                    f = self.body.frame()
            else:
                f = self.body.frame()
        self._frame_n += 1
        path = os.path.join(self.frames_dir,
                            f"frame_{int(f.t * 1000)}_{self._frame_n:05d}{f.ext()}")
        with open(path, "wb") as fh:
            fh.write(f.data)
        return {"path": path, "mime": f.mime, "width": f.width,
                "height": f.height, "t": f.t, "source": f.source}

    # ------------------------------------------------------------ acts

    def act(self, lease: str, *, move: dict | None = None, stop: bool = False,
            head: dict | list | None = None, look: dict | None = None,
            mouth: float | None = None, skill: str | None = None,
            sound: str | None = None) -> dict:
        """Apply any combination of intents in one call, in a fixed order:
        stop, head, look, mouth, move, skill, sound. Each is reported."""
        self._check(lease)
        applied, clamped, errors = [], {}, {}
        with self._lock:
            def attempt(name, fn):
                try:
                    fn()
                    applied.append(name)
                except BodyError as e:          # Unsupported included
                    errors[name] = e.reason
                except Exception as e:          # a media failure, say
                    errors[name] = f"{type(e).__name__}: {e}"

            if stop:
                def _stop():
                    self._move_until = None
                    self.body.stop()
                attempt("stop", _stop)
            if head is not None:
                vals = ([head.get(k, 0.0) for k in
                         ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
                        if isinstance(head, dict) else list(head) + [0.0] * 4)
                hv, hit = c.bound_head(vals[:4])
                if hit:
                    clamped["head"] = hit
                attempt("head", lambda: self.body.head(*hv))
            if look is not None:
                if not hasattr(self.body, "look"):
                    errors["look"] = f"{self.body.name} has no look-at"
                else:
                    attempt("look", lambda: self.body.look(
                        float(look["x"]), float(look["y"]), float(look["z"])))
            if mouth is not None:
                attempt("mouth", lambda: self.body.mouth(c.clamp(float(mouth), 0, 1)))
            if move is not None:
                vx, vy, wz, hit = c.bound_twist(move.get("vx", 0.0),
                                                move.get("vy", 0.0),
                                                move.get("wz", 0.0))
                dur = float(move.get("duration_s", DEFAULT_MOVE_S))
                if dur > self.max_move_s or dur <= 0:
                    hit.append("duration_s")
                    dur = c.clamp(dur, 0.05, self.max_move_s)
                if hit:
                    clamped["move"] = hit

                def _move():
                    self.body.move(vx, vy, wz)
                    self._move_until = self.clock() + dur
                attempt("move", _move)
                if "move" in applied:
                    self._event("move", vx=vx, vy=vy, wz=wz, duration_s=dur)
            if skill is not None:
                def _skill():
                    r = self.body.do(skill)
                    self._event("skill", name=skill,
                                result={k: v for k, v in (r or {}).items()
                                        if k in ("ok", "started", "name")})
                attempt("skill", _skill)
            if sound is not None:
                def _sound():
                    if Channel.SOUND_BANK in self.body.channels():
                        self.body.sound(sound)
                    elif self.speaker is not None:
                        self.speaker.play_tag(sound, mouth=self._mouth_fn())
                    else:
                        raise Unsupported(Channel.SOUND_BANK, self.body.name)
                    self._event("sound", tag=sound)
                attempt("sound", _sound)
        return {"applied": applied, "clamped": clamped, "errors": errors,
                "state": self.state_dict()}

    def _mouth_fn(self):
        if Channel.MOUTH not in self.body.channels():
            return None

        def mouth(v):
            with self._lock:
                self.body.mouth(v)
        return mouth

    def say(self, lease: str, text: str, mood: str = "neutral",
            block: bool = False) -> dict:
        self._check(lease)
        if self.speaker is None:
            raise Unsupported(Channel.SPEAKER, f"{self.body.name} (no host speaker)")
        r = self.speaker.say(text, mood=mood, mouth=self._mouth_fn(), block=False)
        if self.ear is not None and hasattr(self.ear, "muted_until"):
            self.ear.muted_until = c.now() + r["duration_s"] + 0.4
        if hasattr(self.body, "say_annotate"):
            try:
                self.body.say_annotate(text, r["duration_s"])
            except BodyError:
                pass
        self._event("said", text=text, mood=mood, duration_s=r["duration_s"])
        if block:
            while self.speaker.busy:
                time.sleep(0.02)
        return r

    def hear(self, *, path: str | None = None, text: str | None = None) -> dict:
        """Speak into the duck's ear (InjectEar only). No lease needed: this
        is the world talking to the duck, not the duck acting."""
        if not hasattr(self.ear, "hear"):
            raise BodyError("this session's ear is a live microphone; talk to it")
        n = self.ear.hear(path, text=text) if path else self.ear.hear_text(text)
        return {"segments": n}

    # ------------------------------------------------------------ watchdog

    def _watchdog(self):
        while not self._stop.wait(self._tick_s):
            try:
                self._tick()
            except Exception as e:     # never let the safety loop die
                self._event("watchdog_error", error=repr(e)[:200])

    def _tick(self):
        t = self.clock()
        with self._lock:
            L = self._lease
            if L is not None and t >= L["expires"]:
                self._end_lease("lease_expired")
            if self._move_until is not None and t >= self._move_until:
                self._move_until = None
                try:
                    self.body.stop()
                except BodyError:
                    pass
                self._event("move_done")
        # hearing: host ear, then the body's own classifier
        heard = []
        if self.ear is not None:
            heard += self.ear.drain()
        if hasattr(self.body, "drain_heard"):
            try:
                heard += self.body.drain_heard()
            except BodyError:
                pass
        for h in heard:
            d = h.to_dict()
            d["started_at"] = round(d.pop("t"), 3)   # the event's t is when we learned it
            self._event("heard", **d)
        if t - self._last_poll >= STATE_POLL_S:
            self._last_poll = t
            prev = self._last_state
            try:
                with self._lock:
                    s = self.body.state()
            except BodyError as e:
                if prev is not None:
                    self._event("body_unreachable", error=e.reason)
                    self._unreachable = True
                self._last_state = None
                return
            self._last_state = s
            if prev is None:
                if self._unreachable:
                    self._unreachable = False
                    self._event("body_back")
                return
            # A trick that rolls the duck (roulade) is not a fall.
            in_trick = (prev.activity.startswith("trick:")
                        or s.activity.startswith("trick:"))
            if prev.upright and not s.upright and not in_trick:
                with self._lock:
                    self._move_until = None
                    try:
                        self.body.stop()
                    except BodyError:
                        pass
                self._event("fell")
            elif not prev.upright and s.upright and not in_trick:
                self._event("upright")
            elif (prev.activity.startswith("trick:") and not in_trick_now(s)
                  and not s.upright):
                self._event("fell", after=prev.activity)   # the trick ended badly
            if s.controller != prev.controller:
                self._event("controller", controller=s.controller,
                            previous=prev.controller)
            if s.activity != prev.activity:
                self._event("activity", activity=s.activity,
                            previous=prev.activity)

    def close(self):
        with self._lock:
            if self._lease is not None:
                self._end_lease("closed")
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self.ear is not None:
            self.ear.close()
        self.body.close()


from .media import NullEar as _NullEar  # noqa: E402

_NullEarTypes = (_NullEar,)
