"""A fake robotd (and mediad) for RobotdBody's tests.

Faithful where RobotdBody depends on it, and small everywhere else. Every
message shape is transcribed from the upstream Rust types rather than
guessed; paths below are in github.com/pollen-robotics/microduck at API 79
(release 0.25.0):

* Framing, ids, errors: `duck-ipc-proto/src/lib.rs` -- `Request`,
  `Response`, `Error`, `mod code`. Params structs `deny_unknown_fields`, so
  an unknown member is INVALID_PARAMS naming it; a struct never decodes from
  null.
* Connection handling: `robotd/src/main.rs`, the connection loop before
  `dispatch` -- `hello {client}` names the connection; a `robot.move` is
  stamped with that name whether or not it carries an id; notifications get
  no reply; `robot.subscribe` turns the same connection into a state stream
  that still answers requests, decimated per subscriber.
* Answers: `dispatch` in the same file -- `robot.do`'s refusals and their
  order (policy not driving, not homed, a command the skill has no range
  for, unknown name), `robot.enable`'s reasons, `robot.sound`'s refusal on a
  robot with no voice, `robot.stop` zeroing the twist.
* The deadman: `robotd/src/intents.rs` (the twist slot is stamped at
  arrival and starts maximally stale) and `[safety] deadman_ms = 500`
  (`robotd-params/src/lib.rs`); a stale twist is zeroed and reported as
  `deadman` in `move.limited_by` (`main.rs`, `Limit::Deadman`).
* State frames: `RobotState`, `MoveState`, `SafetyState`, `OdomState`,
  `HearingState` in `duck-ipc-proto/src/lib.rs`. Optional fields are left
  out when upstream skips them (`autonomous` while false, `hearing` while
  nothing listens).
* Skill names: `do_names` (ground_pick, sit_toggle, configured skills, then
  emotions); the fallback skills `kick_left`, `kick_right`, `roulade`
  (`robotd-params`, `resolved_skills`); the emotions shipped in
  `robotd/emotions/`.
* A configured skill whose file would not load (v79): left out of
  `do_names` and the subscribe `skills`, listed by `robot.skills` with
  `error` (`skills_report`, `SkillParams.error`), and refused by `robot.do`
  in `dropped_skill`'s words, after the checks that come first.
* Roller mode (`mode="roller"`): `robot.autonomous {active: true}` refused
  (`ROLLER_NOT_AUTONOMOUS`), `sit_toggle` refused on a standing roller
  (`pose_refusal`, `control::ROLLER_NO_SIT`), and the standing network
  reserved for getting up: a driving roller reports `walk` at any twist,
  and `stand` only during `get_up()` (`Controller::route` in
  `robotd/src/control.rs`; `move.applied` stays the loop's command).
* mediad: `mediad/src/frame.rs` -- hello, then `media.frame` answered with a
  `MediaFrameHeader` line and exactly `bytes` raw UYVY bytes, then the
  connection ends.
* The gamepad: `padd` names itself "padd" (`padd/src/main.rs`) and, with
  the duck's own brain off, re-sends an unchanged zero frame every 100 ms
  (`pad-map/src/continuous.rs`, HEARTBEAT); letting go is one zero twist
  (`pad-map/src/engage.rs`).
"""

from __future__ import annotations

import json
import math
import os
import socket
import threading
import time

API_VERSION = 79

# robotd's own words: robotd/src/main.rs, robotd/src/control.rs.
ROLLER_NOT_AUTONOMOUS = ("the duck on its own does not run in roller mode "
                         "yet — switch to walk first")
ROLLER_NO_SIT = ("roller mode does not sit — the wheels cannot take the "
                 "seat")

PARSE_ERROR = -32700
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602

SOUND_TAGS = ("alarm", "greet", "inquire", "peck", "chirp", "coo", "wheee",
              "bwep")
EMOTIONS = ("angry", "curious", "defiant", "devastated", "excited",
            "impatient", "laugh", "mmh", "mock", "no", "sad", "yes",
            "yes_fast")
SLOTS = ("walk", "stand", "sitstand", "ground_pick", "kick_left",
         "kick_right", "roulade")

# duck_control::model
MOUTH_CLOSED = math.radians(-5.0)
MOUTH_OPEN = math.radians(30.0)

# Each params struct's members (deny_unknown_fields), and which are required.
PARAMS = {
    "hello": ({"api_version", "client"}, {"api_version"}),
    "robot.move": ({"vx", "vy", "vyaw"}, set()),
    "robot.head": ({"neck_pitch", "head_pitch", "head_yaw", "head_roll",
                    "alpha"}, set()),
    "robot.look": ({"x", "y", "z", "neck_pitch"}, set()),
    "robot.mouth": ({"open"}, set()),
    "robot.pose": ({"z", "roll", "pitch", "active"}, set()),
    "robot.do": ({"skill", "command"}, {"skill"}),
    "robot.sound": ({"tag", "hold"}, {"tag"}),
    "robot.enable": ({"on", "toggle"}, {"on"}),
    "robot.subscribe": ({"hz"}, set()),
    "robot.autonomous": ({"active"}, {"active"}),
    "robot.loadPolicy": ({"slot", "path"}, set()),
}
UNIT = {"robot.stop", "robot.health", "robot.policies", "robot.skills",
        "robot.mode", "robot.volume", "robot.init", "robot.relax"}


class _Conn:
    def __init__(self, sock):
        self.sock = sock
        self.wlock = threading.Lock()
        self.client: str | None = None
        self.hz: int | None = None
        self.subscribed = False
        self.last_sent = 0.0
        self.alive = True

    def send(self, obj) -> None:
        line = (json.dumps(obj) + "\n").encode()
        try:
            with self.wlock:
                self.sock.sendall(line)
        except OSError:
            self.alive = False


class FakeRobotd:
    """robotd's socket, the subset RobotdBody speaks, with real semantics.

    Test hooks: `fall()`, `get_up()`, `pet()`, `noise()`, `voice()`,
    `drop_clients()`, and `snapshot()` for what the control loop would apply
    right now.

    `skills` holds names, or `{"name": ..., "error": ...}` for a configured
    skill whose file would not load.
    """

    def __init__(self, path: str, *, api_version: int = API_VERSION,
                 deadman_s: float = 0.5, tick_hz: int = 50,
                 homing_s: float = 0.15, has_voice: bool = True,
                 hearing: bool = True, skills=("kick_left", "kick_right",
                                               "roulade"),
                 emotions=EMOTIONS, ranges=None, autonomous: bool = False,
                 mode: str = "walk"):
        self.path = path
        self.api_version = api_version
        self.deadman_s = deadman_s
        self.tick = 1.0 / tick_hz
        self.homing_s = homing_s
        self.has_voice = has_voice
        self.hearing_on = hearing
        self.mode = mode
        self.skill_names = []                # what robot.do answers to
        self.skill_errors = {}               # configured, would not load
        self.configured = []                 # robot.skills' order
        for sk in skills:
            if isinstance(sk, dict):
                self.configured.append(sk["name"])
                if sk.get("error"):
                    self.skill_errors[sk["name"]] = sk["error"]
                    continue
                self.skill_names.append(sk["name"])
            else:
                self.configured.append(sk)
                self.skill_names.append(sk)
        self.emotions = list(emotions)
        self.ranges = dict(ranges or {})   # skill -> (min[3], max[3])

        self.lock = threading.RLock()
        self.epoch = time.monotonic()
        # Stamped at zero: before any client the twist is maximally stale.
        self.twist = [0.0, 0.0, 0.0]
        self.twist_at = -1e9
        self.twist_source: str | None = None
        self.head = [0.0, 0.0, 0.0, 0.0]
        self.mouth = 0.0
        self.enabled = False
        self.homed_at: float | None = None   # None: never homed
        self.sitting = False
        self.fallen = False
        self.getting_up = False
        self.autonomous = autonomous and mode != "roller"
        self.skill_until = 0.0
        self.skill_name = ""
        self.position = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.hearing = {"petting": False, "noises": 0, "voices": 0}
        self.calls: list[tuple] = []        # (client, method, params, id?)
        self.sounds: list[str] = []
        self.dos: list[dict] = []
        self.loads: list[dict] = []
        # (arrival, client, twist) for every robot.move, in order.
        self.move_times: list[tuple] = []
        # False: the control loop stops completing ticks (servo power off),
        # so no state frames go out -- robot.health still answers.
        self.streaming = True

        self.conns: set[_Conn] = set()
        self._stop = threading.Event()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(path):
            os.unlink(path)
        self.listener.bind(path)
        self.listener.listen(16)
        self._threads = [
            threading.Thread(target=self._accept, daemon=True),
            threading.Thread(target=self._loop, daemon=True),
        ]
        for t in self._threads:
            t.start()

    # ---------------- test hooks ----------------

    def now(self) -> float:
        return time.monotonic()

    def fall(self, fallen: bool = True) -> None:
        with self.lock:
            self.fallen = fallen

    def get_up(self, on: bool = True) -> None:
        """A roller getting up with the walking gait after a fall."""
        with self.lock:
            self.getting_up = on

    def pet(self, on: bool = True) -> None:
        with self.lock:
            self.hearing["petting"] = on

    def noise(self, n: int = 1) -> None:
        with self.lock:
            self.hearing["noises"] += n

    def voice(self, n: int = 1) -> None:
        with self.lock:
            self.hearing["voices"] += n

    def drop_clients(self) -> None:
        with self.lock:
            conns = list(self.conns)
        for conn in conns:
            conn.alive = False
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def homed(self) -> bool:
        return self.homed_at is not None and self.now() >= self.homed_at

    def snapshot(self) -> dict:
        """What the loop applies this instant: the deadman gate."""
        with self.lock:
            age = self.now() - self.twist_at
            stale = age >= self.deadman_s
            return {"requested": list(self.twist),
                    "applied": [0.0] * 3 if stale else list(self.twist),
                    "limited_by": ["deadman"] if stale else [],
                    "source": self.twist_source, "age": age}

    def moves_by(self, client) -> list[tuple]:
        with self.lock:
            return [m for m in self.move_times if m[1] == client]

    def methods(self, client=None) -> list[str]:
        with self.lock:
            return [m for (cl, m, _, _) in self.calls
                    if client is None or cl == client]

    def close(self) -> None:
        self._stop.set()
        self.drop_clients()
        try:
            self.listener.close()
        except OSError:
            pass
        if os.path.exists(self.path):
            os.unlink(self.path)

    # ---------------- server ----------------

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                sock, _ = self.listener.accept()
            except OSError:
                return
            conn = _Conn(sock)
            with self.lock:
                self.conns.add(conn)
            threading.Thread(target=self._serve, args=(conn,),
                             daemon=True).start()

    def _serve(self, conn: _Conn) -> None:
        f = conn.sock.makefile("rb")
        try:
            for raw in f:
                if not conn.alive:
                    break
                if not raw.strip():
                    continue
                try:
                    req = json.loads(raw)
                except ValueError as e:
                    conn.send(_err(None, PARSE_ERROR, str(e)))
                    continue
                self._handle(conn, req)
        except OSError:
            pass
        finally:
            conn.alive = False
            with self.lock:
                self.conns.discard(conn)
            try:
                conn.sock.close()
            except OSError:
                pass

    def _handle(self, conn: _Conn, req: dict) -> None:
        method = req.get("method", "")
        params = req.get("params")
        rid = req.get("id")
        with self.lock:
            self.calls.append((conn.client, method, params, rid))
        problem = self._check(method, params)
        if problem is not None:
            if rid is not None:
                conn.send(_err(rid, *problem))
            return
        if method == "hello":
            # The connection keeps its name for robot.move stamping.
            conn.client = (params or {}).get("client")
        if method == "robot.move":
            p = params or {}
            with self.lock:
                self.twist = [float(p.get("vx", 0.0)),
                              float(p.get("vy", 0.0)),
                              float(p.get("vyaw", 0.0))]
                self.twist_at = self.now()
                self.twist_source = conn.client
                self.move_times.append((self.twist_at, conn.client,
                                        list(self.twist)))
            if rid is not None:
                conn.send(_ok(rid, {"accepted": True}))
            return
        if rid is None:
            self._apply(method, params or {})
            return
        if method == "robot.subscribe":
            conn.hz = (params or {}).get("hz")
            conn.subscribed = True
        conn.send(self._dispatch(rid, method, params or {}))

    def _check(self, method, params):
        if method in UNIT:
            return None
        if method not in PARAMS:
            return (METHOD_NOT_FOUND, f"{method} is not served by robotd")
        if not isinstance(params, dict):
            return (INVALID_PARAMS, "invalid type: null, expected a struct")
        allowed, required = PARAMS[method]
        if self.api_version < 60:
            allowed = allowed - {"client", "alpha"}
        if self.api_version < 77:
            allowed = allowed - {"command"} if method == "robot.do" else allowed
        for key in params:
            if key not in allowed:
                return (INVALID_PARAMS,
                        f"unknown field `{key}`, expected one of "
                        f"{', '.join(sorted(allowed))}")
        for key in required:
            if key not in params:
                return (INVALID_PARAMS, f"missing field `{key}`")
        if method == "robot.sound" and params["tag"] not in SOUND_TAGS:
            return (INVALID_PARAMS,
                    f"unknown variant `{params['tag']}`, expected one of "
                    f"{', '.join(SOUND_TAGS)}")
        return None

    def _apply(self, method: str, p: dict) -> bool:
        """Continuous intents (apply_intent): no answer either way."""
        with self.lock:
            if method == "robot.head":
                self.head = [float(p.get(k, 0.0)) for k in
                             ("neck_pitch", "head_pitch", "head_yaw",
                              "head_roll")]
            elif method == "robot.mouth":
                self.mouth = float(p.get("open", 0.0))
            elif method == "robot.sound":
                self.sounds.append(p["tag"])
            elif method == "robot.do":
                if (self.enabled and self.homed() and
                        self._pose_refusal(p["skill"]) is None):
                    self._queue(p["skill"])
            else:
                return False
        return True

    def _known(self) -> list[str]:
        return (["ground_pick", "sit_toggle"] + self.skill_names +
                self.emotions)

    def _pose_refusal(self, skill: str):
        if (skill == "sit_toggle" and self.mode == "roller" and
                not self.sitting):
            return ROLLER_NO_SIT
        return None

    def _queue(self, skill: str) -> bool:
        if skill not in self._known():
            return False
        if skill == "sit_toggle":
            self.sitting = not self.sitting
        self.skill_name = skill
        self.skill_until = self.now() + 0.5
        self.dos.append({"skill": skill})
        return True

    def _dispatch(self, rid, method: str, p: dict) -> dict:
        with self.lock:
            if method == "hello":
                return _ok(rid, {"api_version": self.api_version,
                                 "daemon_version": "0.31.0",
                                 "revision": None})
            if method in ("robot.head", "robot.mouth", "robot.pose"):
                self._apply(method, p)
                return _ok(rid, {"accepted": True})
            if method == "robot.look":
                x, y, z = (float(p.get(k, 0.0)) for k in "xyz")
                yaw = math.atan2(y, x)
                pitch = math.atan2(-z, math.hypot(x, y))  # + looks down
                self.head = [float(p.get("neck_pitch", 0.0)), pitch, yaw, 0.0]
                return _ok(rid, {"head": {"neck_pitch": self.head[0],
                                          "head_pitch": pitch,
                                          "head_yaw": yaw, "head_roll": 0.0},
                                 "clamped": False})
            if method == "robot.stop":
                # intents.stop(): a zero twist, stamped now; the source
                # slot is left as it was.
                self.twist = [0.0, 0.0, 0.0]
                self.twist_at = self.now()
                return _ok(rid, {"accepted": True})
            if method == "robot.enable":
                on = (not self.enabled) if p.get("toggle") else p["on"]
                if on and not self.enabled:
                    self.homed_at = self.now() + self.homing_s
                self.enabled = on
                return _ok(rid, {"accepted": True,
                                 "reason": "enabled — driving" if on else
                                 "disabled — returning to the home pose"})
            if method == "robot.do":
                return _ok(rid, self._do(p))
            if method == "robot.sound":
                if not self.has_voice:
                    return _ok(rid, _refused(
                        "this robot has no voice: audio is disabled, or its "
                        "bank is empty (run `sounds ensure-bank`)"))
                self.sounds.append(p["tag"])
                return _ok(rid, {"accepted": True})
            if method == "robot.subscribe":
                return _ok(rid, {"accepted": True,
                                 "walk": "velstand.onnx",
                                 "stand": "stand.onnx",
                                 "sitstand": "alpha_sitstand.onnx",
                                 "ground_pick": "ground_pick.onnx",
                                 "skills": self.skill_names + self.emotions})
            if method == "robot.health":
                if not self.streaming:
                    return _ok(rid, {"healthy": False, "reason":
                                     "servo power is off (bus voltage 0.0 V)",
                                     "battery": None})
                return _ok(rid, {"healthy": True,
                                 "battery": {"volts": 7.6, "percent": 62.0},
                                 "bus": {"failures": 0}})
            if method == "robot.policies":
                return _ok(rid, {"mode": self.mode, "enabled": True,
                                 "slots": [{"slot": s, "path":
                                            f"/opt/robot/policies/{s}.onnx",
                                            "origin": "official",
                                            "overridden": False,
                                            "error": None} for s in SLOTS],
                                 "skills": list(self.skill_names),
                                 "homed": self.homed(),
                                 "sitting": self.sitting})
            if method == "robot.skills":
                entries = []
                for n in self.configured:
                    e = {"name": n, "duration": 0.5}
                    if n in self.skill_errors and self.api_version >= 79:
                        e["error"] = self.skill_errors[n]
                    entries.append(e)
                return _ok(rid, {"skills": entries,
                                 "built_in": ["ground_pick", "sit_toggle"]})
            if method == "robot.mode":
                r = {"mode": self.mode}
                if self.autonomous:
                    r["autonomous"] = True
                return _ok(rid, r)
            if method == "robot.autonomous":
                if p["active"] and self.mode == "roller":
                    return _ok(rid, _refused(ROLLER_NOT_AUTONOMOUS))
                self.autonomous = bool(p["active"])
                return _ok(rid, {"accepted": True})
            if method == "robot.loadPolicy":
                slot, path = p.get("slot"), p.get("path")
                if slot is None and path is not None:
                    return _ok(rid, _refused("a path needs a slot"))
                if slot is not None and slot not in SLOTS:
                    return _ok(rid, _refused(
                        f"no slot named {slot!r}; this robot has "
                        f"{', '.join(SLOTS)}"))
                if path is not None and not path.startswith("/"):
                    return _ok(rid, _refused("the path must be absolute"))
                self.loads.append({"slot": slot, "path": path})
                return _ok(rid, {"accepted": True})
            if method == "robot.volume":
                return _ok(rid, {"volume": 70, "applies": True})
        return _ok(rid, {"accepted": True})

    def _do(self, p: dict) -> dict:
        skill, command = p["skill"], p.get("command")
        if not self.enabled:
            return _refused("the policy is not driving — press Start on "
                            "the pad")
        if not self.homed():
            return _refused("the robot is still going to its home pose; "
                            "try again in a moment")
        pose = self._pose_refusal(skill)
        if pose is not None:
            return _refused(pose)
        if command is not None:
            if skill not in self.ranges:
                return _refused(f"{skill}: it declares no command range, so "
                                f"it takes no command")
            lo, hi = self.ranges[skill]
            for axis, v, a, b in zip("xyz", command, lo, hi,
                                     strict=False):
                if not a <= v <= b:
                    return _refused(f"{skill}: command {axis} is {v}, "
                                    f"outside the allowed {a} to {b}")
        if not self._queue(skill):
            if skill in self.skill_errors:   # dropped_skill
                return _refused(f"{json.dumps(skill)} is configured but its "
                                f"policy would not load: "
                                f"{self.skill_errors[skill]}")
            return _refused(f"no skill named {json.dumps(skill)}; this "
                            f"robot has {', '.join(self._known())}")
        return {"accepted": True}

    # ---------------- the control loop ----------------

    def _frame(self) -> dict:
        with self.lock:
            now = self.now()
            snap = self.snapshot()
            applied = snap["applied"]
            if not self.enabled or self.fallen:
                applied = [0.0, 0.0, 0.0]
            if not self.enabled:
                policy = "held"
            elif not self.homed():
                policy = "homing"
            elif now < self.skill_until:
                policy = self.skill_name
            elif self.mode == "roller":
                # The standing network is the get-up's alone; the client's
                # twist is withheld from it, not from `applied`.
                policy = "stand" if self.getting_up else "walk"
            else:
                policy = "walk" if any(applied) else "stand"
            # Odometry: integrate what was applied (OdomState).
            self.yaw += applied[2] * self.tick
            self.position[0] += (applied[0] * math.cos(self.yaw) -
                                 applied[1] * math.sin(self.yaw)) * self.tick
            self.position[1] += (applied[0] * math.sin(self.yaw) +
                                 applied[1] * math.cos(self.yaw)) * self.tick
            mouth_rad = MOUTH_CLOSED + max(0.0, min(1.0, self.mouth)) * (
                MOUTH_OPEN - MOUTH_CLOSED)
            joints = [0.0] * 15
            joints[5:9] = self.head
            joints[9] = mouth_rad
            mv = {"requested": snap["requested"], "applied": applied}
            if snap["source"] is not None:
                mv["source"] = snap["source"]
            if snap["limited_by"]:
                mv["limited_by"] = snap["limited_by"]
            frame = {
                "t": now - self.epoch,
                "move": mv,
                "head": list(self.head),
                "policy": policy,
                "safety": {"fallen": self.fallen, "limp": self.fallen,
                           "gravity": [0.0, -1.0, 0.0] if self.fallen
                           else [0.0, 0.0, -1.0],
                           "gain": 800, "picked_up": False},
                "loop": {"hz": 50.0, "missed": 0},
                "joints": joints,
                "targets": joints,
                "odom": {"position": list(self.position), "yaw": self.yaw},
                "t_ns": int(now * 1e9),
            }
            if self.autonomous:
                frame["autonomous"] = True
            if self.hearing_on:
                frame["hearing"] = dict(self.hearing)
            return frame

    def _loop(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            frame = None
            with self.lock:
                conns = [c for c in self.conns if c.subscribed and c.alive
                         and self.streaming]
            for conn in conns:
                now = time.monotonic()
                gap = 1.0 / conn.hz if conn.hz and conn.hz < 50 else 0.0
                if now - conn.last_sent + 1e-4 >= gap:
                    if frame is None:
                        frame = self._frame()
                    conn.last_sent = now
                    conn.send({"jsonrpc": "2.0", "method": "robot.state",
                               "params": frame})
            if frame is None:
                self._frame()             # keep odometry integrating
            nxt += self.tick
            time.sleep(max(0.0, nxt - time.monotonic()))


class FakePad:
    """padd, idle or pushed: a second client on the same socket.

    With the duck's own brain off padd drives whenever a pad is connected:
    an unchanged zero frame goes out every HEARTBEAT (100 ms), a moving
    stick every 20 ms tick. Letting go is one zero twist, then silence.
    """

    def __init__(self, path: str, twist=(0.0, 0.0, 0.0)):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.twist = list(twist)
        self._stop = threading.Event()
        hello = {"jsonrpc": "2.0", "id": 1, "method": "hello",
                 "params": {"api_version": API_VERSION, "client": "padd"}}
        self.sock.sendall((json.dumps(hello) + "\n").encode())
        self.sock.makefile("rb").readline()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _send(self, twist) -> None:
        msg = {"jsonrpc": "2.0", "method": "robot.move",
               "params": {"vx": twist[0], "vy": twist[1],
                          "vyaw": twist[2]}}
        self.sock.sendall((json.dumps(msg) + "\n").encode())

    def _run(self) -> None:
        while not self._stop.is_set():
            self._send(self.twist)
            moving = any(self.twist)
            self._stop.wait(0.02 if moving else 0.1)

    def let_go(self) -> None:
        self._stop.set()
        self._thread.join()
        self._send((0.0, 0.0, 0.0))
        self.sock.close()


def uyvy_pattern(width: int, height: int) -> bytes:
    """A known UYVY frame: a horizontal luma ramp, chroma that varies by row
    pair, and a white top-left pixel so a rotation is visible."""
    out = bytearray()
    for y in range(height):
        for x in range(0, width, 2):
            u = (40 + 17 * y) % 256
            v = (200 - 13 * y) % 256
            y0 = 16 + (219 * x) // max(1, width - 1)
            y1 = 16 + (219 * (x + 1)) // max(1, width - 1)
            out += bytes((u, y0, v, y1))
    out[0], out[1], out[2] = 128, 235, 128
    return bytes(out)


class FakeMediad:
    """mediad's media.frame endpoint (mediad/src/frame.rs).

    `restart(gap_s)` is mediad exiting and systemd bringing it back: the
    socket is gone for `gap_s`, then served again (`mediad/src/wedge.rs`,
    `Restart=always` in mediad.service).
    """

    def __init__(self, path: str, width: int = 16, height: int = 8,
                 rotate: int = 0, fail: bool = False):
        self.path = path
        self.width, self.height, self.rotate = width, height, rotate
        self.fail = fail
        self.data = uyvy_pattern(width, height)
        self.served = 0
        self._listen()

    def _listen(self) -> None:
        if os.path.exists(self.path):
            os.unlink(self.path)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen(4)
        threading.Thread(target=self._accept, args=(self.listener,),
                         daemon=True).start()

    def restart(self, gap_s: float) -> threading.Thread:
        self.close()

        def back():
            time.sleep(gap_s)
            self._listen()
        t = threading.Thread(target=back, daemon=True)
        t.start()
        return t

    def _accept(self, listener) -> None:
        while True:
            try:
                sock, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(sock,),
                             daemon=True).start()

    def _serve(self, sock) -> None:
        f = sock.makefile("rb")
        try:
            for raw in f:
                req = json.loads(raw)
                if req.get("method") == "hello":
                    sock.sendall((json.dumps(_ok(req.get("id"), {
                        "api_version": API_VERSION, "daemon_version": None,
                        "revision": None})) + "\n").encode())
                    continue
                if req.get("method") != "media.frame":
                    sock.sendall((json.dumps(_err(
                        req.get("id"), METHOD_NOT_FOUND,
                        f"{req.get('method')} is not served by mediad"))
                        + "\n").encode())
                    continue
                if self.fail:
                    sock.sendall((json.dumps(_err(
                        req.get("id"), -32603,
                        "no frame arrived within the capture timeout"))
                        + "\n").encode())
                    return
                header = {"width": self.width, "height": self.height,
                          "format": "UYVY", "bytes": len(self.data),
                          "captured_at_unix_us": int(time.time() * 1e6),
                          "rotate": self.rotate}
                sock.sendall((json.dumps(_ok(req.get("id"), header))
                              + "\n").encode() + self.data)
                self.served += 1
                return                    # one frame per connection
        except (OSError, ValueError):
            pass
        finally:
            sock.close()

    def close(self) -> None:
        self.listener.close()
        if os.path.exists(self.path):
            os.unlink(self.path)


def _ok(rid, result) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid, code, message) -> dict:
    return {"jsonrpc": "2.0", "id": rid,
            "error": {"code": code, "message": message}}


def _refused(reason: str) -> dict:
    return {"accepted": False, "reason": reason}
