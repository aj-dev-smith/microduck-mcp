"""RobotdBody over the rendezvous, against a fake service and the fake duck.

The robotd behind the fake lane is the same FakeRobotd test_robotd_body.py
drives over a socket -- 500 ms deadman, deny_unknown_fields, robot.do gated
on enable and home -- so what passes here passed against robotd's rules,
reached the way an untethered duck is reached: SSE in, `POST /send` out,
JSON-RPC inside `peer` envelopes, `hello` answered by updaterd, robotd
connections opened by mediad without a name, notifications rationed.
"""

import json
import logging
import os
import shutil
import tempfile
import time

import pytest

from microduck_mcp.avatar.bodies import open_body, parse_rendezvous
from microduck_mcp.avatar.bodies import rendezvous as rz
from microduck_mcp.avatar.bodies import robotd as rd
from microduck_mcp.avatar.contract import BodyError

from .fake_rendezvous import TOKEN, USERNAME, FakeRendezvous
from .fake_robotd import FakePad, FakeRobotd


def wait_for(pred, timeout=3.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


def driving(f):
    with f.lock:
        f.enabled = True
        f.homed_at = 0.0


@pytest.fixture
def rig():
    """rig.robot(**kw), rig.service(**kw), rig.transport(**kw),
    rig.body(**kw). Everything made is closed at the end."""
    d = tempfile.mkdtemp(prefix="rz-")
    made = []

    class Rig:
        dir = d
        f = None
        svc = None

        def robot(self, **kw):
            self.f = FakeRobotd(os.path.join(d, "robotd.sock"), **kw)
            made.append(self.f)
            return self.f

        def service(self, **kw):
            if self.f is None:
                self.robot()
            self.svc = FakeRendezvous(self.f.path, **kw)
            made.append(self.svc)
            return self.svc

        def transport(self, robot="quack", token=TOKEN, **kw):
            if self.svc is None:
                self.service()
            t = rz.RendezvousTransport(robot, token, base=self.svc.base,
                                       **kw)
            # Fast redials: the defaults (1 s doubling to 30 s) are for the
            # real service.
            t.reconnect_backoff = (0.05, 0.2)
            return t

        def body(self, transport=None, **kw):
            t = transport or self.transport()
            kw.setdefault("camera_sock", None)
            b = rd.RobotdBody("", transport=t, **kw)
            made.append(b)
            return b

    yield Rig()
    for obj in reversed(made):
        try:
            obj.close()
        except Exception:
            pass
    shutil.rmtree(d, ignore_errors=True)


# ---------------- listing ----------------

def test_listing_is_the_accounts_ducks_only(rig):
    svc = rig.service()
    ducks, others = rz.list_ducks(TOKEN, svc.base)
    assert [d.name for d in ducks] == ["quack"]
    assert others == ["mini (reachy_mini)"]
    assert rz.pick_duck(ducks, others, "quack").peer_id == svc.duck_peer
    assert rz.pick_duck(ducks, others, svc.duck_peer).name == "quack"
    assert rz.pick_duck(ducks, others, "").name == "quack"   # the only one
    with pytest.raises(BodyError, match="online: quack") as e:
        rz.pick_duck(ducks, others, "honk")
    assert e.value.retryable
    # Named, not python-httpx: an unnamed client was 429'd by the edge in
    # front of the real Space (upstream rendezvous.py USER_AGENT).
    assert svc.seen_headers[-1]["user-agent"].startswith("microduck-mcp")


def test_a_token_the_service_does_not_know_is_not_retried_as_busy(rig):
    svc = rig.service()
    with pytest.raises(BodyError, match="refused this Hugging Face token") \
            as e:
        rz.list_ducks("hf_wrong", svc.base)
    assert not e.value.retryable


# ---------------- handshake ----------------

def test_handshake_in_upstreams_order(rig):
    f = rig.robot()
    svc = rig.service()
    b = rig.body(client="agent-7")
    # The stream first (POST before it is a 400), then the listener status,
    # then the session -- answered in the POST body -- then the calls.
    types = [t for (t, _) in svc.posts]
    assert types[:2] == ["setPeerStatus", "startSession"]
    assert svc.rpc_posts()[:3] == ["hello", "robot.subscribe",
                                   "robot.policies"]
    # hello is updaterd's over the lane; robotd never hears the name.
    assert svc.hellos == [{"api_version": 79, "client": "agent-7"}]
    assert "hello" not in f.methods()
    assert b.hello["api_version"] == rd.API_VERSION
    # Subscribed at the lane's rate, not the socket's 25 Hz.
    sub = [p for (_, m, p, _) in f.calls if m == "robot.subscribe"]
    assert sub == [{"hz": 5}]
    t = b.transport
    assert t.account == USERNAME and t.session_id
    s = b.state()
    assert s.extra["transport"] == "rendezvous"
    assert s.activity == "held"            # policy off until Start


def test_the_lanes_limits_are_refused_up_front(rig):
    rig.service()
    with pytest.raises(ValueError, match="deadman"):
        rig.body(move_hz=2)
    with pytest.raises(ValueError, match="carry"):
        rig.body(move_hz=20)
    with pytest.raises(ValueError, match="deliver"):
        rig.body(state_hz=25)


def test_a_busy_duck_names_who_has_it(rig):
    svc = rig.service()
    svc.busy_with = "microduck-console"
    with pytest.raises(BodyError, match="busy with microduck-console") as e:
        rig.body(reconnect=False)
    assert e.value.retryable


# ---------------- driving ----------------

def test_move_is_held_at_the_lanes_rate_and_beats_the_deadman(rig):
    f = rig.robot()
    svc = rig.service()
    b = rig.body()
    before = len(svc.rpc_posts("robot.move"))
    b.move(0.1, 0.0, 0.2)
    # Held for 1.2 s: more than twice the deadman, and the robot never saw
    # it go stale.
    stale = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.2:
        snap = f.snapshot()
        if snap["limited_by"]:
            stale += 1
        time.sleep(0.02)
    assert stale == 0
    assert f.snapshot()["applied"] == [0.1, 0.0, 0.2]
    # Nameless: mediad opened robotd's connection without a hello.
    assert f.snapshot()["source"] is None
    sent = len(svc.rpc_posts("robot.move")) - before
    assert 4 <= sent <= 9, sent           # ~5 Hz, not 25
    b.stop()
    assert f.snapshot()["requested"] == [0.0, 0.0, 0.0]
    assert "robot.stop" in svc.rpc_posts()


def test_our_own_nameless_twist_does_not_make_us_yield(rig):
    rig.robot()
    rig.service()
    b = rig.body()
    b.move(0.1)
    time.sleep(0.4)
    s = b.state()
    assert s.extra["yielding_to"] is None
    assert s.extra["driver_live"] is True
    b.move(0.05)                           # still ours to drive


def test_a_named_gamepad_still_takes_over(rig):
    f = rig.robot()
    rig.service()
    b = rig.body()
    b.move(0.1)
    pad = FakePad(f.path, twist=(0.3, 0.0, 0.0))
    try:
        assert wait_for(lambda: b.state().extra["yielding_to"] == "padd")
        with pytest.raises(BodyError, match="padd is driving"):
            b.move(0.1)
    finally:
        pad.let_go()


def test_a_skill_over_the_lane(rig):
    f = rig.robot()
    svc = rig.service()
    b = rig.body()
    out = b.do("yes")
    assert out["accepted"] and out["enabled"]
    assert f.dos[-1] == {"skill": "yes"}
    assert "robot.enable" in svc.rpc_posts()
    assert "yes" in b.skills()


def test_a_call_the_lane_refuses_says_so_by_name(rig):
    rig.service()
    b = rig.body()
    with pytest.raises(BodyError, match="not available over WebRTC"):
        b._request("robot.setMode", {"mode": "roller"})


def test_state_streams_within_the_lanes_notification_budget(rig):
    rig.robot()
    svc = rig.service(lane_notifications=12, lane_window_s=60.0)
    b = rig.body()
    b.state()
    time.sleep(3.2)                        # ~16 frames at 5 Hz, 12 allowed
    lane = next(iter(svc.sessions.values()))
    assert lane.spent == 12 and lane.dropped > 0
    # Replies are never rationed: a request still answers.
    assert isinstance(b.health(), dict)


# ---------------- 429, budgets ----------------

def test_a_429_is_retryable_drops_the_held_twist_and_waits(rig):
    f = rig.robot()
    svc = rig.service()
    b = rig.body()
    t = b.transport
    svc.force_429 = 1
    svc.retry_after = "1"
    with pytest.raises(BodyError, match="rate-limiting") as e:
        b.move(0.1)
    assert e.value.retryable
    assert t.throttled == 1
    posts = len(svc.posts)
    with pytest.raises(BodyError, match="rate-limiting"):
        b.health()                        # refused here, not posted
    assert len(svc.posts) == posts
    time.sleep(0.7)
    # Nothing resumed on its own: the twist that failed is not held.
    assert len(svc.rpc_posts("robot.move")) == 0 or \
        f.snapshot()["limited_by"] == ["deadman"]
    assert wait_for(lambda: t.budget()["throttled_for_s"] == 0, 2.0)
    b.move(0.1)
    assert wait_for(lambda: f.snapshot()["applied"][0] == 0.1)


def test_the_client_side_budget_refuses_before_the_service_must(rig):
    svc = rig.service()
    t = rig.transport(requests_per_minute=6)
    b = rig.body(transport=t, health_ttl=0.0)
    # hello, robot.subscribe, robot.policies spent three of the six.
    for _ in range(3):
        b.health()
    posted = len(svc.posts)
    with pytest.raises(BodyError, match="client-side rendezvous budget") \
            as e:
        b.health()
    assert e.value.retryable
    assert len(svc.posts) == posted       # never sent
    assert 429 not in svc.statuses


def test_the_service_limit_is_never_reached_by_holding_a_twist(rig):
    svc = rig.service(rate_limit=40, rate_window_s=60.0)
    b = rig.body()
    b.move(0.1)
    time.sleep(2.0)
    # 2 s at 5 Hz is ~10 posts plus the handshake: well inside 40.
    assert 429 not in svc.statuses
    b.stop()


# ---------------- reconnect ----------------

def test_a_dropped_stream_reconnects_and_forgets_the_twist(rig):
    f = rig.robot()
    svc = rig.service()
    b = rig.body()
    b.move(0.1)
    svc.kill_streams()
    assert wait_for(lambda: b.reconnects == 1, timeout=5.0)
    assert wait_for(lambda: b._ready, timeout=2.0)
    b.state()
    time.sleep(0.7)
    snap = f.snapshot()
    assert snap["applied"] == [0.0, 0.0, 0.0]
    assert snap["limited_by"] == ["deadman"]
    assert len(svc.hellos) == 2
    assert svc.streams_opened == 2
    b.move(0.05)
    assert wait_for(lambda: f.snapshot()["applied"][0] == 0.05)


def test_the_service_ending_the_session_reconnects_too(rig):
    rig.robot()
    svc = rig.service()
    b = rig.body()
    svc.end_session("robot_disconnected")
    assert wait_for(lambda: b.reconnects == 1, timeout=5.0)
    assert wait_for(lambda: b._ready, timeout=2.0)
    b.state()


def test_crlf_framing_is_read(rig):
    rig.robot()
    rig.service(crlf=True)
    b = rig.body()
    assert b.state().activity == "held"


def test_close_ends_the_session(rig):
    svc = rig.service()
    b = rig.body()
    b.close()
    assert ("endSession", None) in svc.posts
    assert not svc.sessions


# ---------------- the token ----------------

def test_the_token_is_never_logged_or_said(rig, caplog):
    caplog.set_level(logging.DEBUG)
    f = rig.robot()
    svc = rig.service()
    reasons = []
    b = rig.body()
    b.move(0.1)
    b.do("yes")
    svc.force_429 = 1
    try:
        b.health()
    except BodyError as e:
        reasons.append(e.reason)
    time.sleep(1.1)
    svc.kill_streams()
    assert wait_for(lambda: b._ready and b.reconnects == 1, timeout=5.0)
    try:
        rz.list_ducks("hf_wrong_" + TOKEN[3:], svc.base)
    except BodyError as e:
        reasons.append(e.reason)
    state = b.state()
    b.close()
    assert f.dos
    text = caplog.text + "\n".join(reasons) + repr(b.transport)
    text += json.dumps(state.extra, default=str)
    assert TOKEN not in text
    assert TOKEN[3:] not in text
    assert TOKEN not in json.dumps(vars(b.transport), default=str)


# ---------------- the spec string ----------------

def test_spec_options_are_parsed_and_checked():
    assert parse_rendezvous("quack?video=off&fps=3") == (
        "quack", {"video": "off", "fps": "3"})
    assert parse_rendezvous("my%20duck") == ("my duck", {})
    with pytest.raises(ValueError, match="unknown"):
        parse_rendezvous("quack?vidoe=off")


def test_open_body_reaches_the_duck_with_the_env_token(rig, monkeypatch):
    rig.robot()
    svc = rig.service()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("DUCK_HF_TOKEN", TOKEN)
    b = open_body(f"robot+rendezvous://quack?video=off&base={svc.base}",
                  reconnect=False)
    try:
        assert isinstance(b.transport, rz.RendezvousTransport)
        assert b.state().extra["transport"] == "rendezvous"
    finally:
        b.close()


def test_open_body_without_a_token_says_which_variables(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("DUCK_HF_TOKEN", raising=False)
    with pytest.raises(BodyError, match="DUCK_HF_TOKEN"):
        open_body("robot+rendezvous://quack?video=off")


def test_a_tunnel_needs_a_fixed_port(monkeypatch):
    monkeypatch.setenv("DUCK_HF_TOKEN", TOKEN)
    with pytest.raises(ValueError, match="fixed"):
        open_body("robot+rendezvous://quack?video=wss://duck.example.org")
