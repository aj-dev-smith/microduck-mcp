"""RobotdBody against a fake robotd that keeps robotd's own rules.

The fake (`fake_robotd.py`) enforces what the real daemon does to a careless
client -- the 500 ms deadman, `deny_unknown_fields`, robot.do refused until
the policy is driving and homed, last-writer-wins on the twist slot with
the writer's hello name on it -- so a test that passes here passed against
those rules, not against a mock that agrees with whatever it is sent.

Timing is real (sockets, threads, a 50 Hz loop), kept short: the whole file
runs in well under 30 s.
"""

import http.server
import io
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import pytest

from microduck_mcp.avatar import contract as c
from microduck_mcp.avatar.bodies import open_body
from microduck_mcp.avatar.bodies import robotd as rd
from microduck_mcp.avatar.contract import BodyError, Channel, HeardKind

from .fake_robotd import (
    EMOTIONS,
    FakeMediad,
    FakePad,
    FakeRobotd,
    uyvy_pattern,
)


def wait_for(pred, timeout=2.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


@pytest.fixture
def sockdir():
    # Short: a unix socket path is limited to ~107 bytes, and pytest's
    # tmp_path for a long test name is not.
    d = tempfile.mkdtemp(prefix="rd-")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def make(sockdir):
    """make(**fake_kw) -> FakeRobotd; body(fake, **kw) -> RobotdBody.
    Everything made is closed at the end."""
    made = []

    def fake(**kw):
        f = FakeRobotd(os.path.join(sockdir, "robotd.sock"), **kw)
        made.append(f)
        return f

    def body(f, **kw):
        kw.setdefault("camera_sock", None)
        b = rd.RobotdBody(f.path, **kw)
        made.append(b)
        return b

    fake.body = body
    yield fake
    for obj in reversed(made):
        obj.close()


def driving(f):
    """Put the fake in the state Start + homing leaves it in."""
    with f.lock:
        f.enabled = True
        f.homed_at = 0.0


# ---------------- handshake ----------------

def test_handshake_names_itself_then_subscribes(make):
    f = make()
    b = make.body(f, client="agent-7", state_hz=20)
    assert b.hello["api_version"] == rd.API_VERSION
    first = f.calls[0]
    assert first[1] == "hello"
    assert first[2] == {"api_version": 79, "client": "agent-7"}
    assert f.calls[1][1:3] == ("robot.subscribe", {"hz": 20})
    assert f.calls[2][1] == "robot.policies"  # the mode, read up front
    assert b.mode() == "walk"
    # Every request carries an object for params, unit calls included:
    # robotd decodes no params struct from null.
    b.health()
    for _, method, params, _rid in f.calls:
        assert isinstance(params, dict), (method, params)


def test_constructor_refuses_bad_settings(make):
    f = make()
    with pytest.raises(ValueError, match="deadman"):
        make.body(f, move_hz=5)
    with pytest.raises(ValueError, match="gamepad"):
        make.body(f, client="padd")


def test_unreachable_socket_says_so(sockdir):
    with pytest.raises(BodyError, match="robotd"):
        rd.RobotdBody(os.path.join(sockdir, "nothing.sock"),
                      connect_timeout=0.2)


def test_channels_never_claim_speaker_or_mic(make):
    f = make()
    b = make.body(f)
    ch = b.channels()
    for want in (Channel.MOVE, Channel.HEAD, Channel.MOUTH, Channel.SKILLS,
                 Channel.SOUND_BANK, Channel.POLICY, Channel.HEARING):
        assert want in ch
    assert Channel.SPEAKER not in ch and Channel.MIC not in ch
    assert Channel.CAMERA not in ch          # no mediad here


def test_hearing_channel_only_when_robot_hears(make):
    f = make(hearing=False)
    b = make.body(f)
    assert Channel.HEARING not in b.channels()


# ---------------- pacing and the deadman ----------------

def test_pacing_keeps_a_twist_alive_past_the_deadman(make):
    f = make()
    driving(f)
    b = make.body(f, move_hz=25)
    b.move(0.2, 0.0, 0.3)
    time.sleep(1.3)                          # > 2x robotd's deadman
    snap = f.snapshot()
    assert snap["applied"] == [0.2, 0.0, 0.3]
    assert snap["limited_by"] == []
    assert snap["source"] == "avatar"
    times = [t for t, _, _ in f.moves_by("avatar")]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert len(times) >= 25
    assert max(gaps) < 0.2                   # never near the deadman


def test_move_is_bounded_by_the_contract(make):
    f = make()
    b = make.body(f)
    b.move(9.0, -9.0, 9.0)
    assert wait_for(lambda: f.moves_by("avatar"))
    _, _, twist = f.moves_by("avatar")[-1]
    lo_hi = c.LIMITS
    assert twist[0] == lo_hi["vx"][1]
    assert twist[1] == lo_hi["vy"][0]
    assert twist[2] == lo_hi["wz"][1]


def test_close_stops_and_sends_nothing_more(make):
    f = make()
    driving(f)
    b = make.body(f)
    b.move(0.2)
    time.sleep(0.2)
    b.close()
    assert f.twist == [0.0, 0.0, 0.0]
    n = len(f.moves_by("avatar"))
    time.sleep(0.6)
    assert len(f.moves_by("avatar")) == n
    snap = f.snapshot()
    assert snap["applied"] == [0.0, 0.0, 0.0]
    assert snap["limited_by"] == ["deadman"]


_CHILD = """
import sys, time
from microduck_mcp.avatar.bodies.robotd import RobotdBody
b = RobotdBody(sys.argv[1], camera_sock=None)
b.move(0.25)
print("moving", flush=True)
time.sleep(60)
"""


def test_deadman_stops_the_robot_when_the_client_is_killed(make):
    """No close(), no stop: the process just dies. robotd's deadman is the
    only thing standing between that and a duck walking into a wall."""
    f = make()
    driving(f)
    child = subprocess.Popen([sys.executable, "-c", _CHILD, f.path],
                             stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "moving"
        time.sleep(0.3)
        assert f.snapshot()["applied"] == [0.25, 0.0, 0.0]
        os.kill(child.pid, signal.SIGKILL)
        child.wait(5)
        assert wait_for(lambda: f.snapshot()["limited_by"] == ["deadman"],
                        timeout=1.0)
        snap = f.snapshot()
        assert snap["applied"] == [0.0, 0.0, 0.0]
        assert snap["requested"] == [0.25, 0.0, 0.0]  # stale, not erased
    finally:
        if child.poll() is None:
            child.kill()
        child.stdout.close()


# ---------------- stop ----------------

def test_stop_zeroes_the_twist_and_the_pacer_lets_go(make):
    f = make()
    driving(f)
    b = make.body(f)
    b.move(0.2)
    time.sleep(0.2)
    b.stop()                     # robot.stop is answered after the zero
    assert f.moves_by("avatar")[-1][2] == [0.0, 0.0, 0.0]
    assert "robot.stop" in f.methods("avatar")
    assert f.snapshot()["applied"] == [0.0, 0.0, 0.0]
    n = len(f.moves_by("avatar"))
    time.sleep(0.3)
    assert len(f.moves_by("avatar")) == n    # nothing held any more


# ---------------- enable, do, skills ----------------

def test_do_enables_once_waits_for_home_then_runs(make):
    f = make(homing_s=0.3)
    b = make.body(f)
    assert not f.enabled
    r = b.do("kick_left")
    assert r["accepted"] and r["enabled"]
    assert f.dos == [{"skill": "kick_left"}]
    methods = f.methods("avatar")
    enable = methods.index("robot.enable")
    assert enable < methods.index("robot.do")
    assert "robot.policies" in methods[enable:]   # polled homed
    r = b.do("yes")
    assert not r["enabled"]
    assert f.methods("avatar").count("robot.enable") == 1


def test_do_without_enable_is_refused_by_robotd(make):
    f = make()
    b = make.body(f, auto_enable=False)
    with pytest.raises(BodyError, match="press Start"):
        b.do("kick_left")
    assert f.dos == []


def test_do_does_not_reenable_behind_someones_back(make):
    f = make(homing_s=0.0)
    b = make.body(f)
    b.do("kick_left")
    with f.lock:
        f.enabled = False                    # somebody pressed Start
    with pytest.raises(BodyError, match="press Start"):
        b.do("kick_right")
    assert f.methods("avatar").count("robot.enable") == 1


def test_do_command_outside_the_declared_range_is_refused(make):
    f = make(homing_s=0.0, ranges={"kick_left": ([0, -0.1, 0],
                                                 [0.3, 0.1, 0])})
    b = make.body(f)
    assert b.do("kick_left", command=[0.2, 0.0, 0.0])["accepted"]
    with pytest.raises(BodyError, match="outside the allowed"):
        b.do("kick_left", command=[0.9, 0.0, 0.0])
    with pytest.raises(BodyError, match="no command range"):
        b.do("roulade", command=[0.1, 0.0, 0.0])


def test_skill_list_in_robotds_order(make):
    f = make()
    b = make.body(f)
    assert b.skills() == (["ground_pick", "sit_toggle", "kick_left",
                           "kick_right", "roulade"] + list(EMOTIONS))
    with pytest.raises(BodyError, match="no skill 'moonwalk'"):
        b.do("moonwalk")
    assert "robot.do" not in f.methods("avatar")


BOW_ERROR = ("/var/lib/robot/policies/bow.onnx: No such file or directory "
             "(os error 2)")


def test_a_skill_that_would_not_load_is_refused_with_robotds_reason(make):
    f = make(homing_s=0.0, skills=("kick_left",
                                   {"name": "bow", "error": BOW_ERROR}))
    b = make.body(f)
    assert "bow" not in b.skills() and "kick_left" in b.skills()
    assert b.skill_errors() == {"bow": BOW_ERROR}
    with pytest.raises(BodyError, match="would not load: .*No such file") as e:
        b.do("bow")
    assert not e.value.retryable
    # Refused before anything moved: no enable, no robot.do.
    assert "robot.enable" not in f.methods("avatar")
    assert "robot.do" not in f.methods("avatar")
    assert b.do("kick_left")["accepted"]


def test_the_fake_refuses_a_skill_that_would_not_load_like_robotd(make):
    f = make(homing_s=0.0, skills=({"name": "bow", "error": BOW_ERROR},))
    driving(f)
    b = make.body(f)
    with pytest.raises(BodyError, match='"bow" is configured but its policy '
                                        'would not load'):
        b._intent_call("robot.do", {"skill": "bow"})
    assert f.dos == []


def test_skill_errors_from_a_robotd_too_old_to_say(make):
    f = make(api_version=78, skills=({"name": "bow", "error": BOW_ERROR},))
    b = make.body(f)
    assert b.skill_errors() == {}
    with pytest.raises(BodyError, match="no skill 'bow'"):
        b.do("bow")


# ---------------- roller mode ----------------

def test_a_standing_roller_lists_no_sit_toggle_a_seated_one_does(make):
    f = make(mode="roller", homing_s=0.0)
    b = make.body(f, health_ttl=0.0)
    assert b.mode() == "roller"
    assert "sit_toggle" not in b.skills()
    with pytest.raises(BodyError, match="no skill 'sit_toggle'"):
        b.do("sit_toggle")
    assert "robot.do" not in f.methods("avatar")
    with f.lock:
        f.sitting = True                     # parked in its seat
    assert "sit_toggle" in b.skills()
    assert b.do("sit_toggle")["accepted"]    # standing up still goes
    assert not f.sitting
    assert "sit_toggle" not in b.skills()


def test_the_fake_refuses_sit_on_a_standing_roller_like_robotd(make):
    f = make(mode="roller")
    driving(f)
    b = make.body(f)
    with pytest.raises(BodyError, match="roller mode does not sit"):
        b._intent_call("robot.do", {"skill": "sit_toggle"})
    assert not f.sitting


def test_a_roller_never_has_autonomy_switched_on(make):
    f = make(mode="roller")
    driving(f)
    b = make.body(f)
    b.move(0.1)
    with pytest.raises(BodyError, match="does not run in roller mode"):
        b.set_autonomous(True)
    b.close()
    assert not f.autonomous
    assert [p for (cl, m, p, _) in f.calls
            if cl == "avatar" and m == "robot.autonomous"] == [
        {"active": True}]                     # only the refused ask above


def test_close_leaves_autonomy_off_after_a_switch_to_roller(make):
    f = make(autonomous=True)
    b = make.body(f)
    b.move(0.1)
    assert not f.autonomous
    with f.lock:
        f.mode = "roller"                    # somebody switched mode
    b.close()
    assert not f.autonomous
    assert [p for (cl, m, p, _) in f.calls
            if cl == "avatar" and m == "robot.autonomous"] == [
        {"active": False}]


def test_a_roller_getting_up_is_getting_up_not_walking(make):
    f = make(mode="roller")
    driving(f)
    b = make.body(f, health_ttl=0.0)
    b.move(0.2)
    assert wait_for(lambda: b.state().activity == "walking")
    f.get_up()
    assert wait_for(lambda: b.state().activity == "getting_up")
    s = b.state()
    assert s.extra["twist_withheld"] is True and s.extra["mode"] == "roller"
    f.get_up(False)
    assert wait_for(lambda: b.state().activity == "walking")
    assert "twist_withheld" not in b.state().extra


def test_the_limp_fall_labels_are_not_tricks(make):
    f = make()
    b = make.body(f)

    def act(policy, **safety):
        frame = {"policy": policy, "safety": safety}
        return b._to_state(frame, {}).activity

    assert act("limp_fall") == "falling"
    assert act("limp_fall", fallen=True) == "fallen"
    assert act("limp_pose", fallen=True) == "getting_up"
    assert act("rest") == "resting"
    assert act("stand") == "standing"        # walk mode: just standing


# ---------------- sound, head, mouth ----------------

def test_sound_tags(make):
    f = make()
    b = make.body(f)
    for tag in rd.SOUND_TAGS:
        b.sound(tag)
    assert f.sounds == list(rd.SOUND_TAGS)
    with pytest.raises(BodyError, match="voice bank"):
        b.sound("moo")
    assert "moo" not in f.sounds


def test_sound_on_a_robot_without_a_voice(make):
    f = make(has_voice=False)
    b = make.body(f)
    with pytest.raises(BodyError, match="no voice"):
        b.sound("greet")


def test_head_is_held_and_mouth_maps_to_the_joint(make):
    f = make()
    driving(f)
    b = make.body(f)
    b.head(0.1, -0.2, 0.3, 0.0)
    assert wait_for(lambda: f.head == [0.1, -0.2, 0.3, 0.0])
    n = sum(1 for _, m, _, _ in f.calls if m == "robot.head")
    time.sleep(1.2)                          # past robotd's idle after_s
    held = sum(1 for _, m, _, _ in f.calls if m == "robot.head")
    assert held >= n + 2                     # re-sent every HEAD_HOLD_S
    b.mouth(1.0)
    assert wait_for(lambda: b.state().mouth > 0.99)
    b.mouth(0.0)
    assert wait_for(lambda: b.state().mouth < 0.01)
    b.release_head()
    n = sum(1 for _, m, _, _ in f.calls if m == "robot.head")
    time.sleep(0.6)
    assert sum(1 for _, m, _, _ in f.calls if m == "robot.head") == n


# ---------------- state ----------------

def test_state_mapping(make):
    f = make()
    driving(f)
    b = make.body(f)
    b.move(0.2, 0.0, 0.0)
    time.sleep(0.4)
    s = b.state()
    assert s.body == "robotd" and not s.simulated
    assert s.velocity == (0.2, 0.0, 0.0)
    assert s.activity == "walking"
    assert s.controller == "avatar"
    assert s.upright
    assert s.position_m[0] > 0.02
    assert s.battery == pytest.approx(0.62)
    assert s.healthy is True
    assert s.extra["api_version"] == 79
    assert s.extra["mode"] == "walk"
    assert "twist_withheld" not in s.extra
    assert s.extra["limited_by"] == []
    assert s.extra["driver_live"]
    b.stop()
    assert wait_for(lambda: b.state().activity == "standing")


def test_state_when_fallen_and_when_held(make):
    f = make()
    driving(f)
    b = make.body(f)
    f.fall()
    assert wait_for(lambda: b.state().activity == "fallen")
    s = b.state()
    assert not s.upright and s.extra["limp"]
    f.fall(False)
    with f.lock:
        f.enabled = False
    assert wait_for(lambda: b.state().activity == "held")
    assert b.state().upright


def test_state_during_a_trick(make):
    f = make(homing_s=0.0)
    b = make.body(f)
    b.do("roulade")
    assert wait_for(lambda: b.state().activity == "trick:roulade")


def test_no_frames_means_state_names_robots_reason(make):
    f = make()
    b = make.body(f)
    f.streaming = False
    time.sleep(1.1)
    with pytest.raises(BodyError, match="servo power is off") as e:
        b.state()
    assert e.value.retryable


# ---------------- yielding to the gamepad ----------------

def test_a_live_pad_takes_over_and_the_agent_yields(make):
    f = make()
    driving(f)
    b = make.body(f)
    b.move(0.2)
    time.sleep(0.2)
    pad = FakePad(f.path)                    # idle pad: 10 Hz zero frames
    try:
        assert wait_for(lambda: b.state().controller == "padd")
        s = b.state()
        assert s.extra["yielding_to"] == "padd"
        assert s.velocity == (0.0, 0.0, 0.0)
        with pytest.raises(BodyError, match="padd is driving") as e:
            b.move(0.1)
        assert e.value.retryable
        for blocked in (lambda: b.head(0, 0, 0, 0), lambda: b.mouth(1),
                        lambda: b.do("yes")):
            with pytest.raises(BodyError, match="padd"):
                blocked()
        b.sound("greet")                     # a voice is not motion
        n = len(f.moves_by("avatar"))
        time.sleep(0.4)
        assert len(f.moves_by("avatar")) == n  # sends nothing at all
    finally:
        pad.let_go()
    # The pad's twist goes stale at the deadman; 1 s later we may drive.
    assert wait_for(lambda: b.state().extra["yielding_to"] is None,
                    timeout=2.5)
    # ...but the twist we held before the pad came is gone, not resumed.
    assert f.snapshot()["applied"] == [0.0, 0.0, 0.0]
    assert len(f.moves_by("avatar")) == n
    b.move(0.1)
    assert wait_for(lambda: b.state().controller == "avatar")


# ---------------- hearing ----------------

def test_hearing_counters_become_heard_events(make):
    f = make()
    b = make.body(f)
    time.sleep(0.1)                          # baseline frame
    assert b.drain_heard() == []
    f.voice(2)
    f.noise(1)
    f.pet()
    assert wait_for(lambda: len(b._heard) >= 4)
    kinds = [h.kind for h in b.drain_heard()]
    assert kinds.count(HeardKind.VOICE) == 2
    assert kinds.count(HeardKind.SOUND) == 1
    assert kinds.count(HeardKind.PETTING) == 1
    time.sleep(0.1)
    assert b.drain_heard() == []             # petting is an edge, not a level


def test_hearing_marks_the_robots_own_voice(make):
    f = make()
    b = make.body(f)
    time.sleep(0.1)
    b.sound("chirp")
    f.noise()
    assert wait_for(lambda: len(b._heard) >= 1)
    (h,) = b.drain_heard()
    assert h.source == "robot-mic/self"


def test_hearing_counter_reset_is_a_new_baseline(make):
    f = make()
    f.voice(5)
    b = make.body(f)
    time.sleep(0.1)
    with f.lock:
        f.hearing["voices"] = 0              # robotd restarted
    time.sleep(0.15)
    f.voice(1)
    assert wait_for(lambda: len(b._heard) >= 1)
    assert [h.kind for h in b.drain_heard()] == [HeardKind.VOICE]


# ---------------- camera ----------------

def _reference_rgb(data, w, h):
    """uyvy::rgb_from_uyvy, pixel by pixel, in plain Python."""
    def px(y, u, v):
        cc, d, e = y - 16, u - 128, v - 128
        def cl(x):
            return max(0, min(255, x))
        return (cl((298 * cc + 409 * e + 128) >> 8),
                cl((298 * cc - 100 * d - 208 * e + 128) >> 8),
                cl((298 * cc + 516 * d + 128) >> 8))
    rows = []
    for y in range(h):
        row = []
        for x in range(0, w, 2):
            i = (y * w + x) * 2
            u, y0, v, y1 = data[i:i + 4]
            row += [px(y0, u, v), px(y1, u, v)]
        rows.append(row)
    return rows


def test_uyvy_decode_matches_the_reference():
    w, h = 16, 8
    data = uyvy_pattern(w, h)
    rgb = rd.uyvy_to_rgb(data, w, h, 0)
    assert rgb.shape == (h, w, 3)
    assert rgb.tolist() == [[list(p) for p in row]
                            for row in _reference_rgb(data, w, h)]
    assert rgb[0, 0].tolist() == [255, 255, 255]   # Y 235, neutral chroma
    # Known values: Y=16 neutral is black, Y=235 neutral is white.
    black = bytes((128, 16, 128, 16))
    assert rd.uyvy_to_rgb(black, 2, 1).tolist() == [[[0, 0, 0]] * 2]


def test_uyvy_rotation_turns_clockwise():
    w, h = 16, 8
    data = uyvy_pattern(w, h)
    up = rd.uyvy_to_rgb(data, w, h, 0)
    q = rd.uyvy_to_rgb(data, w, h, 90)
    assert q.shape == (w, h, 3)
    # A clockwise quarter turn takes the top-left corner to the top-right.
    assert q[0, h - 1].tolist() == up[0, 0].tolist()
    assert (q[:, ::-1].transpose(1, 0, 2) == up).all()
    half = rd.uyvy_to_rgb(data, w, h, 180)
    assert (half == up[::-1, ::-1]).all()
    three = rd.uyvy_to_rgb(data, w, h, 270)
    assert three[w - 1, 0].tolist() == up[0, 0].tolist()


def test_valid_uyvy_is_mediads_check():
    ok = {"width": 4, "height": 2, "format": "UYVY", "bytes": 16,
          "rotate": 90}
    assert rd.valid_uyvy(ok)
    for bad in ({"width": 3}, {"bytes": 15}, {"rotate": 45},
                {"format": "NV12"}, {"width": 0, "bytes": 0}):
        assert not rd.valid_uyvy({**ok, **bad}), bad


def test_frame_from_mediad_is_an_upright_jpeg(make, sockdir):
    from PIL import Image
    media = FakeMediad(os.path.join(sockdir, "media.sock"), rotate=90)
    try:
        f = make()
        b = make.body(f, camera_sock=media.path)
        assert Channel.CAMERA in b.channels()
        fr = b.frame()
        assert fr.mime == "image/jpeg" and fr.source == "head"
        assert (fr.width, fr.height) == (8, 16)
        im = Image.open(io.BytesIO(fr.data)).convert("L")
        assert im.size == (8, 16)
        # The bright luma end of the ramp (the right edge of the sensor)
        # is the bottom after a clockwise quarter turn.
        assert im.getpixel((4, 15)) > im.getpixel((4, 1)) + 100
    finally:
        media.close()


def test_camera_found_beside_a_forwarded_socket(make, sockdir):
    media = FakeMediad(os.path.join(sockdir, "media.sock"))
    try:
        f = make()
        b = rd.RobotdBody(f.path)            # camera_sock left to _AUTO
        try:
            assert b.camera_sock == media.path
            assert Channel.CAMERA in b.channels()
        finally:
            b.close()
    finally:
        media.close()


class _PNG(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 16), (10, 200, 30)).save(buf, format="PNG")
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.end_headers()
        self.wfile.write(buf.getvalue())

    def log_message(self, *a):
        pass


def test_frame_falls_back_to_mediads_http_png(make, sockdir):
    media = FakeMediad(os.path.join(sockdir, "media.sock"), fail=True)
    srv = http.server.HTTPServer(("127.0.0.1", 0), _PNG)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        f = make()
        url = f"http://127.0.0.1:{srv.server_port}/frame"
        b = make.body(f, camera_sock=media.path, camera_http=url)
        fr = b.frame()
        assert fr.mime == "image/png" and (fr.width, fr.height) == (8, 16)
    finally:
        srv.shutdown()
        srv.server_close()
        media.close()


def test_frame_retries_once_while_mediad_restarts(make, sockdir):
    media = FakeMediad(os.path.join(sockdir, "media.sock"))
    back = None
    try:
        f = make()
        b = make.body(f, camera_sock=media.path, frame_retry_s=0.5)
        back = media.restart(0.15)            # gone, then back
        fr = b.frame()
        assert fr.mime == "image/jpeg"
        assert media.served == 1
    finally:
        if back is not None:
            back.join()
        media.close()


def test_frame_gives_up_after_one_retry(make, sockdir):
    media = FakeMediad(os.path.join(sockdir, "media.sock"))
    back = None
    try:
        f = make()
        b = make.body(f, camera_sock=media.path, frame_retry_s=0.1)
        back = media.restart(1.0)
        t0 = time.monotonic()
        with pytest.raises(BodyError, match="no camera frame") as e:
            b.frame()
        assert e.value.retryable
        assert 0.1 <= time.monotonic() - t0 < 0.9
    finally:
        if back is not None:
            back.join()
        media.close()


def test_no_camera_is_unsupported(make):
    f = make()
    b = make.body(f)
    with pytest.raises(c.Unsupported):
        b.frame()


# ---------------- versions ----------------

def test_a_version_skew_is_reported_not_refused(make, caplog):
    f = make(api_version=70)
    with caplog.at_level(logging.WARNING, logger=rd.log.name):
        b = make.body(f)
    assert "API v70" in caplog.text
    b.sound("greet")                         # works on: nothing moved


def test_strict_api_refuses_any_skew(make):
    f = make(api_version=78)
    with pytest.raises(BodyError, match="strict_api"):
        make.body(f, strict_api=True)


def test_a_robotd_that_cannot_name_clients_is_refused(make):
    f = make(api_version=59)
    with pytest.raises(BodyError, match="older than API v60"):
        make.body(f)


def test_a_moved_call_fails_by_name_on_that_call_alone(make):
    f = make(api_version=76, homing_s=0.0)   # no DoParams.command yet
    b = make.body(f)
    with pytest.raises(BodyError, match="unknown field `command`") as e:
        b.do("kick_left", command=[0.1, 0.0, 0.0])
    assert e.value.code == rd.INVALID_PARAMS
    assert b.do("kick_left")["accepted"]


# ---------------- reconnect ----------------

def test_reconnects_but_never_resumes_motion(make):
    f = make(homing_s=0.0)
    driving(f)
    b = make.body(f)
    b.do("yes")                              # enable-once spent
    assert f.methods("avatar").count("robot.enable") == 1
    b.move(0.2)
    time.sleep(0.2)
    f.drop_clients()
    assert wait_for(lambda: b.reconnects == 1, timeout=3.0)
    assert wait_for(lambda: b._ready, timeout=1.0)
    b.state()                                # usable again
    time.sleep(0.7)
    # The twist held before the drop is gone: the deadman stopped the
    # robot, and nobody asked for it to start again.
    snap = f.snapshot()
    assert snap["applied"] == [0.0, 0.0, 0.0]
    assert snap["limited_by"] == ["deadman"]
    hellos = [m for m in f.methods() if m == "hello"]
    assert len(hellos) == 2
    # robotd may have restarted limp, so enable-once starts over.
    with f.lock:
        f.enabled = False
    b.do("yes")
    assert f.methods("avatar").count("robot.enable") == 2


def test_calls_fail_retryably_while_robotd_is_gone(make, sockdir):
    f = make()
    b = make.body(f)
    f.close()
    assert wait_for(lambda: not b._connected)
    with pytest.raises(BodyError) as e:
        b.move(0.1)
    assert e.value.retryable
    with pytest.raises(BodyError) as e:
        b.state()
    assert e.value.retryable
    b.stop()                                 # silent: nothing to stop
    f2 = make()                              # robotd comes back
    assert wait_for(lambda: b._ready, timeout=4.0)
    b.move(0.1)
    assert wait_for(lambda: f2.moves_by("avatar"))


def test_reconnect_off_stays_down(make):
    f = make()
    b = make.body(f, reconnect=False)
    f.drop_clients()
    assert wait_for(lambda: not b._connected)
    time.sleep(0.3)
    assert not b._connected and b.reconnects == 0


# ---------------- autonomy, policies ----------------

def test_the_ducks_own_brain_is_switched_off_and_restored(make):
    f = make(autonomous=True)
    b = make.body(f)
    b.move(0.1)
    assert not f.autonomous
    b.close()
    assert f.autonomous


def test_policies_and_policy_load(make):
    f = make()
    b = make.body(f)
    p = b.policies()
    assert {s["slot"] for s in p["slots"]} >= {"walk", "stand"}
    b.policy_load("walk", "/var/lib/robot/mine/walk65.onnx")
    assert f.loads == [{"slot": "walk", "path":
                        "/var/lib/robot/mine/walk65.onnx"}]
    with pytest.raises(BodyError, match="absolute"):
        b.policy_load("walk", "walk65.onnx")
    with pytest.raises(BodyError, match="needs a slot"):
        b.policy_load(None, "/x.onnx")
    with pytest.raises(BodyError, match="no slot named"):
        b.policy_load("dance", "/x.onnx")
    b.policy_load(None, None)                # every slot back
    assert f.loads[-1] == {"slot": None, "path": None}


def test_the_fake_rejects_unknown_members_like_robotd(make):
    """The fake's deny_unknown_fields is what makes every test above a
    check of RobotdBody's message shapes."""
    f = make()
    s = socket.socket(socket.AF_UNIX)
    s.connect(f.path)
    s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"robot.sound",'
              b'"params":{"tag":"greet","volume":3}}\n')
    reply = json.loads(s.makefile("rb").readline())
    s.close()
    assert reply["error"]["code"] == rd.INVALID_PARAMS
    assert "volume" in reply["error"]["message"]


# ---------------- ssh ----------------

def test_parse_target():
    assert rd.parse_target("microduck@duck.local") == (
        "microduck@duck.local", None)
    assert rd.parse_target("microduck@10.0.0.5:2222") == (
        "microduck@10.0.0.5", 2222)
    assert rd.parse_target("microduck@[fe80::1]:22") == (
        "microduck@fe80::1", 22)
    assert rd.parse_target("duck") == ("duck", None)


def test_ssh_forward_argv():
    argv = rd.ssh_forward_argv("microduck@10.0.0.5:2222",
                               [("/tmp/x/robotd.sock", "/run/robotd.sock")])
    assert argv == ["ssh", "-N", "-T",
                    "-o", "ExitOnForwardFailure=yes",
                    "-o", "ServerAliveInterval=5",
                    "-o", "ServerAliveCountMax=3",
                    "-o", "BatchMode=yes",
                    "-o", "StreamLocalBindUnlink=yes",
                    "-p", "2222",
                    "-L", "/tmp/x/robotd.sock:/run/robotd.sock",
                    "microduck@10.0.0.5"]


class _Proc:
    """Popen-shaped stand-in for ssh."""

    def __init__(self, rc=None):
        self.rc = rc
        self.pid = 4242
        self.terminated = False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True
        self.rc = -15

    def kill(self):
        self.rc = -9

    def wait(self, timeout=None):
        return self.rc


def test_ssh_forward_waits_for_robotd_then_cleans_up():
    seen = {}
    fakes = []

    def popen(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        # "ssh" comes up and starts listening on the local end.
        local = argv[argv.index("-L") + 1].split(":")[0]
        fakes.append(FakeRobotd(local))
        return _Proc()

    local, fwd = rd.ssh_forward("microduck@duck.local", popen=popen,
                                http_port=18080)
    try:
        argv = seen["argv"]
        assert argv[:3] == ["ssh", "-N", "-T"]
        assert "BatchMode=yes" in argv
        assert "ExitOnForwardFailure=yes" in argv
        assert "ServerAliveInterval=5" in argv
        assert argv[-1] == "microduck@duck.local"
        assert f"{local}:/run/robotd.sock" in argv
        media = fwd.sockets["mediad"]
        assert os.path.dirname(media) == os.path.dirname(local)
        assert f"{media}:/run/mediad/media.sock" in argv
        assert "18080:127.0.0.1:8080" in argv
        assert seen["kw"]["stdin"] == subprocess.DEVNULL
        # The hello went through: the fake answered it.
        assert [m for _, m, _, _ in fakes[0].calls] == ["hello"]
        assert fakes[0].calls[0][2] == {"api_version": rd.API_VERSION}
    finally:
        fakes[0].close()
        fwd.terminate()
    assert fwd.proc.terminated
    assert not os.path.exists(fwd.directory)


def test_ssh_forward_reports_ssh_failing():
    made = {}

    def popen(argv, stderr=None, **kw):
        stderr.write(b"microduck@duck.local: Permission denied "
                     b"(publickey).\n")
        stderr.flush()
        made["dir"] = os.path.dirname(argv[argv.index("-L") + 1]
                                      .split(":")[0])
        return _Proc(rc=255)

    with pytest.raises(BodyError, match="Permission denied") as e:
        rd.ssh_forward("microduck@duck.local", popen=popen)
    assert "(255)" in e.value.reason
    assert not os.path.exists(made["dir"])


def test_ssh_forward_times_out_when_nothing_answers():
    procs = []

    def popen(argv, **kw):
        procs.append(_Proc())
        return procs[0]

    with pytest.raises(BodyError, match="not reachable"):
        rd.ssh_forward("microduck@duck.local", popen=popen, timeout=0.3)
    assert procs[0].terminated


def test_open_body_robot_ssh_wires_the_forward(make, monkeypatch, sockdir):
    f = make()
    proc = _Proc()
    fwd = rd.SshForward(proc, sockdir, {"robotd": f.path}, False,
                        os.path.join(sockdir, "ssh.log"))
    monkeypatch.setattr(rd, "ssh_forward",
                        lambda target: (f.path, fwd))
    b = open_body("robot+ssh://microduck@duck.local", camera_sock=None)
    assert b.hello["api_version"] == rd.API_VERSION
    b.close()
    assert proc.terminated
