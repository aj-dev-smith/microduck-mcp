"""The duck's camera over the rendezvous: `media.stream` asked over the lane,
and the robot dialling a WebSocket on this host.

The sender in fake_rendezvous.py dials the way mediad's stream.rs does --
`Authorization: Bearer <the robot's own token>`, one text hello naming the
encoding, then one binary message per frame -- and redials until stopped.
JPEG needs only `websockets`; the H.264 test also needs PyAV with libx264
and is skipped cleanly without them.
"""

import io
import os
import shutil
import tempfile
import time

import pytest

from microduck_mcp.avatar.bodies import media_stream as ms
from microduck_mcp.avatar.bodies import rendezvous as rz
from microduck_mcp.avatar.bodies import robotd as rd
from microduck_mcp.avatar.contract import BodyError, Channel

from .fake_rendezvous import (
    ROBOT_TOKEN,
    TOKEN,
    USERNAME,
    FakeRendezvous,
    h264_units,
    jpeg_units,
    make_sender,
)
from .fake_robotd import FakeRobotd

pytest.importorskip("websockets")


def fake_whoami(token):
    return {ROBOT_TOKEN: USERNAME, TOKEN: USERNAME,
            "hf_someone_else": "stranger"}.get(token)


def has_x264():
    try:
        import av
        av.codec.Codec("libx264", "w")
        return True
    except Exception:
        return False


@pytest.fixture
def rig():
    d = tempfile.mkdtemp(prefix="rzc-")
    f = FakeRobotd(os.path.join(d, "robotd.sock"))
    svc = FakeRendezvous(f.path)
    made = []

    def body(encoding="jpeg", resolve=fake_whoami, **cam_kw):
        t = rz.RendezvousTransport("quack", TOKEN, base=svc.base)
        cam_kw.setdefault("first_frame_s", 4.0)
        cam = ms.MediaStreamCamera(
            host="127.0.0.1", encoding=encoding,
            verify=ms.same_account(lambda: t.account, resolve=resolve),
            **cam_kw)
        b = rd.RobotdBody("", transport=t, frame_source=cam,
                          camera_sock=None, reconnect=False)
        made.append(b)
        return b, cam

    yield svc, body
    for b in made:
        b.close()
    svc.close()
    f.close()
    shutil.rmtree(d, ignore_errors=True)


def test_a_jpeg_stream_becomes_frames(rig):
    svc, body = rig
    svc.streamer.sender = make_sender(jpeg_units(3, (64, 48)), "jpeg")
    b, cam = body("jpeg")
    assert Channel.CAMERA in b.channels()
    assert not svc.streamer.asked          # lazy: nothing asked yet
    fr = b.frame()
    assert fr.mime == "image/jpeg" and (fr.width, fr.height) == (64, 48)
    asked = svc.streamer.asked[0]
    assert asked["url"] == cam.receiver.url
    assert asked["url"].startswith("ws://127.0.0.1:")
    assert "/frames/" in asked["url"]      # the secret path
    assert asked["encoding"] == "jpeg" and asked["fps"] == 5.0
    assert cam.receiver.stats.robot == "quack"
    # A second frame does not ask again: the stream is running.
    b.frame()
    assert len(svc.streamer.asked) == 1
    b.close()
    assert svc.streamer.asked[-1] == {"url": None}    # stopped on close
    assert svc.streamer.url is None


@pytest.mark.skipif(not has_x264(), reason="PyAV with libx264 not here")
def test_an_h264_stream_decodes_to_frames(rig):
    svc, body = rig
    svc.streamer.sender = make_sender(h264_units(10, (64, 48)), "h264")
    b, cam = body("h264")
    fr = b.frame()
    assert fr.mime == "image/jpeg" and (fr.width, fr.height) == (64, 48)
    from PIL import Image
    with Image.open(io.BytesIO(fr.data)) as im:
        r, g, bl = im.convert("RGB").getpixel((32, 24))
    assert g > 140 and r < 80               # the green the sender drew
    assert svc.streamer.asked[0]["encoding"] == "h264"
    assert cam.receiver.stats.frames >= 1


def test_another_accounts_robot_is_refused(rig):
    svc, body = rig
    refusals = []
    svc.streamer.sender = make_sender(jpeg_units(), "jpeg",
                                      refusals=refusals,
                                      token_override="hf_someone_else")
    b, cam = body("jpeg", first_frame_s=1.5)
    with pytest.raises(BodyError, match="refused") as e:
        b.frame()
    assert e.value.retryable
    assert cam.receiver.stats.refused >= 1
    assert cam.receiver.stats.frames == 0
    assert any("403" in r for r in refusals)


def test_the_wrong_path_is_refused_before_the_upgrade(rig):
    svc, body = rig
    svc.streamer.sender = make_sender(jpeg_units(), "jpeg")
    b, cam = body("jpeg")
    b.frame()
    from websockets.sync.client import connect
    base = cam.receiver.url.split("/frames/")[0]
    with pytest.raises(Exception, match="404"):
        connect(base + "/frames/guess", proxy=None, additional_headers={
            "Authorization": f"Bearer {ROBOT_TOKEN}"}, open_timeout=2)


def test_an_unreachable_receiver_says_what_the_robot_needs(rig):
    svc, body = rig
    svc.streamer.sender = None              # the robot never connects
    b, _cam = body("jpeg", first_frame_s=0.5)
    with pytest.raises(BodyError, match="robot itself can reach") as e:
        b.frame()
    assert e.value.retryable


def test_an_idle_stream_is_stopped_and_restarted_on_demand(rig):
    svc, body = rig
    svc.streamer.sender = make_sender(jpeg_units(), "jpeg")
    b, _cam = body("jpeg", idle_stop_s=0.5, stale_s=0.3)
    b.frame()
    deadline = time.monotonic() + 3.0
    while svc.streamer.url is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert svc.streamer.asked[-1] == {"url": None}
    time.sleep(0.4)                         # the last picture goes stale
    b.frame()                               # asks again
    assert svc.streamer.asked[-1].get("url", "").startswith("ws://")


def test_a_missing_extra_is_named(rig, monkeypatch):
    svc, body = rig
    b, _cam = body("h264")
    monkeypatch.setattr(ms, "deps_missing", lambda enc: ["av"])
    with pytest.raises(BodyError, match="remote-video") as e:
        b.frame()
    assert not e.value.retryable
    assert not svc.streamer.asked


def test_the_robot_token_is_never_logged(rig, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    svc, body = rig
    svc.streamer.sender = make_sender(jpeg_units(), "jpeg")
    b, _cam = body("jpeg")
    b.frame()
    b.close()
    assert ROBOT_TOKEN not in caplog.text
    assert TOKEN not in caplog.text
