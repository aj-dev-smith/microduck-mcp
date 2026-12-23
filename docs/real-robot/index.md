# Real robot

Every tool here drives the simulator today. The
[avatar layer](../avatar/index.md) can now drive the real Microduck too,
through [`RobotdBody`](../avatar/robot-body.md), which talks to `robotd` on
the robot. This page is the **day-one bring-up checklist**: what to check,
in order, the first time the harness meets a real duck.

!!! warning "Written from the source, not yet run on hardware"
    Every step comes from reading upstream's code and docs
    ([pollen-robotics/microduck](https://github.com/pollen-robotics/microduck),
    paths given as `upstream:path`) and from the body's tests against a fake
    robotd. None of it has been done on a real robot yet. Steps marked
    **(unverified)** depend on something only the hardware can answer. Tick
    them off, and correct this page, as you go.

Throughout, the robot is `microduck@192.168.1.42`. Use your robot's user and
address. On a shipping image ssh answers only over the head's USB-C link, at
`microduck@192.168.42.1`, until you open it on Wi-Fi
([step 1](#1-network-ssh-and-the-robot-group)).

## 0. Before power-on

- [ ] The robot is assembled and provisioned per upstream
      (`upstream:docs/robot/install-dev.md`). `robotd` and `mediad` are
      installed as services.
- [ ] Clear floor, a soft surface, a stand or a hand ready, and the power
      switch within reach. **Know how to cut power before anything moves.**
- [ ] A **leash**: a string tied to the trunk (not a leg, not the head),
      short enough that you can lift the robot off the floor by it.
- [ ] Battery charged. `robotctl health` will report the level once it is up.
- [ ] Gamepad paired (`upstream:docs/robot/pair-a-gamepad.md`) as your
      manual fallback, then **switched off** until you need it (see
      [step 4](#4-the-ducks-own-brain-and-the-pad-off)).

## 1. Network, ssh and the `robot` group

- [ ] **ssh on Wi-Fi is open.** A shipping image answers ssh only on the
      head's USB-C link, `microduck@192.168.42.1`, never on Wi-Fi
      (`upstream:docs/robot/duckctl.md`, microduck_yocto#110). Over Wi-Fi,
      `duckctl ssh` stops with "refused ssh". There are three ways to open
      it, and none of them works from Bluetooth, on purpose:

    1. Hold the face button for 5 s (a pin through the hole). The duck
       honks, and ssh is open on Wi-Fi for **30 minutes**, with the network
       LED blinking blue. Holding again restarts the 30 minutes. Sessions
       already open outlive them.
    2. Over the USB-C link, `sudo touch /run/microduck-ssh-wifi`. It stays
       open **until the next reboot**.
    3. Flash the **dev image**, which keeps ssh open on Wi-Fi.

    A reboot closes the first two. `ssh_forward` holds one session open for
    as long as the body lives, so the 30 minutes don't cut a running
    session. But if that ssh session drops after they've passed, a new one
    is refused. For a long
    session, use the second way, or run the harness over the USB-C link
    (`robot+ssh://microduck@192.168.42.1`).

- [ ] The robot is on your network and answers `ssh microduck@192.168.1.42`.
- [ ] Key login works, so nothing waits at a password prompt:

    ```bash
    ssh-copy-id microduck@192.168.1.42
    ssh -o BatchMode=yes microduck@192.168.1.42 true && echo key ok
    ```

    `ssh_forward` runs ssh with `BatchMode=yes` and fails rather than
    prompting.

- [ ] Your user on the robot is in the **`robot` group**. `robotd.sock` and
      `mediad/media.sock` are `0660 root:robot`, so without the group every
      connection gets "permission denied".

    ```bash
    ssh microduck@192.168.1.42 'id -nG; ls -l /run/robotd.sock /run/mediad/media.sock'
    ```

    Provisioning adds the operator for you (`upstream:scripts/provision.sh`).
    By hand it is `sudo usermod -aG robot "$USER"`, then log out and back in
    (`upstream:docs/robot/install-by-hand.md`).

    An OS update replaces `/etc` and the root filesystem; only
    `/var/lib/robot`, its own partition, survives
    (`upstream:docs/design/architecture.md`). Group membership lives in
    `/etc/group`, so a `robot` group added by hand, and any file you left
    outside `/var/lib/robot`, may be gone after an OS update
    **(unverified: what the image's update keeps of users and groups)**.
    If the body says "permission denied" after an update, check `id -nG`
    first.

- [ ] sshd allows unix-socket forwarding (`AllowStreamLocalForwarding`,
      which is on by default) **(unverified on the robot's image)**:

    ```bash
    ssh microduck@192.168.1.42 'sudo sshd -T | grep -i -e streamlocal -e disableforwarding'
    ```

    You want `allowstreamlocalforwarding yes` (or `all`) and
    `disableforwarding no`.

## 2. Versions

- [ ] What is running: `ssh microduck@192.168.1.42 robotctl version`. Keep
      the output for any report.
- [ ] robotd's **API version** is 79, release 0.25.0 (or anything from 60
      up). `robotctl
      version` prints daemon versions, not the API number. Ask robotd
      directly, on the robot **(unverified: that python3 is on the image)**:

    ```bash
    python3 - <<'PY'
    import json, socket
    s = socket.socket(socket.AF_UNIX); s.connect("/run/robotd.sock")
    s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"hello","params":{"api_version":79}}\n')
    print(s.makefile().readline())
    PY
    ```

    Or from the host once [step 5](#5-forward-the-sockets-to-the-host)
    works: `body.hello["api_version"]`. If it isn't 79, `RobotdBody` logs one
    warning and carries on, which is upstream's own rule. Below 60 it
    refuses. Update with `sudo robotctl update apply`.

## 3. Health

- [ ] `ssh microduck@192.168.1.42 robotctl health` exits 0 and reads
      healthy. It reports the battery, motor temperatures, the loop and bus
      numbers, and the IMU.
- [ ] With servo power **off**, robotd sends no state frames at all.
      `RobotdBody.state()` then raises with robot.health's reason rather
      than inventing a pose. Seeing that error once, on purpose, is worth it.
- [ ] Watch the live stream for a few seconds:
      `robotctl monitor --hz 10` (add `--json` for raw `RobotState`).

## 4. The duck's own brain and the pad, off

Two upstream clients would fight an agent for the twist:

- **`autod`**, the duck's own brain, drives whenever autonomy is on, and
  yields only to the gamepad (`upstream:docs/design/autonomous.md` §3).
- **`padd`**, the gamepad. With autonomy off, a connected pad sends a zero
  twist every 100 ms even when nobody touches it
  (`upstream:pad-map/src/continuous.rs`). So the twist slot always says
  `padd`, and `RobotdBody` yields to it for as long as the pad is on.

- [ ] `robotctl autonomous off`, then `robotctl autonomous` says off.
      `RobotdBody` also does this on its first motion and switches it back on
      at `close()`, but do it by hand on day one so you know it happened.
- [ ] Gamepad **off or disconnected** for the agent session. Switching it on
      is then your takeover: the body sees `move.source == "padd"` within a
      frame, lets go, and refuses motion until the pad's twist has been stale
      for 1 s.
- [ ] `robotctl monitor --json --hz 5 | head -3` shows no `source`, or a
      `limited_by` containing `deadman`. Nobody is driving.

## 5. Forward the sockets to the host

- [ ] From the host, in Python:

    ```python
    from microduck_mcp.avatar.bodies.robotd import ssh_forward
    local, fwd = ssh_forward("microduck@192.168.1.42", http_port=18080)
    print(local, fwd.sockets)
    ```

    This returns only once robotd answers a hello **through** the forward,
    so a return proves ssh, the remote socket and the `robot` group all at
    once. On failure the error quotes ssh's own words from `ssh.log`.

- [ ] The same by hand, if you want to see it work without Python
      **(unverified: OpenSSH unix-socket forwarding against this sshd)**:

    ```bash
    ssh -N -T -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes \
        -L /tmp/duck-robotd.sock:/run/robotd.sock microduck@192.168.1.42 &
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"hello","params":{"api_version":79}}' \
        | socat - UNIX-CONNECT:/tmp/duck-robotd.sock
    ```

- [ ] `fwd.terminate()` stops ssh and removes the local sockets and their
      temporary directory.

### Untethered: through the rendezvous instead

Off the USB-C cable, a shipping duck answers no ssh at all, so there is no
socket to forward. `robot+rendezvous://<name>` reaches the same robotd
through Pollen's rendezvous, signed in with a Hugging Face token of the
duck owner's account. The steps below work the same way through it. What
differs is the rate: state at 5 Hz, a held twist refreshed at 5 Hz, and the
camera pushed by the robot to this host. Setup, limits and what is still
unconfirmed are in [Robot body, untethered](../avatar/robot-remote.md).

- [ ] The duck is signed in (`duckctl account login`), and
      `DUCK_HF_TOKEN=hf_... uv run python -m microduck_mcp.avatar.bodies.rendezvous`
      lists it.
- [ ] Control alone first, with someone watching the duck:
      `open_body("robot+rendezvous://<name>?video=off")`, then `state()`.
- [ ] The first held `move(0.05)` keeps going for 5 s without stuttering.
      This is the open question: whether 5 Hz refreshes through the real
      relay beat robotd's 500 ms deadman **(unverified)**.
- [ ] The camera, with the host on the duck's network:
      `uv sync --extra remote-video`, then
      `?listen=0.0.0.0:8765`, then `frame()`.

## 6. First contact, read-only

```python
from microduck_mcp.avatar.bodies import open_body
body = open_body("robot+ssh://microduck@192.168.1.42")
```

- [ ] `body.channels()` has `move head mouth skills sound_bank policy`, plus
      `camera` once mediad answers. `hearing` appears only after
      [step 9](#9-hearing). There is never `speaker` or `mic`.
- [ ] `body.state()`: `upright` is true, `activity` is `held` or `standing`,
      `battery` is plausible, `healthy` is true, `controller` is `None`, and
      `extra["api_version"]` is 79.
- [ ] `body.mode()` is `walk` for a duck on feet, `roller` for one on
      wheels. The two behave differently from here on
      ([Roller mode](../avatar/robot-body.md#roller-mode)).
- [ ] Move the head by hand gently, with torque off. `state().head` follows
      in sign and magnitude **(unverified: joint sign conventions match the
      sim's)**.
- [ ] `state().mouth` reads about 0 closed and about 1 open
      **(unverified: `joints[9]` is the absolute mouth angle, −5° closed to
      30° open)**.
- [ ] `body.skills()` lists the robot's own names. Write them down: they are
      not the sim's.
- [ ] `body.skill_errors()` is empty. A name there is a configured skill
      whose file would not load: robotd left it out of `skills()`, refuses
      it with that reason, and reports itself degraded. Fix or remove the
      entry with `robotctl policy` before going on.

## 7. First motion, smallest steps

Leash on, hand near the switch. Each step is one call, then a look at
`body.state()`.

- [ ] **Stand.** `body.do("yes")` (any emotion). The first `do()` of a
      connection sends `robot.enable`, the pad's Start: the policy takes the
      robot, which stands from sitting and goes to its home pose. Then the
      emotion plays. Or do it explicitly first:
      `ssh microduck@192.168.1.42 robotctl robot enable`.
- [ ] **Head.** `body.head(0, 0, 0.3, 0)`, then `(0, 0, -0.3, 0)`, then each
      other angle by about 0.2 rad, all inside the
      [safety envelope](../avatar/safety.md#the-safety-envelope). The head
      stays put while held. `body.release_head()` hands it back to robotd's
      idle look-around, which starts after 2 s.
- [ ] **Mouth.** `body.mouth(1.0)`, `body.mouth(0.0)`.
- [ ] **Sound.** `body.sound("greet")`, then each tag:
      `alarm greet inquire peck chirp coo wheee bwep`. A refusal saying "no
      voice" means audio is off or the bank is empty
      (`sounds ensure-bank` upstream).
- [ ] **A short move, on the leash.** `body.move(0.1)`, then after about
      1 s `body.stop()`. `state().velocity` shows 0.1 while moving and 0
      after. `extra["limited_by"]` is empty while moving.
- [ ] **Turn in place.** `body.move(0, 0, 0.3)` for 1 s, then `stop()`.
      The envelope caps `wz` at 1.0 rad/s, the pad's own limit.
- [ ] **The deadman, for real.** Start a move from a separate Python
      process and `kill -9` it. The robot must stop within about 0.5 s
      (`[safety] deadman_ms`, default 500). `robotctl monitor --json` shows
      `deadman` in `move.limited_by`. Check the configured value:
      `sudo robotctl configure` **(unverified on the unit)**.
- [ ] **Takeover.** While the body holds a slow move, switch the pad on.
      The robot stops (the pad's zero heartbeat wins), and `state()` shows
      `controller == "padd"` and `extra["yielding_to"] == "padd"`. Switch it
      off; 1.5 s later the body may drive again, but does not resume by
      itself.
- [ ] **Sit and stand.** `body.do("sit_toggle")` twice, if the robot lists it.
      A roller doesn't sit ("roller mode does not sit — the wheels cannot
      take the seat"), so `skills()` leaves `sit_toggle` out while it
      stands.
- [ ] **A fall.** Tip it over gently onto the soft surface.
      `state().upright` goes false and `activity` reads `fallen`. It may read
      `falling` first, while robotd goes soft through a fall it saw coming,
      and `getting_up` while it poses the robot back to standing. Note what
      the robot does next, and
      compare with the sim's
      [getup brain](../guides/policies.md#falls-you-can-recover-from).
- [ ] **A roller's fall**, on a roller. It gets up with the walking gait
      while robotd ignores the agent's twist and head (the mouth still
      works). `state().activity` reads `getting_up` and
      `extra["twist_withheld"]` is true, then it goes back to rolling once
      the robot has been upright for 1 s. Check that the get-up shows as
      `policy: "stand"` in `robotctl monitor --json`, the one thing the body
      reads it from **(unverified on hardware)**.

## 8. Camera

- [ ] `fr = body.frame()`, then `open("f.jpg", "wb").write(fr.data)`. It
      looks like the room and is the right way up. Expect 720×1280 on the
      Zero 3W, whose camera mount is a quarter turn **(unverified)**.
- [ ] Compare with mediad's own picture: `robotctl frame --output f.uyvy`
      on the robot, or the console's `/frame`. The body's JPEG and mediad's
      PNG agree in colour and orientation.
- [ ] Without the socket, through the HTTP fallback:
      `RobotdBody(local, camera_sock="/nonexistent",
      camera_http="http://127.0.0.1:18080/frame").frame()` returns a PNG.
- [ ] Time a frame. mediad waits for a fresh capture (5 s at most), so
      expect a fraction of a second, not a video rate.
- [ ] mediad restarts itself when its WebRTC sink stops taking frames for
      10 s (`upstream:mediad/src/wedge.rs`), and systemd brings it back 5 s
      later. `frame()` retries once after 1 s, so a frame asked for during a
      restart may still fail with a retryable error. Ask again a few seconds
      later.

## 9. Hearing

- [ ] Turn the microphone worker on. `[audio] pet_detect` is off by default
      upstream (`upstream:robotd-params/src/lib.rs`, `AudioParams`): run
      `sudo robotctl configure`, set it to true, and let it restart robotd.
      `robotctl configure` writes `/var/lib/robot/robotd.toml`, which
      survives OS updates. A hand edit to `/etc/robot/robotd.toml` does not:
      an OS update replaces that file (`upstream:docs/design/architecture.md`).
- [ ] `hearing` now appears in `robotctl monitor --json`, and
      `body.channels()` includes `hearing`. Reopen the body: the channel set
      is read from the first frames.
- [ ] Scratch the head. `body.drain_heard()` gives one `petting` event, and
      the robot coos.
- [ ] Talk near it, then clap. `voice` and `sound` events arrive. Note how
      reliable they are: these are robotd's own coarse counters, with no
      text.
- [ ] `body.sound("chirp")`, then drain. Anything heard in the next 1.5 s is
      marked `source="robot-mic/self"`.

## Policies: 61 and 65

The robot runs **two policy families side by side** and tells them apart by
the network's own shape (`upstream:duck-ipc-proto/src/lib.rs`,
`POLICY_SHAPES`):

| Family | Observation | Actions | ONNX metadata |
|---|---|---|---|
| Original | 61 | 14 (mouth not driven) | none needed |
| Mouth | 65 | 15 | `layout = "mouth-v1"`; optionally `mouth = "policy"` |

- The mouth family adds the mouth joint to the joint-position, velocity and
  last-action blocks (15 each, not 14) and a 1-wide mouth command after the
  13-wide command block (`upstream:duck-control/src/obs.rs`).
- A `layout` value other than the one robotd knows for that shape is refused
  at load. A network with no `layout` is judged by its width alone
  (`upstream:duck-control/src/policy.rs`).
- **Who drives the mouth servo is declared, never inferred.** Without
  `mouth = "policy"` in the metadata, a mouth-family network's mouth action
  is discarded and the robot drives the mouth, just as under an original
  network.
- `microduck_rl` now trains and exports the 65-wide `mouth-v1` layout, and
  writes `layout` and the mouth-owner key into the export
  (`microduck_rl: src/mjlab_microduck/layout.py`, `export.py`). Its
  `legacy_ckpt.py` migrates 61-wide checkpoints.

Checks:

- [ ] `robotctl policy list` shows what each slot runs and where the file
      came from.
- [ ] A 65-wide export from this project's training loads (step 10) and
      `robotctl health` reports no slot error.
- [x] The harness sim runs 65-wide policies beside 61-wide ones, on a
      sim-era or a current `microduck_rl`
      (`src/microduck_mcp/sim/layouts.py`,
      [Run the sim](../getting-started/run-the-sim.md#which-microduck_rl)),
      so a 65-wide policy can be tried in the sim first.

## 10. Installing a policy with robotctl

robotd loads only files already on the robot. `robotctl` fetches and
installs them (`upstream:docs/robot/cheatsheet.md`).

- [ ] Copy your export over and load it into a slot. Put it under
      `/var/lib/robot`, the only tree an OS update keeps:

    ```bash
    scp walk65.onnx microduck@192.168.1.42:/tmp/
    ssh microduck@192.168.1.42 'sudo install -D -m 644 /tmp/walk65.onnx /var/lib/robot/mine/walk65.onnx && sudo robotctl policy load walk /var/lib/robot/mine/walk65.onnx'
    ```

    If the robot is walking, it goes to its home pose, loads, and drives
    again. Otherwise nothing moves, and the swap happens underneath. The
    file has to stay there: a slot whose file disappears falls back at the
    next boot. Upstream's own cheatsheet loads from `/home/microduck`, but
    on the shipping image `/` is read-only and the rest of `/var/lib` is in
    RAM, and whether a home directory survives an OS update is
    **(unverified)**. `/var/lib/robot/mine/` is this page's choice of
    directory, not upstream's.

- [ ] Or from the Hub: `sudo robotctl policy load walk org/name[@rev]`.
      Hub policies land in `/var/lib/robot/policies/`, so they survive
      updates too.
      Repos outside `pollen-robotics` need `policy.allow_community = true`
      (`sudo robotctl configure`). Nobody verifies community policies, so
      have the robot on its stand the first time.
- [ ] A one-shot skill: `sudo robotctl policy add <name> <file|repo>` (with
      `--hold`, `--command`, `--command-min/--command-max` as its manifest
      needs), then `body.skills()` lists it and `body.do("<name>")` runs it.
      If its file won't load, robotd drops that skill alone: it is missing
      from `body.skills()` and `body.skill_errors()` says why.
- [ ] Undo: `sudo robotctl policy reset walk`, or with no slot for all
      seven.
- [ ] From the agent's side, `body.policies()` reads the same table, and
      `body.policy_load("walk", "/var/lib/robot/mine/walk65.onnx")` does
      the load for a file already on the robot.

## Audio: what is missing, and what to do

What the robot can do today:

- play one of eight built-in voice-bank tags (`robot.sound`), with the mouth
  moving to it;
- report hearing counters (petting, noises, voices) once the microphone
  worker is on.

What it can't do through any daemon:

- play arbitrary audio, so no speech from a host's TTS;
- stream microphone audio, so no speech recognition from the robot's ears.

So **speech plays on the host**, through the host's speaker, and the agent
listens through the host's microphone. That is why `RobotdBody` claims
neither `speaker` nor `mic`. For a convincing duck in the meantime, drive
the beak from the host while host TTS plays: `body.mouth()` from the TTS's
amplitude envelope at 10 to 20 Hz.

Options for closing the gap, roughly in order of effort (all
**unverified**, none started upstream):

1. **A `robot.play` intent upstream**: robotd plays a WAV or PCM it is sent,
   or one already on the robot, through the same voice path as
   `robot.sound`, mouth included. This is the smallest change that fits the
   existing design. It needs an upstream discussion about size limits and
   who may interrupt whom.
2. **A microphone stream from robotd's microphone worker**, the same PCM
   pet-detect already reads, served on a socket for the `robot` group. The
   capture device is already open there, so a second reader through ALSA
   would likely conflict.
3. **Plain ALSA over ssh** as a stopgap: `ssh … aplay` for output. Expect
   it to clash with robotd's own use of the codec. Fine for an experiment,
   not for a product.

## 11. Step in as the avatar

Everything above drives `RobotdBody` from a Python prompt. This step puts
the [avatar daemon](../avatar/daemon.md) in front of it, so an agent drives
the robot with the same `avatar_*` tools it uses on the sim.

- [ ] On the host, with the duck on its stand or the leash:

    ```bash
    duck-avatar --body robot+ssh://microduck@192.168.1.42 --ear mic
    ```

    It prints the body and its channels. `--ear mic` listens on the host's
    microphone; speech plays on the host's speaker.

- [ ] `duck avatar status` (or the `avatar_status` tool) shows the robot
      body, `held_by` empty, and `upright` true.
- [ ] From an agent: `avatar_attach`, then `avatar_observe(frame=True)`.
      The picture is the room.
- [ ] `avatar_act(head={"head_yaw": 0.3})`, then a one-second
      `avatar_act(move={"vx": 0.1, "duration_s": 1})`. The robot stops by
      itself after a second.
- [ ] `avatar_say("hello")`: the host speaks and the beak moves with it.
- [ ] **The lease, for real.** Attach, start a 5 s move, then kill the
      agent's client. The daemon stops the robot when the move ends, and
      the lease runs out 20 s later (`lease_expired` in the journal,
      `~/.microduck/avatar/journal.jsonl`).
- [ ] Kill `duck-avatar` itself mid-move. robotd's deadman stops the robot
      within about 0.5 s.
- [ ] Switch the pad on while an agent holds the duck. The agent gets a
      `controller` event naming `padd`, and the robot obeys the pad.

## 12. Let duck-mind drive, on the leash

- [ ] With step 11 working, start [duck-mind](../avatar/mind.md) with the
      no-cost brain: `duck mind start --brain echo`. Talk to the duck: it
      answers with why it woke, and glances around between times.
- [ ] Pick it up. The mind stops it and journals `picked_up`.
- [ ] Switch the pad on. `duck mind status` shows it waiting, and it does
      not take the duck back until the pad is off.
- [ ] Then the real brain: `duck mind start`, with `max_turns_per_hour`
      low and quiet hours set. Watch `duck mind tail` for the first session.

## Before an agent drives unattended

Do not leave an agent alone with the robot until every box here is ticked
on the real unit:

- [ ] The deadman stops the robot when the agent process is killed
      ([step 7](#7-first-motion-smallest-steps)), **and** when the network
      drops: pull the host's Wi-Fi while it is moving. The robot stops within
      about 0.5 s, and after reconnecting it **does not move again** until
      the agent asks.
- [ ] A human takeover works: the pad comes on and the robot stops at once.
      Someone who can reach the pad (or the power switch) is around.
- [ ] Autonomy is off, and `close()` puts it back as it was. (A roller has
      none: robotd refuses it in roller mode.)
- [ ] A fall is detected (`upright` false) and the agent's loop reacts by
      stopping, not by pushing on.
- [ ] Speed limits are agreed: the envelope's `wz` limit (1.0 rad/s, the
      pad's own) and `vx` up to 0.30 m/s are safe on your floor.
- [ ] The area is bounded: no stairs, no table edges, nothing it can walk
      off or into. Odometry drifts, so geofence in the real world, not in
      `position_m`.
- [ ] The battery level is watched: `state().battery` is read by the agent,
      and it stops and reports below an agreed level.
- [ ] Motor temperatures in `robotctl health` stay sane through a 10-minute
      session of the agent's typical behaviour.
- [ ] Skills the agent may call are listed. Community policies are kept out.
- [ ] Logs: the agent's actions and `state()` snapshots are recorded, so a
      surprise can be replayed.

## Questions to answer on day one

Write the answer next to each, with the date:

- Does unix-socket forwarding work against the robot's sshd as configured?
- What is `[safety] deadman_ms` on this unit?
- Is `joints[9]` the absolute mouth angle, so the 0..1 mapping is right?
- What `rotate` does mediad report on this board, and are frames upright?
- How reliable are the hearing counters in a normal room?
- Are hello client names unique? Two agents both called `avatar` would not
  yield to each other, so give each its own `client=`.
- Does a 65-wide policy trained here walk like it does in the sim?
- On a roller, does the get-up after a fall show as `policy: "stand"` on
  the stream, and nothing else does?
- Does the `robot` group membership, and anything outside
  `/var/lib/robot`, survive an OS update?

## Record what you learn

- [ ] Note every mismatch between sim and robot behaviour here, with the
      date.
- [ ] Turn the **(unverified)** marks on this page and on
      [Robot body](../avatar/robot-body.md) into facts, or into issues.
- [ ] Update the [roadmap](../roadmap.md).
