# Robot body, untethered

Pollen's shipping images answer ssh only over the head's USB-C link, so
[`robot+ssh://`](robot-body.md#opening-it) only reaches a duck that is on
the cable. For a duck walking around the house, the body goes through
**Pollen's rendezvous** instead: the same route Pollen documents for third
parties (`upstream:docs/faq.md`), signed in with the duck owner's Hugging
Face token.

```bash
export DUCK_HF_TOKEN=hf_...            # a token of the duck owner's account
duck-avatar --body 'robot+rendezvous://quack'
```

It is the same [`RobotdBody`](robot-body.md), with the same handshake, state
mapping, deadman pacing, yielding, skills, roller handling and errors. Only
the wire under it changes. This page covers what the wire can carry, what
it can't, and how to set it up.

!!! warning "Built from the source and tested against fakes, not yet run against the real service"
    Every protocol fact here comes from Pollen's code at release 0.25.0
    (API 79). Paths are given as `upstream:path` in
    [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).
    The tests run against an in-process fake rendezvous whose robot side
    routes into the same fake robotd the socket body is tested against. Nothing
    here has talked to the real rendezvous or a real duck yet. See
    [What is not confirmed](#what-is-not-confirmed).

## How it works

```
this host ──GET /events (SSE), POST /send──►  rendezvous  ◄──SSE, POST──  the duck (mediad)
           {"type":"peer","sessionId":S,"rpc":{JSON-RPC}}                    │
                                                                             ▼
                                                    mediad's control lane → robotd, updaterd
the duck  ═════ media.stream: the robot dials this host's WebSocket, H.264 ═════►  this host
```

**Control** is JSON-RPC inside `peer` envelopes, which upstream calls the
control lane (`upstream:spaces/shared/wire.py`,
`upstream:mediad/src/relay.rs`, `upstream:docs/design/remote-access-design.md`
§3.8). The rendezvous forwards every key of a `peer` envelope except `type`
and `sessionId`. mediad answers an `rpc` key with the same `session::run`
and route table it uses for its WebRTC datachannel
(`upstream:mediad/src/session.rs`, `route.rs`). There is no WebRTC, no ICE
and no relay candidate, so nothing a NAT can refuse.

The order is upstream's, and it isn't a preference:

1. `GET /api/robot-status` lists the account's robots. It opens no stream,
   so it never supersedes a session (`upstream:spaces/shared/rendezvous.py`).
2. `GET /events` opens the SSE stream **first**. A `POST /send` before it
   gets a 400, because the stream is what binds the token to a peer. Then
   the stream sends a `welcome` naming the account.
3. `POST /send {"type":"setPeerStatus","roles":["listener"],...}`, then
   `{"type":"startSession","peerId":<duck>}`. Its answer comes back **in
   the POST body**: `sessionStarted`, `sessionRejected` (busy), or `error`.
4. From then on, every call is `POST /send {"type":"peer","sessionId":S,
   "rpc":{...}}`, and every reply and notification comes back the same way
   on the stream.

**Video** is `media.stream`, mediad's fallback for a program that wants
frames (`upstream:docs/faq.md`, `upstream:mediad/src/stream.rs`). The robot
dials **our** WebSocket outward and pushes frames, so no relay is involved.
It sends `Authorization: Bearer <its own account token>`, a text hello
naming the encoding, then one binary message per frame: one H.264 Annex-B
access unit with SPS/PPS before every keyframe, or one JPEG. Frames arrive
upright. The consumer half here follows upstream's reference receiver
(`upstream:spaces/vision-demo/receiver.py`).

## What the lane can and can't carry

The numbers come from two budgets upstream states:

- **The rendezvous allows 1200 requests per 60 s per token**, sliding. Going
  over gets a 429 on *everything* that token does
  (`remote-access-design.md` §3.3, `wire.py`).
- **The robot rations its notifications on the lane to 400 a minute** and
  drops the rest (`NOTIFICATIONS_PER_WINDOW`, `relay.rs`). Replies aren't
  rationed. Each one answers one of our requests and is posted from the
  robot's own token, the same bucket that holds its place in the listing.
  So our request rate is the robot's reply rate.

| | Over robotd's socket | Over the rendezvous |
|---|---|---|
| `robot.state` stream | 25 Hz | **5 Hz** (300 of the lane's 400 notifications a minute) |
| Held twist refreshed | 25 Hz | **5 Hz** (every 200 ms) |
| Held head re-sent | every 0.5 s | every 1.5 s (robotd's idle look-around takes the head after 2 s) |
| State counted as stale after | 1 s | 2.5 s |
| robotd knows our `hello` name | yes | **no** |
| Reconnect backoff | 0.1 s → 2 s | 1 s → 30 s, ±10% |

**Driving works, at walking pace, not as a joystick.** robotd zeroes a twist
older than 500 ms (`[safety] deadman_ms`), and API 79 gives a client no way
to lengthen it: `MoveParams` is `{vx, vy, vyaw}` and refuses unknown fields
(`upstream:duck-ipc-proto/src/lib.rs`). So a held twist has to be refreshed
inside 500 ms, *through an HTTP relay*. At 5 Hz that is 300 posts a minute.
They cost the robot nothing, because notifications get no reply. One late
post is absorbed, and two in a row stop the robot, which is the safe
direction. Upstream calls this "not a teleop lane" (`relay.rs`). That is
about 50 Hz joystick streams, and it is true here too: every command
crosses the internet twice, so expect latency. `move_hz` may be set between
4 and 6 Hz. The body refuses anything outside that when it starts.

**Our client-side budget** stays well under the 1200: at most 1000 posts a
minute in all. robot.move refreshes may use 300 of those and everything else
700, and at most 600 a minute may be requests the robot has to answer. A call
over budget is a retryable `BodyError` that is never sent.

**A 429** is a retryable `BodyError` too. The transport sends nothing until
`Retry-After` has passed, and the body drops any held twist. By then the
deadman has stopped the robot, and starting again on its own would be motion
the agent never saw. This is the same rule as a dropped connection.

**robotd never learns our name.** Over the lane, mediad routes `hello` to
updaterd (`Call::Hello => (Updater, Prompt)`, in `destination` in
`duck-ipc-proto`). It opens its own robotd connections without a hello
(`Pool::open` in `upstream:mediad/src/upstream.rs`). The handshake still
checks the API version, which comes from the same release. But while we
drive, `move.source` is absent, and `state().controller` is `None`. A
*named* client, such as the gamepad (`padd`), is still seen and yielded to
exactly as over the socket. A nameless twist is taken to be ours, and
`extra["driver_live"]` reads it that way.

**What the lane refuses** is what route.rs refuses any WebRTC peer. The one
that touches this body is `robot.setMode`: switching walk and roller is for
someone in the room. The body only reads the mode, so nothing changes. A
refused call fails by name: `<method> is not available over WebRTC`.

**Standing up without looking.** route.rs permits `robot.enable`,
`robot.init` and the like over this transport because "a peer holding this
session has the camera". It adds that this "would be worth revisiting if a
control-only session without video ever becomes a normal thing". With
`video=off`, that is this session. Keep someone watching the duck, and keep
the leash on.

## The camera

`frame()` starts the robot's stream the first time it is called, and not
before. An open stream costs the robot a second encoder, which mediad keeps
valved shut while nobody streams. After that `frame()` returns the newest
decoded picture as a JPEG. The stream stops again after two minutes without
a `frame()`, and when the body closes. The next `frame()` restarts it.

- **H.264 by default**, decoded with PyAV. `encoding=jpeg` asks the robot for
  JPEGs instead, which pass straight through. They need no keyframe to start,
  but cost more bandwidth.
- **5 fps, 640 px** on the longest side (`fps=`, `longest=`). That's plenty
  for an agent looking around, and cheap for the board.
- **Who may push frames:** the endpoint serves one path, `/frames/<random
  secret>`, which only the robot is told, over the authenticated lane. It
  accepts a connection only when the robot's bearer token resolves, through
  Hugging Face's `whoami-v2`, to **the same account** the rendezvous welcome
  named for us. This is the check upstream's receiver makes. The robot's
  token is never logged or kept. websockets' own header logging is redacted.
- **The stream outlives our session.** mediad's streamer belongs to mediad,
  not to the lane, and it redials for as long as it is on. If the harness
  dies without closing, the robot keeps encoding for nobody until a new
  `media.stream` replaces it, which the next body does on its first
  `frame()`, or until mediad restarts.

Install the decoder and the WebSocket server with the optional extra:

```bash
uv sync --extra remote-video          # or: pip install 'microduck-mcp[remote-video]'
```

Without it the body still drives, and `frame()` fails with a `BodyError`
naming the extra.

### Where the robot sends frames

The robot has to be able to **reach** the URL it is told to dial. The
connection is outbound from the duck, so only this host has to be reachable.

| `video=` | What the robot dials | When |
|---|---|---|
| `lan` (default) | `ws://<this host's LAN address>:<port>/frames/...` | This host and the duck are on the same network |
| `wss://duck.example.org` | that base URL + `/frames/...` | Anywhere else, through a tunnel to `listen=` |
| `off` | nothing | Control only |

- **LAN:** the address is the host's address on its default route, and the
  port is a free one unless you fix it with `listen=0.0.0.0:8765`. Fixing it
  makes a firewall rule possible: macOS asks once to let Python accept
  incoming connections. Guest Wi-Fi networks with client isolation block
  this.
- **Tunnel:** run any tunnel that gives a public `wss://` hostname forwarding
  to `listen=` (for example `cloudflared tunnel --url
  http://localhost:8765`), then
  `robot+rendezvous://quack?video=wss://<tunnel-host>&listen=127.0.0.1:8765`.
  A Tailscale address won't do unless the duck is on the tailnet, which it
  isn't. Tailscale Funnel's public URL would. The traffic is encrypted only
  as far as the tunnel's TLS goes.
- `DUCK_RECEIVER_URL` and `DUCK_RECEIVER_LISTEN` set `video` and `listen`
  when the spec doesn't.

## The spec string

```
robot+rendezvous://[duck][?video=lan|off|wss://...&listen=HOST:PORT
                          &encoding=h264|jpeg&fps=5&longest=640&base=https://...]
```

`duck` is the duck's name or peer id. Leave it empty for the account's only
duck. `base` points at another rendezvous. The default is Pollen's
(`DEFAULT_RENDEZVOUS` in `relay.rs`), or `REACHY_CENTRAL_URL`, the variable
upstream's own clients read. An unknown option is refused by name.

In code:

```python
from microduck_mcp.avatar.bodies import open_body

body = open_body("robot+rendezvous://quack?video=lan&listen=0.0.0.0:8765")
try:
    print(body.state().extra["transport"])     # "rendezvous"
    body.frame()
finally:
    body.close()       # stops the robot, stops the stream, ends the session
```

## The token

- It is read from **`DUCK_HF_TOKEN`**, or from `HF_TOKEN` if that is unset,
  and never from disk.
- It is never logged, never put in an error, a journal line or the state, and
  never written anywhere. The transport holds it in an object that prints as
  `<redacted>`, and the tests check every log line at DEBUG for it.
- **Give the avatar a token of its own**, on the duck owner's account. Peers
  are keyed by token, and a second `/events` on the same token supersedes the
  first (`remote-access-design.md` §3.7). So the console page or a Space
  signed in with the *same* token would take turns with the avatar, each
  knocking the other off. A token of its own also gets its own 1200-a-minute
  budget. A read token is enough: the rendezvous resolves it with one
  `whoami-v2` call and checks no scope (`rendezvous.py`).
- **Never use the robot's own token.** It would supersede the robot's
  registration and take it off the listing (§3.7).

**One consumer per duck.** The rendezvous refuses a second session with
`robot_busy` and the `activeApp` holding it, and the robot's own console
counts. The body reports that as a retryable `BodyError` naming who holds
it, and keeps redialling, more slowly each time.

## Setup on day one

1. **The duck is signed in** to the owner's Hugging Face account
   (`duckctl account login`, or `robotctl account login` on the robot;
   `upstream:docs/robot/duckctl.md`). It appears in the account's listing
   once it is signed in and on a network.
2. **Make a token for the avatar** at huggingface.co, under Settings →
   Access Tokens, on the same account. Read access is enough. Keep it in the
   environment of whatever runs `duck-avatar` (a shell profile, a launchd
   plist), never in the repo.
3. **Find the duck's name:**

    ```bash
    DUCK_HF_TOKEN=hf_... uv run python -m microduck_mcp.avatar.bodies.rendezvous
    ```

    This lists the account's ducks and opens no session.

4. **Control first**, with no video and someone watching the duck:
   `duck-avatar --body 'robot+rendezvous://<name>?video=off'`. Then `state`,
   then a `move` of 0.05 m/s with the leash on.
5. **Then video:** `uv sync --extra remote-video`, then
   `?listen=0.0.0.0:8765` with the host on the duck's network. Allow the
   incoming connection when macOS asks.

## What is not confirmed

Taken from upstream's source and its own comments, but not yet seen working:

- **The service's behaviour.** The wire shapes, the 1200-a-minute limit, the
  400 for a POST before the stream, the body-answered `startSession` and
  superseding are all as upstream's clients and design doc describe the
  rendezvous Space's `app.py`. That file isn't in Pollen's repo, so this body
  hasn't read it directly.
- **Latency against the deadman.** Whether 5 Hz refreshes through the real
  relay keep a twist alive without the deadman cutting in is unmeasured.
  The first `move` on hardware answers it. If it stutters, `move_hz=6` is
  the ceiling, and beyond that the answer is a longer deadman upstream.
- **`hello` with `client` reaching updaterd.** Both share `HelloParams`, so it
  should be accepted. If updaterd refuses the field, the handshake fails by
  name.
- **Consumer liveness.** The 30 s lease and heartbeat are documented for
  *producers*. Upstream's consumer (`wire.py`) sends no heartbeat, and
  neither does this body. If the service ever sweeps idle consumers, the
  stream ends and the body reconnects.
- **The camera path.** It is tested with H.264 from libx264 and JPEGs from
  Pillow, not the board's hardware encoder. Also untested: whether
  `whoami-v2` names the same account for the robot's device-flow token as
  for ours, and whether the duck can reach this host on your network.

## Testing without a robot

`tests/avatar/fake_rendezvous.py` is a fake rendezvous (HTTP and SSE, rate
limit, superseding, busy, session end) with a fake duck lane behind it.
`hello` goes to a fake updaterd, `robot.*` goes to the
[fake robotd](robot-body.md#testing-without-a-robot) on nameless connections,
route refusals answer by name, notifications are rationed, and a fake mediad
streamer dials the frame receiver with the robot's token.
`test_rendezvous_body.py` covers the handshake, driving against the
deadman, a skill, state within the lane's budget, 429s, the client budget,
reconnects and the token never appearing in a log. `test_rendezvous_camera.py`
covers JPEG and H.264 frames, refusing another account's robot, the secret
path, idle stop and a missing extra.

## Upstream references

| Fact | Where |
|---|---|
| The rendezvous route, `media.stream` as the program's fallback | `docs/faq.md` |
| Listing, `User-Agent`, 401 and 429 meanings | `spaces/shared/rendezvous.py` |
| The wire, POST-body answers, stream first, 1200/min | `spaces/shared/wire.py`, `docs/design/remote-access-design.md` §3.2–3.4, §3.8 |
| Peers keyed by token, superseding | `remote-access-design.md` §3.4, §3.7 |
| The robot's lane, notification budget | `mediad/src/relay.rs` (`Budget`, `NOTIFICATIONS_PER_WINDOW`) |
| What a remote peer may call | `mediad/src/route.rs` |
| Lines in, lines out; `media.stream` params | `mediad/src/session.rs` (`handle`, `stream_request`) |
| Per-lane robotd connections without hello | `mediad/src/upstream.rs` (`Pool`) |
| `hello` → updaterd | `duck-ipc-proto/src/lib.rs` (`Call::destination`) |
| robotd stamps a twist with its connection's hello name | `robotd/src/main.rs`, `robotd/src/intents.rs` |
| The frame stream: dial, bearer, hello, units, redial | `mediad/src/stream.rs` |
| The reference receiver | `spaces/vision-demo/receiver.py`, `README.md`, `app.py` |
