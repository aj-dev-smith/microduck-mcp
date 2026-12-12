# Stepping in: `duck-avatar` and the tools

`duck-avatar` is the long-running process that owns one body, the host's
speaker and an ear. An agent steps into the duck through the `avatar_*` MCP
tools, which talk to the daemon; the daemon talks to the body. The same tools
drive the sim and the real robot.

```mermaid
sequenceDiagram
    participant A as Agent (avatar_* tools)
    participant D as duck-avatar
    participant B as Body (sim or robot)
    A->>D: attach("claude")
    D-->>A: lease, channels, skills, limits, state
    loop while attached
      A->>D: observe(wait_s=10, frame=True)
      D-->>A: events since last time, state, camera frame
      A->>D: act(move, head, skill, sound) / say(text)
      D->>B: clamped, bounded intents
    end
    A->>D: detach
    D->>B: stop
```

The daemon is separate from the MCP server on purpose. An MCP server lives
and dies with one agent's client, but the body has to stay safe across agent
restarts: if the agent vanishes, its lease runs out in the daemon and the duck
stops.

## Starting it

=== "Sim"

    ```bash
    duck-sim --web 0 &                 # the harness sim, headless
    duck-avatar --body sim             # speech on this machine's speaker
    ```

=== "Headless (CI, the GPU box)"

    ```bash
    duck-sim --web 0 --no-voice &
    duck-avatar --body sim --speaker silent --ear inject
    ```

    `--speaker silent` renders speech and moves the beak without playing it.

=== "Real robot"

    ```bash
    duck-avatar --body robot+ssh://microduck@192.168.1.42 --ear mic
    ```

    Work through the [bring-up checklist](../real-robot/index.md) first.

| Flag | Default | Meaning |
|---|---|---|
| `--body` | `$DUCK_AVATAR_BODY` or `sim` | `sim[:SOCK]`, `robot[:SOCK]` or `robot+ssh://user@host` |
| `--socket` | `$DUCK_AVATAR_SOCKET` or `~/.microduck/avatar.sock` | Where the daemon listens (mode 0600) |
| `--speaker` | `play` | `play`, `silent` (render only, beak still moves) or `none` |
| `--ear` | `inject` | `inject` (hear files sent with `hear`), `mic` (the host microphone) or `none` |
| `--transcribe` | off | Transcribe speech with faster-whisper, if installed ([host media](media.md)) |
| `--voice-bank` | `$DUCK_VOICE_BANK` | Voice bank for chirps on the host |
| `--lease-ttl` | 20 | Seconds an unrenewed lease lives (3 to 600) |

The daemon writes its journal and saved frames under `~/.microduck/avatar/`.

## The tools

Registered on the `duck-mcp` server next to the sim tools.

| Tool | What it does |
|---|---|
| `avatar_attach(agent, takeover, ttl_s)` | Takes the lease. Returns the body, its channels, skills, the motion limits and its state. `takeover=True` evicts another holder. |
| `avatar_observe(wait_s, frame, view)` | Every event since the last observe, plus the current state. `wait_s` (up to 60) blocks until something happens, so an agent can idle cheaply while it stays attached. `frame=True` adds the duck's camera image. |
| `avatar_act(move, head, mouth, skill, sound, stop)` | Any mix of intents, applied in that order: stop, head, mouth, move, skill, sound. A move always has a duration (default 1 s, at most 5 s) and ends by itself. |
| `avatar_say(text, mood, block)` | Speaks in the duck's voice on the host speaker with the beak in sync. Moods: neutral, excited, sad, alarmed, smug. |
| `avatar_detach()` | The body stops and the lease ends. |
| `avatar_status()` | Who holds the duck, the body, its channels and state. Needs no lease. |

The MCP server keeps the lease itself, so the agent never carries it. One MCP
client is one inhabitant.

### What an act reports

```json
{"applied": ["head", "move"],
 "clamped": {"move": ["vx"]},
 "errors": {"sound": "this body has no sound_bank channel"}}
```

Out-of-range values are clamped to the [safety envelope](safety.md) and named
under `clamped`. A channel the body lacks, or a skill it doesn't know, is
named under `errors` and the rest of the act still happens.

### Events

| Type | When |
|---|---|
| `heard` | The duck heard something: `kind` is `speech`, `sound`, `petting`, ...; speech has `text` when a transcriber runs or the caller knew the words, and `audio_path` when the audio was captured on the host |
| `said` | The duck spoke (`text`, `duration_s`). Its own voice is never reported as heard |
| `skill`, `sound`, `move` | A skill started, a chirp played, a move began (with any clamping) |
| `move_done` | A move ran its duration and the body stopped |
| `fell`, `upright` | The body tipped over or got back up. A fall stops any move. A trick that ends lying down reports `fell` with `after` naming the trick |
| `controller` | Someone else took the body, such as the gamepad (`padd`) on the robot |
| `activity` | The body's activity changed (walking, sitting, a trick) |
| `attached`, `detached`, `lease_expired`, `taken_over` | The lease changed hands; the last three stop the body |
| `body_unreachable`, `body_back` | The body stopped answering (reported once), or answers again |

Every event has a sequence number `seq` and a time `t`; `observe` returns the
events after the `since` it was given (the tools track this for you).

## A human's view: `duck avatar`

None of these takes the lease, so they never fight an agent for the duck.

```bash
duck avatar status                     # who holds it, body, state
duck avatar hear --text "hey duck"     # speak into its ear (synthesized)
duck avatar hear --file clip.wav       # ... or with a recording
duck avatar watch                      # follow the event journal
```

## The wire protocol

Same shape as the [sim socket](../reference/socket-protocol.md): one JSON
request line and one JSON reply line per connection, so an `observe` can
long-poll on its own connection while acts go through others.

| `cmd` | Needs `lease` | Fields |
|---|---|---|
| `ping` | no | |
| `status` | no | |
| `attach` | no | `agent`, `ttl_s`, `takeover` |
| `act` | yes | `move` `{vx, vy, wz, duration_s}`, `head` `{neck_pitch, head_pitch, head_yaw, head_roll}` or a list, `look`, `mouth`, `skill`, `sound`, `stop` |
| `say` | yes | `text`, `mood`, `block` |
| `observe` | yes | `since`, `wait_s`, `frame`, `view` |
| `frame` | yes | `view` |
| `detach` | yes | |
| `hear` | no | `path` or `text` (inject ear only) |

Errors come back as `{"ok": false, "error": "...", "retryable": bool}`.
Every request gets a reply, even a malformed one.
