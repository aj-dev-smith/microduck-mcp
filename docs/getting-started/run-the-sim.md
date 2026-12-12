# Run the sim

`duck-sim` is the one long-running process. It loads a MuJoCo scene and the
ONNX policies, runs the control loop at 50 Hz, and listens on a Unix socket for
intents. Every other program — the CLI, the MCP server, the pet, the AX page —
is a client of that socket.

## Headless

```bash
uv run duck-sim --rl-repo ../microduck_rl --policies ../microduck/policies
```

With sibling clones the two flags are the defaults, so plain
`uv run duck-sim` works too. You should see the control socket path and the
loop rate:

```text
Control socket: /tmp/microduck-sim.sock
Sim loop running at 50 Hz (realtime, headless)
```

Headless is the default and the mode that can always render camera frames.

## With the MuJoCo viewer

Add `--viewer` to watch the duck in MuJoCo's interactive window. On macOS the
viewer has to run under `mjpython`:

```bash
uv run mjpython -m microduck_mcp.sim.server --viewer \
    --rl-repo ../microduck_rl --policies ../microduck/policies
```

!!! warning "Frames in viewer mode"
    On macOS, offscreen rendering may be unavailable under `mjpython`, so
    `duck cam` / `duck_camera` can fail in viewer mode. Run headless when you
    need frames — the [AX debug page](../guides/ax-page.md) gives you a live
    picture without the viewer.

## Useful flags

| Flag | What it does |
|---|---|
| `--scene NAME` | `ball` (default), `pitch` (with a goal and a referee), `plain`, `desktop` (the [pet](../guides/desktop-pet.md)'s strip of screen), or a path to an `.xml` |
| `--fast` | Run faster than real time (headless only) |
| `--web PORT` | Port for the [AX debug page](../guides/ax-page.md); `0` disables it (default `8400`) |
| `--socket PATH` | Listen somewhere other than the default socket |
| `--emotes DIR` | Where the [emote](../guides/emotes.md) TOML lives (default `emotes/` in the working directory) |
| `--voice-bank DIR` | Voice-bank wavs for the chirps a machine's lines and emotes use |
| `--no-voice` | Never speak a machine's `say` lines aloud |

Every flag is in the [CLI reference](../reference/cli.md#program-duck-sim).

## One sim thread, many clients

All MuJoCo calls happen on the sim thread; socket connections only enqueue
requests, which the loop drains between control ticks. So any number of
clients can talk at once — the MCP server and your shell, say — and every
request lands between physics steps, never mid-inference.

Stop the server with ++ctrl+c++; it removes its socket on the way out.
