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
| `--actuator KIND` | `auto` (default), `bam` or `position`: see [below](#which-microduck_rl) |
| `--gears KIND` | Under BAM: `auto` (default: metal for 65-wide policies, plastic for 61-wide), `metal` or `plastic` |
| `--no-command-delay` | Under BAM: skip training's 3–6 physics-step command delay |

Every flag is in the [CLI reference](../reference/cli.md#program-duck-sim).

## Which microduck_rl

The sim runs the policy runner from your `microduck_rl` clone
(`scripts/infer_policy.py`). It works with two generations of it, and says
which one it found at boot:

```text
microduck_rl runner: current (bam=True, command_delay=True, mouth=True) — actuators: bam
```

| | Sim-era clone (Aug 2026) | Current clone (Dec 2026) |
|---|---|---|
| Joints | MuJoCo position servos | BAM's XL330 model, as in training, with its command delay |
| Model | the first CAD export, no mouth joint | the production CAD, with a servoed mouth |
| Policies | 61-wide | 61-wide and 65-wide (`mouth-v1`) |

Policies are trained against BAM, so on a current clone the sim drives the
joints with it. BAM isn't on PyPI and needs Python 3.12; install it with the
`sim-bam` extra:

```bash
uv sync --python 3.12 --extra sim-bam
```

Without it, a current clone still runs, on position servos, and the boot log
warns that those aren't the motors the policies were trained on.
`--actuator bam` refuses to start instead of falling back.

The sim runs one policy family at a time, chosen from the ONNX files' own
shapes. A directory that mixes 61-wide and 65-wide files is refused at boot,
and so is a [live swap](../guides/policies.md) across families. (The robot
can mix them.) What the mouth does in each family is in
[Sim body](../avatar/sim-body.md#the-mouth).

A current clone no longer ships `scene_ball.xml`, so the default `ball`
scene is rebuilt from the clone's robot and `ball.xml`
(`scenes/scene_ball.xml` here). The `pitch` scene still needs a clone that
has `scene_pitch.xml`.

## One sim thread, many clients

All MuJoCo calls happen on the sim thread; socket connections only enqueue
requests, which the loop drains between control ticks. So any number of
clients can talk at once — the MCP server and your shell, say — and every
request lands between physics steps, never mid-inference.

Stop the server with ++ctrl+c++; it removes its socket on the way out.
