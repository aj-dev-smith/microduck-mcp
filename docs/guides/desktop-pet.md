# The desktop pet

`duck-pet` is a macOS overlay that puts the duck on the **top edge of your
Dock**, where it walks around on its own while you work.

<figure markdown>
  ![The duck mid-stride on the top edge of the Dock](../images/pet_on_dock.png){ width="420" }
</figure>

!!! info "Nothing about it is animated"
    The app ships no sprites, no keyframes and no tweens. Every frame is a
    physics step of the same MuJoCo sim, driven by the same shipped ONNX walk
    policy. The sim's ground plane *is* the Dock's top edge — the camera is
    orthographic, so metres-per-pixel is constant and the mapping is exact.
    When the controller stumbles, the duck face-plants on the Dock. Two
    invisible walls stand at the screen edges, so it cannot walk off. Stop the
    daemon and the duck freezes mid-step, tinted cool.

## Up, status, down

```bash
uv run duck pet up         # daemon + machine + overlay, detached
uv run duck pet status     # both halves alive? armed? which node?
uv run duck pet down       # kill both, sweep strays, remove the socket
```

`up` starts a `desktop`-scene sim and the overlay in their own session, so the
duck outlives the terminal that summoned it, then loads and arms
`machines/pet.toml`. Pidfiles and per-half logs land in `~/.microduck/pet/`.
`down` also sweeps the port and socket for strays from launches it never made
— but only processes that look like ours.

The launcher deliberately parks the pet on **its own socket**
(`/tmp/duck-pet.sock`) and **port 8410**, so it can never seize a resident
duck's default socket.

| Flag (for `up`) | Default | What it does |
|---|---|---|
| `--port` | `8410` | The daemon's web port and the overlay's feed |
| `--machine` | `machines/pet.toml` | The behavior loaded and armed |
| `--voice-bank` | `$DUCK_VOICE_BANK`, else `../voicebank` | Chirps and coos; skipped quietly if absent |
| `--rl-repo`, `--policies` | as for `duck-sim` | Where Pollen's clones are |

## The manual recipe

The three verbs are sugar; the pieces still work by hand:

```bash
uv run duck-sim --scene desktop        # headless; --viewer has no offscreen GL
uv run duck machine load machines/pet.toml && uv run duck machine arm
uv run duck-pet                        # both sides default to port 8400
```

## What the pet machine does

[`machines/pet.toml`](https://github.com/aj-dev-smith/microduck-mcp/blob/main/machines/pet.toml)
is the resident pattern aimed at a strip of screen: stroll, amble, pause,
glance around, turn at the walls, doze off — and wake nodes for the two states
a duck cannot talk itself out of, `fallen` and `stuck`. `stuck` escalates
rather than nagging: it tries a leg away from the wall itself, then parks in a
silent node that wakes nobody and retries every ten minutes, because ambient
software gets one chance to be interesting before it is an interruption.

The machine also sees the human: the overlay reports the mouse pointer and
petting, which reach guards as `cursor.*` and `touch.*`, and a carried duck
reads `carried` (see the [guard paths](../reference/machine-toml.md#guard-paths)).

## Touching the duck

The mouse says four things through one button:

| Gesture | What happens |
|---|---|
| A click | A poke — a real shove into the physics |
| A fast stroke | A shove: the controller staggers, and recovers or falls for real |
| A slow, short stroke that ends on the duck | A pet — answered by the duck (`touch.*` in the machine's digest), not by the physics |
| Press and hold still | A **pick-up**: the duck hangs off an invisible welded hand until you let go, and the window climbs the screen with it |

A press on the ball is always a push — it rolls the toy with the same shove
that staggers the duck. Everywhere outside the duck's own box the window is
click-through, so the Dock underneath still works; `--click-through` makes the
duck pure scenery. `duck-pet --mock` runs the window against a built-in
stand-in daemon, with no sim at all.

## Letting an agent in

Because the overlay is a **viewer onto the ordinary daemon**, inhabitation
needs no new protocol: point `duck-mcp` at the same sim, block on
`duck_machine(action="wait")`, and every `duck_drive`, `duck_trick` and
`duck_say` plays out on the Dock in front of you.

!!! warning "Use the manual recipe for this"
    `duck-mcp` talks to the default socket, so the pet daemon must own it —
    start it with the manual recipe above. A pet launched by `duck pet up`
    lives on `/tmp/duck-pet.sock`, which the MCP tools don't see unless you set
    `DUCK_SIM_SOCKET` for the server.

## Inspecting it from the CLI

`duck pet state`, `config`, `frame` and `world` inspect the overlay's surface
without the GUI: the pose the daemon thinks it has on screen, the screen it
thinks it is on (`config` with flags sets values, without flags it only reads),
a test render (`frame`, reporting the PNG size), and the platform ledges
(`world --rects '[…]'`; with no `--rects` it parks them all — the undo). These
are socket intents, so add `duck --socket /tmp/duck-pet.sock pet …` for a pet
started with `duck pet up`.

## Performance

Roughly 18 fps of picture over 50 Hz of physics at the shipped 512 px, 2×
supersampled frame; the overlay drops to 1 fps on display sleep, screen lock
and occlusion. Overlay flags (`--duck-pt`, `--window-pt`, `--fps`, `--level`,
`--screen`, …) are in the [CLI reference](../reference/cli.md#program-duck-pet).
