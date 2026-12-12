# Code map

Where things live in the source. This is the **one page that names module
paths**; the rest of the site talks about commands, tools and file formats, so
when the code moves, this page is what needs updating.

!!! note "Being reorganised"
    The package is moving into subpackages. Paths below are the current
    layout; if one has gone, look for the same file name under a subpackage.
    The entry points in `pyproject.toml` are always authoritative.

All paths are under `src/microduck_mcp/` unless they start with a top-level
directory.

## Programs

| Program | Entry point |
|---|---|
| `duck-sim` | `sim_server:main` |
| `duck` | `client:main` |
| `duck-mcp` | `mcp_server:main` |
| `duck-pet` | `pet_app:main` |

The [Getting started](../getting-started/run-the-sim.md) page runs the MuJoCo
viewer with `uv run mjpython -m microduck_mcp.sim_server --viewer` — the one
place a module path appears in a command, because macOS's `mjpython` needs a
module, not an entry point.

## Simulator and control plane

| Concern | Where |
|---|---|
| The sim, its socket server, every [socket command](socket-protocol.md) | `sim_server.py` |
| Socket client library and the `duck` CLI | `client.py` |
| [Behavior machines](machine-toml.md): grammar, behaviors, executor | `machine.py` |
| [Emotes](emote-toml.md): parsing and rendering | `emote.py` |
| The [AX page](../guides/ax-page.md) (HTTP) | `webui.py` |
| Scenes owned by this repo (such as `desktop`) | `scenes/` |
| Shipped machines | `machines/` |
| Shipped emotes | `emotes/` |

## Agent surface

| Concern | Where |
|---|---|
| The MCP server and every [tool](mcp-tools.md) | `mcp_server.py` |

## Voice, film and judging

| Concern | Where |
|---|---|
| `duck say` / `duck chirp`, moods, the voice bank | `voice.py` |
| `duck film` | `film.py` |
| The film's soundtrack | `soundtrack.py` |
| `duck_review_rollout` (Gemini) | `judge.py` |

## Training

| Concern | Where |
|---|---|
| `duck train` and the `duck_train_*` tools | `train.py` |
| The duck-cam viewer on the GPU box | `scripts/box/` |

## Desktop pet

| Concern | Where |
|---|---|
| The overlay window (`duck-pet`) | `pet_app.py` |
| Its network thread | `pet_feed.py` |
| Screen ↔ sim geometry | `pet_map.py` |
| `duck pet up` / `down` / `status` | `pet_launcher.py` |
| `duck-pet --mock` | `pet_mock.py` |

## Avatar

| Concern | Where |
|---|---|
| [The Body contract](../avatar/contract.md), safety envelope | `avatar/contract.py` |
| `open_body` spec strings | `avatar/bodies/__init__.py` |
| [Sim body](../avatar/sim-body.md) | `avatar/bodies/duck_sim.py` |
| Robot body, host media, session, daemon | planned — not yet in the tree |

## Docs and tests

| Concern | Where |
|---|---|
| This site's config | `zensical.toml` |
| Pages | `docs/` |
| Generator for the CLI and MCP reference pages | `scripts/docs/gen_reference.py` |
| Docs CI | `.github/workflows/docs.yml` |
| Tests | `tests/` (`tests/live/` boots a real sim; slow) |

## Known stale references

Two docstrings still point at the design notes' old path
`docs/mcp-design-notes.md`; the page now lives at
[`docs/architecture/design-notes.md`](../architecture/design-notes.md). They
are in `sim_server.py` (the `pet_carry` handler) and the header of
`mcp_server.py`, and are left for the restructure to fix.
