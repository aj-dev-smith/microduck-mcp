# Code map

Where things live in the source. This is the **one page that names module
paths**; the rest of the site talks about commands, tools and file formats, so
when the code moves, this page is what needs updating.

The entry points in `pyproject.toml` are always authoritative.
[CONTRIBUTING.md](https://github.com/aj-dev-smith/microduck-mcp/blob/main/CONTRIBUTING.md)
describes the layout and its conventions.

All paths are under `src/microduck_mcp/` unless they start with a top-level
directory.

## Programs

| Program | Entry point |
|---|---|
| `duck-sim` | `sim.server:main` |
| `duck` | `cli:main` |
| `duck-mcp` | `mcp_server:main` |
| `duck-pet` | `pet.app:main` |

The [Getting started](../getting-started/run-the-sim.md) page runs the MuJoCo
viewer with `uv run mjpython -m microduck_mcp.sim.server --viewer` — the one
place a module path appears in a command, because macOS's `mjpython` needs a
module, not an entry point.

## Simulator and control plane

| Concern | Where |
|---|---|
| The sim, its socket server, every [socket command](socket-protocol.md) | `sim/server.py` |
| Socket client library | `sim/client.py` |
| The `duck` CLI | `cli.py` |
| Scene loading, the movable beak, policy import | `sim/model.py` |
| Head-camera ball and goal detectors | `sim/perception.py` |
| Goal geometry and the referee | `sim/referee.py` |
| Repo-relative paths (machines, scenes, emotes) | `paths.py` |
| [Behavior machines](machine-toml.md): grammar, behaviors, executor | `behavior/machine.py` |
| [Emotes](emote-toml.md): parsing and rendering | `behavior/emote.py` |
| The [AX page](../guides/ax-page.md) (HTTP) | `sim/webui.py` |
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
| `duck say` / `duck chirp`, moods, the voice bank | `voice/voice.py` |
| `duck film` | `film/film.py` |
| The film's soundtrack | `voice/soundtrack.py` |
| `duck_review_rollout` (Gemini) | `train/judge.py` |

## Training

| Concern | Where |
|---|---|
| `duck train` and the `duck_train_*` tools | `train/train.py` |
| [`duck learn`](../training-pipeline/index.md): jobs, stages, the `duck_learn_*` tools | `train/learn.py` |
| What runs on the box for a learn job | `train/learn_box.py` |
| `duck learn new-task` scaffolding | `train/learn_scaffold.py` |
| Where box scripts run: ssh, or locally as a stand-in box | `train/executor.py` |
| The duck-cam viewer on the GPU box | `scripts/box/` |

## Desktop pet

| Concern | Where |
|---|---|
| The overlay window (`duck-pet`) | `pet/app.py` |
| Its network thread | `pet/feed.py` |
| Screen ↔ sim geometry | `pet/map.py` |
| `duck pet up` / `down` / `status` | `pet/launcher.py` |
| `duck-pet --mock` | `pet/mock.py` |

## Avatar

| Concern | Where |
|---|---|
| [The Body contract](../avatar/contract.md), safety envelope | `avatar/contract.py` |
| `open_body` spec strings | `avatar/bodies/__init__.py` |
| [Sim body](../avatar/sim-body.md) | `avatar/bodies/duck_sim.py` |
| [Robot body](../avatar/robot-body.md) | `avatar/bodies/robotd.py`, its wire in `avatar/bodies/rpc.py` |
| [Robot body, untethered](../avatar/robot-remote.md) | `avatar/bodies/rendezvous.py` (control), `avatar/bodies/media_stream.py` (camera) |
| [Host media](../avatar/media.md): speaker, ears, segmenter | `avatar/media.py` |
| Leases, bounded moves, events, journal | `avatar/session.py` |
| [`duck-avatar`](../avatar/daemon.md) and its socket client | `avatar/daemon.py`, `avatar/client.py` |
| The `avatar_*` MCP tools | `avatar/mcp_tools.py` |
| `duck avatar` | `avatar/cli.py` |

## duck-mind

| Concern | Where |
|---|---|
| Settings (`mind.toml`) | `mind/config.py` |
| What wakes the model | `mind/gate.py` |
| Idle gestures | `mind/idle.py` |
| One Claude turn | `mind/brain.py` |
| The loop, persona, memory, journal | `mind/runner.py` |
| `duck mind`, `duck-mind` | `mind/cli.py` |

## Docs and tests

| Concern | Where |
|---|---|
| This site's config | `zensical.toml` |
| Pages | `docs/` |
| Generator for the CLI and MCP reference pages | `scripts/docs/gen_reference.py` |
| Docs CI | `.github/workflows/docs.yml` |
| Tests | `tests/` (`tests/live/` boots a real sim; slow) |
