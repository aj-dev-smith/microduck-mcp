# Contributing to microduck-mcp

## Layout

```
src/microduck_mcp/
  mcp_server.py      duck-mcp: the MCP tools, each forwarding an intent to the sim
  cli.py             duck: the command line over the same socket
  paths.py           the package/checkout anchor for repo-relative lookups
  sim/               the simulated duck (duck-sim)
    server.py          the daemon: physics, policy, machine/emote clocks, pet
                       scene, socket intents
    model.py           scene registry and binding, the mocap beak, the
                       infer_policy import
    perception.py      "fake mediad": head-camera ball and goal detectors
    referee.py         goal-line geometry and the scoreboard
    client.py          request() and DEFAULT_SOCKET, shared by every caller
    webui.py           the daemon's HTTP side (AX debug page, pet endpoints)
  behavior/          machine.py (guarded states, machines/*.toml) and
                     emote.py (authored gestures, emotes/*.toml)
  voice/             voice.py (duck say / duck chirp) and soundtrack.py
  film/              film.py (duck film)
  pet/               the desktop pet (duck-pet): app, feed, map, mock, launcher
  train/             train.py (RL runs on the GPU box), judge.py, and the
                     one-command learn job: learn.py, learn_box.py,
                     learn_scaffold.py, executor.py
  avatar/            the avatar layer: contract.py (the Body protocol),
                     bodies/ (sim and robotd), media.py (voice, ears),
                     session.py (leases, events), daemon.py (duck-avatar),
                     client.py, mcp_tools.py (avatar_*), cli.py (duck avatar)
machines/  emotes/   behavior as data, hot-reloaded by the running sim
scenes/              MJCF templates bound to a microduck_rl clone at load
tests/<area>/        offline tests, mirroring src/microduck_mcp/<area>/
tests/live/          live tests that boot a real sim (not collected offline)
docs/                design notes and images
scripts/box/         helpers that run on the GPU training box
```

Each package's `__init__.py` is a short map of its modules and nothing else:
import from the module that defines a name (`from microduck_mcp.sim.client
import request`), never through a package re-export.

## Running the tests

```bash
uv sync --group dev
MUJOCO_GL=egl uv run --group dev pytest -q --ignore=tests/live
```

`MUJOCO_GL=egl` is for headless Linux; drop it on a Mac. The offline suite
needs no network, GPU, sim daemon or microduck clone and takes several
minutes, mostly in `tests/behavior/`. Narrow it while you work
(`pytest tests/pet`, `-k wake`).

`tests/sim/test_pet_stream.py` also compiles the real desktop scene when it
finds a microduck_rl clone next to the checkout (or at `MICRODUCK_RL_REPO`);
without one, those tests skip. `python -m unittest discover tests` still
works for the unittest-style tests.

Live tests boot `duck-sim` and drive it in real time (slow, physics-
dependent):

```bash
uv run python -m unittest discover -s tests/live -t tests/live
```

`tests/live/` deliberately has no `__init__.py`, so neither pytest nor
`discover tests` walks into it. Every other test directory is a package.

## Lint

```bash
uv run --group dev ruff check
```

The config lives in `pyproject.toml`. Some findings predate it (unsorted
import blocks, a few unused imports, `zip()` without `strict=`); clear those
in commits of their own, and don't add new ones. `ruff format` is not used.

## Conventions

- **79 columns, wrapped by hand.** Long comments and tables may run past it;
  code shouldn't. Keep existing column alignment where a block uses it.
- **Docstrings explain why.** Every module opens with what it is for and
  the design choice behind it. Write new modules the same way, and say why a
  number has the value it has.
- **Behavior is data.** Machines and emotes are TOML that the sim reloads
  live. Prefer a new file there over new code when that is enough.
- **Honest sensing.** The machine digest holds only what the robot could
  know: camera-derived sightings (`sim/perception.py` never reads the scene),
  proprioception, and its own state. The referee may read ground truth. The
  robot learns only the score.
- **One sim thread.** Every MuJoCo call happens on the 50 Hz loop. Socket
  connections and HTTP handlers enqueue through `sim.submit()`.
- **Intents in, replies out.** Socket intents are JSON lines and every reply
  carries `ok`. Errors are replies, not exceptions. MCP tools raise
  `ToolError` for anything the model should see and recover from.
- **Heavy imports stay lazy.** voice, train/judge, AppKit and film's
  soundtrack are imported inside the function that needs them, so a client
  that never trains or speaks never pays for it (and film/voice don't
  import each other in a ring). Keep it that way.
- **Few dependencies.** The web UI is stdlib HTTP and machines use
  `tomllib`. Add a runtime dependency only when nothing in the stdlib will do.
- **Mirrored constants are pinned.** `pet/map.py` and `pet/mock.py` mirror
  daemon numbers on purpose (the overlay must run without MuJoCo).
  `tests/pet/test_pet_app.py` asserts that each pair agrees. Change both
  sides together.
- **Repo-relative paths go through `microduck_mcp.paths`.** Don't count
  `os.path.dirname` hops from `__file__`.
- **Commits** are small, with a subject prefixed by the area (`pet:`,
  `sim:`, `train:`, `deps:`) and a body that says why.
