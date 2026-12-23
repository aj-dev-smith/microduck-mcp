# Install

The harness reuses two official Pollen Robotics repositories rather than
vendoring them: `microduck` for the pretrained ONNX policies and
`microduck_rl` for the MuJoCo scenes and its `PolicyInference` runner. Clone
all three side by side — the defaults assume siblings.

```bash
git clone https://github.com/pollen-robotics/microduck
git clone https://github.com/pollen-robotics/microduck_rl
git clone https://github.com/aj-dev-smith/microduck-mcp
cd microduck-mcp && uv sync
```

```text
your-workspace/
├── microduck/          # policies/  ← the shipped ONNX brains
├── microduck_rl/       # scenes + PolicyInference
└── microduck-mcp/      # this repo
```

`uv sync` installs four programs into the project environment:

| Program | What it does |
|---|---|
| `duck-sim` | The simulator server — start it first. |
| `duck` | The command-line client. |
| `duck-mcp` | The MCP server an agent talks to. |
| `duck-pet` | The macOS desktop-pet overlay. |

Run them with `uv run <program>` from the repo, as every example on this site
does.

## Somewhere other than siblings?

Point the programs at the clones with flags or environment variables:

| Flag | Environment variable | Default |
|---|---|---|
| `--rl-repo` | `MICRODUCK_RL_REPO` | `../microduck_rl` |
| `--policies` | `MICRODUCK_POLICIES` | `../microduck/policies` |

Setting the environment variables once in your shell profile saves passing the
flags to `duck-sim`, `duck film` and `duck pet up`. The full list is in
[Environment variables](../reference/environment.md).

## Optional extras

| For | You need |
|---|---|
| [`duck say`](../guides/voice.md) | macOS `say`, `afplay`, and `ffmpeg` on `PATH` |
| [`duck chirp`](../guides/voice.md#the-nonverbal-voice) | `afplay`, and a voice bank rendered by the `microduck` repo's `sounds` crate (needs `cargo`) |
| The sim on the [motors policies are trained on](run-the-sim.md#which-microduck_rl) | a current `microduck_rl` clone and `uv sync --python 3.12 --extra sim-bam` (BAM needs Python 3.12) |
| [`duck film`](../guides/filming.md) | `ffmpeg` on `PATH` (`brew install ffmpeg`) |
| [`duck-pet`](../guides/desktop-pet.md) | macOS (the PyObjC dependencies install only there) |
| [`duck train`](../guides/training.md) | an ssh alias for a GPU box with `microduck_rl` checked out |
| [Clip judging](../guides/judging.md) | `GEMINI_API_KEY` in the environment |
| The [docs site](../contributing.md#documentation) | `uv sync --group docs` (Python 3.11+) |

## Run the tests

```bash
uv run --group dev pytest
```
