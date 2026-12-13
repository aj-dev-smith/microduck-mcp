# Getting started

Four steps from nothing to an agent driving a duck:

1. **[Install](install.md)** — clone this repo beside Pollen's two, `uv sync`.
2. **[Run the sim](run-the-sim.md)** — start `duck-sim`, headless or in the
   MuJoCo viewer.
3. **[First commands](first-commands.md)** — poke it from a shell with the
   `duck` CLI.
4. **[Connect an agent](connect-an-agent.md)** — register `duck-mcp` with
   Claude Code (or any MCP client) and hand over the controls.

!!! note "What you need"
    - [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.
    - Clones of [`pollen-robotics/microduck`](https://github.com/pollen-robotics/microduck)
      (the shipped ONNX policies) and
      [`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl)
      (the scenes and the policy runner).
    - No GPU. The simulator is CPU MuJoCo running at 50 Hz in real time.

Everything beyond the core loop is optional and has its own prerequisites —
`ffmpeg` for [filming](../guides/filming.md) and [speech](../guides/voice.md),
macOS for the [desktop pet](../guides/desktop-pet.md), an ssh-reachable GPU box
for [training](../guides/training.md), a Gemini key for
[judging clips](../guides/judging.md). Each guide says what it needs up front.
