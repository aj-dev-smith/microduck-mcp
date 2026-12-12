# Guides

Task-oriented walkthroughs. Each one names the CLI commands and MCP tools it
uses, so you can drive by hand or watch an agent do it. The exact flags and
schemas live in the [Reference](../reference/index.md).

<div class="grid cards" markdown>

-   **[Driving the duck](driving.md)**

    Velocity intents, tricks, gaze, sequences, shoves and resets — and what the
    gait actually does with them.

-   **[What the duck sees](sensing.md)**

    `ball_seen` and `goal_seen`: camera-derived sensing instead of the
    simulator's ground truth.

-   **[Behavior machines](behavior-machines.md)**

    TOML state machines that run the body at 50 Hz and wake the agent when it
    matters.

-   **[Emotes](emotes.md)**

    Keyframed head-and-beak gestures, authored as data and hot-reloaded.

-   **[Voice & chirps](voice.md)**

    TTS through the duck's own modulation, beak lip-sync, moods, and the
    nonverbal voice bank.

-   **[Filming a match](filming.md)**

    `duck film`: an autonomous match cut to an mp4 with HUD, duck cam and a
    soundtrack from the take's own timeline.

-   **[The desktop pet](desktop-pet.md)**

    The duck walking the top edge of your macOS Dock — physics, not animation.

-   **[Training on the GPU box](training.md)**

    Launch, watch and stop RL runs on a remote GPU over ssh.

-   **[Judging clips](judging.md)**

    Gemini watches the rollout videos so reward curves can't lie to you.

-   **[Policies](policies.md)**

    List and hot-swap the ONNX brains in a running body, with rollback.

-   **[The AX debug page](ax-page.md)**

    A browser view of every command, the camera and the state, live.

</div>
