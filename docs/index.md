---
title: Home
description: Drive the Pollen Robotics Microduck — simulated today, real tomorrow — from any MCP client.
---

<div class="duck-hero" markdown>
<div markdown>

# <span class="duck-hero__kicker">microduck-mcp</span> Give an agent a duck to live in.

<p class="duck-hero__lede">An MCP server and a CPU MuJoCo harness for
<a href="https://pollen-robotics.com/microduck/">Microduck</a>, the small open-source
biped from Pollen Robotics and Hugging Face. Claude — or any MCP client — gets
tools to walk the duck, point its head, kick a ball, speak, emote, train it new
tricks on a GPU box, and <em>see</em> through its own camera.</p>

[Get started](getting-started/index.md){ .md-button .md-button--primary }
[MCP tools](reference/mcp-tools.md){ .md-button }

</div>

![The duck walking towards an orange ball, seen from the follow camera](images/walking_follow.png)

</div>

Today it drives the **simulated** duck: CPU MuJoCo running the official
pretrained ONNX policies from
[`pollen-robotics/microduck`](https://github.com/pollen-robotics/microduck). The
control plane is **intents only** — velocities, tricks, gaze, beak — mirroring
the real robot's `robotd` contract, so a hardware backend can slot in behind the
same tools when the duck arrives.

<div class="grid cards" markdown>

-   :material-controller:{ .lg .middle } **Drive it**

    ---

    Sticky velocity intents, tricks, gaze and server-side command sequences —
    shaped for an agent whose turn takes seconds while the sim runs in real time.

    [:octicons-arrow-right-24: Driving the duck](guides/driving.md)

-   :material-eye:{ .lg .middle } **Honest senses**

    ---

    `ball_seen` and `goal_seen` come from the duck's own 320×240 head camera, not
    from the simulator's ground truth — the same *features, not frames* contract
    the real robot uses.

    [:octicons-arrow-right-24: What the duck sees](guides/sensing.md)

-   :material-state-machine:{ .lg .middle } **Autonomy between thoughts**

    ---

    Behavior machines in TOML run at 50 Hz on the sim thread, guarded only by
    what the robot can sense, and *wake the agent* when something deserves a mind.

    [:octicons-arrow-right-24: Behavior machines](guides/behavior-machines.md)

-   :material-account-voice:{ .lg .middle } **A voice and a body language**

    ---

    `duck say` speaks in an honestly synthetic duck voice with beak lip-sync;
    `duck chirp` plays its own voice bank; emotes are keyframed gestures you can
    edit while it stands there.

    [:octicons-arrow-right-24: Voice & chirps](guides/voice.md)

-   :material-school:{ .lg .middle } **Teach it new tricks**

    ---

    Launch RL runs on a remote GPU box over ssh, read them, have Gemini judge
    the rollout videos, then hot-swap the exported ONNX into the running body.

    [:octicons-arrow-right-24: Training on the GPU box](guides/training.md)

-   :material-robot-happy:{ .lg .middle } **One body, sim or real**

    ---

    `duck-avatar` puts camera, voice, ears and motion behind one `Body`
    contract, so an agent steps into the sim today and the robot tomorrow
    with the same `avatar_*` tools.

    [:octicons-arrow-right-24: Avatar](avatar/index.md)

</div>

## Thirty seconds of duck

```bash
uv run duck-sim --rl-repo ../microduck_rl --policies ../microduck/policies &
uv run duck drive 0.2          # walk forward at 0.2 m/s
uv run duck trick roulade      # forward roll
uv run duck cam follow         # render a frame, prints the PNG path
uv run duck say "hello!"       # speak: audio host-side, beak in the sim
```

| Out for a walk | Mid-roulade | Waiting for orders |
|:---:|:---:|:---:|
| ![Duck walking, follow camera](images/walking_follow.png) | ![Duck mid forward-roll](images/roulade_mid_roll.png) | ![Duck standing beside the ball](images/standing_side.png) |

*Every frame on this site was rendered by the `duck_camera` tool — this is
literally what the agent sees while driving.*

## How it fits together

```mermaid
flowchart LR
    A["MCP client<br/>(Claude, …)"] -- stdio --> M[duck-mcp]
    C["duck CLI<br/>(humans, scripts)"] --> S
    W["browser<br/>AX debug page"] -- "http :8400" --> S
    M --> S(("Unix socket<br/>JSON lines"))
    S --> D["duck-sim<br/>50 Hz MuJoCo loop<br/>ONNX policy hot-swap"]
```

Read more in [Architecture](architecture/index.md), or jump straight to the
[CLI](reference/cli.md) and [MCP tool](reference/mcp-tools.md) references.
