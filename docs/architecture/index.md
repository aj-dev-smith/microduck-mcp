# Architecture

How the pieces fit: one simulator process, one control plane, many clients.

```mermaid
flowchart TB
    subgraph clients["Clients"]
      A["MCP client<br/><small>Claude, …</small>"]
      H["duck CLI<br/><small>humans, scripts</small>"]
      B["Browser<br/><small>AX page</small>"]
      P["duck-pet overlay"]
    end
    M["duck-mcp<br/><small>stdio MCP server</small>"]
    S[("Unix socket<br/>JSON lines")]
    W["Built-in web server<br/><small>AX page, /pet routes</small>"]
    subgraph sim["duck-sim"]
      L["50 Hz MuJoCo loop"]
      Q["ONNX policies<br/><small>hot-swappable, one per role</small>"]
      X["Behavior machine<br/><small>guards over the sensed digest</small>"]
      E["Emote engine"]
      F["Event feed"]
    end
    A -- stdio --> M --> S
    H --> S
    B -- "http :8400" --> W
    P -- http --> W
    S --> L
    W --> L
    L --- Q & X & E
    L --> F
```

## One thread owns the physics

The sim server runs every MuJoCo call on a single sim thread. Socket clients
only **enqueue** requests; the sim thread drains the queue between physics
steps and answers each one. That is why several clients can drive the same duck
at once (an agent over MCP, you at the CLI, the AX page) without racing, and
why a [policy swap](../guides/policies.md) can never land mid-inference.

The one exception is a blocking `machine wait`, which parks on the client's own
connection thread so a long wait never stalls the loop — see the
[socket protocol](../reference/socket-protocol.md#long-polling-for-wakes).

## Three ways an agent can act

1. **Intents** — one-shot commands: drive, look, trick, say, emote. Fast, but
   the agent is in the loop for every decision.
2. **Behavior machines** — the agent writes a TOML state machine and arms it;
   the sim runs it at 50 Hz with no agent round-trips, and a
   [wake node](../reference/machine-toml.md#wake-nodes) calls the agent back
   when a decision is genuinely needed.
3. **New brains** — the agent [trains](../guides/training.md) a policy on a GPU
   box and [swaps it in](../guides/policies.md) live.

## Honest sensing

Everything a machine guard can read is something the real robot could know:
camera-derived sightings, proprioception, its own odometry and machine state —
never the simulator's ground truth about where anything *else* is. The state
snapshot carries some ground truth for debugging, but the
[guard vocabulary](../reference/machine-toml.md#guard-paths) does not. See
[What the duck sees](../guides/sensing.md).

## Audio lives on the host

The sim has no speaker. `say` and `chirp` render and play audio on the host
while streaming beak openings to the sim; the sim records the act on its event
feed so the [film](../guides/filming.md) and the AX page show it.

## Where it's heading

The [avatar layer](../avatar/index.md) puts a single
[Body contract](../avatar/contract.md) between agents and whatever body they
inhabit, so the same session can drive this sim today and the real robot later.

## Design notes

The reasoning behind the MCP surface — tools versus resources, structured
output, error semantics, live policy swaps — is in the
[MCP design notes](design-notes.md).
