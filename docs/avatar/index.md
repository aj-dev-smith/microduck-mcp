# Avatar

!!! tip "Quick start"
    `duck-sim --web 0 &`, then `duck-avatar --body sim`, then from an agent
    with the `duck-mcp` server: `avatar_attach`, `avatar_observe(frame=True)`,
    `avatar_act(...)`, `avatar_say(...)`. See [Stepping in](daemon.md).

Everything else on this site drives *the simulator*. The avatar layer is about
something larger: letting an agent **inhabit the duck** — whichever duck — with
its camera, microphone, speaker and motion behind **one interface**. Today
that body is the CPU sim; the day the real Microduck arrives, it is the robot,
and the agent's session should not have to change.

## The idea in one picture

```mermaid
flowchart TB
    subgraph agents["Agents"]
      MCP["MCP tools"]
      CLI["duck CLI"]
    end
    D["duck-avatar daemon<br/><small>lease · safety envelope · event journal</small>"]
    subgraph host["Host media"]
      E["Ear (mic in)"]
      S["Speaker (audio out)"]
    end
    subgraph bodies["Bodies — one contract"]
      SB["DuckSimBody<br/><small>duck-sim over its socket</small>"]
      RB["RobotdBody<br/><small>robotd on the duck</small>"]
    end
    MCP --> D
    CLI --> D
    D --> E & S
    D -- "Body protocol" --> SB & RB
```

## Pieces

| Piece | Role | Status |
|---|---|---|
| [The Body contract](contract.md) | The protocol and types every layer speaks: channels, state, frames, what was heard | In code, tested |
| [Sim body](sim-body.md) | `DuckSimBody`: `duck-sim` behind the contract | In code, run end to end against a live sim |
| [Robot body](robot-body.md) | `RobotdBody`: `robotd` on the real duck, locally or over ssh | In code, tested against a fake robotd; unverified on hardware |
| [Host media](media.md) | The duck's voice on the host speaker with the beak in sync; ears from a file or the host microphone | In code, tested |
| [Safety](safety.md) | The lease, the safety envelope, bounded moves, fall stops, the event journal | In code, tested |
| [`duck-avatar` and the tools](daemon.md) | The daemon agents attach to, the `avatar_*` MCP tools and `duck avatar` | In code, tested |
| [duck-mind](mind.md) | Claude living in the duck on its own: a wake gate, idle life, memory, safety caps | In code, tested; no real-model turn yet |

## Design principles

**Channels are the capability negotiation.** A body says up front which
channels it has — move, head, mouth, camera, speaker, mic… — and a body that
lacks one raises `Unsupported` instead of pretending. The daemon reports the
set on attach, so an agent knows on its first call what this body can and
cannot do (for example, that the real robot cannot yet play arbitrary speech on
its own speaker).

**The robot's conventions, inherited once.** SI units, the trunk frame
(x forward, y left, z up), four head angles in a fixed order with positive
pitch looking down, and a mouth opening in 0..1 — taken from the robot's own
IPC protocol so nothing has to be translated twice.

**Every field is sensed.** `BodyState` reports what the body knows about
itself, not what a simulator knows about the world — the same principle as
[honest sensing](../guides/sensing.md).

**Safety lives above the body.** The daemon clamps every intent to one
envelope chosen inside both the sim policy's and the robot's trained ranges,
whatever the body — see [Safety](safety.md).
