# Avatar

!!! wip "In progress"
    The avatar layer is being built now. This section describes its design and
    the parts that exist in code today (the contract and the sim body); pages
    marked <span class="duck-wip">in progress</span> are placeholders the author
    will fill in as the pieces land.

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
| [The Body contract](contract.md) | The protocol and types every layer speaks: channels, state, frames, what was heard | In code |
| [Sim body](sim-body.md) | `DuckSimBody` — `duck-sim` behind the contract | In code, work in progress |
| [Robot body](robot-body.md) | `RobotdBody` — `robotd` on the real duck, locally or over ssh | <span class="duck-wip">in progress</span> |
| Host media | `Ear` (audio in) and `Speaker` (audio out) on the host | <span class="duck-wip">in progress</span> |
| [Safety](safety.md) | The lease, the safety envelope, the deadman, the event journal | Envelope in code; lease <span class="duck-wip">in progress</span> |
| `duck-avatar` | The long-running daemon agents attach to | <span class="duck-wip">in progress</span> |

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
