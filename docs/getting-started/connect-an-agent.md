# Connect an agent

`duck-mcp` is a stdio MCP server. It owns no simulation of its own: each tool
call becomes an intent on the sim's socket, so **start `duck-sim` first**. If
the sim is not running, every tool returns an actionable error telling the
agent to start it, rather than a protocol error it cannot recover from.

## Claude Code

```bash
claude mcp add duck -- uv --directory /path/to/microduck-mcp run duck-mcp
```

## Any other stdio MCP client

Configure a server whose command is `uv` with the arguments
`--directory /path/to/microduck-mcp run duck-mcp`. For a client that takes a
JSON `mcpServers` map, that is:

```json
{
  "mcpServers": {
    "duck": {
      "command": "uv",
      "args": ["--directory", "/path/to/microduck-mcp", "run", "duck-mcp"]
    }
  }
}
```

The server reads the same `DUCK_SIM_SOCKET` as the CLI, so set it in the
client's environment for that server if your sim is not on the default socket.

## What the agent gets

Twenty tools, all listed with their exact descriptions and schemas in the
[MCP tool reference](../reference/mcp-tools.md). The shape of the toolset:

| Family | Tools |
|---|---|
| Sense | `duck_state`, `duck_camera` |
| Move | `duck_drive`, `duck_stop`, `duck_look`, `duck_trick`, `duck_sequence`, `duck_push`, `duck_reset` |
| Express | `duck_say`, `duck_chirp`, `duck_mouth`, `duck_emote` |
| Autonomy | `duck_machine` |
| Learn | `duck_train_tasks`, `duck_train_start`, `duck_train_status`, `duck_train_stop`, `duck_review_rollout`, `duck_policy` |

Every state-returning tool emits typed structured output, and every mutating
tool returns the post-action state, so the agent rarely needs a follow-up poll.
[MCP design notes](../architecture/design-notes.md) explains why the server is
shaped this way.

## A first prompt

Try something that needs looking as well as moving:

> Find the orange ball using the head camera, walk up to it, and kick it.
> Check `ball_seen` in the state rather than guessing where it is.

## Let the duck call the agent

An agent does not have to drive every step. Arm a
[behavior machine](../guides/behavior-machines.md) and block on
`duck_machine(action="wait")`: the machine runs the body at 50 Hz and wakes the
agent only when a node decides something deserves a mind.

```text
duck_machine(action="load", path="machines/resident.toml")
duck_machine(action="arm", block_s=300)   # arm, then block for the first wake
# ...act on the wake pack: force a node, reload edited source, say something...
duck_machine(action="wait")               # block again
```
