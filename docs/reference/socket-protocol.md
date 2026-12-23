# Sim socket protocol

`duck-sim` is controlled over a **Unix domain socket** with **JSON lines**: one
JSON object per line in, one JSON object per line out. The `duck` CLI, the MCP
server, the AX page and the [sim body](../avatar/sim-body.md) are all clients
of this one protocol, so anything they do you can do with a few lines of code.

```bash
echo '{"cmd": "ping"}' | nc -U "${DUCK_SIM_SOCKET:-/tmp/microduck-sim.sock}"
# {"ok": true, "server": "microduck-sim", "sim_time_s": 12.34}
```

!!! tip
    `/tmp/microduck-sim.sock` is the default on Linux and similar systems. The
    default is really `<tmp>/microduck-sim.sock` under the system temp
    directory, which on macOS is not `/tmp` — see
    [`DUCK_SIM_SOCKET`](environment.md).

## Framing

- **Socket:** `$DUCK_SIM_SOCKET`, else `<tmp>/microduck-sim.sock`.
- **Request:** a JSON object terminated by `\n`. A connection may carry several
  requests, answered in order; the bundled client opens one connection per
  request.
- **Response:** a JSON object terminated by `\n`. Every response has `ok`; a
  failure has `ok: false` and an `error` sentence.
- **Threading:** requests are queued and handled on the sim thread between
  physics steps, so a command never lands mid-inference. `machine wait` is the
  exception: it long-polls on the connection's own thread (see
  [below](#long-polling-for-wakes)).

## Common fields

| Field | Meaning |
|---|---|
| `cmd` | The command (required) |
| `client` | Optional tag for the event feed: `cli` (the default), `mcp`, `web`. A non-poll request tagged `mcp` lights the "inhabited" indicator |

Every accepted request except ambient traffic (`ping`, `mouth`, `camera_web`,
`pet_frame`, `pet_state`, `pet_sense`, carry `move`s) lands on the **event
feed** shown on the [AX page](../guides/ax-page.md).

## Commands

### Body and motion

| `cmd` | Fields | Reply |
|---|---|---|
| `ping` | — | `server: "microduck-sim"`, `sim_time_s` |
| `state` | — | The full state snapshot (see the [`DuckState`](mcp-tools.md#duckstate) result type for the fields) |
| `set_velocity` | `vx`, `vy`, `wz` (each default 0; clamped to the policy's command range) | State |
| `trick` | `name`: `sit`, `stand`, `ground_pick`, `kick_left`, `kick_right`, `roulade`; `stage_ball` (default true) | Whether it started |
| `look` | `neck_pitch`, `head_pitch`, `head_yaw`, `head_roll` (radians, default 0; clamped) | State |
| `push` | `magnitude` (0..2, default 1), `angle_deg` (random if omitted), `target` (`duck` or `ball`, default `duck`), optional `vz` | What was pushed |
| `reset` | — | Back to the start pose, at rest |

### Voice and gesture

| `cmd` | Fields | Reply |
|---|---|---|
| `mouth` | `opening` (0..1) | The opening |
| `say` | `text` (first 200 characters kept), `duration_s` | An **annotation** only: speech is rendered and played on the host |
| `chirp` | `tag` | Annotation of a voice-bank call. The one call the server can **veto**: `wheee` is refused unless the referee has a goal on the board |
| `emote` | `name`, or `action: "list"` | Playing: `emote`, `sound`, `duration_s`, `note`. List: `dir`, `emotes` (each with `valid` and any `error`), `playing` |

### Camera

| `cmd` | Fields | Reply |
|---|---|---|
| `camera` | `view`: `follow` (default), `front`, `side`, `top`, `head`; `distance` (metres, default 0.7; not for `head`) | State plus `frame` (a PNG path) and `view` |
| `camera_web` | same | Same, but one file per view overwritten in place (used by the AX page) |

### Behavior machines

`cmd: "machine"` with an `action`:

| `action` | Fields | Effect |
|---|---|---|
| `load` | `path` | Validate and load a [machine file](machine-toml.md), **disarmed**. Reply includes `warnings` (for example an emote the server doesn't have) |
| `reload` | — | Re-read the same file; on error the old machine is kept. Armed state and current node carry over when the node still exists |
| `arm` | optional `block_s` | Enter the initial node and run. With `block_s`, then wait for a wake |
| `disarm` | — | Stop, and zero the velocity intent |
| `force` | `node`, optional `block_s` | Jump to a node. With `block_s`, then wait for a wake |
| `status` | — | The default action |
| `wait` | `block_s` (default 55, capped at 600) | [Long-poll](#long-polling-for-wakes) for a wake |

Status replies carry `name`, `source`, `armed`, `node`, `nodes`, and the lists
`wake_nodes`, `say_nodes`, `say_mood_nodes`, `emote_nodes`.

### Policies

`cmd: "policy"`:

| `action` | Fields | Effect |
|---|---|---|
| `list` (default) | — | `active_policy` and every role's slot |
| `swap` | `role`, `path` | Load and validate the ONNX off to the side, then rebind; any failure leaves the incumbent untouched. Reply includes `previous` for rollback |

See [Policies](../guides/policies.md).

### Desktop pet

Used by `duck-pet`'s overlay on the pet's `desktop` scene; other scenes refuse
them.

| `cmd` | Fields | Effect |
|---|---|---|
| `pet_config` | screen and camera settings, such as `screen_width_px`, `wall_margin_m`, `camera_distance_m`, `azimuth_deg`, `elevation_deg` (none: read only) | Tell the sim what screen it lives on |
| `pet_world` | `rects`: list of `{x, y, w, h}` in metres | Place window ledges; the list is the whole world |
| `pet_frame` | optional `size_px`, `supersample` | A cut-out render of the duck plus its pose |
| `pet_state` | — | The pose alone |
| `pet_sense` | `present`, `x_m`, `z_m`, optional `t_s` | Where the cursor is |
| `pet_touch` | `kind` (`pet`), optional `x_m`, `z_m`, `duration_s`, `travel_m` | A hand laid on the duck |
| `pet_carry` | `action`: `start`, `move`, `end`; `token` (from `start`), `x_m`, `z_m` | Pick up, carry, put down |

## Long-polling for wakes

`machine wait` blocks on the connection until a [wake node](machine-toml.md#wake-nodes)
parks a pack, then returns `{"ok": true, "wake": {...}}`. If nothing wakes
within `block_s` it returns `{"ok": true, "no_wake": true, "waited_s": ...}`
and you simply wait again — which keeps each request shorter than any client's
timeout. It fails at once if no machine is loaded or the machine is disarmed,
because then nothing would ever wake.

`arm` and `force` take `block_s` too, so "arm, then wait for the first wake" is
one request.
