# Policies: live brain swap

The duck's behaviour comes from ONNX policies — one per **role** — that the sim
runs behind one shared observation contract (61-wide with the stock set, or
65-wide `mouth-v1` on a [current microduck_rl](../getting-started/run-the-sim.md#which-microduck_rl)),
exactly as on the robot: driving engages `walking`, a zero command returns to `standing`, and
episodic tricks time out back to standing.

`duck_policy` makes those brains inspectable and mutable **while the body
runs**. It is the last leg of the learning loop: train on the GPU box, export
an ONNX, swap it into the live sim — no restart, no dropped pose, active on the
next control tick.

## List

```text
duck_policy(action="list")
```

Shows every role — `walking`, `standing`, `sitstand`, `ground_pick`,
`kick_left`, `kick_right`, `roulade` — which ONNX file each runs (symlinks
resolved), its observation width, and which role is driving right now.

## Swap

```text
duck_policy(action="swap", role="sitstand", path="~/exports/standup_1500.onnx")
```

The contract is **refuse-before-touch**: the candidate session is built off to
the side and its observation width checked against the incumbent's, and its
family against the sim's, *before* anything is rebound. A missing file, a
malformed ONNX, an observation-width mismatch or a network of the other
family (even into an empty role) is refused with the old brain still flying — a bad export can never
brick the body. The rebind lands between physics steps, never mid-inference.

Every successful swap replies with `previous`: the path it displaced. One more
swap with that path is the rollback.

!!! tip "Swap, then engage"
    A swapped-in brain inherits the body wherever it stands — and inherits
    stale mode state. The `sit` trick is a transition that gets consumed: swap
    a sitter in after the transition already happened under a brain that
    ignored it, and nothing descends. Swap experimental policies while the duck
    is standing still, unless the handoff itself is the experiment.

## Falls you can recover from

Pollen ships no get-up policy. When the `sitstand` slot holds one —
the first here were trained from scratch with the `Mjlab-StandUp-*` tasks and
swapped in live — `duck trick stand` fires it from the floor, and
`resident.toml`'s fall reflex spends two honest stand attempts before waking
anyone.

After a swap lands, the
[`new_brain`](emotes.md#the-shelf) emote is the gesture for it — the sim doesn't
play it automatically; whoever did the swapping can.

## The swap as an instrument

Dropping a policy into a body state it never met in training — a stand-only
policy into a seated body — revealed learned command-tracking no evaluation had
shown. Cheap behavioural probes beat speculation about what a checkpoint
"knows". More in the [MCP design notes](../architecture/design-notes.md#live-policy-swaps-duck_policy).
