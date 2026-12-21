# Policies: live brain swap

The duck's behaviour comes from ONNX policies — one per **role** — that the sim
runs behind one of two observation layouts, exactly as on the robot: legacy
61 -> 14 or mouth-v1 65 -> 15, picked each tick from the network about to
run, so the two can be loaded side by side on either
[microduck_rl clone](../getting-started/run-the-sim.md#which-microduck_rl)
(`sim/layouts.py`, after upstream `duck-control/src/obs.rs`; see
[Sim body](../avatar/sim-body.md#two-policy-families-side-by-side)). Under
the mouth family the beak is joint 9 of the observation; its action is
replaced by the commanded mouth unless the export's metadata says
`mouth = "policy"`. Then: driving engages `walking`, a zero command returns to `standing`, and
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
the side and its shape checked *before* anything is rebound: 61 -> 14 or
65 -> 15, in any role, loaded or empty, beside networks of either family. A
missing file, a malformed ONNX, any other shape, or a `mouth` metadata value
the daemon would refuse is refused with the old brain still flying — a bad export can never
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
