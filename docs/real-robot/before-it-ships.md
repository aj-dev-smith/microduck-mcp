# Before the duck ships

Everything that can be proven without the robot, in order. Each step logs
one line to `~/duck-overnight/status.md` (what ran, result, numbers), so a
long unattended run can be read back in the morning.

The GPU box stays credential-free: copy no tokens, keys or logins to it.
Real-model calls happen only in step 6, within its caps.

## 1. Set up the harness

```bash
cd ~/code && [ -d microduck-mcp ] || git clone https://github.com/aj-dev-smith/microduck-mcp
cd ~/code/microduck-mcp && git checkout avatar-rig && git pull --ff-only
uv sync --group dev
```

The sim needs Pollen's repos at the harness-era commits:

- `microduck_rl` at `bf19b34`;
- `microduck`'s `policies/` from commit `ef4becf1^`: the 61-in, 14-out
  alpha networks.

Use existing clones if there are any, otherwise `git worktree add` at those
commits. Then point the sim at them and check it boots:

```bash
export MICRODUCK_RL_REPO=~/code/microduck_rl MICRODUCK_POLICIES=~/code/microduck/policies
uv run duck-sim --web 0 --no-voice &   # then:
uv run duck ping
```

## 2. Does the sim run in real time?

```bash
uv run python -m unittest discover -s tests/live -t tests/live -p test_live_sim.py
```

Log the real-time factor. The target is 0.9; a cloud CPU box gave 0.70.

## 3. Is the GPU box ready?

```bash
ssh duck-4090-wsl 'ps -p 1 -o comm=; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; \
  cd ~/microduck_rl && git log -1 --format="%h %cd" && git status --porcelain | head; \
  ~/.local/bin/uv run list-envs 2>/dev/null | grep -iE "velstand|velocity"; tmux ls'
```

PID 1 should be `systemd` (see [What the tools enforce](../guides/training.md#what-the-tools-enforce)).
If another run is live, don't start one; go to step 5.

## 4. A first real `duck learn` job

Train `Mjlab-VelStand-Flat-MicroDuck`, the walk-and-stand task the robot's
own `velstand.onnx` comes from:

```bash
uv run duck learn start Mjlab-VelStand-Flat-MicroDuck --iterations 300 --num-envs 2048 --eval bench --deploy none --dry-run
uv run duck learn start Mjlab-VelStand-Flat-MicroDuck --iterations 300 --num-envs 2048 --eval bench --deploy none
uv run duck learn status <job>     # every few minutes
uv run duck learn report <job>
```

Then work through [To verify on the real box](../training-pipeline/on-the-box.md#to-verify-on-the-real-box)
and log which items held. The job was built against a fake box, so expect
bugs. Fix real ones with tests, then `duck learn resume <job>`. If the
300-iteration run is healthy, start a 3000-iteration one.

## 5. Pollen's walk policy in the sim

The robot walks with `velstand.onnx` from the Hugging Face repo
`pollen-robotics/microduck-policies`. The sim's alpha walker barely moves
below about 0.25 m/s.

```bash
uvx --from huggingface_hub hf download pollen-robotics/microduck-policies --local-dir ~/code/microduck-policies
```

If the download needs a login, stop here and log that: no new credentials.

1. Print the network's input and output shapes with onnxruntime. Expect
   61 → 14, and note whether it is recurrent.
2. In a running sim, put it in the walking slot ([Policies](../guides/policies.md)).
3. Drive `vx` 0.10, 0.15, 0.20 and 0.30 for 4 s each with `duck drive`,
   and log the distance for each.

If it walks well at all four speeds, make it the documented default for
the sim, with any loader change it needs and tests.

## 6. First duck-mind turns with a real model

Use the host's existing Claude Code login.

1. Start the sim and the avatar:

    ```bash
    uv run duck-sim --web 0 --no-voice &
    uv run duck-avatar --body sim --speaker silent --ear inject &
    ```

2. Write `~/.microduck/mind.toml`:

    ```toml
    [wake]
    max_turns_per_hour = 4
    curiosity_every_s = 0

    [limits]
    max_turn_s = 90
    max_budget_usd_per_turn = 0.25
    max_tool_calls_per_turn = 8
    session_max_h = 1
    ```

3. Start the mind and talk to the duck:

    ```bash
    uv run duck mind start &
    uv run duck avatar hear --text "Hi duck, can you look around and tell me what you see?"
    ```

4. Wait for the turn in `~/.microduck/mind/journal.jsonl`. Run at most
   three turns in all, then `uv run duck mind stop`.

Log each turn's text, cost, steps and errors. Likely first bugs:

- the MCP server not starting inside the turn;
- tool names not matching `mcp__duck__avatar_*`;
- the inherited lease being refused;
- frames not reaching the model.

Fix real ones in `src/microduck_mcp/mind/` or `avatar/mcp_tools.py` with
tests, and re-run within the three turns.

## 7. 65-wide policies in the sim

Done in the sim, Dec 21, 2026: the sim runs 65-wide networks beside 61-wide
ones, on a sim-era or a current `microduck_rl`, feeding each the layout its
shape names (`src/microduck_mcp/sim/layouts.py`). The mouth is joint 9, and
the sim's beak feeds the 1-wide mouth command. See
[Sim body](../avatar/sim-body.md#two-policy-families-side-by-side).

What's checked: on both clones, a mixed directory boots and each family
drives in turn (standing, walking, a roulade, a live swap across families);
the observations match microduck_rl's own builder value for value; and a
robot-owned mouth lands the servo on its command, at the walking scale too.
The networks used were stand-ins from the test fixtures, not trained
policies.

Still to do: run the step 4 export in the sim on a current clone with the
`sim-bam` extra, and record how it walks:

```bash
uv sync --python 3.12 --extra sim-bam
mkdir -p /tmp/pol65 && cp <export>/policy.onnx /tmp/pol65/alpha_walking.onnx
uv run duck-sim --rl-repo <current microduck_rl> --policies /tmp/pol65
```

The other roles may stay 61-wide: copy the stock set in beside it to see a
65-wide walker hand over to the legacy standing network and back. With any
65-wide file loaded, BAM's `--gears auto` picks metal, which is what a
December export trained on.

## 8. Soak

Run duck-mind with no model against the sim for hours, with quiet hours
off:

```bash
uv run duck mind start --brain echo &
while sleep 600; do uv run duck avatar hear --text "hello duck"; done
```

Every 30 minutes, log the memory and CPU of `duck-sim`, `duck-avatar` and
`duck-mind`. Report any crash, leak or stuck lease.

## Changes and pushes

- Commit fixes with tests.
- Push to the open pull request's branch only after the offline suite
  passes:

    ```bash
    MUJOCO_GL=egl uv run --group dev pytest -q --ignore=tests/live
    ```

- Nobody merges without the owner.
