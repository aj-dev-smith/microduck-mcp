# Roadmap

Where the project is going. Shipped items stay listed for context.

## Bodies

- [ ] **The avatar layer** — one [Body contract](avatar/contract.md) for every
      body. The contract and the [sim body](avatar/sim-body.md) are in code; the
      host media (`Ear`, `Speaker`), the session (lease, safety envelope,
      event journal) and the `duck-avatar` daemon are next.
- [ ] **Real-robot backend** — a [robot body](avatar/robot-body.md) speaking to
      the robot's daemon behind the same tools (see `microduck`'s
      `design/architecture.md` §5.3).
- [ ] **Day-one bring-up** — work through the
      [real-robot checklist](real-robot/index.md) when the duck arrives.
- [ ] **Body-pose intents** — crouch or lean while standing.

## Learning

- [x] **Recoverable falls** — an optional stand-up policy slot, so falls are
      recoverable without `duck_reset`. Shipped as `duck_policy` live hot-swap
      plus the resident machine's try-twice fall reflex, running a self-trained
      getup brain.
- [ ] **Close the training loop** — a `duck_train_export` that takes a finished
      run's `wandb_run_path` straight to an ONNX in the sim's policy directory,
      so train → export → hot-swap needs no human hands.
- [ ] **One-command learn job** — chain train, judge, export and swap into a
      single job; see the [training pipeline](training-pipeline/index.md).

## Docs

- [x] This site.
- [ ] Fill in the pages marked <span class="duck-wip">in progress</span> as the
      avatar, pipeline and robot work lands.
