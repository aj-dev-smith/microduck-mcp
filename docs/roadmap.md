# Roadmap

Where the project is going. Shipped items stay listed for context.

## Bodies

- [x] **The avatar layer**: one [Body contract](avatar/contract.md) for every
      body, the [`duck-avatar` daemon](avatar/daemon.md) with leases and an
      event journal, [host media](avatar/media.md) and the `avatar_*` tools.
- [x] **Real-robot backend**: a [robot body](avatar/robot-body.md) speaking to
      robotd behind the same tools, tested against a fake robotd.
- [x] **duck-mind**: [Claude living in the duck](avatar/mind.md) on its own,
      woken only by what matters, with idle life and safety caps.
- [ ] **A first real-model duck-mind session** in the sim, to tune the
      persona, the wake rules and the cost.
- [ ] **A WebRTC body**: shipping robots answer ssh only over USB-C, so an
      untethered duck needs Pollen's WebRTC route (video plus a control
      channel, through their rendezvous, signed in with a Hugging Face
      token; see upstream `docs/faq.md` and `spaces/vision-demo/`).
- [ ] **Pollen's walk policy in the sim**: the robot walks with
      `velstand.onnx`; running it in the sim should fix slow walking.
- [ ] **Verify the robot body on hardware**: the **(unverified)** marks on the
      robot pages.
- [ ] **Audio on the robot**: a `robot.play` intent and a microphone stream
      upstream, so speech plays and is heard on the duck itself.
- [ ] **65-wide policies in the sim**: the sim builds the 61-wide
      observation only, so new `mouth-v1` exports can't be tried there yet.
- [ ] **Day-one bring-up** — work through the
      [real-robot checklist](real-robot/index.md) when the duck arrives.
- [ ] **Body-pose intents** — crouch or lean while standing.

## Learning

- [x] **Recoverable falls** — an optional stand-up policy slot, so falls are
      recoverable without `duck_reset`. Shipped as `duck_policy` live hot-swap
      plus the resident machine's try-twice fall reflex, running a self-trained
      getup brain.
- [x] **One-command learn job**: `duck learn start` chains validate, smoke,
      train, pick, export, check, evaluate, report and deploy; see the
      [training pipeline](training-pipeline/index.md).
- [ ] **A first real run on the GPU box**: proven so far against a simulated
      box.
- [ ] **A better sim walking policy**: the alpha one ignores speeds under
      about 0.25 m/s.

## Docs

- [x] This site.
- [x] Fill in the avatar, pipeline and robot pages as the work lands.
