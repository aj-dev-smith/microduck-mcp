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
- [x] **An untethered body**: shipping robots answer ssh only over USB-C,
      so [`robot+rendezvous://`](avatar/robot-remote.md) reaches the duck
      through Pollen's rendezvous instead, signed in with a Hugging Face
      token. Control runs on the rendezvous control lane and the camera on
      `media.stream`, with no WebRTC in the path. It is tested against fakes
      only; the real service and a real duck are still to come.
- [ ] **A WebRTC body**: the untethered body drives at walking pace (5 Hz,
      through an HTTP relay) and sees at 5 fps. Live video and a teleop
      datachannel need Pollen's WebRTC session and a relay candidate
      (upstream `remote-access-design.md` §6). Upstream hasn't opened its
      `teleop` channel yet (`remote-webrtc.md` §6).
- [ ] **Pollen's walk policy in the sim**: the robot walks with
      `velstand.onnx`. The sim now runs the motors it was trained on, and
      that didn't fix slow walking for the alpha walkers
      ([measurements](avatar/sim-body.md)). `velstand.onnx` itself is still
      to be measured on them.
- [ ] **Verify the robot body on hardware**: the **(unverified)** marks on the
      robot pages.
- [ ] **Audio on the robot**: a `robot.play` intent and a microphone stream
      upstream, so speech plays and is heard on the duck itself.
- [x] **65-wide policies in the sim**: the sim builds both layouts, per
      tick, from the running network's width (`sim/layouts.py`), beside the
      61-wide set, on either `microduck_rl`; on a current one the beak is a
      servoed joint fed the mouth command. A trained export still has to be
      walked there
      ([checklist step 7](real-robot/before-it-ships.md#7-65-wide-policies-in-the-sim)).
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
