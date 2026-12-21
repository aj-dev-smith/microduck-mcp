# Environment variables

Every variable the programs read. Where a variable is the default for a flag,
the flag wins when both are given.

| Variable | Read by | Default | Meaning |
|---|---|---|---|
| `DUCK_SIM_SOCKET` | `duck-sim` (`--socket`), `duck`, `duck-mcp`, the sim body | `<tmp>/microduck-sim.sock` | The sim's control socket; `<tmp>` is the system temp directory |
| `MICRODUCK_RL_REPO` | `duck-sim`, `duck film` (`--rl-repo`) | `../microduck_rl` | A `microduck_rl` clone: scenes and policy inference |
| `MICRODUCK_POLICIES` | `duck-sim`, `duck film` (`--policies`) | `../microduck/policies` | Directory of ONNX policies (the `microduck` repo's `policies/`) |
| `DUCK_EMOTES` | `duck-sim` (`--emotes`) | `emotes` (under the working directory) | Directory of [emote TOML](emote-toml.md) files |
| `DUCK_SCENES` | `duck-sim` | the packaged `scenes/`, then the checkout's, then `./scenes` | Where the repo's own scenes (such as `desktop`, and the `ball` scene for a clone without one) are found |
| `DUCK_VOICE_BANK` | `duck-sim`, `duck say`, `duck chirp`, `duck film` (`--voice-bank`); `duck-mcp` tools when no `voice_bank` is passed | none | Directory of voice-bank WAVs for the nonverbal calls |
| `MICRODUCK_SOUNDS_REPO` | `duck film` | the repo containing `--policies` | The `microduck` checkout whose `sounds` crate can render a voice bank when none is given |
| `DUCK_FFMPEG` | `duck film` (`--ffmpeg`) | `ffmpeg` on `PATH` | The ffmpeg binary to encode with |
| `DUCK_TRAIN_HOST` | `duck train`, `duck_train_*` | `duck-4090-wsl` | ssh host alias for the GPU box |
| `DUCK_TRAIN_VIA_WSL` | `duck train`, `duck_train_*` | off | Any value but empty, `0` or `false`: hop into `wsl -d Ubuntu` on a Windows host |
| `DUCK_LEARN_HOME` | `duck learn`, `duck_learn_*` | `~/.microduck/learn` | Where learn jobs keep their local mirror |
| `DUCK_AVATAR_SOCKET` | `duck-avatar` (`--socket`), `duck avatar`, `avatar_*` tools | `~/.microduck/avatar.sock` | The avatar daemon's socket |
| `DUCK_AVATAR_BODY` | `duck-avatar` (`--body`) | `sim` | Which body the daemon opens |
| `DUCK_HF_TOKEN`, `HF_TOKEN` | the [untethered robot body](../avatar/robot-remote.md) | none | A Hugging Face token of the duck owner's account; `DUCK_HF_TOKEN` is read first. Never logged or stored |
| `DUCK_RECEIVER_URL` | the untethered robot body | `lan` | Where the robot sends its camera when the spec has no `video=`: `lan`, `off`, or a tunnel's `wss://` base URL |
| `DUCK_RECEIVER_LISTEN` | the untethered robot body | `0.0.0.0`, any free port | `HOST:PORT` the frame receiver binds when the spec has no `listen=` |
| `REACHY_CENTRAL_URL` | the untethered robot body | Pollen's rendezvous | Another rendezvous, as upstream's own clients read it |
| `DUCK_MIND_CONFIG` | `duck-mind`, `duck mind` | `~/.microduck/mind.toml` | The mind's settings |
| `DUCK_MIND_CLAUDE` | `duck-mind` | `claude` on `PATH` | The Claude Code binary a turn runs |
| `DUCK_AVATAR_LEASE`, `DUCK_AVATAR_SEQ` | the `avatar_*` tools | none | Set by `duck-mind` for a turn's MCP server: act under the mind's lease from its event cursor |
| `DUCK_WHISPER_MODEL` | `duck-avatar --transcribe` | `base.en` | faster-whisper model for speech-to-text |
| `GEMINI_API_KEY` | `duck_review_rollout` | none | Required for [clip judging](../guides/judging.md) |

## Fixed paths (not configurable by environment)

| Path | Used for |
|---|---|
| `/tmp/duck-pet.sock` | The [desktop pet](../guides/desktop-pet.md)'s own sim socket, kept apart from the dev sim's |
| port `8410` | The pet's AX page (the dev sim's defaults to `8400`, `duck-sim --web`) |
| `~/.microduck/pet/` | The pet launcher's pidfiles and logs |
| `~/.microduck/avatar/` | The avatar daemon's journal (`journal.jsonl`) and saved frames |
| `~/.microduck/mind/` | duck-mind's journal, memory, status and pidfile |
| `<tmp>/microduck-frames` | Camera frames (`duck-sim --frames-dir` changes it) |
