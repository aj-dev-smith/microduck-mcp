"""The simulated duck: the CPU MuJoCo harness and its control plane.

    server.py      `duck-sim` — the sim daemon: physics, policy, the machine
                   and emote clocks, the desktop-pet scene, and the
                   Unix-socket intents
    model.py       building the MuJoCo model: scenes (microduck_rl's and the
                   templates in scenes/), the mocap beak, infer_policy import
    referee.py     goal-line geometry and the scoreboard (pitch scene only)
    perception.py  "fake mediad": the head-camera ball and goal detectors —
                   pure pixels + pinhole geometry, never the scene
    client.py      `request()` — one JSON intent over that socket, and the
                   default socket path every caller agrees on
    webui.py       the daemon's HTTP side: the AX debug page and the desktop
                   pet's frame/state/touch endpoints (started by `--web`)
"""
