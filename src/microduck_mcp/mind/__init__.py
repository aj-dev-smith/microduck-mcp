"""duck-mind: Claude living in the duck on its own.

    config.py   MindConfig, from ~/.microduck/mind.toml (every field has a default)
    gate.py     which events are worth waking the model for, and how often
    idle.py     small signs of life between turns, with no model at all
    brain.py    one model turn: Claude Code headless with the avatar tools
    runner.py   the loop: hold the lease, watch, idle, wake, journal
    cli.py      `duck mind start | status | stop` and the `duck-mind` entry point
"""
