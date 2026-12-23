"""Avatar: one interface for inhabiting Microduck, simulated or real.

    contract.py  - the Body protocol and the types every layer speaks
    bodies/      - DuckSimBody (the CPU MuJoCo sim) and RobotdBody (the robot)
    media.py     - Ear (audio in) and Speaker (audio out) on the host side
    session.py   - the lease, safety envelope and event journal
    daemon.py    - `duck-avatar`: the long-running process agents attach to
"""

from .contract import (
                       CONTRACT_VERSION,
                       Body,
                       BodyError,
                       BodyState,
                       Channel,
                       Frame,
                       Heard,
                       HeardKind,
                       Unsupported,
)

__all__ = ["CONTRACT_VERSION", "Body", "BodyError", "BodyState", "Channel",
           "Frame", "Heard", "HeardKind", "Unsupported"]
