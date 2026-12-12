"""Body backends. `open_body(spec)` picks one from a short string:

    sim[:/path/to.sock]            the harness sim (duck-sim)
    robot[:/run/robotd.sock]       robotd on the duck itself, or a forwarded socket
    robot+ssh://microduck@host     robotd reached by forwarding its socket over ssh
"""

from __future__ import annotations


def open_body(spec: str, **kw):
    kind, _, rest = spec.partition(":")
    if kind == "sim":
        from .duck_sim import DuckSimBody
        return DuckSimBody(rest or None, **kw)
    if kind == "robot":
        from .robotd import RobotdBody
        return RobotdBody(rest or "/run/robotd.sock", **kw)
    if spec.startswith("robot+ssh://"):
        from .robotd import RobotdBody, ssh_forward
        target = spec[len("robot+ssh://"):]
        local, proc = ssh_forward(target)
        try:
            body = RobotdBody(local, **kw)
        except BaseException:
            proc.terminate()       # never leave a forward running for nobody
            raise
        body.on_close(proc.terminate)
        return body
    raise ValueError(f"unknown body {spec!r} (sim[:sock] | robot[:sock] | robot+ssh://user@host)")
