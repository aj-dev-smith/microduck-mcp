"""Talk to `duck-avatar`: one JSON line out, one back, per connection."""

from __future__ import annotations

import json
import socket

from .daemon import DEFAULT_SOCKET


class AvatarUnavailable(RuntimeError):
    pass


def call(req: dict, sock_path: str | None = None, timeout: float = 15.0) -> dict:
    path = sock_path or DEFAULT_SOCKET
    if req.get("cmd") == "observe":
        timeout = max(timeout, float(req.get("wait_s", 0.0)) + 15.0)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(path)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except (FileNotFoundError, ConnectionRefusedError) as e:
        raise AvatarUnavailable(
            f"duck-avatar is not running (socket {path}); start it with "
            "`duck-avatar --body sim` (after duck-sim) or `--body robot+ssh://…`"
        ) from e
    return json.loads(buf.decode())
