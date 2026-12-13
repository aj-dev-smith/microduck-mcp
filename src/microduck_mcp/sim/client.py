"""Client for the Microduck sim server's Unix-socket control plane.

`request()` sends one JSON intent and returns the reply; DEFAULT_SOCKET is the
path every caller (the `duck` CLI, the MCP server, the voice, the pet
launcher, avatar bodies) agrees on unless told otherwise. The CLI over it is
microduck_mcp.cli.
"""

import json
import os
import socket
import tempfile

DEFAULT_SOCKET = os.environ.get(
    "DUCK_SIM_SOCKET", os.path.join(tempfile.gettempdir(), "microduck-sim.sock"))


def request(req: dict, sock_path: str = None, timeout: float = 12.0) -> dict:
    sock_path = sock_path or DEFAULT_SOCKET
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode())
