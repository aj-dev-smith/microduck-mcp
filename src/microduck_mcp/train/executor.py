"""Where a box script runs: one interface for the GPU box and its stand-ins.

The learn job (learn.py) never talks to ssh directly. Everything it does on
the box is one of two things, and both go through an Executor:

    run(script)          a bash script on stdin; (exit code, stdout+stderr)
    fetch(remote, local) one file off the box, written locally

`SshExecutor` is the real thing and is a thin coat over train.run_script —
same `bash -l -s` on stdin, same brace-wrapping, same "could not reach the
box" errors — so a learn job and a `duck train` run reach the box in exactly
one way. `LocalExecutor` runs the same scripts with bash on THIS machine
against a HOME of your choosing: the tests point it at a fake box (a stub
microduck_rl, `uv` and `tmux` in a temp dir) and the whole pipeline runs end
to end without a GPU, a network or a second machine.

## Why fetch rides the script channel

A file comes back as base64 between two marker lines on the script's own
stdout, not over scp. scp would need a second route to get right: through
the PowerShell fallback (DUCK_TRAIN_VIA_WSL) it lands on the Windows side of
the box, not in the WSL home the runs live in, and `~` in a remote scp path
means different things to the legacy and SFTP protocols. The script channel
already works on both routes, already expands `~` the one way bash does, and
the files a job pulls back (an ONNX, a metrics table, a bench report, a
clip) are kilobytes to a few megabytes. FETCH_MAX_BYTES keeps a mistake —
pointing it at a checkpoint directory's worth of video — from hanging a call.
"""

import base64
import os
import re
import shlex
import subprocess

from . import train

# Rendered evaluation clips are the largest thing a job pulls back (a few
# MB at 960x720); 64 MB is an order of magnitude of headroom and still a
# fast failure for the file nobody meant to fetch.
FETCH_MAX_BYTES = 64 * 1024 * 1024

# Base64 of 64 MB over ssh is a few seconds on a LAN and a minute on a slow
# link; the default ssh timeout (30 s) is for launching things, not this.
FETCH_TIMEOUT_S = 180.0

_B64 = re.compile(r"^=== b64 (\d+)\n(.*?)\n=== end$", re.M | re.S)


class ExecutorError(train.TrainError):
    """The box answered, but not with the file or result asked for."""


def fetch_script(remote_path: str) -> str:
    """Shell that prints one file as base64 between marker lines.

    `remote_path` is embedded unquoted ONLY up to a leading `~/` so bash can
    expand it; the rest is shell-quoted, so a path is never a command.
    """
    path = quote_remote(remote_path)
    return (
        f"P={path}\n"
        f"if [ ! -f \"$P\" ]; then echo \"=== missing $P\"; exit 4; fi\n"
        f"N=$(wc -c < \"$P\" | tr -d ' ')\n"
        f"if [ \"$N\" -gt {FETCH_MAX_BYTES} ]; then "
        f"echo \"=== too-big $N\"; exit 5; fi\n"
        f"echo \"=== b64 $N\"\n"
        f"base64 < \"$P\" | tr -d '\\n'\n"
        f"echo\n"
        f"echo '=== end'\n"
    )


def quote_remote(path: str) -> str:
    """`~/a b/c` -> `~/'a b/c'`: tilde left for bash, the rest quoted once."""
    if path == "~":
        return "~"
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    return shlex.quote(path)


def decode_fetch(text: str, remote_path: str) -> bytes:
    """The fetch script's stdout -> the file's bytes, length-checked."""
    m = _B64.search(text)
    if not m:
        if "=== missing" in text:
            raise ExecutorError(f"no file at {remote_path} on the box")
        if "=== too-big" in text:
            raise ExecutorError(f"{remote_path} is over "
                                f"{FETCH_MAX_BYTES // (1024 * 1024)} MB — "
                                f"not fetching it")
        raise ExecutorError(f"fetch of {remote_path} returned no data: "
                            f"{text.strip()[:300]}")
    want = int(m.group(1))
    data = base64.b64decode(re.sub(r"\s+", "", m.group(2)))
    if len(data) != want:
        raise ExecutorError(f"fetch of {remote_path} was truncated "
                            f"({len(data)} of {want} bytes)")
    return data


class Executor:
    """Run box scripts; fetch box files. Subclasses supply `run`."""

    host = "?"

    def run(self, script: str, timeout: float = train.SSH_TIMEOUT_S
            ) -> tuple[int, str]:
        raise NotImplementedError

    def fetch(self, remote_path: str, local_path: str,
              timeout: float = FETCH_TIMEOUT_S) -> str:
        """Copy one file off the box to `local_path`; returns local_path."""
        rc, text = self.run(fetch_script(remote_path), timeout=timeout)
        data = decode_fetch(text, remote_path)
        os.makedirs(os.path.dirname(os.path.abspath(local_path)),
                    exist_ok=True)
        tmp = local_path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, local_path)
        return local_path


class SshExecutor(Executor):
    """The GPU box, over the same ssh route `duck train` uses."""

    def __init__(self, host: str | None = None, via_wsl: bool | None = None):
        self._host = host
        self._via_wsl = via_wsl

    @property
    def host(self) -> str:
        return self._host or train.SSH_HOST

    def run(self, script: str, timeout: float = train.SSH_TIMEOUT_S
            ) -> tuple[int, str]:
        return train.run_script(script, timeout=timeout, host=self._host,
                                via_wsl=self._via_wsl)


class LocalExecutor(Executor):
    """Box scripts run by bash on this machine, under a HOME you choose.

    `bash --noprofile --norc -s`, not the login shell the ssh route uses:
    a login shell sources /etc/profile, which on Debian resets PATH and
    would hide the stub `tmux` a fake box puts in front of the real one.
    The scripts themselves are identical — they name `uv` by absolute path
    and use nothing else a profile would provide.
    """

    def __init__(self, home: str, path_prefix: list[str] | None = None,
                 env: dict | None = None, host: str = "local"):
        self.home = os.path.abspath(home)
        self.host = host
        self.env = dict(os.environ)
        self.env["HOME"] = self.home
        if path_prefix:
            self.env["PATH"] = os.pathsep.join(
                [*path_prefix, self.env.get("PATH", "")])
        if env:
            self.env.update(env)

    def run(self, script: str, timeout: float = train.SSH_TIMEOUT_S
            ) -> tuple[int, str]:
        try:
            p = subprocess.run(["bash", "--noprofile", "--norc", "-s"],
                               input=train.wrap_script(script),
                               capture_output=True, text=True,
                               timeout=timeout, env=self.env, cwd=self.home)
        except subprocess.TimeoutExpired as e:
            raise ExecutorError(f"local box script did not finish within "
                                f"{timeout:.0f}s") from e
        return p.returncode, (p.stdout or "") + (p.stderr or "")
