"""POSIX guest command and environment serialization for Lima and Firecracker."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def validate_env_names(env: dict[str, str]) -> None:
    for key in env:
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")


def guest_env(env: dict[str, str]) -> dict[str, str]:
    """Keep one line per variable in both the export file and Lima config."""
    validate_env_names(env)
    return {key: str(value).replace("\n", " ") for key, value in env.items()}


def write_env_file(workspace: str, env: dict[str, str]) -> None:
    if not env:
        return
    exports = (f"export {key}={shlex.quote(value)}\n" for key, value in guest_env(env).items())
    Path(workspace, ".env").write_text("".join(exports), encoding="utf-8")


def guest_command(command: list[str]) -> str:
    # Load exports after login, in the child shell, so wrapper variables stay separate.
    # The shell consumes entry.sh as $0 and passes the original argv through "$@".
    script = 'if [ -f /workspace/.env ]; then . /workspace/.env || exit $?; fi\n"$@"'
    return shlex.join(["/bin/sh", "-lc", script, "entry.sh", *command])
