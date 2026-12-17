"""Shared POSIX entry script and completion marker for Firecracker and Lima."""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
from datetime import datetime
from pathlib import Path

STATUS_FILE = ".sandbox_status.json"
_MAX_STATUS_BYTES = 1024
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def validate_env_names(env: dict[str, str]) -> None:
    """Reject names that cannot be used for POSIX shell exports."""
    for key in env:
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")


def guest_env(env: dict[str, str]) -> dict[str, str]:
    """Keep one line per variable in both the export file and Lima config."""
    validate_env_names(env)
    return {key: str(value).replace("\n", " ") for key, value in env.items()}


def write_env_file(workspace: str, env: dict[str, str]) -> None:
    """Write quoted exports for the child login shell."""
    if not env:
        return
    exports = (f"export {key}={shlex.quote(value)}\n" for key, value in guest_env(env).items())
    Path(workspace, ".env").write_text("".join(exports), encoding="utf-8")


def guest_command(command: list[str]) -> str:
    """Load exports inside the login shell, separate from the status wrapper."""
    # The shell consumes entry.sh as $0 and passes the original argv through "$@".
    script = 'if [ -f /workspace/.env ]; then . /workspace/.env || exit $?; fi\n"$@"'
    return shlex.join(["/bin/sh", "-lc", script, "entry.sh", *command])


def write_guest_entry(workspace: str, command: list[str], *, stored_log_bytes: int | None = None) -> None:
    """Run the command under a login shell and atomically publish the original exit status."""
    # The host can start polling before the guest boots. Discard any copied marker first.
    (Path(workspace) / STATUS_FILE).unlink(missing_ok=True)
    output = "/workspace/run.log"
    setup = cleanup = ""
    if stored_log_bytes is not None:
        output = '"$log_pipe"'
        setup = f"""log_dir=$(mktemp -d)
log_pipe="$log_dir/output"
mkfifo "$log_pipe"
{{ head -c {stored_log_bytes}; cat >/dev/null; }} < "$log_pipe" > /workspace/run.log &
log_pid=$!
"""
        cleanup = """wait "$log_pid" || true
rm -rf "$log_dir" || true
"""

    script = f"""#!/bin/sh
set -e
now_ms() {{
  # Some date implementations print an unsupported %3N literally.
  value=$(date +%s%3N 2>/dev/null) || value=
  case "$value" in
    ''|*[!0-9]*) date +%s000 ;;
    *) echo "$value" ;;
  esac
}}
start_ms=$(now_ms)
{setup}
exit_code=0
{guest_command(command)} > {output} 2>&1 || exit_code=$?
{cleanup}
end_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
end_ms=$(now_ms)
duration_ms=$((end_ms - start_ms))
[ "$duration_ms" -ge 0 ] || duration_ms=0
status=/workspace/{STATUS_FILE}
tmp=$(mktemp "$status.XXXXXX")
trap 'rm -f "$tmp"' EXIT
cat > "$tmp" <<EOF_STATUS
{{"exit_code": $exit_code, "reason": "exit", "duration_ms": $duration_ms, "timestamp": "$end_ts"}}
EOF_STATUS
mv -f "$tmp" "$status"
trap - EXIT
sync "$status" 2>/dev/null || true
exit "$exit_code"
"""
    entry = Path(workspace) / "entry.sh"
    entry.write_text(script, encoding="utf-8")
    entry.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous markers instead of letting a later exit code override an earlier one."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate guest status field")
    return fields


def read_guest_exit_code(path: Path) -> int:
    """Accept only a complete status from the guest, without coercing values to zero."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("expected a regular guest status file")
        raw = stream.read(_MAX_STATUS_BYTES + 1)
    if len(raw) > _MAX_STATUS_BYTES:
        raise ValueError("oversized guest status")
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(payload, dict) or payload.get("reason") != "exit":
        raise ValueError("invalid guest exit marker")
    code = payload.get("exit_code")
    duration = payload.get("duration_ms")
    if type(code) is not int or not 0 <= code <= 255:
        raise ValueError("invalid guest exit code")
    if type(duration) is not int or duration < 0:
        raise ValueError("invalid guest duration")
    datetime.strptime(payload["timestamp"], "%Y-%m-%dT%H:%M:%SZ")
    return code
