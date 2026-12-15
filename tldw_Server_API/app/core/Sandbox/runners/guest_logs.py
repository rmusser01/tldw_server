"""Shared bounded guest log transport for Lima and Firecracker."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

from loguru import logger

from ..streams import RunStreamHub

_OWNER_EXEC_ONLY_FILE_MODE = stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR
_DEFAULT_LIMIT = 10 * 1024 * 1024


def guest_log_limit() -> int:
    """Use the existing positive Lima limit for both Linux guest runners."""
    try:
        limit = int(os.getenv("SANDBOX_MAX_LOG_BYTES", str(_DEFAULT_LIMIT)))
    except ValueError:
        return _DEFAULT_LIMIT
    return limit if limit > 0 else _DEFAULT_LIMIT


def write_entry_script(workspace: str, command: list[str]) -> None:
    """Write the entry script that will run inside the VM."""
    import shlex

    log_path = "/workspace/run.log"
    status_path = "/workspace/.sandbox_status.json"
    user_cmd = " ".join(shlex.quote(x) for x in command)
    stored_log_bytes = guest_log_limit() + 1

    script = f"""#!/bin/sh
set -e
if [ -f /workspace/.env ]; then
  . /workspace/.env
fi
start_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
start_ms=$(date +%s%3N 2>/dev/null || date +%s)
# Retain one extra byte so the host can report truncation; drain the rest.
log_dir=$(mktemp -d)
log_pipe="$log_dir/output"
mkfifo "$log_pipe"
{{ head -c {stored_log_bytes}; cat >/dev/null; }} < "$log_pipe" > {log_path} &
log_pid=$!
set +e
/bin/sh -lc {shlex.quote(user_cmd)} > "$log_pipe" 2>&1
exit_code=$?
wait "$log_pid"
rm -rf "$log_dir"
set -e
end_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
end_ms=$(date +%s%3N 2>/dev/null || date +%s)
duration_ms=$((end_ms - start_ms))
cat > {status_path} <<EOF_STATUS
{{"exit_code": $exit_code, "reason": "exit", "duration_ms": $duration_ms, "timestamp": "$end_ts"}}
EOF_STATUS
sync {status_path} 2>/dev/null || true
exit $exit_code
"""
    entry = Path(workspace) / "entry.sh"
    entry.write_text(script, encoding="utf-8")
    os.chmod(entry, _OWNER_EXEC_ONLY_FILE_MODE)


def tail_guest_log(hub: RunStreamHub, run_id: str, log_path: str, stop_flag: dict[str, bool]) -> None:
    """Publish one bounded cursor through the last bytes written before stop."""
    limit = guest_log_limit()
    remaining = limit + 1
    try:
        while True:
            stopped = stop_flag.get("stop", False)
            try:
                handle = open(log_path, "rb")
                break
            except FileNotFoundError:
                if stopped:
                    return
                time.sleep(0.05)
        with handle:
            while remaining:
                stopped = stop_flag.get("stop", False)
                chunk = handle.read(min(64 * 1024, remaining))
                if chunk:
                    hub.publish_stdout(run_id, chunk, limit)
                    remaining -= len(chunk)
                elif stopped:
                    return
                else:
                    time.sleep(0.05)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Guest log reader stopped for run {}: {}", run_id, exc)
