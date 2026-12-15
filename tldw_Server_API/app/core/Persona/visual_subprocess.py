"""Bound Persona media tools in a private POSIX process group."""

import os
import shutil
import signal

# The converter needs direct process-group ownership for cancellation and reaping.
import subprocess  # nosec B404
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic

import psutil


class VisualMediaError(ValueError):
    """A user-safe media failure code."""


_LIMIT_AND_EXEC = """
import os
import resource
import sys

file_bytes = int(sys.argv[1])
for kind, cap in (
    (resource.RLIMIT_CPU, 25),
    (resource.RLIMIT_FSIZE, file_bytes),
    (resource.RLIMIT_CORE, 0),
) + (((resource.RLIMIT_AS, 1536 * 1024 * 1024),) if sys.platform.startswith("linux") else ()):
    _, hard = resource.getrlimit(kind)
    cap = min(cap, hard) if hard != resource.RLIM_INFINITY else cap
    resource.setrlimit(kind, (cap, cap))
os.execv(sys.argv[2], sys.argv[2:])
"""


def find_visual_tool(tool: str) -> str | None:
    """Find installed tools on hosts able to enforce conversion limits."""
    if os.name != "posix" or tool not in {"ffmpeg", "ffprobe"}:
        return None
    path = shutil.which(tool)
    return path if path and Path(path).is_absolute() else None


def run_bounded_visual_process(
    tool: str,
    args: list[str],
    *,
    max_file_bytes: int,
    max_stdout_bytes: int = 256 * 1024,
    timeout: float = 35,
    cancelled: Callable[[], bool] = lambda: False,
) -> bytes:
    """Run a server-built command with bounded CPU, address space, time and I/O."""
    executable = find_visual_tool(tool)
    if executable is None:
        raise VisualMediaError(f"{tool}_unavailable")
    if cancelled():
        raise VisualMediaError("conversion_cancelled")
    deadline = monotonic() + timeout
    with TemporaryFile() as stdout:
        # The limit shim runs in the child, avoiding preexec_fn in the threaded worker.
        command = [sys.executable, "-I", "-c", _LIMIT_AND_EXEC, str(max_file_bytes), executable, *args]
        # Only the selected local binary receives server-built arguments.
        with subprocess.Popen(  # nosec B603
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as process:
            try:
                while process.poll() is None:
                    if cancelled():
                        raise VisualMediaError("conversion_cancelled")
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise VisualMediaError("media_tool_timeout")
                    if os.fstat(stdout.fileno()).st_size > max_stdout_bytes:
                        raise VisualMediaError("media_tool_output_limit")
                    # Darwin reserves a large virtual address arena even for tiny processes.
                    # Bound resident memory there, with fixed decoder thread/allocation limits.
                    if sys.platform == "darwin":
                        try:
                            resident = psutil.Process(process.pid).memory_info().rss
                        except psutil.NoSuchProcess:
                            resident = 0
                        if resident > 512 * 1024 * 1024:
                            raise VisualMediaError("media_tool_memory_limit")
                    try:
                        process.wait(timeout=min(0.05, remaining))
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                _stop_visual_process(process)
                raise
            if process.returncode:
                raise VisualMediaError("media_tool_rejected_input")
        if cancelled():
            raise VisualMediaError("conversion_cancelled")
        stdout.seek(0)
        result = stdout.read(max_stdout_bytes + 1)
        if len(result) > max_stdout_bytes:
            raise VisualMediaError("media_tool_output_limit")
        return result


def _stop_visual_process(process: subprocess.Popen) -> None:
    """Terminate and reap the session before returning to its owner."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
    process.wait()
