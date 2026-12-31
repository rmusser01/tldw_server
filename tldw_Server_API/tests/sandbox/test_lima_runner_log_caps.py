from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import tldw_Server_API.app.core.Sandbox.runners.firecracker_runner as firecracker
import tldw_Server_API.app.core.Sandbox.runners.lima_runner as lima_module
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners.guest_entry import STATUS_FILE, read_guest_exit_code
from tldw_Server_API.app.core.Sandbox.runners.guest_logs import tail_guest_log
from tldw_Server_API.app.core.Sandbox.runners.lima_runner import LimaRunner
from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub


def test_lima_tail_reads_newline_free_output_in_bounded_chunks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    log_path = tmp_path / "run.log"
    count = 3 * 1024 * 1024
    log_path.write_bytes(b"a" * count)
    state = {"stop": False}
    chunks: list[int] = []

    def publish(run_id: str, data: bytes, cap: int) -> None:
        del run_id, cap
        chunks.append(len(data))
        if sum(chunks) >= count:
            state["stop"] = True

    monkeypatch.setattr(lima_module, "get_hub", lambda: SimpleNamespace(publish_stdout=publish))
    LimaRunner._tail_log("long-lima-log", str(log_path), state)

    assert sum(chunks) == count
    assert max(chunks) <= 64 * 1024


@pytest.mark.parametrize("write_entry", [LimaRunner._write_entry_script, firecracker._write_entry_script])
def test_guest_entry_script_bounds_stored_output_and_preserves_failure(
    write_entry: Callable[[str, list[str]], None], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SANDBOX_MAX_LOG_BYTES", "5")
    marker = tmp_path / STATUS_FILE
    marker.write_text("stale", encoding="utf-8")
    write_entry(str(tmp_path), ["/bin/sh", "-c", "head -c 1048576 /dev/zero; head -c 1048576 /dev/zero >&2; exit 7"])
    assert not marker.exists()  # nosec B101 -- Pytest checks removal of stale status.
    entry = tmp_path / "entry.sh"
    script = entry.read_text().replace("/workspace", str(tmp_path))
    entry.write_text(script)

    result = subprocess.run(["/bin/sh", str(entry)], capture_output=True, timeout=10)

    assert result.returncode == 7
    assert read_guest_exit_code(marker) == 7
    # The extra byte records truncation without retaining further guest output.
    assert (tmp_path / "run.log").stat().st_size == 6


@pytest.mark.parametrize("timeout", [False, True])
def test_lima_real_run_drains_before_cleanup(
    timeout: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SANDBOX_MAX_LOG_BYTES", "5")
    monkeypatch.setenv("TLDW_SANDBOX_LIMA_VERSION", "0.0-test")

    run_dir = tmp_path / "lima-run"
    run_dir.mkdir()
    workspace = run_dir / "workspace"

    monkeypatch.setattr(lima_module.tempfile, "mkdtemp", lambda prefix: str(run_dir))

    def _fake_run(args: list[str], **kwargs: object) -> SimpleNamespace:
        del kwargs
        if args[:2] == ["limactl", "shell"]:
            (workspace / "run.log").write_bytes(b"abcdef")
            if timeout:
                raise subprocess.TimeoutExpired(args, 5)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lima_module.subprocess, "run", _fake_run)

    status = LimaRunner()._run_real(
        f"run-lima-log-cap-{timeout}",
        RunSpec(
            session_id=None,
            runtime=RuntimeType.lima,
            base_image="ubuntu-24.04",
            command=["/bin/echo", "ok"],
            network_policy="deny_all",
            timeout_sec=5,
        ),
    )

    assert status.phase == (RunPhase.timed_out if timeout else RunPhase.completed)
    assert not run_dir.exists()
    assert status.resource_usage["log_bytes"] == 5
    assert status.resource_usage["log_limit_bytes"] == 5
    assert status.resource_usage["log_truncated"] == 1


@pytest.mark.parametrize("runner", [lima_module, firecracker])
def test_guest_final_drain_uses_live_cursor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner: object) -> None:
    """A final write before stop must follow the live prefix exactly once."""
    log = tmp_path / "run.log"
    log.write_bytes(b"prefix")
    chunks: list[bytes] = []
    state = {"stop": False}

    def publish(run_id: str, data: bytes, cap: int) -> None:
        chunks.append(data)
        if len(chunks) == 1:
            with log.open("ab") as handle:
                handle.write(b"x" * 200000)
            state["stop"] = True

    monkeypatch.setattr(runner, "get_hub", lambda: SimpleNamespace(publish_stdout=publish))
    tail = LimaRunner._tail_log if runner is lima_module else firecracker._tail_log
    tail("guest-drain", str(log), state)
    assert b"".join(chunks) == log.read_bytes()
    assert max(map(len, chunks)) <= 64 * 1024


def test_guest_log_tail_rejects_symlink_without_publishing_host_file(tmp_path: Path) -> None:
    secret = tmp_path / "host-secret.txt"
    secret.write_bytes(b"top-secret-host-data")
    link = tmp_path / "run.log"
    link.symlink_to(secret)
    hub = RunStreamHub()
    tail_guest_log(hub, "guest-symlink", str(link), {"stop": False})
    assert hub.get_log_bytes("guest-symlink") == 0
    assert hub.get_buffer_snapshot("guest-symlink") == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo unavailable on this platform")
def test_guest_log_tail_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "run.log"
    os.mkfifo(fifo)
    hub = RunStreamHub()
    tail_guest_log(hub, "guest-fifo", str(fifo), {"stop": False})
    assert hub.get_log_bytes("guest-fifo") == 0
    assert hub.get_buffer_snapshot("guest-fifo") == []
