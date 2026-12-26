"""Regression tests for OCR managed process lifecycle and CLI cleanup fixes (TASK-17894 / #4833, #4826)."""

from __future__ import annotations

import os
import signal
import subprocess  # nosec B404 - testing managed subprocess cleanup
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from typing import Any, Literal, cast

import psutil
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import _process_cleanup as cleanup
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import cli, managed_processes

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    managed_processes.reset_managed_process_registry()
    yield
    managed_processes.reset_managed_process_registry()


class _FakeProc:
    def __init__(self, *, pid: int = 99999) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = 0
        self.killed = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated += 1
        self.returncode = 0

    def kill(self) -> None:
        self.killed += 1
        self.returncode = -9


def test_cleanup_record_keeps_handle_visible_to_shutdown_and_never_reinserts_post_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4833: _cleanup_record keeps record registered until stop_children completes."""
    proc = _FakeProc()
    managed_processes.register_managed_process("llamacpp", proc)
    record = managed_processes._registry.records["llamacpp"]

    entered = threading.Event()
    release = threading.Event()
    shutdown_saw_record: list[bool] = []

    real_stop = managed_processes.stop_children

    def gated_stop(children: list[cleanup.OwnedChild], timeout: float) -> list[cleanup.OwnedChild]:
        if len(children) == 1 and children[0] is record.child and not entered.is_set():
            entered.set()
            release.wait(timeout=5.0)
            # Simulate timeout on _cleanup_record's side after shutdown has already cleared it.
            return list(children)
        shutdown_saw_record.append(any(c.process is proc for c in children))
        return real_stop(children, timeout)

    monkeypatch.setattr(managed_processes, "stop_children", gated_stop)

    cleanup_result: list[bool] = []
    t = threading.Thread(target=lambda: cleanup_result.append(managed_processes.cleanup_managed_process("llamacpp")))
    t.start()
    try:
        assert entered.wait(timeout=2.0)

        # Record is still visible to shutdown_managed_processes while _cleanup_record is stopping it.
        assert "llamacpp" in managed_processes._registry.records
        assert managed_processes.shutdown_managed_processes(timeout=1.0) is True
        assert shutdown_saw_record == [True]
        assert "llamacpp" not in managed_processes._registry.records
    finally:
        release.set()
        t.join(timeout=2.0)
    assert not t.is_alive()
    assert cleanup_result == [False]
    # Must NOT re-insert the timed-out record post-shutdown.
    assert "llamacpp" not in managed_processes._registry.records


def test_concurrent_shutdown_waits_for_inflight_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    """#4833: concurrent shutdown_managed_processes waits on Condition instead of returning False immediately."""
    proc = _FakeProc()
    managed_processes.register_managed_process("chatllm", proc)

    in_stop = threading.Event()
    allow_finish = threading.Event()
    real_stop = managed_processes.stop_children

    def slow_stop(children: list[cleanup.OwnedChild], timeout: float) -> list[cleanup.OwnedChild]:
        in_stop.set()
        allow_finish.wait(timeout=5.0)
        return real_stop(children, timeout)

    monkeypatch.setattr(managed_processes, "stop_children", slow_stop)

    results: dict[str, bool] = {}
    t1 = threading.Thread(
        target=lambda: results.__setitem__("first", managed_processes.shutdown_managed_processes(timeout=2.0))
    )
    waiter_done = threading.Event()

    def second_caller() -> None:
        results["second"] = managed_processes.shutdown_managed_processes(timeout=2.0)
        waiter_done.set()

    t2 = threading.Thread(target=second_caller)
    t1.start()
    try:
        assert in_stop.wait(timeout=2.0)
        t2.start()

        # Second caller must still be waiting while first drain is in flight.
        assert not waiter_done.wait(timeout=0.05)
    finally:
        allow_finish.set()
        t1.join(timeout=2.0)
        if t2.ident is not None:
            t2.join(timeout=2.0)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert results == {"first": True, "second": True}
    assert proc.returncode == 0


def test_concurrent_shutdown_waiter_drains_remaining_records_if_first_drain_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4833: waiter with remaining budget retries drain when an earlier short drain failed."""
    proc = _FakeProc()
    managed_processes.register_managed_process("llamacpp", proc)

    in_first_stop = threading.Event()
    allow_first_finish = threading.Event()
    call_count = 0
    real_stop = managed_processes.stop_children

    def fail_then_succeed(children: list[cleanup.OwnedChild], timeout: float) -> list[cleanup.OwnedChild]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            in_first_stop.set()
            allow_first_finish.wait(timeout=5.0)
            return list(children)
        return real_stop(children, timeout)

    monkeypatch.setattr(managed_processes, "stop_children", fail_then_succeed)

    results: dict[str, bool] = {}
    t1 = threading.Thread(
        target=lambda: results.__setitem__("first", managed_processes.shutdown_managed_processes(timeout=0.05))
    )
    t2 = threading.Thread(
        target=lambda: results.__setitem__("second", managed_processes.shutdown_managed_processes(timeout=2.0))
    )
    t1.start()
    try:
        assert in_first_stop.wait(timeout=2.0)
        t2.start()
        # Give t2 a moment to block on the condition before releasing t1.
        threading.Event().wait(0.03)
    finally:
        allow_first_finish.set()
        t1.join(timeout=2.0)
        if t2.ident is not None:
            t2.join(timeout=2.0)
    assert not t1.is_alive()
    assert not t2.is_alive()
    assert results == {"first": False, "second": True}
    assert proc.returncode == 0
    assert call_count == 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group ownership")
def test_owned_group_preserved_when_fast_launcher_zombies_before_inspection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4833: OwnedChild retains POSIX pgroup even if getsid/getpgid raises ProcessLookupError on a zombied launcher."""
    proc = subprocess.Popen(  # nosec B603 - fixed Python fixture
        [sys.executable, "-I", "-c", "import time; time.sleep(10)"],
        start_new_session=True,
    )
    try:
        monkeypatch.setattr(os, "getsid", lambda _pid: (_ for _ in ()).throw(ProcessLookupError()))
        monkeypatch.setattr(os, "getpgid", lambda _pid: (_ for _ in ()).throw(ProcessLookupError()))

        # Isolated session path (used by start_managed_process) preserves group directly.
        owned_isolated = cleanup.OwnedChild(proc, isolated_session=True)
        assert owned_isolated.group == proc.pid

        # Non-flagged register path verifies pgroup existence via killpg(pid, 0).
        owned_detected = cleanup.OwnedChild(proc, isolated_session=False)
        assert owned_detected.group == proc.pid
    finally:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=3)


@pytest.mark.skipif(os.name != "posix", reason="POSIX getpgid PID reuse check")
def test_group_present_handles_permission_error_and_concurrent_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4833: PermissionError from getpgid and concurrent self.group clear do not crash stop_children."""
    reused = _FakeProc(pid=42424)
    reused.returncode = 0
    child = cleanup.OwnedChild(reused)
    child.group = 42424

    other = _FakeProc(pid=42425)
    other_child = cleanup.OwnedChild(other)

    monkeypatch.setattr(os, "getpgid", lambda _pid: (_ for _ in ()).throw(PermissionError("not owned")))

    remaining = cleanup.stop_children([child, other_child], timeout=0.2)
    assert remaining == []
    assert child.group is None
    assert other.returncode == 0

    # Concurrent clear between reading self.group and calling os.killpg must not pass None.
    raced = _FakeProc(pid=42426)
    raced_child = cleanup.OwnedChild(raced)
    raced_child.group = 42426
    seen_groups: list[int] = []

    def fake_killpg(pgid: int, _sig: int) -> None:
        assert isinstance(pgid, int)
        seen_groups.append(pgid)
        raced_child.group = None
        raise ProcessLookupError()

    monkeypatch.setattr(os, "killpg", fake_killpg)
    assert raced_child._group_present() is False
    assert seen_groups == [42426]


@pytest.mark.parametrize(
    ("exc_factory", "expected_exc"),
    [
        (lambda: KeyboardInterrupt(), KeyboardInterrupt),
        (lambda: UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"), UnicodeDecodeError),
        (lambda: OSError("pipe broken"), OSError),
    ],
)
def test_run_ocr_command_kills_process_on_non_timeout_base_exception(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Callable[[], BaseException],
    expected_exc: type[BaseException],
) -> None:
    """#4826: run_ocr_command kills child tree on KeyboardInterrupt and UnicodeDecodeError, not only TimeoutExpired."""
    killed: list[object] = []

    class _BoomPopen:
        returncode = None
        pid = 12345

        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def communicate(self, *, timeout: float) -> tuple[str, str]:
            raise exc_factory()

        def __enter__(self) -> _BoomPopen:
            return self

        def __exit__(self, *_a: object) -> Literal[False]:
            return False

    monkeypatch.setattr(subprocess, "Popen", _BoomPopen)
    monkeypatch.setattr(cli, "_kill_command", killed.append)

    with pytest.raises(expected_exc):
        cli.run_ocr_command(["fake-ocr"], timeout=1.0)
    assert len(killed) == 1


def test_kill_command_suppresses_oserror_and_psutil_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4826: _kill_command suppresses OSError and psutil.Error so bounded timeouts never crash."""

    class _StubProc:
        pid = 54321
        returncode: int | None = None

        def __init__(self) -> None:
            self.kill_calls = 0

        def kill(self) -> None:
            self.kill_calls += 1
            raise PermissionError("access denied")

    proc = _StubProc()

    # POSIX path: PermissionError on killpg falls back to process.kill() and suppresses OSError.
    monkeypatch.setattr(cli.os, "name", "posix")
    monkeypatch.setattr(
        cli.os,
        "killpg",
        lambda _pid, _sig: (_ for _ in ()).throw(PermissionError("eperm")),
        raising=False,
    )
    cli._kill_command(cast(Any, proc))
    assert proc.kill_calls == 1

    # Non-POSIX path 1: psutil.AccessDenied during children() plus OSError on process.kill().
    proc_win = _StubProc()
    monkeypatch.setattr(cli.os, "name", "nt")

    class _BadPsutilProc:
        def __init__(self, _pid: int) -> None:
            pass

        def children(self, *, recursive: bool = True) -> list[object]:
            raise psutil.AccessDenied(pid=54321)

    monkeypatch.setattr(psutil, "Process", _BadPsutilProc)
    cli._kill_command(cast(Any, proc_win))
    assert proc_win.kill_calls == 1

    # Non-POSIX path 2: first child.kill() raises AccessDenied, second child still gets killed.
    proc_win2 = _StubProc()
    second_child_killed = 0

    class _DeniedChild:
        def kill(self) -> None:
            raise psutil.AccessDenied(pid=54322)

    class _GoodChild:
        def kill(self) -> None:
            nonlocal second_child_killed
            second_child_killed += 1

    class _MixedPsutilProc:
        def __init__(self, _pid: int) -> None:
            pass

        def children(self, *, recursive: bool = True) -> list[object]:
            return [_DeniedChild(), _GoodChild()]

    monkeypatch.setattr(psutil, "Process", _MixedPsutilProc)
    cli._kill_command(cast(Any, proc_win2))
    assert second_child_killed == 1
    assert proc_win2.kill_calls == 1
