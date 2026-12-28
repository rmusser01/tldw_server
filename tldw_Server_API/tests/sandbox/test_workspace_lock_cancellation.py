"""Cancellation at each stage of an upload must leave the workspace usable."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import UploadFile

from tldw_Server_API.app.api.v1.endpoints import sandbox
from tldw_Server_API.app.core.Sandbox import default_service, service

pytestmark = pytest.mark.asyncio


@pytest.fixture
def svc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> service.SandboxService:
    """Give the real upload path a private workspace and lock directory."""
    monkeypatch.setenv("SANDBOX_ROOT_DIR", str(tmp_path))
    instance = service.SandboxService()
    monkeypatch.setattr(instance._orch, "get_session_owner", lambda sid: 12)
    monkeypatch.setattr(instance._orch, "get_session_workspace_path", lambda sid, **kw: str(tmp_path))
    monkeypatch.setattr(default_service, "sandbox_service", instance)
    return instance


async def _upload(file: UploadFile) -> None:
    await sandbox.upload_files(
        request=None,
        session_id="upload",
        files=[file],
        current_user=SimpleNamespace(id=12, is_admin=False, roles=[]),
        audit_service=None,
    )


async def _probe(svc: service.SandboxService, sid: str) -> str:
    async with svc.async_workspace_operation_lock(sid) as root:
        return root


async def test_cancel_local_waiter_preserves_active_owner_and_future_uploads(
    svc: service.SandboxService, tmp_path: Path
) -> None:
    lock = svc._snapshot_lock("upload")
    with lock:
        waiter = asyncio.create_task(_upload(UploadFile(io.BytesIO(b"pending"), filename="first.txt")))
        await asyncio.sleep(0)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, 2)
        assert lock.locked()
        assert svc._snapshot_lock("upload") is lock
        assert await asyncio.wait_for(_probe(svc, "independent"), 2) == str(tmp_path)
    # A cancelled worker must not take ownership when the original holder leaves.
    assert not lock.locked()
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)
    assert not (tmp_path / "first.txt").exists()


@pytest.mark.parametrize("fallback", [False, True])
async def test_cancel_during_host_acquisition_releases_late_handle(
    svc: service.SandboxService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    if fallback:
        monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_FCNTL", False)
        monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_MSVCRT", False)
    acquired = threading.Event()
    resume = threading.Event()
    released = threading.Event()
    acquire = service._acquire_workspace_file_lock
    release = service._release_workspace_file_lock

    def delayed(path: str) -> tuple[str, object]:
        handle = acquire(path)
        acquired.set()
        if not resume.wait(4):
            release(handle)
            raise TimeoutError("test failed to resume acquisition")
        return handle

    def record_release(handle: tuple[str, object]) -> None:
        release(handle)
        released.set()

    monkeypatch.setattr(service, "_acquire_workspace_file_lock", delayed)
    monkeypatch.setattr(service, "_release_workspace_file_lock", record_release)
    upload = asyncio.create_task(_upload(UploadFile(io.BytesIO(b"pending"), filename="late.txt")))
    try:
        assert await asyncio.to_thread(acquired.wait, 2)
        upload.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(upload, 2)
    finally:
        resume.set()
    assert await asyncio.to_thread(released.wait, 2)
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)
    assert not (tmp_path / "late.txt").exists()


async def test_active_upload_cancellation_and_idle_lock_reclamation(
    svc: service.SandboxService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_FCNTL", False)
    monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_MSVCRT", False)
    entered = asyncio.Event()
    prepared: list[tuple[int, str]] = []
    orig_mkstemp = tempfile.mkstemp

    def record_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        fd, temp_path = orig_mkstemp(*args, **kwargs)
        prepared.append((fd, temp_path))
        return fd, temp_path

    monkeypatch.setattr(tempfile, "mkstemp", record_mkstemp)
    upload = UploadFile(io.BytesIO(b"active"), filename="active.txt")

    async def blocked_read(size: int = -1) -> bytes:
        entered.set()
        await asyncio.Event().wait()
        return b""

    monkeypatch.setattr(upload, "read", blocked_read)
    task = asyncio.create_task(_upload(upload))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(prepared) == 1
    fd, temp_path = prepared[0]
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not Path(temp_path).exists()
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)
    for index in range(10):
        with svc._workspace_operation_lock(str(index)) as root:
            assert root == str(tmp_path)
    assert not svc._snapshot_locks
    assert not any(str(tmp_path) in name for name in service._SANDBOX_WORKSPACE_FALLBACK_LOCKS)


@pytest.mark.parametrize("backend", ["fcntl", "msvcrt"])
@pytest.mark.parametrize("operation", ["acquire", "release"])
async def test_file_lock_errors_close_the_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, operation: str
) -> None:
    """Check failed native calls even when a traceback retains the file object."""
    handle = (tmp_path / "error.lock").open("a+b")

    def lock(fd: int, mode: int, *args: int) -> None:
        assert fd == handle.fileno()
        if mode == (1 if operation == "acquire" else 2):
            raise OSError("fixture lock error")

    monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_FCNTL", backend == "fcntl")
    monkeypatch.setattr(service, "_SANDBOX_SERVICE_HAS_MSVCRT", backend == "msvcrt")
    adapter = SimpleNamespace(LOCK_EX=1, LOCK_UN=2, LK_LOCK=1, LK_UNLCK=2, locking=lock, flock=lock)
    monkeypatch.setattr(service, backend, adapter, raising=False)
    monkeypatch.setattr(service, "open", lambda *a, **kw: handle, raising=False)
    with pytest.raises(OSError, match="fixture lock error"):
        async with service._async_workspace_file_lock(str(tmp_path / "error.lock")):
            assert operation == "release"
    assert handle.closed


async def test_cancel_again_during_unlock_cannot_abandon_the_handle(
    svc: service.SandboxService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entering = asyncio.Event()
    unlocking = threading.Event()
    proceed = threading.Event()
    released = threading.Event()
    release = service._release_workspace_file_lock

    def delayed_release(handle: tuple[str, object]) -> None:
        unlocking.set()
        try:
            proceed.wait(3)
        finally:
            release(handle)
            released.set()

    async def hold() -> None:
        async with svc.async_workspace_operation_lock("upload"):
            entering.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(service, "_release_workspace_file_lock", delayed_release)
    owner = asyncio.create_task(hold())
    await asyncio.wait_for(entering.wait(), 2)
    owner.cancel()
    try:
        assert await asyncio.to_thread(unlocking.wait, 2)
        owner.cancel()
    finally:
        proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(owner, 2)
    assert await asyncio.to_thread(released.wait, 2)
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)


async def test_cancel_during_write_worker_does_not_close_fd_while_in_use(
    svc: service.SandboxService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling while a chunk write is active waits for the write before closing/unlinking."""
    writing = threading.Event()
    resume = threading.Event()
    write_errors: list[BaseException] = []
    prepared: list[tuple[int, str]] = []
    prepared_fds: set[int] = set()
    orig_mkstemp = tempfile.mkstemp
    orig_os_write = os.write

    def record_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        fd, temp_path = orig_mkstemp(*args, **kwargs)
        prepared.append((fd, temp_path))
        prepared_fds.add(fd)
        return fd, temp_path

    def slow_os_write(fd: int, data: bytes) -> int:
        if fd not in prepared_fds:
            return orig_os_write(fd, data)
        writing.set()
        assert resume.wait(4)
        try:
            return orig_os_write(fd, data)
        except BaseException as exc:  # pragma: no cover
            write_errors.append(exc)
            raise

    monkeypatch.setattr(tempfile, "mkstemp", record_mkstemp)
    monkeypatch.setattr(os, "write", slow_os_write)
    upload = UploadFile(io.BytesIO(b"hello-world"), filename="in-flight.txt")
    task = asyncio.create_task(_upload(upload))
    try:
        assert await asyncio.to_thread(writing.wait, 2)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert not write_errors
    assert len(prepared) == 1
    fd, temp_path = prepared[0]
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not Path(temp_path).exists()
    assert not (tmp_path / "in-flight.txt").exists()
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)


async def test_cancel_during_prepare_worker_waits_before_releasing_workspace_lock(
    svc: service.SandboxService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling while prepare_sync creates the temp target waits before unlocking the workspace."""
    preparing = threading.Event()
    resume = threading.Event()
    prepared: list[tuple[int, str]] = []
    orig_mkstemp = tempfile.mkstemp

    def slow_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        preparing.set()
        assert resume.wait(4)
        fd, temp_path = orig_mkstemp(*args, **kwargs)
        prepared.append((fd, temp_path))
        return fd, temp_path

    monkeypatch.setattr(tempfile, "mkstemp", slow_mkstemp)
    upload = UploadFile(io.BytesIO(b"hello-world"), filename="in-flight-prepare.txt")
    task = asyncio.create_task(_upload(upload))
    try:
        assert await asyncio.to_thread(preparing.wait, 2)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert len(prepared) == 1
    fd, temp_path = prepared[0]
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not Path(temp_path).exists()
    assert not (tmp_path / "in-flight-prepare.txt").exists()
    assert await asyncio.wait_for(_probe(svc, "upload"), 2) == str(tmp_path)
