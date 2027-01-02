"""Workspace upload staging must commit only complete files and account for committed bytes."""

from __future__ import annotations

import asyncio
import io
import os
import tarfile
import threading
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, UploadFile

from tldw_Server_API.app.api.v1.endpoints.sandbox import upload_files
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Sandbox import default_service

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("kind", ["plain", "zip", "tar"])]


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Use the real workspace lock and a private, prepopulated target."""
    orch = default_service.sandbox_service._orch
    monkeypatch.setattr(orch, "get_session_owner", lambda _: "1")
    monkeypatch.setattr(orch, "get_session_workspace_path", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setenv("SANDBOX_WORKSPACE_CAP_MB", "1")
    target = tmp_path / "state.bin"
    target.write_bytes(b"previous")
    return target


def _upload(kind: str, data: bytes) -> UploadFile:
    """Package identical input as a plain file or single-member archive."""
    buffer = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("state.bin", data)
    elif kind == "tar":
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            member = tarfile.TarInfo("state.bin")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    else:
        return UploadFile(filename="state.bin", file=io.BytesIO(data))
    buffer.seek(0)
    return UploadFile(filename=f"archive.{kind}", file=buffer)


async def _submit(kind: str, data: bytes, audit: AsyncMock):
    return await upload_files(
        request=None,
        session_id="session-short-write",
        files=[_upload(kind, data)],
        current_user=User(id=1, username="user", is_active=True, is_admin=False),
        audit_service=audit,
    )


async def test_short_writes_replace_exactly_at_quota(
    kind: str, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multi-chunk replacement fits exactly after subtracting the previous file."""
    payload = bytes(range(256)) * 4096
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:4093]))
    audit = AsyncMock()
    result = await _submit(kind, payload, audit)
    assert workspace.read_bytes() == payload
    assert (result.file_count, result.bytes_received) == (1, len(payload))
    assert audit.log_event.await_args.kwargs["metadata"] == {"bytes_received": len(payload), "file_count": 1}

    with pytest.raises(HTTPException) as failure:
        await _submit(kind, payload + b"!", audit)
    assert failure.value.status_code == 413
    assert workspace.read_bytes() == payload
    assert not list(workspace.parent.glob("*.upload"))


@pytest.mark.parametrize("failure", ["stalled", "error"])
async def test_failed_short_write_keeps_prior_target(
    kind: str, workspace: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A failed continuation cannot publish the prefix or credit the original length."""
    write = os.write

    def partial(fd: int, data: bytes) -> int:
        if bytes(data) == b"abcdefgh":
            return write(fd, data[:2])
        if bytes(data) == b"cdefgh":
            if failure == "error":
                raise OSError("disk full")
            return 0
        return write(fd, data)

    monkeypatch.setattr(os, "write", partial)
    audit = AsyncMock()
    result = await _submit(kind, b"abcdefgh", audit)
    assert workspace.read_bytes() == b"previous"
    assert not list(workspace.parent.glob("*.upload"))
    assert (result.file_count, result.bytes_received) == (0, 0)
    assert audit.log_event.await_args.kwargs["metadata"] == {"bytes_received": 0, "file_count": 0}


async def test_cancellation_during_write_discards_staged_prefix(
    kind: str, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The active writer must finish before its descriptor or archive member closes."""
    write = os.write
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()

    def paused(fd: int, data: bytes) -> int:
        if bytes(data) != b"abcdefgh":
            return write(fd, data)
        count = write(fd, data[:2])
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release writer")
        finished.set()
        return count

    monkeypatch.setattr(os, "write", paused)
    audit = AsyncMock()
    task = asyncio.create_task(_submit(kind, b"abcdefgh", audit))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.05)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not done, "cancellation must not release the workspace while the writer still owns its descriptor"
    assert finished.is_set()
    assert workspace.read_bytes() == b"previous"
    assert not list(workspace.parent.glob("*.upload"))
    audit.log_event.assert_not_awaited()
