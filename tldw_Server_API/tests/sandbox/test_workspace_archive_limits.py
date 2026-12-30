"""Archive admission and publication through the workspace upload API."""

from __future__ import annotations

import asyncio
import io
import struct
import tarfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

from tldw_Server_API.app.api.v1.endpoints import sandbox
from tldw_Server_API.app.core.Sandbox import default_service

pytestmark = pytest.mark.asyncio


@pytest.fixture
def upload(monkeypatch, tmp_path: Path):
    """Exercise the real workspace lock and per-file publisher in a local workspace."""
    service = default_service.sandbox_service
    monkeypatch.setattr(sandbox, "_require_session_owner", lambda *args: "1")
    monkeypatch.setattr(service, "get_session_workspace_path", lambda *args: str(tmp_path))
    monkeypatch.setattr(service._orch, "get_session_workspace_path", lambda *args, **kwargs: str(tmp_path))

    async def send(*files: UploadFile):
        return await sandbox.upload_files(
            request=None,
            session_id="workspace-limits",
            files=list(files),
            current_user=SimpleNamespace(id=1),
            audit_service=None,
        )

    return send


def _archive(kind: str, names: list[str], content: bytes = b"") -> UploadFile:
    buffer = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(buffer, "w") as archive:
            for name in names:
                archive.writestr(name, b"" if name.endswith("/") else content)
    else:
        mode = {"tar": "w", "tgz": "w:gz", "tbz2": "w:bz2"}[kind]
        with tarfile.open(fileobj=buffer, mode=mode) as tar:
            for name in names:
                info = tarfile.TarInfo(name)
                if name.endswith("/"):
                    info.type = tarfile.DIRTYPE
                else:
                    info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    buffer.seek(0)
    return UploadFile(filename=f"bundle.{kind}", file=buffer)


@pytest.mark.parametrize("kind", ["zip", "tar", "tgz", "tbz2"])
async def test_member_budget_precedes_publication(upload, tmp_path, monkeypatch, kind):
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "3")
    many = _archive(kind, ["folder/"] + [f"f{i}" for i in range(100)])
    with pytest.raises(HTTPException) as error:
        await upload(many)
    assert (error.value.status_code, error.value.detail) == (413, "archive_entry_limit_exceeded")
    assert not list(tmp_path.iterdir())


async def test_budget_spans_archives_and_preserves_completed_files(upload, monkeypatch, tmp_path):
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "2")
    with pytest.raises(HTTPException) as error:
        await upload(_archive("tgz", ["first"], b"saved"), _archive("zip", ["empty/", "last"]))
    assert error.value.status_code == 413
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"first": b"saved"}


@pytest.mark.parametrize("kind", ["zip", "tar", "tgz"])
async def test_metadata_budget_rejects_long_names_before_publication(upload, tmp_path, monkeypatch, kind):
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_METADATA_BYTES", "2048")
    archive = _archive(kind, ["first", "x" * 4096])
    with pytest.raises(HTTPException) as error:
        await upload(archive)
    assert (error.value.status_code, error.value.detail) == (413, "archive_metadata_limit_exceeded")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("declared", [1, 100])
async def test_zip_checks_directory_count_and_records_before_open(upload, tmp_path, monkeypatch, declared):
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "2")
    archive = _archive("zip", ["one", "two", "three"])
    archive.file.seek(-14, io.SEEK_END)
    archive.file.write(struct.pack("<HH", declared, declared))

    def unexpected(*args, **kwargs):
        pytest.fail("ZipFile should not allocate a rejected central directory")

    monkeypatch.setattr(zipfile, "ZipFile", unexpected)
    with pytest.raises(HTTPException) as error:
        await upload(archive)
    assert error.value.status_code == 413
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["tar", "zip"])
async def test_inspection_is_off_loop_and_success_preserves_overwrite_quota(upload, tmp_path, monkeypatch, kind):
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "2")
    monkeypatch.setenv("SANDBOX_WORKSPACE_CAP_MB", "1")
    (tmp_path / "old").write_bytes(bytes(1024 * 1024))
    loop_thread = threading.get_ident()
    archive = _archive(kind, ["old", "nested/file"], b"new")
    original_read = archive.file.read
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def read(size: int = -1):
        assert threading.get_ident() != loop_thread
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return original_read(size)

    monkeypatch.setattr(archive.file, "read", read)
    task = asyncio.create_task(upload(archive))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        release.set()
        result = await task
    assert (result.file_count, result.bytes_received) == (2, 6)
    assert (tmp_path / "nested/file").read_bytes() == b"new"
    assert (tmp_path / "old").read_bytes() == b"new"


@pytest.mark.parametrize("kind", ["tar", "zip"])
async def test_invalid_archive_returns_error_and_keeps_earlier_upload(upload, tmp_path, kind):
    first = UploadFile(filename="first", file=io.BytesIO(b"saved"))
    broken = UploadFile(filename=f"bad.{kind}", file=io.BytesIO(b"invalid"))
    with pytest.raises(HTTPException) as error:
        await upload(first, broken)
    assert (error.value.status_code, error.value.detail) == (400, "invalid_archive")
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"first": b"saved"}


async def test_zip64_comment_and_exact_metadata_boundary(upload, tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a", b"one")
        archive.writestr("b", b"two")
        archive.comment = b"note"
    # Two 46-byte directory entries, two one-byte names and a four-byte comment.
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_METADATA_BYTES", "97")
    with pytest.raises(HTTPException) as error:
        await upload(UploadFile(filename="notes.zip", file=buffer))
    assert error.value.status_code == 413
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_METADATA_BYTES", "98")
    result = await upload(UploadFile(filename="notes.zip", file=buffer))
    assert (result.file_count, result.bytes_received) == (2, 6)


@pytest.mark.parametrize("kind", ["zip", "tar"])
@pytest.mark.parametrize("stage", ["before-write", "during-write", "during-close"])
@pytest.mark.parametrize("cancellations", [1, 2])
async def test_cancel_waits_for_workspace_worker(upload, tmp_path, monkeypatch, kind, stage, cancellations):
    """Join the writer, discard its unpublished file and leave committed members alone."""
    archive = _archive(kind, ["first", "active", "later"], b"saved")
    if stage != "before-write":
        (tmp_path / "active").write_bytes(b"previous")
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    method = {
        "before-write": "_stream_reader_to_target_sync",
        "during-write": "_write_fd_chunk_sync",
        "during-close": "close",
    }[stage]
    original = getattr(sandbox.os if method == "close" else sandbox, method)
    calls = 0

    def delayed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls != 2:
            return original(*args, **kwargs)
        if stage != "before-write":
            original(*args, **kwargs)
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        if stage == "before-write":
            return original(*args, **kwargs)
        return None

    if method == "close":
        # Only pause descriptor closes in the endpoint, never the event loop.
        monkeypatch.setattr(sandbox, "os", SimpleNamespace(**{**vars(sandbox.os), "close": delayed}))
    else:
        monkeypatch.setattr(sandbox, method, delayed)
    task = asyncio.create_task(upload(archive))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        for _ in range(cancellations):
            task.cancel()
            await asyncio.sleep(0)
        done, _ = await asyncio.wait({task}, timeout=0.25)
        assert not done, "workspace lock released while archive writer was still running"
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    expected = {"first": b"saved"}
    if stage != "before-write":
        expected["active"] = b"previous"
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == expected


async def test_zip64_with_prepended_bytes_checks_real_central_directory(upload, tmp_path, monkeypatch):
    """ZIP64 with prepended data must inspect the real central directory at record[9] - size."""
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "2")
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("a", b"1")
        archive.writestr("b", b"2")
        archive.writestr("c", b"3")
    prepended = io.BytesIO(b"PREPEND_HEADER" * 4 + raw.getvalue())
    with pytest.raises(HTTPException) as error:
        await upload(UploadFile(filename="prepended64.zip", file=prepended))
    assert (error.value.status_code, error.value.detail) == (413, "archive_entry_limit_exceeded")
    assert not list(tmp_path.iterdir())

    # Within the entry budget, the central directory scan at `start` succeeds and extracts all members.
    monkeypatch.setenv("SANDBOX_ARCHIVE_MAX_ENTRIES", "5")
    prepended.seek(0)
    result = await upload(UploadFile(filename="prepended64.zip", file=prepended))
    assert (result.file_count, result.bytes_received) == (3, 3)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a": b"1", "b": b"2", "c": b"3"}


async def test_tar_chained_extension_headers_rejected_as_invalid_archive(upload, tmp_path):
    """Consecutive TAR extension headers beyond the chain bound return 400 instead of RecursionError."""
    buf = io.BytesIO()
    payload = b"x\n"
    for _ in range(20):
        info = tarfile.TarInfo("long")
        info.type = tarfile.GNUTYPE_LONGNAME
        info.size = len(payload)
        buf.write(info.tobuf())
        buf.write(payload.ljust(tarfile.BLOCKSIZE, b"\0"))
    member = tarfile.TarInfo("final.txt")
    member.size = 2
    buf.write(member.tobuf())
    buf.write(b"ok".ljust(tarfile.BLOCKSIZE, b"\0"))
    buf.write(b"\0" * (tarfile.BLOCKSIZE * 2))
    buf.seek(0)
    with pytest.raises(HTTPException) as error:
        await upload(UploadFile(filename="chained.tar", file=buf))
    assert (error.value.status_code, error.value.detail) == (400, "invalid_archive")
    assert not list(tmp_path.iterdir())


async def test_corrupted_bz2_and_encrypted_zip_return_400_invalid_archive(upload, tmp_path):
    """Corrupted bz2 decompression and encrypted ZIP members return 400 invalid_archive."""
    # Corrupted bz2 payload: valid header + corrupted stream
    valid_tbz2 = _archive("tbz2", ["ok.txt"], b"a" * 4096).file.read()
    broken_tbz2 = valid_tbz2[: len(valid_tbz2) // 2] + b"\xff" * 64
    with pytest.raises(HTTPException) as bz_err:
        await upload(UploadFile(filename="corrupt.tbz2", file=io.BytesIO(broken_tbz2)))
    assert (bz_err.value.status_code, bz_err.value.detail) == (400, "invalid_archive")

    # Encrypted ZIP flag (bit 0 in general purpose bit flag) triggers RuntimeError in ZipFile.open()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("secret.txt", b"hello")
    data = bytearray(buf.getvalue())
    # Set encrypted flag bit (0x0001) in local file header (offset 6) and central directory header
    data[6] |= 0x01
    cd_pos = data.find(b"PK\x01\x02")
    assert cd_pos != -1
    data[cd_pos + 8] |= 0x01
    with pytest.raises(HTTPException) as zip_err:
        await upload(UploadFile(filename="encrypted.zip", file=io.BytesIO(bytes(data))))
    assert (zip_err.value.status_code, zip_err.value.detail) == (400, "invalid_archive")
    assert not list(tmp_path.iterdir())
