"""Archive files and catalog rows must agree across cancellation and slow storage."""

import asyncio
import errno
import hashlib
import io
import os
import shutil
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, UploadFile

from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as endpoint
from tldw_Server_API.app.core.AuthNZ import database as auth_database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Ingestion_Sources import archive_snapshot, jobs, service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def _archive_bytes(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("alpha.md", text)
    return buffer.getvalue()


@pytest.fixture
async def archive_source(tmp_path, monkeypatch):
    storage = tmp_path / "users"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(storage))
    pool = DatabasePool(get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path}/catalog.db"}))
    await pool.initialize()
    async with pool.transaction() as db:
        await service.ensure_ingestion_sources_schema(db)
        source = await service.create_source(
            db, user_id=1, payload={"source_type": "archive_snapshot", "sink_type": "notes"}
        )
    monkeypatch.setattr(auth_database, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(jobs, "enqueue_ingestion_source_job", lambda **kwargs: {"id": "job"})
    try:
        yield pool, source["id"], storage, scratch
    finally:
        await pool.close()


async def _upload(source_id, payload):
    upload = UploadFile(io.BytesIO(payload), filename="notes.zip")
    return await endpoint.upload_ingestion_source_archive(source_id, upload, SimpleNamespace(id=1))


def _files(root):
    return {path for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("boundary", ["read", "inspection", "insert", "commit"])
async def test_cancelled_upload_preserves_only_committed_artifacts(archive_source, monkeypatch, boundary):
    pool, source_id, storage, scratch = archive_source
    old_bytes = _archive_bytes("previous snapshot")
    await _upload(source_id, old_bytes)
    async with pool.transaction() as db:
        (old_artifact,) = await service.list_source_artifacts(db, source_id=source_id)
    marker = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    upload = UploadFile(io.BytesIO(_archive_bytes("replacement")), filename="notes.zip")

    async def pause(*args, **kwargs):
        marker.set()
        await asyncio.Future()

    if boundary == "read":
        target, attr, replacement = upload, "read", pause
    elif boundary == "inspection":
        inspect_file = endpoint.inspect_archive_candidate_file

        def inspect(**kwargs):
            loop.call_soon_threadsafe(marker.set)
            assert release.wait(5)
            return inspect_file(**kwargs)

        target, attr, replacement = endpoint, "inspect_archive_candidate_file", inspect
    elif boundary == "insert":
        target, attr, replacement = archive_snapshot, "create_source_artifact", pause
    else:
        original_transaction = pool.transaction
        transactions = 0

        @asynccontextmanager
        async def transaction():
            nonlocal transactions
            async with original_transaction() as db:
                yield db
            transactions += 1
            if transactions == 1:
                marker.set()
                await asyncio.to_thread(release.wait, 5)

        target, attr, replacement = pool, "transaction", transaction

    monkeypatch.setattr(target, attr, replacement)

    task = asyncio.create_task(endpoint.upload_ingestion_source_archive(source_id, upload, SimpleNamespace(id=1)))
    try:
        await asyncio.wait_for(marker.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        if boundary == "inspection":
            assert not task.done(), "cleanup returned while the inspector still owned the candidate"
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with pool.transaction() as db:
        artifacts = await service.list_source_artifacts(db, source_id=source_id)
        snapshots = await service.list_source_snapshots(db, source_id=source_id)
    assert len(artifacts) == len(snapshots) == (2 if boundary == "commit" else 1)
    assert Path(old_artifact["storage_path"]).read_bytes() == old_bytes
    assert _files(storage) | _files(scratch) == {Path(row["storage_path"]) for row in artifacts}


@pytest.mark.parametrize(("payload", "status"), [(b"", 400), (b"too long", 413)])
async def test_invalid_upload_closes_before_windows_style_unlink(archive_source, monkeypatch, payload, status):
    _, source_id, storage, scratch = archive_source
    monkeypatch.setenv("INGESTION_SOURCES_ARCHIVE_UPLOAD_MAX_BYTES", "1")
    create_temp = tempfile.NamedTemporaryFile
    handles = {}

    def create(**kwargs):
        handle = create_temp(**kwargs)
        handles[Path(handle.name)] = handle
        return handle

    unlink = Path.unlink

    def windows_unlink(path, *args, **kwargs):
        if path in handles and not handles[path].closed:
            raise PermissionError("file still open")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", create)
    monkeypatch.setattr(Path, "unlink", windows_unlink)
    with pytest.raises(HTTPException) as error:
        await _upload(source_id, payload)
    assert error.value.status_code == status
    assert not (_files(storage) | _files(scratch))


@pytest.mark.parametrize("mode", ["same-device", "cross-device", "copy-failure"])
async def test_archive_io_leaves_event_loop_and_writer_available(archive_source, monkeypatch, mode):
    pool, source_id, storage, scratch = archive_source
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    data = _archive_bytes("staging test")
    started = asyncio.Event()
    release = threading.Event()
    stage_paths = set()
    writes = []
    copies = []
    create_temp = tempfile.NamedTemporaryFile
    replace = os.replace
    copy = shutil.copyfileobj

    def create(**kwargs):
        handle = create_temp(**kwargs)
        stage_paths.add(Path(handle.name))
        write = handle.write

        def write_chunk(chunk):
            writes.append(threading.get_ident())
            return write(chunk)

        handle.write = write_chunk
        return handle

    def maybe_exdev(src, dst):
        if Path(src) in stage_paths and Path(src).suffix == ".zip" and mode != "same-device":
            raise OSError(errno.EXDEV, "different devices")
        return replace(src, dst)

    def slow_copy(src, dst, *args, **kwargs):
        copies.append(threading.get_ident())
        if threading.get_ident() != loop_thread:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        if mode == "copy-failure":
            dst.write(b"partial")
            raise OSError("copy failed")
        return copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", create)
    monkeypatch.setattr(os, "replace", maybe_exdev)
    monkeypatch.setattr(shutil, "copyfileobj", slow_copy)
    task = asyncio.create_task(_upload(source_id, data))
    if mode != "same-device":
        wait_started = asyncio.create_task(started.wait())
        try:
            await asyncio.wait({wait_started, task}, return_when=asyncio.FIRST_COMPLETED, timeout=5)
            if started.is_set():
                async with asyncio.timeout(3):
                    async with pool.transaction() as writer:
                        await service.create_source(
                            writer, user_id=1, payload={"source_type": "archive_snapshot", "sink_type": "notes"}
                        )
        finally:
            release.set()
            wait_started.cancel()
    if mode == "copy-failure":
        with pytest.raises(OSError, match="copy failed"):
            await task
    else:
        assert (await task)["status"] == "queued"
    assert stage_paths and all(path.is_relative_to(storage) for path in stage_paths)
    assert writes and loop_thread not in writes
    assert len(copies) == (0 if mode == "same-device" else 1)
    assert loop_thread not in copies
    async with pool.transaction() as db:
        artifacts = await service.list_source_artifacts(db, source_id=source_id)
    if mode == "copy-failure":
        assert not artifacts and not (_files(storage) | _files(scratch))
    else:
        (artifact,) = artifacts
        path = Path(artifact["storage_path"])
        assert _files(storage) | _files(scratch) == {path}
        assert path.read_bytes() == data
        assert artifact["metadata"]["checksum"] == hashlib.sha256(data).hexdigest()
        assert artifact["metadata"]["byte_size"] == len(data)


@pytest.mark.parametrize("outcome", ["rejected", "committed", "catalog-unavailable"])
async def test_uncertain_commit_preserves_a_possibly_owned_artifact(archive_source, monkeypatch, outcome):
    commit_applied = outcome != "rejected"
    pool, source_id, storage, scratch = archive_source
    original_transaction = pool.transaction
    calls = 0

    @asynccontextmanager
    async def transaction():
        nonlocal calls
        calls += 1
        publishing = calls == 1
        if calls == 2 and outcome == "catalog-unavailable":
            raise ConnectionError("catalog unavailable during reconciliation")
        async with original_transaction() as db:
            yield db
            if publishing and not commit_applied:
                raise RuntimeError("commit refused")
        if publishing:
            raise RuntimeError("commit acknowledgement lost")

    monkeypatch.setattr(pool, "transaction", transaction)
    data = _archive_bytes("acknowledgement")
    with pytest.raises(RuntimeError if commit_applied else TransactionError):
        await _upload(source_id, data)
    async with original_transaction() as db:
        artifacts = await service.list_source_artifacts(db, source_id=source_id)
    assert len(artifacts) == int(commit_applied)
    assert _files(storage) | _files(scratch) == {Path(row["storage_path"]) for row in artifacts}
    if artifacts:
        assert Path(artifacts[0]["storage_path"]).read_bytes() == data


@pytest.mark.parametrize("cross_device", [False, True])
async def test_file_persistence_helper_consumes_existing_stage(archive_source, monkeypatch, cross_device):
    pool, source_id, storage, scratch = archive_source
    source = scratch / "external.zip"
    data = _archive_bytes("legacy caller")
    source.write_bytes(data)
    real_replace = os.replace

    def replace(src, dst):
        if cross_device and Path(src) == source:
            raise OSError(errno.EXDEV, "different devices")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    async with pool.transaction() as db:
        snapshot = await service.create_source_snapshot(
            db, source_id=source_id, snapshot_kind="archive_snapshot", status="staged"
        )
        artifact = await archive_snapshot.persist_archive_artifact_from_file(
            db,
            source_id=source_id,
            user_id=1,
            snapshot_id=snapshot["id"],
            filename=source.name,
            staged_file_path=source,
            byte_size=len(data),
            checksum=hashlib.sha256(data).hexdigest(),
        )

    path = Path(artifact["storage_path"])
    assert _files(storage) | _files(scratch) == {path}
    assert path.read_bytes() == data


async def test_cancellation_waits_for_cross_device_copy_before_discarding_files(archive_source, monkeypatch):
    pool, source_id, storage, scratch = archive_source
    loop = asyncio.get_running_loop()
    copying = asyncio.Event()
    release = threading.Event()
    copied = threading.Event()
    real_replace = os.replace
    real_copy = shutil.copyfileobj

    def replace(src, dst):
        if Path(src).suffix == ".zip":
            raise OSError(errno.EXDEV, "different devices")
        return real_replace(src, dst)

    def copy(src, dst, **kwargs):
        loop.call_soon_threadsafe(copying.set)
        assert release.wait(5)
        real_copy(src, dst, **kwargs)
        copied.set()

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(shutil, "copyfileobj", copy)
    task = asyncio.create_task(_upload(source_id, _archive_bytes("cancel during copy")))
    try:
        await asyncio.wait_for(copying.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert copied.is_set()
    async with pool.transaction() as db:
        assert not await service.list_source_artifacts(db, source_id=source_id)
    assert not (_files(storage) | _files(scratch))


async def test_cancel_during_upload_close_discards_stage_without_waiting_for_client(tmp_path, monkeypatch):
    closing = asyncio.Event()
    release = asyncio.Event()

    class PausedClose(UploadFile):
        async def close(self):
            await super().close()
            closing.set()
            await release.wait()

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    upload = PausedClose(io.BytesIO(b"upload"), filename="test.zip")
    task = asyncio.create_task(
        endpoint._stream_archive_upload_to_temp_file(upload, filename="test.zip", directory=tmp_path)
    )
    await asyncio.wait_for(closing.wait(), 3)
    task.cancel()
    try:
        done, _ = await asyncio.wait({task}, timeout=1)
        assert done, "caller-owned upload close blocked cancellation"
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not _files(tmp_path)


async def test_direct_upload_staging_keeps_default_temp_directory_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = await endpoint._stream_archive_upload_to_temp_file(UploadFile(io.BytesIO(b"upload")), filename="test.zip")
    path = result["temp_path"]
    assert path.parent == tmp_path and path.read_bytes() == b"upload"
