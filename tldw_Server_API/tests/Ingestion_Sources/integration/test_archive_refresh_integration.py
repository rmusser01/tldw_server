from __future__ import annotations

import io
import json
import zipfile
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import aiosqlite
import pytest

from tldw_Server_API.tests.Ingestion_Sources.test_ingestion_sources_worker import _FakeJobManager


class _SQLitePool:
    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db

    @asynccontextmanager
    async def transaction(self):
        yield self._db

    acquire = transaction


@pytest.mark.asyncio
@pytest.mark.integration
async def test_archive_sync_sink_failure_marks_item_degraded_and_preserves_previous_binding(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))

    import hashlib
    import json

    import tldw_Server_API.app.services.ingestion_sources_worker as worker
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Ingestion_Sources.service import (
        create_source,
        create_source_snapshot,
        ensure_ingestion_sources_schema,
        upsert_source_item,
    )

    meta_db_path = tmp_path / "ingestion_sources.sqlite3"
    async with aiosqlite.connect(str(meta_db_path)) as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "policy": "canonical",
                "config": {},
            },
        )

        notes_db = CharactersRAGDB(
            db_path=str(DatabasePaths.get_chacha_db_path(1)),
            client_id="1",
        )
        note_id = notes_db.add_note(title="Alpha", content="previous body")
        note = notes_db.get_note_by_id(note_id=note_id)
        assert note is not None

        await upsert_source_item(
            db,
            source_id=int(source["id"]),
            normalized_relative_path="alpha.md",
            content_hash=hashlib.sha256("previous body".encode("utf-8")).hexdigest(),
            sync_status="sync_managed",
            binding={
                "note_id": note_id,
                "sync_status": "sync_managed",
                "current_version": int(note["version"]),
            },
            present_in_source=True,
        )

        previous_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="success",
            summary={"status": "completed", "current_item_count": 1},
        )
        await db.execute(
            "UPDATE ingestion_source_state SET last_successful_snapshot_id = ? WHERE source_id = ?",
            (int(previous_snapshot["id"]), int(source["id"])),
        )

        staged_text = "# Alpha\n\nnew archive body\n"
        staged_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="staged",
            summary={
                "filename": "notes-v2.zip",
                "items": {
                    "alpha.md": {
                        "relative_path": "alpha.md",
                        "content_hash": hashlib.sha256(staged_text.encode("utf-8")).hexdigest(),
                        "text": staged_text,
                        "source_format": "markdown",
                        "raw_metadata": {},
                    }
                },
            },
        )

        async def _fake_get_db_pool():
            return _SQLitePool(db)

        def _explode_apply_notes_change(*args, **kwargs):
            raise ValueError("simulated archive apply failure")

        monkeypatch.setattr(worker, "get_db_pool", _fake_get_db_pool, raising=False)
        monkeypatch.setattr(worker, "apply_notes_change", _explode_apply_notes_change)

        jm = _FakeJobManager()
        await worker._process_sync_job(
            jm,
            jid=91,
            lease_id="lease-91",
            worker_id="worker-1",
            source_id=int(source["id"]),
            user_id=1,
        )

        assert jm.failed is None
        assert jm.completed is not None
        assert jm.completed["result"]["status"] == "completed"
        assert jm.completed["result"]["degraded_items"] == 1
        assert jm.completed["result"]["sink_failed_items"] == 1

        state_cur = await db.execute(
            "SELECT last_successful_snapshot_id, last_sync_status, active_job_id "
            "FROM ingestion_source_state WHERE source_id = ?",
            (int(source["id"]),),
        )
        state_row = await state_cur.fetchone()
        assert state_row["last_successful_snapshot_id"] == int(staged_snapshot["id"])
        assert state_row["last_sync_status"] == "success"
        assert state_row["active_job_id"] is None

        snapshot_cur = await db.execute(
            "SELECT status, summary_json FROM ingestion_source_snapshots WHERE id = ?",
            (int(staged_snapshot["id"]),),
        )
        snapshot_row = await snapshot_cur.fetchone()
        assert snapshot_row["status"] == "success"
        assert json.loads(snapshot_row["summary_json"])["degraded_items"] == 1

        item_cur = await db.execute(
            "SELECT content_hash, sync_status, binding_json, present_in_source FROM ingestion_source_items "
            "WHERE source_id = ? AND normalized_relative_path = ?",
            (int(source["id"]), "alpha.md"),
        )
        item_row = await item_cur.fetchone()
        assert item_row["content_hash"] == hashlib.sha256("previous body".encode("utf-8")).hexdigest()
        assert item_row["sync_status"] == "degraded_sink_error"
        assert json.loads(item_row["binding_json"])["note_id"] == note_id
        assert item_row["present_in_source"] == 1

        updated_note = notes_db.get_note_by_id(note_id=note_id)
        assert updated_note is not None
        assert updated_note["content"] == "previous body"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_archive_media_sync_marks_failed_member_degraded_without_false_delete(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))

    import hashlib

    import tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot as archive_snapshot
    import tldw_Server_API.app.services.ingestion_sources_worker as worker
    from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import persist_archive_artifact
    from tldw_Server_API.app.core.Ingestion_Sources.service import (
        create_source,
        create_source_snapshot,
        ensure_ingestion_sources_schema,
        upsert_source_item,
    )

    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("export/good.md", "# Good\n\nfresh body\n")
        archive.writestr("export/broken.pdf", b"%PDF-1.4 broken\n")
    archive_bytes = archive_buffer.getvalue()

    meta_db_path = tmp_path / "ingestion_sources.sqlite3"
    async with aiosqlite.connect(str(meta_db_path)) as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "media",
                "policy": "canonical",
                "config": {},
            },
        )
        await upsert_source_item(
            db,
            source_id=int(source["id"]),
            normalized_relative_path="broken.pdf",
            content_hash=hashlib.sha256(b"previous synced pdf body").hexdigest(),
            sync_status="active",
            binding={"media_id": 77},
            present_in_source=True,
        )

        staged_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="staged",
            summary={"filename": "docs-v2.zip"},
        )
        artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(staged_snapshot["id"]),
            filename="docs-v2.zip",
            archive_bytes=archive_bytes,
        )
        await db.execute(
            "UPDATE ingestion_source_snapshots SET summary_json = ? WHERE id = ?",
            (
                json.dumps(
                    {
                        "filename": "docs-v2.zip",
                        "artifact_id": int(artifact["id"]),
                        "item_count": 2,
                    }
                ),
                int(staged_snapshot["id"]),
            ),
        )

        async def _fake_get_db_pool():
            return _SQLitePool(db)

        def _fake_process_pdf(file_input, *, filename, **kwargs):
            del file_input, kwargs
            if filename == "broken.pdf":
                return {
                    "status": "Error",
                    "error": "pdf parse failed",
                    "warnings": ["pdf parse failed"],
                }
            raise AssertionError("Unexpected PDF extraction request")

        monkeypatch.setattr(worker, "get_db_pool", _fake_get_db_pool, raising=False)
        monkeypatch.setattr(archive_snapshot, "process_pdf", _fake_process_pdf)

        jm = _FakeJobManager()
        await worker._process_sync_job(
            jm,
            jid=93,
            lease_id="lease-93",
            worker_id="worker-1",
            source_id=int(source["id"]),
            user_id=1,
        )

        assert jm.failed is None
        assert jm.completed is not None
        assert jm.completed["result"]["status"] == "completed"
        assert jm.completed["result"]["created"] == 1
        assert jm.completed["result"]["deleted"] == 0
        assert jm.completed["result"]["degraded_items"] == 1

        broken_cur = await db.execute(
            "SELECT sync_status, binding_json, present_in_source "
            "FROM ingestion_source_items WHERE source_id = ? AND normalized_relative_path = ?",
            (int(source["id"]), "broken.pdf"),
        )
        broken_row = await broken_cur.fetchone()
        assert broken_row["sync_status"] == "degraded_ingestion_error"
        assert json.loads(broken_row["binding_json"])["media_id"] == 77
        assert broken_row["present_in_source"] == 1

        good_cur = await db.execute(
            "SELECT sync_status, binding_json, present_in_source "
            "FROM ingestion_source_items WHERE source_id = ? AND normalized_relative_path = ?",
            (int(source["id"]), "good.md"),
        )
        good_row = await good_cur.fetchone()
        assert good_row["sync_status"] == "active"
        from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id

        product = worker._create_sink_db(sink_type="media", user_id=1)
        assert get_media_by_id(product, json.loads(good_row["binding_json"])["media_id"])["title"] == "good.md"
        assert good_row["present_in_source"] == 1


@pytest.mark.asyncio
@pytest.mark.integration
async def test_archive_sync_rebuilds_items_from_persisted_artifact_when_snapshot_summary_has_no_items(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))

    import tldw_Server_API.app.services.ingestion_sources_worker as worker
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import persist_archive_artifact
    from tldw_Server_API.app.core.Ingestion_Sources.service import (
        create_source,
        create_source_snapshot,
        ensure_ingestion_sources_schema,
        get_source_snapshot_by_id,
    )

    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("export/alpha.md", "# Alpha\n\nfrom artifact\n")
    archive_bytes = archive_buffer.getvalue()

    meta_db_path = tmp_path / "ingestion_sources.sqlite3"
    async with aiosqlite.connect(str(meta_db_path)) as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "policy": "canonical",
                "config": {},
            },
        )
        staged_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="staged",
            summary={"filename": "notes-v1.zip"},
        )
        artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(staged_snapshot["id"]),
            filename="notes-v1.zip",
            archive_bytes=archive_bytes,
        )
        await db.execute(
            "UPDATE ingestion_source_snapshots SET summary_json = ? WHERE id = ?",
            (
                json.dumps(
                    {
                        "filename": "notes-v1.zip",
                        "artifact_id": int(artifact["id"]),
                        "item_count": 1,
                    }
                ),
                int(staged_snapshot["id"]),
            ),
        )

        async def _fake_get_db_pool():
            return _SQLitePool(db)

        monkeypatch.setattr(worker, "get_db_pool", _fake_get_db_pool, raising=False)

        jm = _FakeJobManager()
        await worker._process_sync_job(
            jm,
            jid=92,
            lease_id="lease-92",
            worker_id="worker-1",
            source_id=int(source["id"]),
            user_id=1,
        )

        assert jm.failed is None
        assert jm.completed is not None
        assert jm.completed["result"]["processed"] == 1

        notes_db = CharactersRAGDB(
            db_path=str(DatabasePaths.get_chacha_db_path(1)),
            client_id="1",
        )
        notes = notes_db.list_notes(limit=10, offset=0)
        assert len(notes) == 1
        assert notes[0]["title"] == "Alpha"
        assert str(notes[0]["content"]).rstrip("\n") == "# Alpha\n\nfrom artifact"

        updated_snapshot = await get_source_snapshot_by_id(db, snapshot_id=int(staged_snapshot["id"]))
        assert updated_snapshot is not None
        assert updated_snapshot["status"] == "success"

        artifact_cur = await db.execute(
            "SELECT status FROM ingestion_source_artifacts WHERE id = ?",
            (int(artifact["id"]),),
        )
        artifact_row = await artifact_cur.fetchone()
        assert artifact_row is not None
        assert artifact_row["status"] == "active"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_archive_sync_prunes_superseded_success_snapshot_and_artifact_when_retention_is_one(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setenv("INGESTION_SOURCES_SUCCESSFUL_SNAPSHOT_RETENTION_COUNT", "1")

    import tldw_Server_API.app.services.ingestion_sources_worker as worker
    from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import persist_archive_artifact
    from tldw_Server_API.app.core.Ingestion_Sources.service import (
        create_source,
        create_source_snapshot,
        ensure_ingestion_sources_schema,
        update_source_artifact,
    )

    old_buffer = io.BytesIO()
    with zipfile.ZipFile(old_buffer, "w") as archive:
        archive.writestr("export/alpha.md", "# Alpha\n\nold body\n")
    new_buffer = io.BytesIO()
    with zipfile.ZipFile(new_buffer, "w") as archive:
        archive.writestr("export/alpha.md", "# Alpha\n\nnew body\n")

    meta_db_path = tmp_path / "ingestion_sources.sqlite3"
    async with aiosqlite.connect(str(meta_db_path)) as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "policy": "canonical",
                "config": {},
            },
        )
        previous_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="success",
            summary={"filename": "notes-v1.zip", "item_count": 1},
        )
        previous_artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(previous_snapshot["id"]),
            filename="notes-v1.zip",
            archive_bytes=old_buffer.getvalue(),
        )
        await update_source_artifact(
            db,
            artifact_id=int(previous_artifact["id"]),
            status="active",
        )
        await db.execute(
            "UPDATE ingestion_source_state SET last_successful_snapshot_id = ? WHERE source_id = ?",
            (int(previous_snapshot["id"]), int(source["id"])),
        )

        staged_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="staged",
            summary={"filename": "notes-v2.zip", "item_count": 1},
        )
        staged_artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(staged_snapshot["id"]),
            filename="notes-v2.zip",
            archive_bytes=new_buffer.getvalue(),
        )
        await db.execute(
            "UPDATE ingestion_source_snapshots SET summary_json = ? WHERE id = ?",
            (
                json.dumps(
                    {
                        "filename": "notes-v2.zip",
                        "artifact_id": int(staged_artifact["id"]),
                        "item_count": 1,
                    }
                ),
                int(staged_snapshot["id"]),
            ),
        )

        async def _fake_get_db_pool():
            return _SQLitePool(db)

        monkeypatch.setattr(worker, "get_db_pool", _fake_get_db_pool, raising=False)

        jm = _FakeJobManager()
        old_storage_path = str(previous_artifact["storage_path"])
        new_storage_path = str(staged_artifact["storage_path"])
        await worker._process_sync_job(
            jm,
            jid=93,
            lease_id="lease-93",
            worker_id="worker-1",
            source_id=int(source["id"]),
            user_id=1,
        )

        assert jm.failed is None
        assert jm.completed is not None

        snapshot_cur = await db.execute(
            "SELECT id, status FROM ingestion_source_snapshots WHERE source_id = ? ORDER BY id ASC",
            (int(source["id"]),),
        )
        remaining_snapshots = await snapshot_cur.fetchall()
        assert len(remaining_snapshots) == 1
        assert remaining_snapshots[0]["id"] == int(staged_snapshot["id"])
        assert remaining_snapshots[0]["status"] == "success"

        artifact_cur = await db.execute(
            "SELECT id, status, storage_path FROM ingestion_source_artifacts WHERE source_id = ? ORDER BY id ASC",
            (int(source["id"]),),
        )
        remaining_artifacts = await artifact_cur.fetchall()
        assert len(remaining_artifacts) == 1
        assert remaining_artifacts[0]["id"] == int(staged_artifact["id"])
        assert remaining_artifacts[0]["status"] == "active"
        assert remaining_artifacts[0]["storage_path"] == new_storage_path
        assert not Path(old_storage_path).exists()
        assert Path(new_storage_path).exists()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_prune_archive_source_retention_removes_expired_failed_and_staged_candidates(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))

    from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import (
        persist_archive_artifact,
        prune_archive_source_retention,
    )
    from tldw_Server_API.app.core.Ingestion_Sources.service import (
        create_source,
        create_source_snapshot,
        ensure_ingestion_sources_schema,
        update_source_artifact,
    )

    failed_buffer = io.BytesIO()
    with zipfile.ZipFile(failed_buffer, "w") as archive:
        archive.writestr("export/failed.md", "# Failed\n\nbody\n")
    staged_buffer = io.BytesIO()
    with zipfile.ZipFile(staged_buffer, "w") as archive:
        archive.writestr("export/staged.md", "# Staged\n\nbody\n")

    meta_db_path = tmp_path / "ingestion_sources.sqlite3"
    async with aiosqlite.connect(str(meta_db_path)) as db:
        db.row_factory = aiosqlite.Row
        await ensure_ingestion_sources_schema(db)
        source = await create_source(
            db,
            user_id=1,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "policy": "canonical",
                "config": {},
            },
        )
        failed_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="failed",
            summary={"filename": "failed.zip"},
        )
        failed_artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(failed_snapshot["id"]),
            filename="failed.zip",
            archive_bytes=failed_buffer.getvalue(),
        )
        await update_source_artifact(
            db,
            artifact_id=int(failed_artifact["id"]),
            status="failed",
        )

        staged_snapshot = await create_source_snapshot(
            db,
            source_id=int(source["id"]),
            snapshot_kind="archive_snapshot",
            status="staged",
            summary={"filename": "staged.zip"},
        )
        staged_artifact = await persist_archive_artifact(
            db,
            user_id=1,
            source_id=int(source["id"]),
            snapshot_id=int(staged_snapshot["id"]),
            filename="staged.zip",
            archive_bytes=staged_buffer.getvalue(),
        )

        failed_storage_path = str(failed_artifact["storage_path"])
        staged_storage_path = str(staged_artifact["storage_path"])
        result = await prune_archive_source_retention(
            db,
            source_id=int(source["id"]),
            successful_snapshots_to_keep=1,
            failed_snapshot_max_age_seconds=0,
            staged_snapshot_max_age_seconds=0,
        )

        assert result == {
            "deleted_snapshots": 2,
            "deleted_artifacts": 2,
            "deleted_files": 2,
        }
        snapshot_cur = await db.execute(
            "SELECT COUNT(*) AS cnt FROM ingestion_source_snapshots WHERE source_id = ?",
            (int(source["id"]),),
        )
        assert (await snapshot_cur.fetchone())["cnt"] == 0

        artifact_cur = await db.execute(
            "SELECT COUNT(*) AS cnt FROM ingestion_source_artifacts WHERE source_id = ?",
            (int(source["id"]),),
        )
        assert (await artifact_cur.fetchone())["cnt"] == 0
        assert not Path(failed_storage_path).exists()
        assert not Path(staged_storage_path).exists()


class _ArchivePool:
    """Give each operation an independent SQLite connection and real commit/rollback."""

    def __init__(self, path):
        self.path = path

    @asynccontextmanager
    async def transaction(self):
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            try:
                yield db
                await db.commit()
            except BaseException:
                await db.rollback()
                raise

    acquire = transaction


@pytest.fixture
async def archive_source(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.services import ingestion_sources_cleanup_service as cleanup
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("TEST_MODE", "true")
    queue = JobManager(db_path=tmp_path / "queue.sqlite", backend="sqlite")
    monkeypatch.setattr(jobs, "JobManager", lambda: queue)
    pool = _ArchivePool(tmp_path / "sources.sqlite")

    async def get_pool():
        return pool

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    monkeypatch.setattr(worker, "get_db_pool", get_pool)
    monkeypatch.setattr(cleanup, "get_db_pool", get_pool)
    async with pool.transaction() as db:
        await service.ensure_ingestion_sources_schema(db)
        source = await service.create_source(db, user_id=1, payload={
            "source_type": "archive_snapshot", "sink_type": "notes", "config": {},
        })
    return pool, queue, source["id"]


@pytest.fixture
def zero_archive_retention(monkeypatch):
    monkeypatch.setenv("INGESTION_SOURCES_FAILED_SNAPSHOT_RETENTION_SECONDS", "0")
    monkeypatch.setenv("INGESTION_SOURCES_STAGED_SNAPSHOT_RETENTION_SECONDS", "0")


@contextmanager
def _queue_receipt_outcomes(monkeypatch, queue, outcomes):
    remaining = iter(outcomes)

    def next_receipt(*args, **kwargs):
        outcome = next(remaining)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with monkeypatch.context() as scoped:
        scoped.setattr(queue, "get_job_or_archived_by_idempotency_key", next_receipt)
        yield


async def _upload_note(source_id, content):
    from types import SimpleNamespace

    from fastapi import UploadFile

    from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as routes

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("lessons/page.md", content)
    buffer.seek(0)
    return await routes.upload_ingestion_source_archive(
        source_id, UploadFile(buffer, filename="notes.zip"), SimpleNamespace(id=1),
    )


@pytest.mark.parametrize("newer_first", [False, True])
@pytest.mark.asyncio
async def test_archive_jobs_own_staged_snapshots_and_preserve_publication_order(archive_source, monkeypatch, newer_first):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    monkeypatch.setenv("INGESTION_SOURCES_SUCCESSFUL_SNAPSHOT_RETENTION_COUNT", "1")
    monkeypatch.setenv("INGESTION_SOURCES_FAILED_SNAPSHOT_RETENTION_SECONDS", "0")
    monkeypatch.setenv("INGESTION_SOURCES_STAGED_SNAPSHOT_RETENTION_SECONDS", "0")
    pool, queue, sid = archive_source
    jobs = [queue.get_job((await _upload_note(sid, content))["job_id"])
            for content in ("Earlier content", "Latest content")]
    older, newer = jobs
    manual = _FakeJobManager()
    await worker._process_sync_job(manual, 900, "test-lease", "test", sid, 1)
    assert manual.completed["result"]["status"] == "no_staged_snapshot"
    order = [newer, older, newer] if newer_first else [older, newer, older, newer]
    for job in order:
        manager = _FakeJobManager()
        snapshot_id = job["payload"]["snapshot_id"]
        await worker._process_sync_job(manager, job["id"], "test-lease", "test", sid, 1, snapshot_id)
        assert manager.failed is None
        assert manager.completed["result"]["snapshot_id"] == snapshot_id
        if newer_first and job is older:
            assert manager.completed["result"]["status"] == "superseded"
    async with pool.transaction() as db:
        state = await service.get_source_by_id(db, source_id=sid, user_id=1)
        assert state["last_successful_snapshot_id"] == newer["payload"]["snapshot_id"]
        events = await (await db.execute("SELECT COUNT(*) FROM ingestion_item_events")).fetchone()
        assert events[0] == (1 if newer_first else 2)
        [retained] = await service.list_source_artifacts(db, source_id=sid)
        assert retained["snapshot_id"] == newer["payload"]["snapshot_id"]
        assert len(await service.list_source_snapshots(db, source_id=sid)) == 2
    notes = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
    try:
        [note] = notes.list_notes(limit=10, offset=0)
        assert note["content"] == "Latest content"
    finally:
        notes.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_ack", [False, True])
async def test_archive_dispatch_recovery_converges_with_real_jobs(archive_source, monkeypatch, lost_ack):
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    enqueue = jobs.enqueue_ingestion_source_job

    def unavailable(**kwargs):
        if lost_ack:
            enqueue(**kwargs)
        raise RuntimeError("queue acknowledgement unavailable")

    with monkeypatch.context() as scoped:
        scoped.setattr(jobs, "enqueue_ingestion_source_job", unavailable)
        response = await _upload_note(sid, "Week one")
    assert response["status"] == "pending_enqueue" and response["job_id"] is None
    async with pool.transaction() as db:
        [intent] = await service.pending_archive_uploads(db)
    assert await worker._recover_archive_uploads(pool, 0) == intent["snapshot_id"]
    assert await worker._recover_archive_uploads(pool, 0) == 0

    same = await jobs.dispatch_archive_upload(pool, **intent)
    acquire = {"domain": jobs.DOMAIN, "queue": jobs.ingestion_sources_queue(), "lease_seconds": 30, "worker_id": "test"}
    job = queue.acquire_next_job(**acquire)
    assert job["id"] == same["id"] and job["payload"]["snapshot_id"] == intent["snapshot_id"]
    await worker._process_sync_job(queue, job["id"], job["lease_id"], "test", sid, 1, intent["snapshot_id"])
    assert queue.get_job(job["id"])["status"] == "completed"
    assert queue.acquire_next_job(**acquire) is None
    async with pool.transaction() as db:
        [item] = await service.list_source_items(db, source_id=sid)
        assert item["normalized_relative_path"] == "page.md"
        assert len(await service.list_source_snapshots(db, source_id=sid)) == 1


@pytest.mark.asyncio
async def test_over_budget_refresh_keeps_published_head_and_binding(archive_source, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    async def run_upload(content, *, member_limit=None):
        job = queue.get_job((await _upload_note(sid, content))["job_id"])
        stage = job["payload"]["snapshot_id"]
        if member_limit:
            monkeypatch.setenv("INGESTION_SOURCES_ARCHIVE_MEMBER_MAX_BYTES", str(member_limit))
        manager = _FakeJobManager()
        await worker._process_sync_job(manager, job["id"], "lease", "test", sid, 1, stage)
        return stage, manager

    earlier, good_job = await run_upload("Original text")
    assert good_job.completed
    async with pool.transaction() as db:
        original = await service.list_source_items(db, source_id=sid)
    later, failed_job = await run_upload("A second version", member_limit=8)
    assert failed_job.failed
    async with pool.transaction() as db:
        assert (await service.get_source_by_id(db, source_id=sid, user_id=1))["last_successful_snapshot_id"] == earlier
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=later))["status"] == "failed"
        assert await service.list_source_items(db, source_id=sid) == original


@pytest.mark.asyncio
async def test_manual_archive_job_consumes_latest_legacy_stage_with_modern_upload_waiting(archive_source):
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    async with pool.transaction() as db:
        legacy = await service.create_source_snapshot(
            db, source_id=sid, snapshot_kind="archive_snapshot", status="staged",
            summary={"items": {"legacy.md": {"text": "Older notes", "content_hash": "legacy", "source_format": "md"}}},
        )
    job = queue.get_job((await _upload_note(sid, "Current notes"))["job_id"])
    modern_id = job["payload"]["snapshot_id"]
    manager = _FakeJobManager()
    await worker._process_sync_job(manager, 700, "lease", "test", sid, 1)
    assert manager.completed["result"]["snapshot_id"] == legacy["id"]
    async with pool.transaction() as db:
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=modern_id))["status"] == "staged"


@pytest.mark.asyncio
@pytest.mark.parametrize("during_publication", [False, True])
async def test_cancelling_archive_worker_releases_lease_and_cleans_its_spool(archive_source, monkeypatch, during_publication):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    job = queue.get_job((await _upload_note(sid, "Durable note"))["job_id"])
    snapshot_id = job["payload"]["snapshot_id"]
    manager = _FakeJobManager()
    releases = []
    manager.release_job = lambda *args, **kwargs: releases.append(kwargs["reason"])
    ready, finish = asyncio.Event(), asyncio.Event()
    spools = []
    extract = worker._extract_archive_for_job
    apply = worker._apply_snapshot_changes

    async def extraction(stage, artifact, sink_type, text_dir):
        result = await extract(stage, artifact, sink_type, text_dir)
        spools.append(text_dir)
        if not during_publication:
            ready.set()
            await finish.wait()
        return result

    async def publication(**kwargs):
        result = await apply(**kwargs)
        if during_publication:
            ready.set()
            await finish.wait()
        return result

    monkeypatch.setattr(worker, "_extract_archive_for_job", extraction)
    monkeypatch.setattr(worker, "_apply_snapshot_changes", publication)
    task = asyncio.create_task(worker._process_sync_job(manager, job["id"], "lease", "test", sid, 1, snapshot_id))
    await asyncio.wait_for(ready.wait(), timeout=10)
    assert spools[0].is_dir()
    task.cancel()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert releases == ["worker stopped"] and not spools[0].exists()
    async with pool.transaction() as db:
        expected = "success" if during_publication else "staged"
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=snapshot_id))["status"] == expected
    await worker._process_sync_job(manager, job["id"], "next-lease", "test", sid, 1, snapshot_id)
    assert manager.completed["result"]["snapshot_id"] == snapshot_id
    async with pool.transaction() as db:
        assert (await (await db.execute("SELECT COUNT(*) FROM ingestion_item_events")).fetchone())[0] == 1


@pytest.mark.asyncio
async def test_cancelled_upload_after_commit_preserves_pending_enqueue_for_recovery(archive_source, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    ready = asyncio.Event()

    async def pause_dispatch(*args, **kwargs):
        ready.set()
        await asyncio.Future()

    with monkeypatch.context() as scoped:
        scoped.setattr(jobs, "dispatch_archive_upload", pause_dispatch)
        upload = asyncio.create_task(_upload_note(sid, "Saved before disconnect"))
        await asyncio.wait_for(ready.wait(), timeout=10)
        upload.cancel()
        with pytest.raises(asyncio.CancelledError):
            await upload

    async with pool.transaction() as db:
        [intent] = await service.pending_archive_uploads(db)
        [artifact] = await service.list_source_artifacts(db, source_id=sid)
        assert Path(artifact["storage_path"]).is_file()
    assert await worker._recover_archive_uploads(pool, 0) == intent["snapshot_id"]
    job = queue.acquire_next_job(
        domain=jobs.DOMAIN, queue=jobs.ingestion_sources_queue(), lease_seconds=30, worker_id="test"
    )
    assert job is not None and job["payload"]["snapshot_id"] == intent["snapshot_id"]


@pytest.mark.asyncio
async def test_redelivery_after_completion_ack_failure_replays_committed_result(archive_source):
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    job = queue.get_job((await _upload_note(sid, "One publication"))["job_id"])
    snapshot_id = job["payload"]["snapshot_id"]

    class MissingAck(_FakeJobManager):
        def complete_job(self, *args, **kwargs):
            super().complete_job(*args, **kwargs)
            raise RuntimeError("queue acknowledgement unavailable")

    first = MissingAck()
    with pytest.raises(RuntimeError, match="acknowledgement unavailable"):
        await worker._process_sync_job(first, job["id"], "first", "test", sid, 1, snapshot_id)
    replay = _FakeJobManager()
    await worker._process_sync_job(replay, job["id"], "second", "test", sid, 1, snapshot_id)
    assert replay.completed["result"] == first.completed["result"]
    async with pool.transaction() as db:
        assert (await service.get_source_by_id(db, source_id=sid, user_id=1))["last_successful_snapshot_id"] == snapshot_id
        assert (await (await db.execute("SELECT COUNT(*) FROM ingestion_item_events")).fetchone())[0] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [False, True])
async def test_cleanup_reconciles_cancelled_archive_jobs_across_pages(
    archive_source, zero_archive_retention, monkeypatch, archived
):
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.core.Jobs import admin_operations
    from tldw_Server_API.app.services import ingestion_sources_cleanup_service as cleanup
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    monkeypatch.setattr(jobs, "_ARCHIVE_RECONCILE_PAGE_SIZE", 2, raising=False)
    uploads = [queue.get_job((await _upload_note(sid, str(i)))["job_id"]) for i in range(5)]
    assert queue.cancel_job(uploads[0]["id"], queued_only=True)
    assert (
        admin_operations.batch_cancel(
            queue,
            domain=jobs.DOMAIN,
            queue=None,
            job_type=None,
            job_id=None,
            dry_run=False,
        )
        == 4
    )
    if archived:
        monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
        assert queue.prune_jobs(statuses=["cancelled"], older_than_days=0, domain=jobs.DOMAIN) == len(uploads)
        assert queue.get_job_by_uuid(uploads[0]["uuid"]) is None
    # Newer queued and processing uploads occupy the first page.
    protected = [queue.get_job((await _upload_note(sid, str(i)))["job_id"]) for i in range(2)]
    acquired = queue.acquire_next_job(
        domain=jobs.DOMAIN, queue=jobs.ingestion_sources_queue(), lease_seconds=120, worker_id="owner"
    )
    assert acquired["id"] == protected[0]["id"]
    async with pool.transaction() as db:
        files = {
            a["snapshot_id"]: Path(a["storage_path"]) for a in await service.list_source_artifacts(db, source_id=sid)
        }
    await cleanup.run_ingestion_sources_cleanup_once()
    await cleanup.run_ingestion_sources_cleanup_once()
    async with pool.transaction() as db:
        stages = {s["id"]: s["status"] for s in await service.list_source_snapshots(db, source_id=sid)}
        assert not await service.list_source_items(db, source_id=sid)
    for job in uploads:
        snapshot_id = job["payload"]["snapshot_id"]
        assert stages[snapshot_id] == "cancelled"
        assert not files[snapshot_id].exists()
        replay = _FakeJobManager()
        await worker._process_sync_job(replay, job["id"], "lease", "worker", sid, 1, snapshot_id)
        assert replay.completed["result"] == {
            "status": "cancelled",
            "source_id": sid,
            "snapshot_id": snapshot_id,
            "processed": 0,
        }
    for job in protected:
        snapshot_id = job["payload"]["snapshot_id"]
        assert stages[snapshot_id] == "staged"
        assert files[snapshot_id].is_file()


@pytest.mark.asyncio
async def test_absent_or_unreadable_archive_job_receipt_does_not_reclaim_input(
    archive_source, zero_archive_retention, monkeypatch
):
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_cleanup_service as cleanup

    pool, queue, sid = archive_source
    job = queue.get_job((await _upload_note(sid, "Keep"))["job_id"])
    assert queue.cancel_job(job["id"], queued_only=True)

    protected_results = [
        RuntimeError("queue unavailable"),
        None,
        {**job, "status": "quarantined"},
        {**job, "status": "completed"},
        {**job, "status": "cancelled", "payload": {"snapshot_id": 99}},
    ]
    with _queue_receipt_outcomes(monkeypatch, queue, protected_results):
        for _ in protected_results:
            await cleanup.run_ingestion_sources_cleanup_once()
            async with pool.transaction() as db:
                (stage,) = await service.list_source_snapshots(db, source_id=sid)
                (artifact,) = await service.list_source_artifacts(db, source_id=sid)
                assert stage["status"] == "staged" and Path(artifact["storage_path"]).is_file()
    await cleanup.run_ingestion_sources_cleanup_once()
    async with pool.transaction() as db:
        assert not await service.list_source_artifacts(db, source_id=sid)


@pytest.mark.asyncio
async def test_failed_archive_job_retries_file_cleanup_without_losing_its_receipt(
    archive_source, zero_archive_retention, monkeypatch
):
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_cleanup_service as cleanup

    pool, queue, sid = archive_source
    response = await _upload_note(sid, "Before extraction")
    job = queue.acquire_next_job(
        domain=jobs.DOMAIN, queue=jobs.ingestion_sources_queue(), lease_seconds=120, worker_id="owner"
    )
    assert response["job_id"] == job["id"]
    queue.fail_job(
        job["id"],
        error="Worker unavailable",
        retryable=False,
        worker_id="owner",
        lease_id=job["lease_id"],
        completion_token=job["lease_id"],
    )
    assert queue.get_job(job["id"])["status"] == "failed"
    async with pool.transaction() as db:
        (artifact,) = await service.list_source_artifacts(db, source_id=sid)
        path = Path(artifact["storage_path"])
    unlink = Path.unlink

    def busy_file(self, *args, **kwargs):
        if self == path:
            raise PermissionError("file handle still open")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "unlink", busy_file)
        await cleanup.run_ingestion_sources_cleanup_once()
    async with pool.transaction() as db:
        assert len(await service.list_source_artifacts(db, source_id=sid)) == 1
    assert path.exists()
    await cleanup.run_ingestion_sources_cleanup_once()
    async with pool.transaction() as db:
        assert not await service.list_source_artifacts(db, source_id=sid)
        stage = await service.get_source_snapshot_by_id(db, snapshot_id=job["payload"]["snapshot_id"])
        assert stage["status"] == "failed" and not path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [True, False])
async def test_upload_whose_job_was_erased_is_released(archive_source, monkeypatch, tmp_path, acknowledged):
    """Data-subject erasure cancels the job, also when the server stopped before noting that it was queued."""
    from tldw_Server_API.app.core.DB_Management.jobs_subject_erasure import erase_subject_jobs
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    job = queue.get_job((await _upload_note(sid, "Erased"))["job_id"])
    snapshot_id = job["payload"]["snapshot_id"]
    if not acknowledged:
        async with pool.transaction() as db:
            await service.update_source_snapshot(db, snapshot_id=snapshot_id, status="pending_enqueue")
    erase_subject_jobs(queue, job["owner_user_id"])
    await worker._recover_archive_uploads(pool, 0)
    await jobs.reconcile_archive_upload_page(pool)
    assert queue.list_jobs(domain="ingestion_sources", status="queued") == []
    async with pool.transaction() as db:
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=snapshot_id))["status"] == "cancelled"


@pytest.mark.asyncio
async def test_terminal_job_cannot_replace_committed_archive_receipt(archive_source, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    job = queue.get_job((await _upload_note(sid, "Already published"))["job_id"])
    snapshot_id = job["payload"]["snapshot_id"]
    existing = jobs.lock_archive_source
    published = _FakeJobManager()

    async def lock_after_publication(db, **kwargs):
        await worker._process_sync_job(published, job["id"], "lease", "publisher", sid, 1, snapshot_id)
        return await existing(db, **kwargs)

    # The initial scan saw the stage; the worker committed before the catalog write lock.
    assert queue.cancel_job(job["id"], queued_only=True)
    monkeypatch.setattr(jobs, "lock_archive_source", lock_after_publication)
    await jobs.reconcile_archive_upload_page(pool)
    assert published.completed["result"]["status"] == "completed"
    async with pool.transaction() as db:
        stage = await service.get_source_snapshot_by_id(db, snapshot_id=snapshot_id)
        assert stage["status"] == "success" and stage["summary"]["job_result"] == published.completed["result"]


@pytest.mark.asyncio
async def test_worker_only_processes_snapshot_of_its_owned_source(archive_source):
    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    job = queue.get_job((await _upload_note(sid, "Owned snapshot"))["job_id"])
    snapshot_id = job["payload"]["snapshot_id"]
    async with pool.transaction() as db:
        other = await service.create_source(db, user_id=2, payload={
            "source_type": "archive_snapshot", "sink_type": "notes", "config": {},
        })
    for source_id, owner in ((other["id"], 2), (sid, 2)):
        manager = _FakeJobManager()
        await worker._process_sync_job(manager, job["id"], "lease", "test", source_id, owner, snapshot_id)
        assert manager.failed and manager.completed is None
    async with pool.transaction() as db:
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=snapshot_id))["status"] == "staged"
        assert await service.list_source_items(db, source_id=sid) == []


@pytest.mark.asyncio
async def test_delayed_extraction_cannot_overwrite_newer_publication(archive_source, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    jobs = [queue.get_job((await _upload_note(sid, text))["job_id"]) for text in ("One", "Two")]
    old, new = (job["payload"]["snapshot_id"] for job in jobs)
    started, finish = asyncio.Event(), asyncio.Event()
    extract = worker._extract_archive_for_job

    async def delayed(stage, *args):
        items = await extract(stage, *args)
        if stage["id"] == old:
            started.set()
            await finish.wait()
        return items

    monkeypatch.setattr(worker, "_extract_archive_for_job", delayed)
    first, second = _FakeJobManager(), _FakeJobManager()
    older = asyncio.create_task(worker._process_sync_job(first, jobs[0]["id"], "a", "one", sid, 1, old))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await worker._process_sync_job(second, jobs[1]["id"], "b", "two", sid, 1, new)
    finally:
        finish.set()
        await older
    assert second.completed["result"]["snapshot_id"] == new
    assert first.completed["result"] == {"status": "superseded", "source_id": sid, "snapshot_id": old, "processed": 0}
    async with pool.transaction() as db:
        assert (await service.get_source_by_id(db, source_id=sid, user_id=1))["last_successful_snapshot_id"] == new
        assert (await (await db.execute("SELECT COUNT(*) FROM ingestion_item_events")).fetchone())[0] == 1


@pytest.mark.asyncio
async def test_cancellation_while_closing_upload_removes_uncommitted_tempfile(tmp_path, monkeypatch):
    import asyncio
    from functools import partial
    import tempfile

    from fastapi import UploadFile

    from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as routes

    closing = asyncio.Event()

    class PausedClose(UploadFile):
        async def close(self):
            await super().close()
            closing.set()
            await asyncio.Event().wait()

    create_temp = partial(tempfile.NamedTemporaryFile, dir=tmp_path)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", create_temp)
    upload = PausedClose(io.BytesIO(b"Ordinary upload"), filename="notes.zip")
    task = asyncio.create_task(routes._stream_archive_upload_to_temp_file(upload, filename="notes.zip"))
    await asyncio.wait_for(closing.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_loss_at_catalog_commit_preserves_previous_raw_file_and_replays_product(archive_source, monkeypatch):
    from pathlib import Path

    from tldw_Server_API.app.core.Ingestion_Sources import service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, jm, sid = archive_source
    monkeypatch.setenv("INGESTION_SOURCES_SUCCESSFUL_SNAPSHOT_RETENTION_COUNT", "1")

    def claim():
        return jm.acquire_next_job(domain=worker.DOMAIN, queue=worker.ingestion_sources_queue(),
                                   worker_id="worker", lease_seconds=120)

    async def process(job):
        await worker._process_sync_job(jm, job["id"], job["lease_id"], "worker", sid, 1, job["payload"]["snapshot_id"])

    await _upload_note(sid, "First")
    first = claim()
    await process(first)
    async with pool.transaction() as db:
        (old_artifact,) = await service.list_source_artifacts(db, source_id=sid)
    original_path = Path(old_artifact["storage_path"])
    await _upload_note(sid, "Second")
    second = claim()
    publish = worker.record_source_result

    async def lose_before_commit(*args):
        await publish(*args)
        assert jm.release_job(second["id"], worker_id="worker", lease_id=second["lease_id"], enforce=True)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "record_source_result", lose_before_commit)
        await process(second)
    assert original_path.is_file()
    async with pool.transaction() as db:
        assert (await service.get_source_by_id(db, source_id=sid))["last_successful_snapshot_id"] == first["payload"]["snapshot_id"]
        assert (await service.get_source_snapshot_by_id(db, snapshot_id=second["payload"]["snapshot_id"]))["status"] == "staged"
    await process(claim())
    assert not original_path.exists()
    (note,) = worker._create_sink_db(sink_type="notes", user_id=1).list_notes(limit=10)
    assert (note["content"], note["version"]) == ("Second", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in_extract", [False, True])
async def test_archive_job_failure_still_fails_job_when_source_deleted_concurrently(
    archive_source, monkeypatch, raise_in_extract
):
    from tldw_Server_API.app.core.Ingestion_Sources import jobs, service
    from tldw_Server_API.app.services import ingestion_sources_worker as worker

    pool, queue, sid = archive_source
    response = await _upload_note(sid, "Deleted mid-flight")
    job = queue.acquire_next_job(
        domain=jobs.DOMAIN, queue=jobs.ingestion_sources_queue(), lease_seconds=30, worker_id="test"
    )
    assert job["id"] == response["job_id"]
    snapshot_id = job["payload"]["snapshot_id"]
    extract = worker._extract_archive_for_job

    async def delete_source_during_extract(stage, artifact, sink_type, text_dir):
        extracted = await extract(stage, artifact, sink_type, text_dir)
        async with pool.transaction() as db:
            await db.execute("PRAGMA foreign_keys = ON")
            await db.execute("DELETE FROM ingestion_sources WHERE id = ?", (sid,))
        if raise_in_extract:
            raise ValueError("Archive extraction failed after delete")
        return extracted

    monkeypatch.setattr(worker, "_extract_archive_for_job", delete_source_during_extract)
    await worker._process_sync_job(queue, job["id"], job["lease_id"], "test", sid, 1, snapshot_id)
    failed = queue.get_job(job["id"])
    assert failed["status"] == "failed"
    assert failed["lease_id"] is None
    assert failed["error_message"] == worker._SYNC_FAILURE_ERROR_LABEL
    async with pool.transaction() as db:
        assert not await service.get_source_by_id(db, source_id=sid, user_id=1)
        assert await service.get_source_snapshot_by_id(db, snapshot_id=snapshot_id) is None
