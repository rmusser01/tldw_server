"""File export cleanup against real per-user storage and independent database handles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import files
from tldw_Server_API.app.api.v1.schemas.file_artifacts_schemas import FileCreateOptions
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import (
    DEFAULT_EXPORT_TTL_SECONDS,
    FileArtifactsService,
)
from tldw_Server_API.app.services import file_artifacts_export_gc_service as gc

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
USER_ID = 777
NOW = datetime.now(timezone.utc)
PAST = (NOW - timedelta(days=1)).isoformat()
FUTURE = (NOW + timedelta(days=1)).isoformat()


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, monkeypatch, tmp_path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(DatabasePaths, "get_user_temp_outputs_dir", lambda _user_id: outputs)

    def open_store(user_id):
        return CollectionsDatabase.from_backend(user_id, backend)

    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(open_store))
    try:
        with open_store(USER_ID) as db:
            yield db, outputs
    finally:
        backend.get_pool().close_all()


def create_export(db, outputs, *, expires=PAST):
    row = db.create_file_artifact(
        file_type="data_table",
        title="Roster",
        structured_json="{}",
        validation_json="{}",
        export_status="ready",
        export_format="csv",
        export_storage_path="file_1.csv",
        export_content_type="text/csv",
        export_bytes=3,
        export_expires_at=expires,
        retention_until=PAST,
    )
    path = outputs / row.export_storage_path
    path.write_bytes(b"old")
    return row, path


def deny_unlink(patch, path):
    unlink = Path.unlink

    def deny(self, *args, **kwargs):
        if self == path:
            raise PermissionError("private filename in driver error")
        return unlink(self, *args, **kwargs)

    patch.setattr(Path, "unlink", deny)


async def download(db, row):
    return await files.export_file_artifact(row.id, format="csv", cdb=db, current_user=SimpleNamespace(id=USER_ID))


async def collect():
    return await gc._purge_expired_exports_for_user(USER_ID, datetime.now(timezone.utc).isoformat())


async def test_unlink_failure_retains_expired_reference_and_retries(stores, monkeypatch):
    db, outputs = stores
    row, path = create_export(db, outputs)
    with monkeypatch.context() as patch:
        deny_unlink(patch, path)
        assert await collect() == (0, 0)
        with pytest.raises(HTTPException) as exc:
            await download(db, row)
        assert exc.value.detail == "export_expired"
        assert db.get_file_artifact(row.id).export_storage_path == path.name
    assert await collect() == (1, 1)
    assert not path.exists()
    assert await collect() == (0, 0)


async def test_gc_skips_refresh_reusing_historical_path(stores, monkeypatch):
    db, outputs = stores
    row, path = create_export(db, outputs)
    scan = CollectionsDatabase.list_file_artifacts_expired_exports

    def refresh_after_scan(store, *, now_iso):
        expired = scan(store, now_iso=now_iso)
        with CollectionsDatabase.for_user(USER_ID) as producer:
            path.write_bytes(b"replacement")
            producer.update_file_artifact_export(
                row.id,
                export_status="ready",
                export_format="csv",
                export_storage_path=path.name,
                export_bytes=11,
                export_content_type="text/csv",
                export_job_id="new",
                export_expires_at=FUTURE,
            )
        return expired

    monkeypatch.setattr(CollectionsDatabase, "list_file_artifacts_expired_exports", refresh_after_scan)
    assert await collect() == (0, 0)
    current = db.get_file_artifact(row.id)
    assert (current.export_status, current.export_storage_path, current.export_job_id) == ("ready", path.name, "new")
    assert path.read_bytes() == b"replacement"


async def test_published_replacement_survives_previous_download(stores, monkeypatch):
    db, outputs = stores
    row, historical = create_export(db, outputs, expires=FUTURE)
    response = await download(db, row)
    service = FileArtifactsService(db, user_id=USER_ID)

    async def registered(**kwargs):
        pass

    monkeypatch.setattr(service, "_register_generated_file_export", registered)
    await service.export_artifact_for_job(
        adapter=service.get_adapter("data_table"),
        structured={"columns": ["Name"], "rows": [["Fresh"]]},
        file_id=row.id,
        export_format="csv",
        options=FileCreateOptions(persist=True),
    )
    current = db.get_file_artifact(row.id)
    assert current.export_storage_path != historical.name
    assert Path(response.path).read_bytes() == b"old"
    await response.background()
    assert not historical.exists()
    assert db.get_file_artifact(row.id) == current
    assert b"Fresh" in (outputs / current.export_storage_path).read_bytes()


@pytest.mark.parametrize("writer_fails", [False, True])
async def test_stale_job_cannot_publish_or_reset_a_newer_export(stores, monkeypatch, writer_fails):
    from tldw_Server_API.app.core.exceptions import FileArtifactsJobError
    from tldw_Server_API.app.core.File_Artifacts.jobs_worker import _handle_export_job

    db, outputs = stores
    row = db.create_file_artifact(
        file_type="data_table",
        title="Roster",
        structured_json='{"columns":["Name"],"rows":[["old"]]}',
        validation_json="{}",
        export_status="pending",
        export_format="csv",
        export_job_id="1",
    )
    path = outputs / "new.csv"

    async def publish_during_registration(self, **kwargs):
        path.write_bytes(b"newer")
        with CollectionsDatabase.for_user(USER_ID) as producer:
            producer.update_file_artifact_export(
                row.id,
                export_status="ready",
                export_storage_path=path.name,
                export_format="csv",
                export_expires_at=FUTURE,
            )
        if writer_fails:
            raise OSError("stale writer")

    monkeypatch.setattr(FileArtifactsService, "_register_generated_file_export", publish_during_registration)
    job = {"id": 1, "owner_user_id": USER_ID, "payload": {"user_id": USER_ID, "file_id": row.id, "export_format": "csv"}}
    if writer_fails:
        with pytest.raises(FileArtifactsJobError):
            await _handle_export_job(job)
    else:
        result = await _handle_export_job(job)
        assert result == {"skipped": True, "status": "ready"}
    assert db.get_file_artifact(row.id).export_storage_path == path.name
    assert path.read_bytes() == b"newer"
    assert list(outputs.iterdir()) == [path]


async def test_stale_one_time_claim_cannot_consume_same_path_replacement(stores, monkeypatch):
    db, outputs = stores
    row, path = create_export(db, outputs, expires=FUTURE)
    original_claim = db.consume_file_artifact_export

    def refresh_then_claim(file_id, **claim):
        path.write_bytes(b"newer")
        with CollectionsDatabase.for_user(USER_ID) as producer:
            producer.update_file_artifact_export(
                row.id,
                export_status="ready",
                export_format="csv",
                export_storage_path=path.name,
                export_expires_at=FUTURE,
                export_content_type="text/csv",
            )
        return original_claim(file_id, **claim)

    with monkeypatch.context() as patch:
        patch.setattr(db, "consume_file_artifact_export", refresh_then_claim)
        with pytest.raises(HTTPException) as stale:
            await download(db, row)
        assert stale.value.status_code == 409
    assert db.get_file_artifact(row.id).export_consumed_at is None
    response = await download(db, row)
    assert Path(response.path).read_bytes() == b"newer"
    await response.background()
    with pytest.raises(HTTPException) as duplicate:
        await download(db, row)
    assert duplicate.value.detail == "export_consumed"


async def test_absent_export_and_historical_offset(stores):
    db, outputs = stores
    expires = (datetime.now(timezone(-timedelta(hours=8))) + timedelta(hours=1)).isoformat()
    row, path = create_export(db, outputs, expires=expires)
    assert await collect() == (0, 0)
    assert db.get_file_artifact(row.id).export_status == "ready"
    path.unlink()
    with pytest.raises(HTTPException) as missing:
        await download(db, row)
    assert missing.value.detail == "export_missing"
    assert db.get_file_artifact(row.id).export_storage_path is None
    assert await collect() == (0, 0)


async def test_failed_cleanup_is_retained_when_replaced(stores, monkeypatch):
    db, outputs = stores
    row, path = create_export(db, outputs)
    current_path = outputs / "next.csv"
    current_path.write_bytes(b"new")
    with monkeypatch.context() as patch:
        deny_unlink(patch, path)
        assert await collect() == (0, 0)
        db.update_file_artifact_export(
            row.id,
            export_status="ready",
            export_format="csv",
            export_storage_path=current_path.name,
            export_expires_at=FUTURE,
        )
    assert await collect() == (1, 1)
    assert not path.exists()
    assert db.get_file_artifact(row.id).export_storage_path == current_path.name
    assert current_path.read_bytes() == b"new"


async def test_collector_and_publisher_overlap_inside_physical_unlink(stores, monkeypatch):
    import asyncio
    import threading

    db, outputs = stores
    row, path = create_export(db, outputs)
    original_unlink = Path.unlink
    entered = threading.Event()
    started = threading.Event()
    release = threading.Event()

    def pause(self, *args, **kwargs):
        if self == path:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("cleanup did not resume")
        return original_unlink(self, *args, **kwargs)

    async def refresh():
        with CollectionsDatabase.for_user(USER_ID) as producer:
            service = FileArtifactsService(producer, user_id=USER_ID)

            async def registered(**kwargs):
                started.set()

            monkeypatch.setattr(service, "_register_generated_file_export", registered)
            await service.export_artifact_for_job(
                adapter=service.get_adapter("data_table"),
                structured={"columns": ["Name"], "rows": [["new"]]},
                file_id=row.id,
                export_format="csv",
                options=FileCreateOptions(persist=True),
            )

    monkeypatch.setattr(Path, "unlink", pause)
    cleanup = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(collect())))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        producing = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(refresh())))
        assert await asyncio.to_thread(started.wait, 10)
    finally:
        release.set()
    assert await cleanup == (1, 1)
    await producing
    fresh = db.get_file_artifact(row.id)
    assert fresh.export_status == "ready"
    assert b"new" in (outputs / fresh.export_storage_path).read_bytes()


async def test_inflight_historical_download_keeps_its_bytes_after_same_path_refresh(stores):
    db, outputs = stores
    row, path = create_export(db, outputs, expires=FUTURE)
    response = await download(db, row)
    path.write_bytes(b"newer")
    fresh = db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=path.name,
        export_expires_at=FUTURE,
    )
    import asyncio

    body = []

    async def receive():
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            body.append(message["body"])

    await response({"type": "http", "method": "GET", "headers": []}, receive, send)
    assert b"".join(body) == b"old"
    assert db.get_file_artifact(row.id) == fresh
    assert path.read_bytes() == b"newer"
    assert list(outputs.iterdir()) == [path]


async def test_expired_alias_cleanup_preserves_other_live_file(stores):
    db, outputs = stores
    row, alias = create_export(db, outputs)
    live = outputs / "live.csv"
    live.write_bytes(b"keep")
    alias.unlink()
    alias.symlink_to(live)
    with pytest.raises(HTTPException) as denied:
        await download(db, row)
    assert denied.value.detail == "export_expired"
    assert live.read_bytes() == b"keep"
    assert not alias.is_symlink()
    assert db.get_file_artifact(row.id).export_storage_path is None


async def test_pre_generation_store_reopens_and_cleans_its_original_file(stores):
    from tldw_Server_API.app.core.DB_Management import schema_once

    db, outputs = stores
    row, path = create_export(db, outputs)
    db.backend.execute("DROP TABLE file_artifact_export_cleanup")
    db.backend.execute("ALTER TABLE file_artifacts DROP COLUMN export_generation")
    schema_once.reset("collections")
    CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(db.backend))
    with CollectionsDatabase.for_user(USER_ID) as reopened:
        old = reopened.get_file_artifact(row.id)
        assert old.export_ref.generation == ""
        assert (old.title, old.export_storage_path, old.export_expires_at) == (row.title, path.name, PAST)
        assert await collect() == (1, 1)
    assert not path.exists()
    with CollectionsDatabase.for_user(USER_ID) as reopened:
        assert reopened.get_file_artifact(row.id).export_status == "none"
    assert await collect() == (0, 0)


async def test_gc_compares_expiry_when_older_publisher_preserves_generation(stores, monkeypatch):
    db, outputs = stores
    row, path = create_export(db, outputs)
    scan = CollectionsDatabase.list_file_artifacts_expired_exports

    def old_publisher_after_scan(store, *, now_iso):
        expired = scan(store, now_iso=now_iso)
        path.write_bytes(b"extended")
        db.backend.execute(
            "UPDATE file_artifacts SET export_expires_at = ?, export_bytes = ? WHERE id = ? AND user_id = ?",
            (FUTURE, 8, row.id, str(USER_ID)),
        )
        return expired

    monkeypatch.setattr(CollectionsDatabase, "list_file_artifacts_expired_exports", old_publisher_after_scan)
    assert await collect() == (0, 0)
    assert db.get_file_artifact(row.id).export_expires_at == FUTURE
    assert path.read_bytes() == b"extended"


async def test_shared_historical_name_is_kept_for_the_other_ready_artifact(stores):
    db, outputs = stores
    row, path = create_export(db, outputs)
    other = db.create_file_artifact(
        file_type="data_table",
        title="Newer",
        structured_json="{}",
        validation_json="{}",
        export_status="ready",
        export_format="csv",
        export_storage_path=path.name,
        export_expires_at=FUTURE,
    )
    assert await collect() == (1, 0)
    assert db.get_file_artifact(row.id).export_storage_path is None
    assert db.get_file_artifact(other.id).export_storage_path == path.name
    assert path.read_bytes() == b"old"


async def test_interrupted_historical_download_without_expiry_can_be_collected(stores):
    db, outputs = stores
    row, path = create_export(db, outputs, expires=None)
    response = await download(db, row)
    assert path.exists()
    snapshot = Path(response.path)
    assert snapshot.read_bytes() == b"old"
    future = (NOW + timedelta(days=10)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, future) == (2, 2)
    assert not path.exists()
    assert not snapshot.exists()
    assert db.get_file_artifact(row.id).export_consumed_at
    assert await gc._purge_expired_exports_for_user(USER_ID, future) == (0, 0)


async def test_historical_offset_does_not_collect_an_active_response(stores):
    db, outputs = stores
    deadline = (datetime.now(timezone(-timedelta(hours=8))) + timedelta(hours=2)).isoformat()
    row, path = create_export(db, outputs, expires=deadline)
    response = await download(db, row)
    assert await collect() == (0, 0)
    assert path.exists()
    assert Path(response.path).read_bytes() == b"old"
    await response.background()
    assert not path.exists()


async def test_gc_does_not_unlink_inflight_generation_download_past_expiry_before_recovery(stores):
    db, outputs = stores
    now = datetime.now(timezone.utc)
    expires_soon = (now + timedelta(seconds=30)).isoformat()
    row = db.create_file_artifact(
        file_type="data_table",
        title="Roster",
        structured_json="{}",
        validation_json="{}",
    )
    gen_name = f"file_{row.id}_{uuid4().hex}.csv"
    path = outputs / gen_name
    path.write_bytes(b"inflight")
    row = db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=gen_name,
        export_content_type="text/csv",
        export_bytes=8,
        export_expires_at=expires_soon,
    )

    response = await download(db, row)
    assert Path(response.path) == path

    after_expiry_before_recover = (now + timedelta(seconds=60)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, after_expiry_before_recover) == (0, 0)
    assert path.exists()
    assert Path(response.path).read_bytes() == b"inflight"
    assert db.get_file_artifact(row.id).export_storage_path == gen_name

    await response.background()
    assert not path.exists()
    assert db.get_file_artifact(row.id).export_status == "none"


async def test_replacing_consumed_export_preserves_recovery_window(stores):
    db, outputs = stores
    now = datetime.now(timezone.utc)
    expires_soon = (now + timedelta(seconds=30)).isoformat()
    row = db.create_file_artifact(
        file_type="data_table",
        title="Roster",
        structured_json="{}",
        validation_json="{}",
    )
    old_name = f"file_{row.id}_{uuid4().hex}.csv"
    old_path = outputs / old_name
    old_path.write_bytes(b"old-stream")
    row = db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=old_name,
        export_content_type="text/csv",
        export_bytes=10,
        export_expires_at=expires_soon,
    )

    response = await download(db, row)
    assert Path(response.path) == old_path

    new_name = f"file_{row.id}_{uuid4().hex}.csv"
    new_path = outputs / new_name
    new_path.write_bytes(b"new-export")
    db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=new_name,
        export_content_type="text/csv",
        export_bytes=10,
        export_expires_at=FUTURE,
    )

    after_expiry_before_recover = (now + timedelta(seconds=60)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, after_expiry_before_recover) == (0, 0)
    assert old_path.exists()
    assert Path(response.path).read_bytes() == b"old-stream"
    assert new_path.read_bytes() == b"new-export"

    after_recover = (now + timedelta(seconds=DEFAULT_EXPORT_TTL_SECONDS + 60)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, after_recover) == (1, 1)
    assert not old_path.exists()
    assert new_path.read_bytes() == b"new-export"
    assert db.get_file_artifact(row.id).export_storage_path == new_name


async def test_replacing_consumed_export_without_cleanup_row_uses_recovery_ttl(stores):
    db, outputs = stores
    now = datetime.now(timezone.utc)
    row = db.create_file_artifact(
        file_type="data_table",
        title="LegacyConsumed",
        structured_json="{}",
        validation_json="{}",
    )
    old_name = f"file_{row.id}_{uuid4().hex}.csv"
    old_path = outputs / old_name
    old_path.write_bytes(b"legacy-old")
    row = db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=old_name,
        export_content_type="text/csv",
        export_bytes=10,
        export_expires_at=None,
    )
    assert db.consume_file_artifact_export(
        row.id,
        consumed_at=now.isoformat(),
        expected=row.export_ref,
        cleanup_due_at=None,
    )

    new_name = f"file_{row.id}_{uuid4().hex}.csv"
    new_path = outputs / new_name
    new_path.write_bytes(b"fresh")
    db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="csv",
        export_storage_path=new_name,
        export_content_type="text/csv",
        export_bytes=5,
        export_expires_at=FUTURE,
    )

    before_ttl = (now + timedelta(seconds=60)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, before_ttl) == (0, 0)
    assert old_path.exists()
    assert old_path.read_bytes() == b"legacy-old"

    after_ttl = (now + timedelta(seconds=DEFAULT_EXPORT_TTL_SECONDS + 60)).isoformat()
    assert await gc._purge_expired_exports_for_user(USER_ID, after_ttl) == (1, 1)
    assert not old_path.exists()
    assert new_path.read_bytes() == b"fresh"
