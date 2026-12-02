"""Mounted Files submissions race native Jobs and independent Collections connections."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints.files import router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    reset_managed_sqlite_backends,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.File_Artifacts import jobs_worker
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
from tldw_Server_API.app.core.Jobs.manager import JobManager

PAYLOAD = {
    "file_type": "markdown_table",
    "title": "Roster",
    "payload": {"columns": ["Name"], "rows": [["Ada"]]},
    "export": {"format": "md", "mode": "url", "async_mode": "async"},
    "options": {"persist": True},
}


@dataclass
class FileHandoffRuntime:
    client: TestClient
    jobs: JobManager
    db: CollectionsDatabase
    temp: Path


@pytest.fixture(params=["sqlite", "postgres"])
def file_handoff_runtime(request, tmp_path, monkeypatch):
    """Use real native stores and owner-scoped Files routes without an external renderer."""
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        jobs_config = request.getfixturevalue("pg_secondary_database_config")
        cluster = urlsplit(request.getfixturevalue("pg_temp_db")["dsn"])
        jobs = JobManager(backend="postgres", db_url=cluster._replace(path=f"/{jobs_config.pg_database}").geturl())
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
        jobs = JobManager(tmp_path / "jobs.db", backend="sqlite")
        backend = DatabaseBackendFactory.create_backend(config)
    db = CollectionsDatabase.from_backend(41, backend)
    temp = tmp_path / "temp-exports"
    temp.mkdir()
    monkeypatch.setattr(DatabasePaths, "get_user_temp_outputs_dir", lambda uid: temp)
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", lambda uid: tmp_path / "outputs")
    monkeypatch.setattr(FileArtifactsService, "_get_jobs_manager", lambda self: jobs)
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", lambda user_id: CollectionsDatabase.from_backend(user_id, backend)
    )
    from tldw_Server_API.app.core.File_Artifacts import file_artifacts_service as files_service

    records = {}

    async def existing(_user, generation):
        return records.get(generation)

    async def account(self, **kwargs):
        if "generation" not in kwargs:
            return None
        generation = kwargs["generation"]
        directory = DatabasePaths.get_user_outputs_dir(41)
        directory.mkdir(exist_ok=True)
        (directory / generation).write_bytes(kwargs["content"])
        records[generation] = {
            "storage_path": generation,
            "file_size_bytes": len(kwargs["content"]),
            "mime_type": kwargs["content_type"],
            "expires_at": kwargs["expires_at"],
        }
        return records[generation]

    monkeypatch.setattr(files_service, "registered_export", existing)
    monkeypatch.setattr(FileArtifactsService, "_register_generated_file_export", account)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=41, username="file-owner", is_active=True)
    app.dependency_overrides[get_collections_db_for_user] = lambda: db
    try:
        with scoped_context(user_id=41), TestClient(app) as client:
            yield FileHandoffRuntime(client, jobs, db, temp)
    finally:
        if request.param == "sqlite":
            reset_managed_sqlite_backends(backends=[backend])


def test_worker_can_finish_before_submission_returns(file_handoff_runtime, monkeypatch):
    case = file_handoff_runtime
    create = case.jobs.create_job

    def finish_before_return(**kwargs):
        job = create(**kwargs)
        with ThreadPoolExecutor(max_workers=1) as worker:
            claimed = case.jobs.get_job(job["id"])
            worker.submit(asyncio.run, jobs_worker._handle_export_job(claimed)).result(timeout=10)
        return job

    monkeypatch.setattr(case.jobs, "create_job", finish_before_return)
    response = case.client.post("/api/v1/files/create", json=PAYLOAD)
    assert response.status_code == 202, response.text  # nosec B101
    artifact = response.json()["artifact"]
    retrieved = case.client.get(f"/api/v1/files/{artifact['file_id']}").json()["artifact"]
    assert retrieved["export"]["status"] == "ready"  # nosec B101
    download = case.client.get(retrieved["export"]["url"])
    assert download.status_code == 200  # nosec B101
    assert b"Ada" in download.content  # nosec B101


def test_retry_after_admission_or_lost_response_reuses_the_same_job(file_handoff_runtime, monkeypatch):
    case = file_handoff_runtime
    create = case.jobs.create_job
    admitted = []

    def lose_response(**kwargs):
        job = create(**kwargs)
        admitted.append(case.jobs.get_job(job["id"]))
        raise ConnectionError("response lost after Jobs committed")

    with monkeypatch.context() as patch:
        patch.setattr(case.jobs, "create_job", lose_response)
        first = case.client.post("/api/v1/files/create", headers={"Idempotency-Key": "file-upload-one"}, json=PAYLOAD)
    assert first.status_code in (202, 500, 503)  # nosec B101
    retry = case.client.post("/api/v1/files/create", headers={"Idempotency-Key": "file-upload-one"}, json=PAYLOAD)
    assert retry.status_code == 202, retry.text  # nosec B101
    artifact = retry.json()["artifact"]
    assert artifact["file_id"] == admitted[0]["payload"]["file_id"]  # nosec B101
    assert int(artifact["export"]["job_id"]) == int(admitted[0]["id"])  # nosec B101
    asyncio.run(jobs_worker._handle_export_job(admitted[0]))
    assert case.client.get(f"/api/v1/files/{artifact['file_id']}").json()["artifact"]["export"]["status"] == "ready"  # nosec B101


def test_worker_recovers_an_unadmitted_intent_after_restart(file_handoff_runtime, monkeypatch):
    case = file_handoff_runtime
    with monkeypatch.context() as patch:

        def offline(**kwargs):
            raise ConnectionError("Jobs unavailable before admission")

        patch.setattr(case.jobs, "create_job", offline)
        assert case.client.post("/api/v1/files/create", json=PAYLOAD).status_code >= 500  # nosec B101
    service = FileArtifactsService(case.db, user_id=41, job_manager=case.jobs)
    assert service.recover_pending_exports() == 1  # nosec B101
    assert service.recover_pending_exports() == 0  # nosec B101
    row = case.db.backend.execute("SELECT id, export_job_id FROM file_artifacts WHERE user_id = ?", ("41",)).first
    asyncio.run(jobs_worker._handle_export_job(case.jobs.get_job(int(row["export_job_id"]))))
    assert case.client.get(f"/api/v1/files/{row['id']}").json()["artifact"]["export"]["status"] == "ready"  # nosec B101


def test_temporary_write_error_keeps_pending_until_retry(file_handoff_runtime, monkeypatch):
    case = file_handoff_runtime
    resp = case.client.post("/api/v1/files/create", json=PAYLOAD)
    artifact = resp.json()["artifact"]
    job = case.jobs.get_job(int(artifact["export"]["job_id"]))
    with monkeypatch.context() as patch:

        async def unavailable(*args, **kwargs):
            raise OSError("temporary storage failure")

        patch.setattr(FileArtifactsService, "_export_sync", unavailable)
        with pytest.raises(jobs_worker.FileArtifactsJobError) as error:
            asyncio.run(jobs_worker._handle_export_job(job))
        assert error.value.retryable  # nosec B101
    assert case.db.get_file_artifact(artifact["file_id"]).export_status == "pending"  # nosec B101
    asyncio.run(jobs_worker._handle_export_job(job))
    row = case.db.get_file_artifact(artifact["file_id"])
    assert row.export_status == "ready" and (case.temp / row.export_storage_path).read_bytes()  # nosec B101


def test_partial_url_write_is_removed_before_retry(file_handoff_runtime, monkeypatch):
    from tldw_Server_API.app.core.File_Artifacts import file_artifacts_service as files

    case = file_handoff_runtime
    service = FileArtifactsService(case.db, user_id=41)
    original = files.aiofiles.open

    class InterruptedWrite:
        def __init__(self, *args, **kwargs):
            self.context = original(*args, **kwargs)

        async def __aenter__(self):
            self.file = await self.context.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await self.context.__aexit__(*args)

        async def write(self, content):
            await self.file.write(content[:2])
            raise OSError("filesystem temporarily unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(files.aiofiles, "open", InterruptedWrite)
        with pytest.raises(OSError):
            asyncio.run(service._write_export_file(1, "md", b"original bytes"))
    assert list(case.temp.iterdir()) == []  # nosec B101
    filename, size = asyncio.run(service._write_export_file(1, "md", b"original bytes"))
    assert (case.temp / filename).read_bytes() == b"original bytes" and size == 14  # nosec B101


def test_conflicting_http_replay_keeps_original_owner_and_bytes(file_handoff_runtime):
    case = file_handoff_runtime
    key = {"Idempotency-Key": "fixed-key"}
    first = case.client.post("/api/v1/files/create", headers=key, json=PAYLOAD).json()["artifact"]
    conflict = case.client.post("/api/v1/files/create", headers=key, json={**PAYLOAD, "title": "different"})
    assert conflict.status_code == 409  # nosec B101
    case.db.delete_file_artifact(first["file_id"], hard=True)
    assert case.client.post("/api/v1/files/create", headers=key, json=PAYLOAD).status_code == 409  # nosec B101
    replacement = case.client.post("/api/v1/files/create", json=PAYLOAD).json()["artifact"]
    assert replacement["export"]["job_id"] != first["export"]["job_id"]  # nosec B101
    old_job = case.jobs.get_job(int(first["export"]["job_id"]))
    if replacement["file_id"] == first["file_id"]:  # SQLite may reuse a deleted INTEGER PRIMARY KEY.
        assert asyncio.run(jobs_worker._handle_export_job(old_job))["skipped"]  # nosec B101
    assert case.db.get_file_artifact(replacement["file_id"]).export_status == "pending"  # nosec B101


@pytest.mark.parametrize("invalid", ["format", "json", "content"])
def test_historical_pending_job_rejects_permanent_inputs_once(file_handoff_runtime, invalid, monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.File_Artifacts import file_artifacts_service as files
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

    case = file_handoff_runtime
    row = case.db.create_file_artifact(
        file_type="markdown_table",
        title="Historical record",
        structured_json={
            "format": '{"columns":["A"],"rows":[["x"]]}',
            "json": "{broken",
            "content": '{"columns":[],"rows":[]}',
        }[invalid],
        validation_json="{}",
    )
    fmt = "xlsx" if invalid == "format" else "md"
    job = case.jobs.create_job(
        domain="files",
        queue="default",
        job_type="file_artifact_export",
        owner_user_id="41",
        payload={"file_id": row.id, "user_id": "41", "export_format": fmt},
        max_retries=3,
    )
    case.db.update_file_artifact_export(
        row.id, export_status="pending", export_format=fmt, export_job_id=str(job["id"])
    )
    monkeypatch.setattr(files, "abandon_job_export", AsyncMock())
    sdk = WorkerSDK(case.jobs, WorkerConfig(domain="files", queue="default", worker_id="legacy-files"))
    errors = []

    async def consume(claim):
        try:
            return await jobs_worker._handle_export_job(claim)
        except jobs_worker.FileArtifactsJobError as exc:
            errors.append(exc)
            raise
        finally:
            sdk.stop()

    asyncio.run(sdk.run(handler=consume, on_failed=jobs_worker._record_terminal_failure))
    assert len(errors) == 1 and not errors[0].retryable  # nosec B101
    assert case.jobs.get_job(job["id"])["status"] == "failed"  # nosec B101
    assert case.db.get_file_artifact(row.id).export_status == "none"  # nosec B101
    assert list(case.temp.iterdir()) == []  # nosec B101


def test_production_worker_discovers_interrupted_submission(file_handoff_runtime, monkeypatch, tmp_path):
    case = file_handoff_runtime
    with monkeypatch.context() as offline:

        def refuse(**_kwargs):
            raise ConnectionError("no acknowledgement")

        offline.setattr(case.jobs, "create_job", refuse)
        assert case.client.post("/api/v1/files/create", json=PAYLOAD).status_code >= 500  # nosec B101
    if case.jobs.backend == "postgres":
        monkeypatch.setattr(jobs_worker, "get_content_backend", lambda _config: case.db.backend)
    else:
        root = tmp_path / "owners"
        (root / "41").mkdir(parents=True)
        monkeypatch.setattr(DatabasePaths, "get_user_db_base_dir", lambda: root)
        monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda _user: tmp_path / "collections.db")
        monkeypatch.setattr(jobs_worker, "get_content_backend", lambda _config: None)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: case.jobs)

    async def run_until_ready():
        stop = asyncio.Event()
        running = asyncio.create_task(jobs_worker.run_file_artifacts_jobs_worker(stop))
        try:
            async with asyncio.timeout(8):
                while True:
                    row = case.db.backend.execute(
                        "SELECT export_status FROM file_artifacts WHERE user_id = ?", ("41",)
                    ).first
                    if row["export_status"] == "ready":
                        break
                    await asyncio.sleep(0.02)
        finally:
            stop.set()
            await asyncio.wait_for(running, 5)

    asyncio.run(run_until_ready())
    row = case.db.backend.execute("SELECT id, export_job_id FROM file_artifacts WHERE user_id = ?", ("41",)).first
    assert case.jobs.get_job(int(row["export_job_id"]))["status"] == "completed"  # nosec B101
    assert b"Ada" in case.client.get(f"/api/v1/files/{row['id']}/export?format=md").content  # nosec B101


def test_old_jobs_cannot_attach_to_another_generation(file_handoff_runtime):
    case = file_handoff_runtime
    live = case.client.post("/api/v1/files/create", json=PAYLOAD).json()["artifact"]
    other = case.jobs.create_job(
        domain="files",
        queue="default",
        job_type="file_artifact_export",
        owner_user_id="41",
        payload={"file_id": live["file_id"], "user_id": "41", "export_format": "md"},
    )
    assert asyncio.run(jobs_worker._handle_export_job(case.jobs.get_job(other["id"])))["skipped"]  # nosec B101
    assert case.db.get_file_artifact(live["file_id"]).export_job_id == live["export"]["job_id"]  # nosec B101
    assert list(case.temp.iterdir()) == []  # nosec B101


def test_archived_job_supplies_lost_numeric_receipt(file_handoff_runtime, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

    case = file_handoff_runtime
    headers = {"Idempotency-Key": "retained-receipt"}
    with monkeypatch.context() as stopped:
        stopped.setattr(FileExportHandoffs, "attach_job", lambda *args: None)
        orig = case.client.post("/api/v1/files/create", headers=headers, json=PAYLOAD).json()["artifact"]
        worker = WorkerSDK(case.jobs, WorkerConfig(domain="files", queue="default", worker_id="before-prune"))

        async def run(job):
            try:
                return await jobs_worker._handle_export_job(job)
            finally:
                worker.stop()

        asyncio.run(worker.run(handler=run))
    assert case.db.get_file_artifact(orig["file_id"]).export_job_id is None  # nosec B101
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")

    class Later:
        def now_utc(self):
            return datetime.now(timezone.utc) + timedelta(days=60)

    monkeypatch.setattr(case.jobs, "_clock", Later())
    assert case.jobs.prune_jobs(domain="files", older_than_days=0) == 1  # nosec B101
    replay = case.client.post("/api/v1/files/create", headers=headers, json=PAYLOAD).json()["artifact"]
    assert replay["export"]["job_id"] == orig["export"]["job_id"]  # nosec B101
    assert b"Ada" in case.client.get(replay["export"]["url"]).content  # nosec B101


@pytest.mark.parametrize("outcome", ["pending", "ledger_pending", "none", "published_and_consumed"])
def test_sdk_completes_only_a_published_generation(file_handoff_runtime, monkeypatch, outcome):
    """A competing publication may have been downloaded between the fence and acknowledgement."""
    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

    case = file_handoff_runtime
    response = case.client.post("/api/v1/files/create", json=PAYLOAD)
    assert response.status_code == 202, response.text  # nosec B101
    artifact = response.json()["artifact"]
    file_id, job_id = artifact["file_id"], int(artifact["export"]["job_id"])
    if outcome in {"pending", "ledger_pending"}:
        if outcome == "pending":
            table, condition = "file_artifacts", "OLD.export_status='pending' AND NEW.export_status='ready'"
        else:
            table, condition = "file_export_handoffs", "OLD.published=FALSE AND NEW.published=TRUE"
        # Native suppression reports zero affected rows instead of raising an exception.
        if case.jobs.backend == "postgres":
            ddl = f"""
                CREATE FUNCTION suppress_test_publication() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN RETURN NULL; END $$;
                CREATE TRIGGER suppress_publication BEFORE UPDATE ON {table}
                FOR EACH ROW WHEN ({condition}) EXECUTE FUNCTION suppress_test_publication();
            """
        else:
            ddl = f"""
                CREATE TRIGGER suppress_publication BEFORE UPDATE ON {table}
                WHEN {condition} BEGIN SELECT RAISE(IGNORE); END;
            """
        case.db.backend.create_tables(ddl)
    else:
        publish = FileExportHandoffs.publish

        def race(store, intent, **kwargs):
            if outcome == "none":
                case.db.update_file_artifact_export(file_id, export_status="none", export_job_id=str(job_id))
            else:
                assert publish(store, intent, **kwargs)  # nosec B101
                download = case.client.get(f"/api/v1/files/{file_id}/export", params={"format": "md"})
                assert download.status_code == 200 and b"Ada" in download.content  # nosec B101
            return publish(store, intent, **kwargs)

        monkeypatch.setattr(FileExportHandoffs, "publish", race)

    sdk = WorkerSDK(case.jobs, WorkerConfig(domain="files", queue="default", worker_id="fence-check", retry_backoff_seconds=0))
    failures = []

    async def consume(job):
        try:
            return await jobs_worker._handle_export_job(job)
        except jobs_worker.FileArtifactsJobError as exc:
            failures.append(exc.retryable)
            raise
        finally:
            sdk.stop()

    asyncio.run(sdk.run(handler=consume))
    receipt = FileExportHandoffs(case.db).get(file_id)
    if outcome == "published_and_consumed":
        assert receipt.published and case.jobs.get_job(job_id)["status"] == "completed"  # nosec B101
        assert case.client.get(f"/api/v1/files/{file_id}/export", params={"format": "md"}).status_code == 409  # nosec B101
    else:
        assert not receipt.published and case.db.get_file_artifact(file_id).export_status == ("none" if outcome == "none" else "pending")  # nosec B101
        assert case.jobs.get_job(job_id)["status"] == "queued" and failures == [True]  # nosec B101
