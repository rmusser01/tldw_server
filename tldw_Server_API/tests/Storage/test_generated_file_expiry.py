"""Generated-file expiry through the native AuthNZ schemas and mounted Storage routes."""

import asyncio
from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from openpyxl import load_workbook

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import files, storage, storage_user_files
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import ensure_single_user_rbac_seed_if_needed, setup_database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos import generated_files_repo
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo, _TransactionBoundPool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_schemas import FileCreateRequest
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
from tldw_Server_API.app.core.File_Artifacts.jobs_worker import _handle_export_job
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.services.storage_cleanup_service import cleanup_expired_files
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService, reset_storage_service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
OWNER = 729
UTC = timezone.utc


@pytest.fixture(params=["sqlite", "postgres"])
async def store(request, tmp_path, monkeypatch):
    backend = request.param
    if backend == "postgres":
        # setup_database opens this URL with asyncpg and psycopg, and only asyncpg accepts ?timezone=.
        url = request.getfixturevalue("pg_temp_db")["dsn"] + "?options=-c%20timezone%3DPacific%2FHonolulu"
    else:
        url = f"sqlite:///{tmp_path / 'auth.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", str(OWNER))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    reset_settings()
    await reset_storage_service()
    await reset_users_db()
    await reset_db_pool()
    try:
        assert await setup_database()
        await ensure_single_user_rbac_seed_if_needed()
        pool = await get_db_pool()
        yield backend, AuthnzGeneratedFilesRepo(pool)
    finally:
        await reset_storage_service()
        await reset_users_db()
        await reset_db_pool()
        reset_settings()


async def register(repo, name, expires=None):
    return await repo.create_file(
        user_id=OWNER,
        filename=name,
        storage_path=name,
        file_category="export",
        source_feature="export",
        expires_at=expires,
        retention_policy="custom",
    )


def storage_app(repo):
    app = FastAPI()
    app.include_router(storage.router, prefix="/api/v1")
    app.dependency_overrides[storage.get_request_user] = lambda: SimpleNamespace(id=OWNER)
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=OWNER)
    app.dependency_overrides[storage_user_files._get_storage_service] = lambda: StorageQuotaService(
        db_pool=repo.db_pool
    )
    return app


async def test_native_create_reads_equivalent_instants(store):
    backend, repo = store
    instant = datetime(2031, 3, 5, 0, 18, 7, 716241, tzinfo=UTC)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=storage_app(repo)), base_url="http://test"
    ) as client:
        for value in (instant.astimezone(timezone(-timedelta(hours=7))), instant, instant.replace(tzinfo=None), None):
            record = await register(repo, "report", value)
            raw = await repo.db_pool.fetchone("SELECT expires_at FROM generated_files WHERE id = ?", record["id"])
            expected = instant.replace(tzinfo=None) if backend == "postgres" else instant.isoformat()
            assert raw["expires_at"] == (expected if value is not None else None)
            response = await client.get(f"/api/v1/storage/files/{record['id']}")
            assert response.status_code == 200, response.text
            expiry = response.json()["file"]["expires_at"]
            assert (datetime.fromisoformat(expiry) if expiry else None) == (instant if value is not None else None)


async def test_patch_preserves_the_instant_and_enforces_ownership(store):
    _, repo = store
    record = await register(repo, "draft")
    path = f"/api/v1/storage/files/{record['id']}"
    app = storage_app(repo)
    expected = datetime(2031, 3, 4, 22, 0, 0, 432198, tzinfo=UTC)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for value in ("2031-03-05T03:30:00.432198+05:30", "2031-03-04T22:00:00.432198Z", "2031-03-04T22:00:00.432198"):
            response = await client.patch(path, json={"expires_at": value})
            assert response.status_code == 200, response.text
            assert datetime.fromisoformat(response.json()["file"]["expires_at"]) == expected
        app.dependency_overrides[storage.get_request_user] = lambda: SimpleNamespace(id=OWNER + 1)
        assert (await client.patch(path, json={"expires_at": "2030-01-01T00:00:00Z"})).status_code == 403
        app.dependency_overrides[storage.get_request_user] = lambda: SimpleNamespace(id=OWNER)
        result = await client.patch(path, json={"folder_tag": "kept"})
        assert result.status_code == 200
        assert datetime.fromisoformat(result.json()["file"]["expires_at"]) == expected
        assert result.json()["file"]["retention_policy"] == "custom"


async def test_expiry_scan_orders_historical_offsets_and_ignores_live_or_deleted_files(store, tmp_path, monkeypatch):
    backend, repo = store
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: tmp_path))
    now = datetime.now(UTC)
    rows = {}
    for name, hours, offset in (("later-due", -1, 10), ("earliest", -2, 12), ("future", 1, -12), ("trashed", -3, 8)):
        record = await register(repo, name)
        (tmp_path / name).write_text(name)
        rows[name] = record["id"]
        instant = now + timedelta(hours=hours)
        raw = (
            instant.replace(tzinfo=None)
            if backend == "postgres"
            else instant.astimezone(timezone(timedelta(hours=offset, seconds=15))).isoformat()
        )
        await repo.db_pool.execute("UPDATE generated_files SET expires_at = ? WHERE id = ?", raw, record["id"])
    await repo.soft_delete_file(rows["trashed"])
    await register(repo, "no-expiry")
    if backend == "sqlite":
        for value in ("0000-corrupt", "0001-01-01T00:00:00+23:59"):
            malformed = await register(repo, "unknown-deadline")
            await repo.db_pool.execute("UPDATE generated_files SET expires_at = ? WHERE id = ?", value, malformed["id"])
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=storage_app(repo)), base_url="http://test"
            ) as client:
                response = await client.get(f"/api/v1/storage/files/{malformed['id']}")
                assert response.status_code == 200 and response.json()["file"]["expires_at"] is None
    async with repo.db_pool.transaction() as conn:
        bound = AuthnzGeneratedFilesRepo(_TransactionBoundPool(conn, postgres=backend == "postgres"))
        if backend == "postgres":
            # AuthNZ pins new sessions to UTC. Exercise a different zone only for this scan.
            assert await conn.fetchval("SELECT current_setting('TimeZone')") == "UTC"
            await conn.fetchval("SELECT set_config('TimeZone', 'Pacific/Honolulu', true)")
            assert await conn.fetchval("SELECT current_setting('TimeZone')") == "Pacific/Honolulu"
        assert [row["id"] for row in await bound.get_expired_files(limit=1)] == [rows["earliest"]]
        assert [row["id"] for row in await bound.get_expired_files()] == [rows["earliest"], rows["later-due"]]
    assert await cleanup_expired_files(StorageQuotaService(db_pool=repo.db_pool), repo) == 2
    assert (tmp_path / "future").exists() and (tmp_path / "trashed").exists()
    assert not (tmp_path / "earliest").exists() and not (tmp_path / "later-due").exists()


async def test_queued_workbook_registers_its_expiry_and_accounted_bytes(store, request, monkeypatch, tmp_path):
    backend, repo = store
    if backend == "postgres":
        config = request.getfixturevalue("pg_database_config")
        jobs = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
        jobs = JobManager(backend="sqlite", db_path=str(tmp_path / "jobs.db"))
    collections_backend = DatabaseBackendFactory.create_backend(config)
    monkeypatch.setattr(
        CollectionsDatabase,
        "for_user",
        staticmethod(lambda user_id: CollectionsDatabase.from_backend(user_id, collections_backend)),
    )
    monkeypatch.setattr(DatabasePaths, "get_user_temp_outputs_dir", staticmethod(lambda user_id: tmp_path))
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: tmp_path / "saved"))
    try:
        with CollectionsDatabase.for_user(OWNER) as db:
            artifact, status = await FileArtifactsService(db, user_id=OWNER, job_manager=jobs).create_artifact(
                FileCreateRequest(
                    file_type="data_table",
                    payload={"columns": ["Value"], "rows": [[0], [False], ["=A1"]]},
                    options={"persist": True},
                    export={"format": "xlsx", "mode": "url", "async_mode": "async"},
                )
            )
            assert status == 202
            job_id = int(artifact.export.job_id)
            job = jobs.get_job(job_id, owner_user_id=str(OWNER))
            worker = WorkerSDK(jobs, WorkerConfig(domain="files", queue=job["queue"], worker_id="expiry-test"))

            async def stop_worker(*_args):
                worker.stop()

            await asyncio.wait_for(worker.run(handler=_handle_export_job, on_completed=stop_worker), timeout=20)
            assert jobs.get_job(job_id, owner_user_id=str(OWNER))["status"] == "completed"
            row = db.get_file_artifact(artifact.file_id)
            app = storage_app(repo)
            app.include_router(files.router, prefix="/api/v1")
            app.dependency_overrides[files.get_collections_db_for_user] = lambda: db
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.get(f"/api/v1/files/{artifact.file_id}/export", params={"format": "xlsx"})
            assert response.status_code == 200
            data = response.content
        records, total = await repo.list_files(user_id=OWNER, file_category="spreadsheet")
        assert total == 1 and records[0]["is_transient"]
        assert parse_iso_utc(records[0]["expires_at"]).replace(microsecond=0) == parse_iso_utc(row.export_expires_at)
        assert (tmp_path / "saved" / records[0]["storage_path"]).read_bytes() == data
        assert (await repo.get_user_storage_usage(OWNER))["total_bytes"] == len(data)
        assert list(load_workbook(BytesIO(data)).active.values) == [("Value",), (0,), (False,), ("'=A1",)]
    finally:
        collections_backend.get_pool().close_all()


async def test_expiry_scan_observes_the_strict_microsecond_boundary(store, monkeypatch):
    backend, repo = store
    async with repo.db_pool.transaction() as conn:
        bound = AuthnzGeneratedFilesRepo(_TransactionBoundPool(conn, postgres=backend == "postgres"))
        if backend == "postgres":
            cutoff = (await conn.fetchval("SELECT CURRENT_TIMESTAMP AT TIME ZONE 'UTC'")).replace(tzinfo=UTC)
        else:
            cutoff = datetime(2031, 5, 4, 12, 0, 0, 2, tzinfo=UTC)

            class FrozenDatetime(datetime):
                @classmethod
                def now(cls, tz=None):
                    return cutoff.astimezone(tz)

            monkeypatch.setattr(generated_files_repo, "datetime", FrozenDatetime)
        for label, shift in (("equal", 0), ("later", 1), ("just-before", -1), ("earlier", -3)):
            record = await register(bound, label)
            instant = cutoff + timedelta(microseconds=shift)
            raw = (
                instant.replace(tzinfo=None)
                if backend == "postgres"
                else instant.astimezone(timezone(timedelta(hours=-3))).isoformat()
            )
            await bound.db_pool.execute("UPDATE generated_files SET expires_at = ? WHERE id = ?", raw, record["id"])
        assert [r["filename"] for r in await bound.get_expired_files()] == ["earlier", "just-before"]
