"""Exercise the mounted source catalog, scheduler and worker through the same AuthNZ pool."""

import asyncio
import io
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as api
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Ingestion_Sources.service import list_source_artifacts
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services import ingestion_sources_scheduler as scheduler
from tldw_Server_API.app.services import ingestion_sources_worker as worker

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _exercise_archive_catalog(pool: database.DatabasePool, tmp_path: Path, monkeypatch) -> None:
    """Follow an archive from HTTP upload through Jobs and back to the owner's item list."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("INGESTION_SOURCES_POLL_INTERVAL_SECONDS", "0.02")
    monkeypatch.setattr(database, "get_settings", lambda: pool.settings)
    monkeypatch.setattr(app_services(), "db_pool", pool)

    owner = api.User(id=741, username="catalog-owner")
    other = api.User(id=742, username="other-owner")
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_request_user] = lambda: owner
    app.dependency_overrides[api.check_rate_limit] = lambda: None
    route = "/api/v1/ingestion-sources"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post(f"{route}/", json={"source_type": "archive_snapshot", "sink_type": "notes"})
        assert created.status_code == 201, created.text
        source = created.json()
        assert type(source["id"]) is int and source["user_id"] == owner.id
        path = f"{route}/{source['id']}"
        assert (await client.get(f"{route}/")).json() == [source]
        schedule = {"interval_minutes": 30}
        patched = await client.patch(path, json={"schedule_enabled": True, "schedule": schedule})
        assert patched.status_code == 200, patched.text
        assert patched.json()["schedule_enabled"] is True and patched.json()["schedule_config"] == schedule

        app.dependency_overrides[api.get_request_user] = lambda: other
        assert (await client.get(f"{route}/")).json() == []
        assert (await client.get(path)).status_code == 404
        assert (await client.patch(path, json={"enabled": False})).status_code == 404
        app.dependency_overrides[api.get_request_user] = lambda: owner

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("alpha.md", "# Alpha\n\nObservatory notes.\n")
        uploaded = await client.post(f"{path}/archive", files={"archive": ("notes.zip", buffer.getvalue())})
        assert uploaded.status_code == 202, uploaded.text
        queued = uploaded.json()
        assert queued["snapshot_status"] == "staged" and queued["source_id"] == source["id"]
        async with pool.transaction() as db:
            (artifact,) = await list_source_artifacts(db, source_id=source["id"])
        assert Path(artifact["storage_path"]).read_bytes() == buffer.getvalue()

        jobs = JobManager()
        stop = asyncio.Event()
        task = asyncio.create_task(worker.run_ingestion_sources_worker(stop))
        try:
            async with asyncio.timeout(20):
                while (job := jobs.get_job(queued["job_id"]))["status"] not in {"completed", "failed", "cancelled"}:
                    await asyncio.sleep(0.02)
        finally:
            stop.set()
            await task
        assert job["status"] == "completed" and job["result"]["processed"] == 1
        synced = (await client.get(path)).json()
        assert synced["last_successful_snapshot_id"] == artifact["snapshot_id"]
        assert synced["active_job_id"] is None
        (item,) = (await client.get(f"{path}/items")).json()
        assert item["normalized_relative_path"] == "alpha.md" and item["present_in_source"] is True
        assert item["source_id"] == source["id"] and item["binding"]["note_id"]
        async with pool.transaction() as db:
            (active,) = await list_source_artifacts(db, source_id=source["id"])
        assert active["id"] == artifact["id"] and active["status"] == "active"

        await scheduler.get_ingestion_sources_scheduler()._scan_once()
        (scheduled,) = jobs.list_jobs(domain=worker.DOMAIN, job_type="scheduled_sync")
        assert scheduled["owner_user_id"] == str(owner.id)
        assert scheduled["payload"]["source_id"] == source["id"]
        app.dependency_overrides[api.get_request_user] = lambda: other
        assert (await client.get(f"{path}/items")).status_code == 404


async def test_archive_source_catalog_sqlite(tmp_path, monkeypatch) -> None:
    """The guarded SQLite AuthNZ pool supports the source lifecycle across connections."""
    pool = database.DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}"))
    await pool.initialize()
    try:
        await _exercise_archive_catalog(pool, tmp_path, monkeypatch)
    finally:
        await pool.close()


async def test_archive_source_catalog_postgres(test_db_pool, tmp_path, monkeypatch) -> None:
    """The same API and Jobs lifecycle works on the official native asyncpg fixture."""
    await _exercise_archive_catalog(test_db_pool, tmp_path, monkeypatch)
