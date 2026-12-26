"""Exercise connector request admission against the real Jobs backends."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import asynccontextmanager, closing
from threading import get_ident

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.Jobs import manager

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def jobs(request, tmp_path, monkeypatch):
    backend = request.param
    postgres = backend == "postgres"
    dsn = request.getfixturevalue("jobs_pg_dsn") if postgres else None
    path = None if postgres else tmp_path / "jobs.db"

    class TestManager(manager.JobManager):
        def __init__(self):
            super().__init__(path, backend=backend, db_url=dsn)

    monkeypatch.setattr(manager, "JobManager", TestManager)
    return TestManager()


@pytest.fixture
async def client(tmp_path, monkeypatch):
    async with aiosqlite.connect(tmp_path / "sources.db", isolation_level=None) as db:
        db.row_factory = aiosqlite.Row
        await svc._ensure_tables(db)
        await db.execute("INSERT INTO external_accounts(id,user_id,provider) VALUES (1,7,'drive'),(2,8,'drive')")
        await db.execute(
            "INSERT INTO external_sources(id,account_id,provider,remote_id,type) VALUES "
            "(1,1,'drive','one','folder'),(2,1,'drive','two','folder'),(3,2,'drive','three','folder')"
        )

        class Pool:
            @asynccontextmanager
            async def transaction(self):
                yield db

        async def get_pool():
            return Pool()

        monkeypatch.setattr(database, "get_db_pool", get_pool)
        app = FastAPI()
        app.include_router(api.router)
        app.dependency_overrides[api.get_login_db_connection] = lambda: db
        app.dependency_overrides[api.get_auth_principal] = lambda user=7: AuthPrincipal(
            kind="user", user_id=int(user), roles=["user"]
        )
        app.dependency_overrides[api.get_org_policy_from_principal] = lambda: {
            "org_id": 1,
            "quotas_per_role": {"member": {"max_jobs_per_day": 1}},
        }
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
            yield session, db


async def test_last_slot_is_shared_by_import_and_sync_and_reusable_by_owner(jobs, client, monkeypatch):
    session, db = client
    urls = ("/connectors/sources/1/import", "/connectors/sources/2/sync")
    headers = {"X-Request-ID": "same-request"}
    ready = asyncio.Barrier(2)
    create = svc.create_import_job

    async def start_together(*args, **kwargs):
        await asyncio.wait_for(ready.wait(), timeout=10)
        return await create(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(svc, "create_import_job", start_together)
        results = await asyncio.gather(*(session.post(url, headers=headers) for url in urls))
    assert sorted(result.status_code for result in results) == [200, 429]
    winner = next(result for result in results if result.status_code == 200)
    response = winner.json()
    job = response.get("job", response)
    # A stale source link to another owner's active job cannot grant reuse.
    await svc.reserve_source_sync_job(db, source_id=3, job_id=job["id"])
    other = await session.post("/connectors/sources/3/import?user=8", headers=headers)
    assert other.status_code == 200 and other.json()["id"] != job["id"]
    claimed = jobs.acquire_next_job(
        domain="connectors", queue="default", worker_id="test", lease_seconds=60, owner_user_id="7"
    )
    assert str(claimed["id"]) == job["id"]
    url = winner.request.url
    active = (await session.post(url, headers=headers)).json()
    active_job = active.get("job", active)
    assert active_job["status"] == "running" and active_job["id"] == job["id"]
    assert jobs.complete_job(claimed["id"], worker_id="test", lease_id=claimed["lease_id"])
    replay = (await session.post(url, headers=headers)).json()
    replayed = replay.get("job", replay)
    assert replayed["status"] == "succeeded" and replayed["id"] == job["id"]
    state = await svc.get_source_sync_state(db, source_id=job["source_id"])
    assert state["active_job_id"] is None
    assert (await session.post(url, headers={"X-Request-ID": "different"})).status_code == 429


async def test_quota_and_creation_run_off_the_event_loop(jobs, client, monkeypatch):
    session, _ = client
    event_loop_thread = get_ident()
    connect = type(jobs)._connect
    threads = []

    def record_thread(self, *args, **kwargs):
        threads.append(get_ident())
        return connect(self, *args, **kwargs)

    monkeypatch.setattr(type(jobs), "_connect", record_thread)
    assert (await session.post("/connectors/sources/1/import")).status_code == 200
    assert threads and event_loop_thread not in threads


async def test_sqlite_daily_limit_uses_utc_creation_day_and_rolls_back_with_events(tmp_path, monkeypatch):
    path = tmp_path / "jobs.db"
    monkeypatch.setenv("JOBS_TEST_NOW_EPOCH", "1767225599")  # 2025-12-31 23:59:59 UTC
    args = {"domain": "connectors", "queue": "default", "job_type": "import", "owner_user_id": "7", "payload": {}}
    manager.JobManager(path, backend="sqlite").create_job(**args)
    monkeypatch.setenv("JOBS_TEST_NOW_EPOCH", "1767225600")
    current = manager.JobManager(path, backend="sqlite")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TRIGGER fail_event BEFORE INSERT ON job_events BEGIN SELECT RAISE(ABORT, 'event'); END")
        with pytest.raises(sqlite3.IntegrityError, match="event"):
            current.create_job(**args, submits_per_day_quota=1)
        conn.execute("DROP TRIGGER fail_event")
    assert current.create_job(**args, submits_per_day_quota=1)["status"] == "queued"
    with pytest.raises(ValueError, match="Quota exceeded"):
        current.create_job(**args, submits_per_day_quota=1)
