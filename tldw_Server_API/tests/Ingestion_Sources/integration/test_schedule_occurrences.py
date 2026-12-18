"""Recurring source admission through native catalogs, Jobs and the mounted source API."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as api
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Ingestion_Sources.jobs import DOMAIN, enqueue_ingestion_source_job
from tldw_Server_API.app.core.Ingestion_Sources.service import create_source, get_source_by_id, start_source_sync_job
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services import ingestion_sources_scheduler as scheduler

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def exercise_occurrences(pool, tmp_path, monkeypatch, *, postgres: bool):
    owner = api.User(id=8712, username="schedule-owner")
    monkeypatch.setattr(database, "get_settings", lambda: pool.settings)
    monkeypatch.setattr(app_services(), "db_pool", pool)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    if postgres:
        monkeypatch.setenv("JOBS_DB_URL", str(pool.settings.DATABASE_URL))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("INGESTION_SOURCES_JOBS_QUEUE", "source-test")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_INGESTION_SOURCES", "source-test,source-next")
    monkeypatch.setenv("INGESTION_SOURCES_SCHEDULER_SCAN_SEC", "120")
    jobs = JobManager()
    assert jobs.backend == ("postgres" if postgres else "sqlite")
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_request_user] = lambda: owner
    app.dependency_overrides[api.check_rate_limit] = lambda: None
    first = int(datetime(2030, 3, 1, 12, 0, tzinfo=timezone.utc).timestamp())
    clock = [first]
    monkeypatch.setattr(scheduler, "_now_seconds", lambda: clock[0], raising=False)
    scan = scheduler._IngestionSourcesScheduler()._scan_once
    other_scan = scheduler._IngestionSourcesScheduler()._scan_once

    def scheduled(sid):
        return [j for j in jobs.list_jobs(domain=DOMAIN, job_type="scheduled_sync") if j["payload"]["source_id"] == sid]

    def complete(job):
        lease = jobs.acquire_next_job(domain=DOMAIN, queue=job["queue"], worker_id="source-worker", lease_seconds=60)
        assert lease and lease["uuid"] == job["uuid"]
        assert jobs.complete_job(lease["id"], worker_id="source-worker", lease_id=lease["lease_id"], enforce=True)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        root = "/api/v1/ingestion-sources"

        async def create(**changes):
            fields = {"source_type": "archive_snapshot", "sink_type": "notes", "schedule_enabled": True}
            response = await client.post(f"{root}/", json={**fields, **changes})
            assert response.status_code == 201, response.text
            return response.json()["id"]

        sid = await create(schedule={"interval_minutes": 15})
        disabled = await create(enabled=False)
        unscheduled = await create(schedule_enabled=False)
        await asyncio.gather(scan(), other_scan())
        (original,) = scheduled(sid)
        assert original["owner_user_id"] == str(owner.id) and original["queue"] == "source-test"
        assert not scheduled(disabled) and not scheduled(unscheduled)
        clock[0] += 900
        await scan()  # The first occurrence is still queued, with no active catalog worker.
        assert [j["uuid"] for j in scheduled(sid)] == [original["uuid"]]
        lease = await asyncio.to_thread(
            jobs.acquire_next_job,
            domain=DOMAIN,
            queue=original["queue"],
            worker_id="source-worker",
            lease_seconds=60,
        )
        assert lease and lease["uuid"] == original["uuid"]
        with jobs.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=str(owner.id)):
            with jobs.lock_live_lease(lease["id"], lease["lease_id"]) as owned:
                assert owned
                assert await asyncio.wait_for(scheduler._reserve_due(pool, jobs, sid, owner.id), timeout=3) is None
            assert jobs.complete_job(lease["id"], worker_id="source-worker", lease_id=lease["lease_id"], enforce=True)

        await asyncio.gather(other_scan(), scan())
        assert len(scheduled(sid)) == 2
        newer = next(j for j in scheduled(sid) if j["uuid"] != original["uuid"])
        await asyncio.to_thread(complete, newer)
        clock[0] += 899
        await scan()
        assert len(scheduled(sid)) == 2
        clock[0] += 1
        await asyncio.gather(scan(), other_scan())
        assert len(scheduled(sid)) == 3

        manual = [await client.post(f"{root}/{sid}/sync") for _ in range(2)]
        assert all(r.status_code == 202 for r in manual)
        assert len({r.json()["job_id"] for r in manual}) == 2
        assert len(scheduled(sid)) == 3

        active = await create()
        manual_job = enqueue_ingestion_source_job(user_id=owner.id, source_id=active)
        async with pool.transaction() as db:
            await start_source_sync_job(db, source_id=active, job_id=str(manual_job["id"]))
        await scan()
        assert scheduled(active) == []
        assert jobs.cancel_job(manual_job["id"])
        await scan()
        assert len(scheduled(active)) == 1

        stale = await create()
        reserve = scheduler._reserve_due

        async def disable_before_reservation(current_pool, jm, source_id, user_id):
            if source_id == stale:
                response = await client.patch(f"{root}/{stale}", json={"enabled": False})
                assert response.status_code == 200
            return await reserve(current_pool, jm, source_id, user_id)

        with monkeypatch.context() as patch:
            patch.setattr(scheduler, "_reserve_due", disable_before_reservation)
            await scan()
        assert (await client.get(f"{root}/{stale}")).json()["enabled"] is False
        assert scheduled(stale) == []

        legacy = await create()
        key = f"ingestion_source_schedule:{legacy}"

        def old_job(old_owner):
            return enqueue_ingestion_source_job(
                user_id=old_owner,
                source_id=legacy,
                job_type="scheduled_sync",
                idempotency_key=key,
            )

        old = old_job(owner.id)
        monkeypatch.setenv("INGESTION_SOURCES_JOBS_QUEUE", "source-next")
        second_old = old_job(owner.id)
        foreign = old_job(owner.id + 1)
        assert jobs.cancel_job(second_old["id"])
        monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
        assert (
            jobs.prune_jobs(
                statuses=["cancelled"],
                domain=DOMAIN,
                queue="source-next",
                job_type="scheduled_sync",
                older_than_days=0,
            )
            == 1
        )
        await scan()
        assert {r["uuid"] for r in scheduled(legacy)} == {old["uuid"], foreign["uuid"]}
        assert jobs.cancel_job(old["id"])
        # Historical Jobs store native PG instants and UTC text in SQLite.
        latest = datetime.fromisoformat(str(second_old["created_at"]))
        if latest.tzinfo is None:
            latest = latest.replace(tzinfo=timezone.utc)
        clock[0] = int(latest.timestamp()) + 119
        await scan()
        assert {r["uuid"] for r in scheduled(legacy)} == {old["uuid"], foreign["uuid"]}
        clock[0] = int(latest.timestamp()) + 1200
        await asyncio.gather(scan(), other_scan())
        owned = [r for r in scheduled(legacy) if r["owner_user_id"] == str(owner.id)]
        assert len(owned) == 2
        fresh = next(r for r in owned if r["uuid"] != old["uuid"])
        assert jobs.cancel_job(fresh["id"])
        # Empty schedule configuration falls back to the 120-second scan interval.
        clock[0] += 119
        await scan()
        assert len(scheduled(legacy)) == 3
        clock[0] += 1
        await scan()
        assert len(scheduled(legacy)) == 4


async def test_occurrences_sqlite(tmp_path, monkeypatch):
    pool = database.DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'catalog.db'}"))
    await pool.initialize()
    try:
        await exercise_occurrences(pool, tmp_path, monkeypatch, postgres=False)
    finally:
        await pool.close()


async def test_occurrences_postgres(test_db_pool, tmp_path, monkeypatch):
    await exercise_occurrences(test_db_pool, tmp_path, monkeypatch, postgres=True)


async def exercise_recovery(pool, tmp_path, monkeypatch, phase, *, postgres):
    """Reopen an old populated catalog, then interrupt dispatch on either side of the Jobs commit."""
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    if postgres:
        monkeypatch.setenv("JOBS_DB_URL", str(pool.settings.DATABASE_URL))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("INGESTION_SOURCES_JOBS_QUEUE", "default")
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_INGESTION_SOURCES", "relocated")
    async with pool.transaction() as db:
        source = await create_source(
            db,
            user_id=892,
            payload={
                "source_type": "archive_snapshot",
                "sink_type": "notes",
                "schedule_enabled": True,
                "schedule": {"interval_minutes": 10},
            },
        )
    if postgres:
        import asyncpg

        installer = await asyncpg.connect(str(pool.settings.DATABASE_URL))
        try:
            await installer.execute("DROP TABLE ingestion_source_schedule_occurrences")
        finally:
            await installer.close()
    else:
        with closing(sqlite3.connect(tmp_path / "catalog.db")) as installer:
            installer.execute("DROP TABLE ingestion_source_schedule_occurrences")

    restarted = database.DatabasePool(pool.settings)
    await restarted.initialize()
    try:
        async with restarted.acquire() as db:
            assert (await get_source_by_id(db, source_id=source["id"]))["schedule_config"] == {"interval_minutes": 10}
        monkeypatch.setattr(database, "get_settings", lambda: restarted.settings)
        monkeypatch.setattr(app_services(), "db_pool", restarted)
        epoch = [int(datetime.now(timezone.utc).timestamp()) + 10]
        monkeypatch.setattr(scheduler, "_now_seconds", lambda: epoch[0])
        manager = JobManager()
        monkeypatch.setattr(manager._clock, "now_utc", lambda: datetime.fromtimestamp(epoch[0], timezone.utc))
        monkeypatch.setattr(scheduler, "JobManager", lambda: manager)
        captured = []
        admit = manager.admit_idempotent_operation

        def lose_ack(command):
            captured.append(command)
            if phase == "after":
                admit(command)
            raise RuntimeError("simulated process interruption")

        with monkeypatch.context() as patch:
            patch.setattr(manager, "admit_idempotent_operation", lose_ack)
            await scheduler._IngestionSourcesScheduler()._scan_once()
        (original,) = captured
        jobs = manager.list_jobs(domain=DOMAIN, job_type="scheduled_sync")
        assert len(jobs) == (1 if phase == "after" else 0)
        monkeypatch.setenv("INGESTION_SOURCES_JOBS_QUEUE", "relocated")
        if phase == "after":
            assert manager.cancel_job(jobs[0]["id"])
            assert manager.prune_jobs(older_than_days=0, domain=DOMAIN, job_type="scheduled_sync") == 1
            await scheduler._IngestionSourcesScheduler()._scan_once()
            assert manager.list_jobs(domain=DOMAIN) == []
            archived = manager.replay_idempotent_operation(original)
            assert archived.job["uuid"] == jobs[0]["uuid"]
            # Simulate normal archive and receipt retention while the scheduler is offline.
            epoch[0] += 34 * 86400
            assert manager.prune_idempotency_receipts(now=manager._clock.now_utc()) == 1
        elif phase == "deadline":
            epoch[0] = int(original.receipt_expires_at.timestamp()) - 30 * 86400
        elif phase == "expired":
            epoch[0] += 34 * 86400
        else:
            epoch[0] += 1200  # The previous pending slot retains its original queue.
        await asyncio.gather(*[scheduler._IngestionSourcesScheduler()._scan_once() for _ in range(2)])
        (recovered,) = manager.list_jobs(domain=DOMAIN)
        assert recovered["queue"] == ("default" if phase in {"before", "deadline"} else "relocated")
        if phase in {"before", "deadline"}:
            assert manager.replay_idempotent_operation(original).job["uuid"] == recovered["uuid"]
        else:
            with pytest.raises(ValueError, match="30 days"):
                admit(original)
            assert len(manager.list_jobs(domain=DOMAIN)) == 1
    finally:
        await restarted.close()


@pytest.mark.parametrize("phase", ["before", "after", "deadline", "expired"])
async def test_recover_occurrence_sqlite(tmp_path, monkeypatch, phase):
    pool = database.DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'catalog.db'}"))
    await pool.initialize()
    try:
        await exercise_recovery(pool, tmp_path, monkeypatch, phase, postgres=False)
    finally:
        await pool.close()


@pytest.mark.parametrize("phase", ["before", "after", "deadline", "expired"])
async def test_recover_occurrence_postgres(test_db_pool, tmp_path, monkeypatch, phase):
    await exercise_recovery(test_db_pool, tmp_path, monkeypatch, phase, postgres=True)


async def test_schedule_config_uses_only_positive_integer_intervals(monkeypatch):
    monkeypatch.setenv("INGESTION_SOURCES_SCHEDULER_SCAN_SEC", "90")
    for config in (
        None,
        [],
        {},
        {"cron": "*"},
        {"interval_minutes": False},
        {"interval_minutes": "2"},
        {"interval_minutes": 0},
        {"interval_minutes": -1},
        {"interval_minutes": 1.5},
    ):
        assert scheduler._cadence_seconds(config) == 90
    assert scheduler._cadence_seconds({"interval_minutes": 2}) == 120
