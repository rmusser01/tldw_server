"""Real Jobs and connector receipts must survive interrupted callback delivery."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.exceptions import ConnectorServiceError
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.Jobs import manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
USE_SHARED_JOBS_POSTGRES = True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def stores(request, monkeypatch, tmp_path):
    backend = request.param
    if backend == "postgres":
        dsn = request.getfixturevalue("jobs_pg_dsn")
        pool = database.DatabasePool()
        path = None
    else:
        settings = database.get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path}/auth.db"})
        pool = database.DatabasePool(settings)
        path = tmp_path / "jobs.db"
        dsn = None

    class ScopedJobs(manager.JobManager):
        def __init__(self):
            super().__init__(path, backend=backend, db_url=dsn)

    async def get_pool():
        return pool

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    monkeypatch.setattr(manager, "JobManager", ScopedJobs)
    return pool, ScopedJobs()


@pytest.fixture
async def callbacks(stores):
    pool, jobs = stores
    try:
        async with pool.acquire_statement_autocommit() as db:
            await svc._ensure_tables(db)
            await db.execute(
                "INSERT INTO external_accounts(id,user_id,provider,display_name) "
                "VALUES (71,42,'drive','Docs'),(72,43,'onedrive','Office')"
            )
            await db.execute(
                "INSERT INTO external_sources(id,account_id,provider,remote_id,type) "
                "VALUES (81,71,'drive','one','folder'),(82,72,'onedrive','two','folder')"
            )
            for source_id, key in [(81, "token"), (82, "clientState")]:
                await svc.upsert_source_sync_state(
                    db,
                    source_id=source_id,
                    webhook_subscription_id=f"sub-{source_id}",
                    webhook_metadata={key: "callback-value"},
                )

        async def connection():
            async with pool.acquire_statement_autocommit() as db:
                yield db

        app = FastAPI()
        app.include_router(api.router)
        app.dependency_overrides[api.get_login_db_connection] = connection
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client, pool, jobs
    finally:
        await pool.close()


def notify(client, provider, request_id, *, number="1"):
    headers = {"X-Request-ID": request_id}
    url = f"/connectors/providers/{provider}/webhook"
    if provider == "drive":
        headers.update(
            {
                "X-Goog-Channel-Id": "sub-81",
                "X-Goog-Channel-Token": "callback-value",
                "X-Goog-Message-Number": number,
                "X-Goog-Resource-State": "change",
            }
        )
        return client.post(url, headers=headers)
    item = {"subscriptionId": "sub-82", "clientState": "callback-value", "resource": number}
    return client.post(url, headers=headers, json={"value": [item]})


@pytest.mark.parametrize(("provider", "owner", "source"), [("drive", 42, 81), ("onedrive", 43, 82)])
async def test_redeliver_interrupted_receipt_concurrently(callbacks, monkeypatch, provider, owner, source):
    client, pool, jobs = callbacks

    async def interrupted(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(svc, "create_import_job", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await notify(client, provider, "original")

    assert await pool.fetchval("SELECT COUNT(*) FROM external_webhook_receipts") == 1
    assert jobs.count_jobs(domain="connectors") == 0
    results = await asyncio.gather(notify(client, provider, "again"), notify(client, provider, "other"))
    assert [r.status_code for r in results] == [202, 202]
    bodies = [r.json() for r in results]
    assert sorted((b["queued_jobs"], b["duplicate_notifications"]) for b in bodies) == [(0, 1), (1, 0)]
    assert [s for b in bodies for s in b["source_ids"]] == [source]
    assert jobs.count_jobs(domain="connectors") == 1
    (job,) = jobs.list_jobs(domain="connectors", owner_user_id=str(owner))
    assert job["job_type"] == "incremental_sync"
    assert job["payload"]["source_id"] == source
    assert job["idempotency_key"]
    assert (await notify(client, provider, "third")).json()["status"] == "duplicate"


async def test_completed_job_recovers_after_receipt_acknowledgement_interruption(callbacks, monkeypatch):
    client, pool, jobs = callbacks
    submit = svc.create_import_job

    async def interrupted(*args, **kwargs):
        await submit(*args, **kwargs)
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(svc, "create_import_job", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await notify(client, "drive", "original")

    job = jobs.acquire_next_job(domain="connectors", queue="default", worker_id="delivery", lease_seconds=60)
    assert jobs.complete_job(job["id"], worker_id="delivery", lease_id=job["lease_id"])
    async with pool.acquire_statement_autocommit() as db:
        await svc.finish_source_sync_job(db, source_id=81, job_id=str(job["id"]), outcome="success")
    replay = await notify(client, "drive", "redelivered")
    assert replay.status_code == 202
    assert jobs.count_jobs(domain="connectors") == 1
    async with pool.acquire_statement_autocommit() as db:
        assert (await svc.get_source_sync_state(db, source_id=81))["active_job_id"] is None
    assert await pool.fetchval("SELECT submitted_job_id FROM external_webhook_receipts") == str(job["id"])


async def test_unconfirmed_enqueue_is_retryable_and_batch_counts_are_durable(callbacks, monkeypatch):
    client, _, jobs = callbacks
    item = {"subscriptionId": "sub-82", "clientState": "callback-value", "resource": "a"}
    batch = {"value": [item, item, {**item, "resource": "b"}, {"subscriptionId": "missing"}]}
    url = "/connectors/providers/onedrive/webhook"

    async def failed(*args, **kwargs):
        raise ConnectorServiceError("queue unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "create_import_job", failed)
        assert (await client.post(url, json=batch)).status_code == 503
    result = await client.post(url, json=batch)
    assert result.status_code == 202
    assert result.json() == {
        "provider": "onedrive",
        "status": "queued",
        "queued_jobs": 1,
        "duplicate_notifications": 1,
        "ignored_notifications": 1,
        "source_ids": [82],
    }
    assert (await client.post(url, json=batch)).json()["duplicate_notifications"] == 3
    assert jobs.count_jobs(domain="connectors", owner_user_id="43") == 1


async def test_reordered_onedrive_batch_has_one_durable_winner(callbacks):
    client, pool, jobs = callbacks
    url = "/connectors/providers/onedrive/webhook"
    items = [{"subscriptionId": "sub-82", "clientState": "callback-value", "resource": str(i)} for i in range(20)]
    replies = await asyncio.gather(
        client.post(url, json={"value": items}),
        client.post(url, json={"value": items[::-1]}),
    )
    assert [reply.status_code for reply in replies] == [202, 202]
    assert sorted((r.json()["queued_jobs"], r.json()["duplicate_notifications"]) for r in replies) == [(0, 20), (1, 0)]
    assert jobs.count_jobs(domain="connectors", owner_user_id="43") == 1
    assert await pool.fetchval("SELECT COUNT(DISTINCT delivery_key) FROM external_webhook_receipts") == 1
    assert await pool.fetchval("SELECT COUNT(submitted_job_id) FROM external_webhook_receipts") == len(items)


async def test_unverified_job_cannot_close_receipt_or_be_pruned(callbacks, monkeypatch):
    client, pool, jobs = callbacks

    async def fake_ack(*args, **kwargs):
        return {"id": "123", "source_id": 81, "status": "queued"}

    with monkeypatch.context() as patch:
        patch.setattr(svc, "create_import_job", fake_ack)
        response = await notify(client, "drive", "first")
    assert response.status_code == 503
    async with pool.acquire_statement_autocommit() as db:
        assert await svc.prune_webhook_receipts(db, older_than="2099-01-01T00:00:00Z") == 0
    assert (await notify(client, "drive", "again")).json()["queued_jobs"] == 1
    assert jobs.count_jobs(domain="connectors", owner_user_id="42") == 1


async def test_legacy_receipt_stays_duplicate_during_upgrade(stores):
    pool, jobs = stores
    try:
        async with pool.acquire_statement_autocommit() as db:
            legacy_table = """
                CREATE TABLE IF NOT EXISTS external_webhook_receipts (
                    id INTEGER PRIMARY KEY, provider TEXT NOT NULL, receipt_key TEXT NOT NULL,
                    source_id INTEGER, payload_hash TEXT, received_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (provider, receipt_key)
                )
                """
            if jobs.backend == "postgres":
                legacy_table = legacy_table.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY")
            await db.execute(legacy_table)
            await db.execute(
                "INSERT INTO external_webhook_receipts(provider, receipt_key, source_id) "
                "VALUES ('drive', 'original', 81)"
            )
            await svc._ensure_tables(db)
            assert await svc.submit_webhook_receipts(
                db, user_id=42, source_id=81, provider="drive", receipts=[("original", None)]
            ) == (0, 1)
            assert await svc.reserve_webhook_receipts(
                db,
                provider="drive",
                source_id=81,
                receipts={"original": None, "new": None},
                delivery_key="fresh",
                postgres=jobs.backend == "postgres",
            ) == {"fresh": 1}
        assert jobs.count_jobs(domain="connectors") == 0
    finally:
        await pool.close()


async def test_unrelated_active_job_leaves_new_event_retryable(callbacks):
    client, pool, jobs = callbacks
    assert (await notify(client, "drive", "repeated-request")).json()["queued_jobs"] == 1
    first = jobs.acquire_next_job(domain="connectors", queue="default", worker_id="active", lease_seconds=60)
    busy = await notify(client, "drive", "repeated-request", number="2")
    assert busy.status_code == 503
    assert jobs.complete_job(first["id"], worker_id="active", lease_id=first["lease_id"])
    async with pool.acquire_statement_autocommit() as db:
        await svc.finish_source_sync_job(db, source_id=81, job_id=str(first["id"]), outcome="success")
    second = await notify(client, "drive", "repeated-request", number="2")
    assert second.json()["queued_jobs"] == 1
    assert jobs.count_jobs(domain="connectors", owner_user_id="42") == 2
    assert await pool.fetchval("SELECT COUNT(DISTINCT submitted_job_id) FROM external_webhook_receipts") == 2


async def test_lost_source_reservation_cannot_acknowledge_cancelled_job(callbacks, monkeypatch):
    client, pool, jobs = callbacks
    reserve = svc.reserve_source_sync_job

    async def lose_race(db, *, source_id, job_id):
        winner = jobs.create_job(
            domain="connectors",
            queue="default",
            job_type="import",
            owner_user_id="42",
            payload={"user_id": 42, "source_id": source_id},
        )
        await reserve(db, source_id=source_id, job_id=str(winner["id"]))
        return await reserve(db, source_id=source_id, job_id=job_id)

    with monkeypatch.context() as patch:
        patch.setattr(svc, "reserve_source_sync_job", lose_race)
        reply = await notify(client, "drive", "first")
    assert reply.status_code == 503
    assert await pool.fetchval("SELECT submitted_job_id FROM external_webhook_receipts") is None
    job = jobs.acquire_next_job(domain="connectors", queue="default", worker_id="other", lease_seconds=60)
    assert job["job_type"] == "import"
    assert jobs.complete_job(job["id"], worker_id="other", lease_id=job["lease_id"])
    async with pool.acquire_statement_autocommit() as db:
        await svc.finish_source_sync_job(db, source_id=81, job_id=str(job["id"]), outcome="success")
    assert (await notify(client, "drive", "retry")).json()["queued_jobs"] == 1
    incremental = jobs.acquire_next_job(domain="connectors", queue="default", worker_id="sync", lease_seconds=60)
    assert incremental["job_type"] == "incremental_sync"
    assert await pool.fetchval("SELECT submitted_job_id FROM external_webhook_receipts") == str(incremental["id"])


async def test_replay_secures_source_when_interrupted_before_reservation(callbacks, monkeypatch):
    client, pool, jobs = callbacks

    async def interrupted(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(svc, "reserve_source_sync_job", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await notify(client, "drive", "first")

    (job,) = jobs.list_jobs(domain="connectors", owner_user_id="42")
    assert (await notify(client, "drive", "retry")).json()["queued_jobs"] == 1
    assert jobs.count_jobs(domain="connectors") == 1
    async with pool.acquire_statement_autocommit() as db:
        assert (await svc.get_source_sync_state(db, source_id=81))["active_job_id"] == str(job["id"])


async def test_busy_onedrive_source_does_not_starve_later_source_on_redelivery(callbacks):
    client, pool, jobs = callbacks
    async with pool.acquire_statement_autocommit() as db:
        await db.execute(
            "INSERT INTO external_accounts(id,user_id,provider,display_name) VALUES (73,44,'onedrive','Docs')"
        )
        await db.execute(
            "INSERT INTO external_sources(id,account_id,provider,remote_id,type) VALUES (83,73,'onedrive','three','folder')"
        )
        await svc.upsert_source_sync_state(
            db, source_id=83, webhook_subscription_id="sub-83", webhook_metadata={"clientState": "other"}
        )

    assert (await notify(client, "onedrive", "initial")).json()["queued_jobs"] == 1
    busy = jobs.acquire_next_job(domain="connectors", queue="default", worker_id="busy", lease_seconds=60)
    url = "/connectors/providers/onedrive/webhook"
    batch = {
        "value": [
            {"subscriptionId": "sub-82", "clientState": "callback-value", "resource": "2"},
            {"subscriptionId": "sub-83", "clientState": "other", "resource": "3"},
        ]
    }
    for _ in range(2):
        assert (await client.post(url, json=batch)).status_code == 503
        independent = jobs.list_jobs(domain="connectors", owner_user_id="44")
        assert len(independent) == 1
        assert independent[0]["payload"]["source_id"] == 83
        submitted = await pool.fetchval("SELECT submitted_job_id FROM external_webhook_receipts WHERE source_id=83")
        assert submitted == str(independent[0]["id"])

    assert jobs.complete_job(busy["id"], worker_id="busy", lease_id=busy["lease_id"])
    async with pool.acquire_statement_autocommit() as db:
        await svc.finish_source_sync_job(db, source_id=82, job_id=str(busy["id"]), outcome="success")
    retry = await client.post(url, json=batch)
    assert retry.status_code == 202
    assert retry.json()["source_ids"] == [82]
    assert retry.json()["queued_jobs"] == retry.json()["duplicate_notifications"] == 1
    assert jobs.count_jobs(domain="connectors") == 3
