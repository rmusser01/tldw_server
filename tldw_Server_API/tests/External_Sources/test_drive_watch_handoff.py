"""Durable Drive renewal with injected provider failures and real connector storage."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from secrets import token_bytes
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.External_Sources import google_drive
from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncWebhookSubscription
from tldw_Server_API.app.services.connectors_sync_scheduler import _ConnectorsSyncScheduler
from tldw_Server_API.tests.External_Sources.test_connectors_sync_storage import _create_account_and_source

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

CALLBACK = "https://example.org/drive"
OLD = FileSyncWebhookSubscription(
    "old",
    "2025-02-01T00:00:00Z",
    {"callback_url": CALLBACK, "pageToken": "page", "resourceId": "r1", "clientState": "state"},
)
NEW = FileSyncWebhookSubscription("new", "2099-02-01T00:00:00Z", {**OLD.metadata, "resourceId": "r2"})


@pytest.fixture(autouse=True)
def envelope_key(monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(32)).decode("ascii"))


class SQLitePool:
    def __init__(self, path):
        self.path = path

    @asynccontextmanager
    async def transaction(self):
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("BEGIN")
            yield db
            await db.commit()


async def seed(pool):
    async with pool.transaction() as db:
        _, source = await _create_account_and_source(db)
        sid = source["id"]
        await svc.upsert_source_sync_state(
            db,
            source_id=sid,
            active_job_id="11",
            cursor="checkpoint",
            webhook_status="active",
            webhook_subscription_id="old",
            webhook_expires_at=OLD.expires_at,
            webhook_metadata=OLD.metadata,
        )
        return sid


async def state(pool, sid):
    async with pool.transaction() as db:
        return await svc.get_source_sync_state(db, source_id=sid)


async def reconcile(pool, sid, register, stop, job="11", check=lambda: None):
    from tldw_Server_API.app.core.External_Sources.drive_watch import handoff_drive_watch

    row = await state(pool, sid)
    return await handoff_drive_watch(
        pool,
        source_id=sid,
        job_id=job,
        current=FileSyncWebhookSubscription(
            row["webhook_subscription_id"], str(row["webhook_expires_at"]), row["webhook_metadata"]
        ),
        register=register,
        stop=stop,
        check_lease=check,
    )


async def test_provider_failure_leaves_old_watch_running(monkeypatch):
    provider = google_drive.GoogleDriveConnector()
    stop = AsyncMock()
    monkeypatch.setattr(provider, "revoke_webhook", stop)
    monkeypatch.setattr(provider, "subscribe_webhook", AsyncMock(side_effect=TimeoutError()))
    with pytest.raises(TimeoutError):
        await provider.renew_webhook({}, subscription=OLD)
    stop.assert_not_awaited()


async def verify_recovery(pool):
    sid = await seed(pool)
    register = AsyncMock(return_value=NEW)
    calls = []

    async def stop(previous):
        current = await state(pool, sid)
        assert current["webhook_subscription_id"] == "new"
        assert current["webhook_metadata"]["clientState"] == "state"
        assert current["cursor"] == "checkpoint"
        assert (previous.subscription_id, previous.metadata["resourceId"]) == ("old", "r1")
        calls.append("stop")
        if len(calls) == 1:
            raise asyncio.CancelledError
        return True

    with pytest.raises(asyncio.CancelledError):
        await reconcile(pool, sid, register, stop)
    async with pool.transaction() as db:
        assert await svc.get_source_by_webhook_subscription(db, provider="drive", subscription_id="old") is None
        active = await svc.get_source_by_webhook_subscription(db, provider="drive", subscription_id="new")
        assert active["id"] == sid
        for expected in (True, False):
            assert (
                await svc.record_webhook_receipt(
                    db, provider="drive", source_id=sid, receipt_key="new:1:change:r2", payload_hash="digest"
                )
                is expected
            )
    await reconcile(pool, sid, register, stop)
    await reconcile(pool, sid, register, stop)
    register.assert_awaited_once()
    assert calls == ["stop", "stop"]
    async with pool.transaction() as db:
        await svc.finish_source_sync_job(db, source_id=sid, job_id="11", outcome="success")
        source = next(r for r in await svc.list_sources_for_scheduler(db) if r["id"] == sid)
        scheduler = _ConnectorsSyncScheduler()
        assert scheduler._select_job_type(source, now=datetime.now(UTC)) == "incremental_sync"
        row = await svc.start_source_sync_job(db, source_id=sid, job_id="12")
        await svc.acknowledge_drive_watch_sync(db, source_id=sid, job_id="12", previous=row)
        await svc.finish_source_sync_job(db, source_id=sid, job_id="12", outcome="success")
        source = next(r for r in await svc.list_sources_for_scheduler(db) if r["id"] == sid)
        assert scheduler._select_job_type(source, now=datetime.now(UTC)) is None


async def test_interrupted_retirement_replays_sqlite(tmp_path):
    await verify_recovery(SQLitePool(tmp_path / "drive.db"))


@pytest.mark.postgres
async def test_interrupted_retirement_replays_postgres(isolated_test_environment):
    _, database = isolated_test_environment
    pool = DatabasePool()
    try:
        async with pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == database
        await verify_recovery(pool)
    finally:
        await pool.close()


@pytest.mark.parametrize("committed", [False, True])
async def test_failed_or_ambiguous_commit_never_stops_the_durable_watch(tmp_path, committed):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)
    register = AsyncMock(return_value=NEW)
    stop = AsyncMock(return_value=True)
    transact = pool.transaction
    pending = True

    @asynccontextmanager
    async def fail_switch():
        nonlocal pending
        async with transact() as db:
            yield db
            changed = (await svc.get_source_sync_state(db, source_id=sid))["webhook_subscription_id"] == "new"
            fail = pending and changed
            if fail:
                pending = False
                if not committed:
                    raise RuntimeError("rollback")
        if fail:
            raise RuntimeError("commit response lost")

    pool.transaction = fail_switch
    with pytest.raises(RuntimeError):
        await reconcile(pool, sid, register, stop)
    row = await state(pool, sid)
    assert row["webhook_subscription_id"] == ("new" if committed else "old")
    assert [c.args[0].subscription_id for c in stop.await_args_list] == ([] if committed else ["new"])
    if committed:
        await reconcile(pool, sid, register, stop)
        register.assert_awaited_once()
        assert stop.await_args.args[0].subscription_id == "old"
    else:
        assert row["webhook_metadata"] == OLD.metadata


async def test_replaced_owner_cannot_publish_or_retire_active_channel(tmp_path):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)

    async def register(old):
        async with pool.transaction() as db:
            await svc.upsert_source_sync_state(db, source_id=sid, active_job_id="22")
        return NEW

    stop = AsyncMock(return_value=True)
    with pytest.raises(RuntimeError):
        await reconcile(pool, sid, register, stop)
    row = await state(pool, sid)
    assert row["webhook_subscription_id"] == "old" and row["active_job_id"] == "22"
    assert [c.args[0].subscription_id for c in stop.await_args_list] == ["new"]


@pytest.mark.parametrize("status", [404, 410, 403])
async def test_retry_old_watch_stop_only_tolerates_already_absent(monkeypatch, status):
    def respond(request):
        assert request.url.path.endswith("/channels/stop")
        assert request.method == "POST"
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(http_client, "_avalidate_egress_or_raise", AsyncMock(return_value=None))
        monkeypatch.setattr(google_drive, "afetch", partial(http_client.afetch, client=client))
        stop = google_drive.GoogleDriveConnector().revoke_webhook(
            {"tokens": {"access_token": "test"}}, subscription=OLD
        )
        if status == 403:
            with pytest.raises(httpx.HTTPStatusError):
                await stop
        else:
            assert await stop


@pytest.mark.parametrize("expiry", ["not-an-instant", "2001-01-01T00:00:00Z", "2099-01-01"])
async def test_invalid_expiry_cannot_displace_live_watch(tmp_path, expiry):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)
    async with pool.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=sid, webhook_expires_at="2098-01-01T00:00:00Z")
    stop = AsyncMock(return_value=True)
    with pytest.raises(ValueError):
        await reconcile(pool, sid, AsyncMock(return_value=replace(NEW, expires_at=expiry)), stop)
    row = await state(pool, sid)
    assert row["webhook_subscription_id"] == "old"
    assert row["webhook_expires_at"] == "2098-01-01T00:00:00Z"
    assert row["webhook_metadata"] == OLD.metadata
    assert [c.args[0].subscription_id for c in stop.await_args_list] == ["new"]


async def test_unrelated_stale_cursor_update_cannot_revert_the_new_route(tmp_path, monkeypatch):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)
    before = await state(pool, sid)
    await reconcile(pool, sid, AsyncMock(return_value=NEW), AsyncMock(return_value=True))
    async with pool.transaction() as db:
        with monkeypatch.context() as patch:
            patch.setattr(svc, "get_source_sync_state", AsyncMock(return_value=before))
            await svc.upsert_source_sync_state(db, source_id=sid, cursor="next")
    current = await state(pool, sid)
    assert current["cursor"] == "next"
    assert current["webhook_subscription_id"] == "new"
    assert current["webhook_expires_at"] == NEW.expires_at
    assert current["webhook_metadata"]["resourceId"] == "r2"


async def test_refused_stop_remains_scheduled_after_catchup_and_new_job_reconciles(tmp_path):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)
    register = AsyncMock(return_value=NEW)
    stop = AsyncMock(side_effect=[False, True])
    with pytest.raises(RuntimeError, match="retirement"):
        await reconcile(pool, sid, register, stop)
    async with pool.transaction() as db:
        await svc.finish_source_sync_job(db, source_id=sid, job_id="11", outcome="failure")
        row = await svc.start_source_sync_job(db, source_id=sid, job_id="12")
        await svc.acknowledge_drive_watch_sync(db, source_id=sid, job_id="12", previous=row)
        await svc.finish_source_sync_job(db, source_id=sid, job_id="12", outcome="success")
        source = (await svc.list_sources_for_scheduler(db))[0]
        assert _ConnectorsSyncScheduler()._select_job_type(source, now=datetime.now(UTC)) == "subscription_renewal"
        await svc.start_source_sync_job(db, source_id=sid, job_id="13")
    await reconcile(pool, sid, register, stop, job="13")
    assert stop.await_count == 2
    register.assert_awaited_once()


@pytest.mark.parametrize(
    "candidate",
    [None, OLD, FileSyncWebhookSubscription("new", NEW.expires_at, {**NEW.metadata, "clientState": "wrong"})],
)
async def test_invalid_registration_never_retires_old_or_replaces_validation_state(tmp_path, candidate):
    pool = SQLitePool(tmp_path / "drive.db")
    sid = await seed(pool)
    stop = AsyncMock(return_value=True)
    with pytest.raises(ValueError):
        await reconcile(pool, sid, AsyncMock(return_value=candidate), stop)
    assert (await state(pool, sid))["webhook_metadata"] == OLD.metadata
    assert all(c.args[0].subscription_id != "old" for c in stop.await_args_list)


@pytest.mark.parametrize("expiry", [0, "", "invalid", None])
async def test_malformed_provider_expiry_does_not_inherit_requested_lifetime(monkeypatch, expiry):
    reply = httpx.Response(
        200,
        request=httpx.Request("POST", CALLBACK),
        json={"id": "new", "resourceId": "r2", "expiration": expiry},
    )
    monkeypatch.setattr(google_drive, "afetch", AsyncMock(return_value=reply))
    watch = await google_drive.GoogleDriveConnector().renew_webhook(
        {"tokens": {"access_token": "test"}}, subscription=OLD
    )
    assert watch.expires_at is None
