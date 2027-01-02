"""Connector lifecycle times use the storage type and UTC semantics of each backend."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

OFFSET_TEXT = "2026-03-17T01:15:02.123456-05:30"
UTC_NAIVE = datetime(2026, 3, 17, 6, 45, 2, 123456)


def utc_value(value):
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


async def seed(db):
    await svc._ensure_tables(db)
    await db.execute(
        "INSERT INTO external_accounts(id,user_id,provider,display_name) VALUES (71,42,'drive','calendar')"
    )
    await db.execute(
        "INSERT INTO external_sources(id,account_id,provider,remote_id,type) VALUES (72,71,'drive','root','folder')"
    )
    await db.execute("INSERT INTO external_source_sync_state(source_id) VALUES (72)")
    if isinstance(db, aiosqlite.Connection):
        await db.commit()


async def sync_lifecycle(db):
    await seed(db)
    fields = {"source_id": 72, "job_id": "first"}
    assert (await svc.reserve_source_sync_job(db, **fields))["active_job_id"] == "first"
    started = await svc.start_source_sync_job(db, **fields)
    assert started["last_sync_started_at"] == started["active_job_started_at"]
    repeated = await svc.reserve_source_sync_job(db, **fields)
    assert repeated["active_job_started_at"] == started["active_job_started_at"]
    assert abs(datetime.now(timezone.utc) - utc_value(started["active_job_started_at"])) < timedelta(minutes=2)
    stale = await svc.finish_source_sync_job(db, source_id=72, job_id="other", outcome="success")
    assert stale["active_job_id"] == "first"
    failed = await svc.finish_source_sync_job(db, **fields, outcome="failure", error="retry")
    assert failed["last_sync_failed_at"] and failed["retry_backoff_count"] == 1
    assert abs(datetime.now(timezone.utc) - utc_value(failed["last_sync_failed_at"])) < timedelta(minutes=2)
    fields["job_id"] = "second"
    assert (await svc.reserve_source_sync_job(db, **fields))["active_job_started_at"] is None
    await svc.start_source_sync_job(db, **fields)
    done = await svc.finish_source_sync_job(db, **fields, outcome="success")
    assert done["last_sync_succeeded_at"] and done["last_sync_failed_at"] is None
    assert abs(datetime.now(timezone.utc) - utc_value(done["last_sync_succeeded_at"])) < timedelta(minutes=2)
    assert done["retry_backoff_count"] == 0 and done["active_job_id"] is None
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_db_transaction] = lambda: db
    app.dependency_overrides[api.get_login_db_connection] = lambda: db
    app.dependency_overrides[api.get_auth_principal] = lambda: SimpleNamespace(user_id=42)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        result = await client.get("/connectors/sources/72/sync")
    assert result.status_code == 200, result.text
    assert utc_value(result.json()["last_sync_succeeded_at"]) == utc_value(done["last_sync_succeeded_at"])


async def insert_oauth_at(db, state, stamp):
    if isinstance(db, aiosqlite.Connection):
        await db.execute(
            "INSERT INTO external_oauth_state (state, user_id, provider, created_at) VALUES (?, 42, 'drive', ?)",
            (state, stamp.isoformat()),
        )
        await db.commit()
    else:
        await db.execute(
            "INSERT INTO external_oauth_state (state, user_id, provider, created_at) VALUES ($1, 42, 'drive', $2)",
            state,
            stamp.astimezone(timezone.utc).replace(tzinfo=None),
        )


async def oauth_age(db):
    await svc.create_oauth_state(db, 42, "drive", "fresh")
    kwargs = {"user_id": 42, "provider": "drive", "max_age_minutes": 10}
    assert not await svc.consume_oauth_state(db, **{**kwargs, "user_id": 43}, state="fresh")
    fresh = await svc.consume_oauth_state(db, **kwargs, state="fresh")
    assert fresh["state"] == "fresh"
    assert not await svc.consume_oauth_state(db, **kwargs, state="fresh")
    now = datetime.now(timezone.utc)
    for state, delta in [("old", 11), ("recent", 9)]:
        stamp = now - timedelta(minutes=delta)
        offset = timezone(timedelta(hours=11 if state == "old" else -11))
        await insert_oauth_at(db, state, stamp.astimezone(offset))
    assert not await svc.consume_oauth_state(db, **kwargs, state="old")
    assert (await svc.consume_oauth_state(db, **kwargs, state="recent"))["state"] == "recent"


async def oauth_exact_expiry(db):
    await svc._ensure_tables(db)
    now = datetime(2026, 3, 17, 7, 0, 0, 750000, tzinfo=timezone.utc)
    cutoff = now - timedelta(minutes=10)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    with patch.object(svc, "datetime", Clock):
        for state, micros in [("before", -1), ("equal", 0), ("after", 1)]:
            stamp = (cutoff + timedelta(microseconds=micros)).astimezone(timezone(timedelta(hours=-7)))
            await insert_oauth_at(db, state, stamp)
            result = await svc.consume_oauth_state(db, user_id=42, provider="drive", state=state)
            assert bool(result) == (micros >= 0)


async def item_timestamps(db):
    await seed(db)
    item = {"source_id": 72, "provider": "drive", "external_id": "file"}
    fresh = await svc.upsert_external_item_binding(db, **item)
    assert abs(datetime.now(timezone.utc) - utc_value(fresh["last_seen_at"])) < timedelta(minutes=2)
    assert fresh["modified_at"] is None
    fields = (
        "modified_at",
        "last_seen_at",
        "last_content_sync_at",
        "last_metadata_sync_at",
        "remote_deleted_at",
        "access_revoked_at",
    )
    updated = await svc.upsert_external_item_binding(db, **item, **dict.fromkeys(fields, OFFSET_TEXT))
    expected = OFFSET_TEXT if isinstance(db, aiosqlite.Connection) else UTC_NAIVE
    assert {updated[field] for field in fields} == {expected}
    assert not await svc.should_ingest_item(db, **item, modified_at=OFFSET_TEXT, version=None, content_hash=None)
    assert await svc.should_ingest_item(db, **item, modified_at="2026-03-17 06:45:03", version=None, content_hash=None)
    archived = await svc.mark_external_item_archived(db, **item)
    assert archived["remote_deleted_at"] == expected
    restored = await svc.restore_external_item_binding(db, **item, modified_at=OFFSET_TEXT)
    assert restored["modified_at"] == expected and restored["last_seen_at"] == restored["last_metadata_sync_at"]
    assert restored["remote_deleted_at"] is None and restored["access_revoked_at"] is None


async def reference_and_ingestion(db):
    await seed(db)
    fields = {
        "source_id": 72,
        "provider": "zotero",
        "provider_item_key": "ref",
        "provider_library_id": None,
        "collection_key": None,
        "collection_name": None,
        "provider_version": None,
        "media_id": None,
        "dedupe_match_reason": None,
        "raw_reference_metadata": None,
    }
    row = await svc.upsert_reference_item_binding(db, **fields, provider_updated_at=OFFSET_TEXT)
    expected = OFFSET_TEXT if isinstance(db, aiosqlite.Connection) else UTC_NAIVE
    assert row["provider_updated_at"] == expected
    preserved = await svc.upsert_reference_item_binding(db, **fields, provider_updated_at=None)
    assert preserved["provider_updated_at"] == expected
    item = {"source_id": 72, "provider": "drive", "external_id": "ingested"}
    await svc.record_ingested_item(
        db, **item, name=None, mime=None, size=None, version=None, modified_at=OFFSET_TEXT, content_hash=None
    )
    recorded = await svc.get_external_item_binding(db, **item)
    assert recorded["modified_at"] == expected and recorded["last_content_sync_at"]


async def receipt_expiration(db):
    await seed(db)
    for key, delta in [("old", -1), ("same", 0), ("later", 1)]:
        stamp = UTC_NAIVE + timedelta(microseconds=delta)
        if isinstance(db, aiosqlite.Connection):
            await db.execute(
                "INSERT INTO external_webhook_receipts(provider,receipt_key,received_at) VALUES('drive',?,?)",
                (key, stamp.isoformat(" ")),
            )
        else:
            await db.execute(
                "INSERT INTO external_webhook_receipts (provider, receipt_key, received_at) VALUES ($1, $2, $3)",
                "drive",
                key,
                stamp,
            )
    assert await svc.prune_webhook_receipts(db, older_than=OFFSET_TEXT) == 1
    assert not await svc.record_webhook_receipt(db, provider="drive", receipt_key="same")
    assert await svc.record_webhook_receipt(db, provider="drive", receipt_key="old")
    await svc.prune_webhook_receipts(db, older_than=datetime.now(timezone.utc) - timedelta(minutes=5))
    assert not await svc.record_webhook_receipt(db, provider="drive", receipt_key="old")


async def sync_state_timestamps(db):
    await seed(db)
    fields = (
        "last_bootstrap_at",
        "last_sync_started_at",
        "last_sync_succeeded_at",
        "last_sync_failed_at",
        "webhook_expires_at",
        "active_job_started_at",
    )
    # A legacy scalar JSON document keeps this timestamp regression independent of the JSON-object codec work.
    updated = await svc.upsert_source_sync_state(
        db, source_id=72, webhook_metadata='"legacy"', **dict.fromkeys(fields, OFFSET_TEXT)
    )
    expected = OFFSET_TEXT if isinstance(db, aiosqlite.Connection) else UTC_NAIVE
    assert {updated[field] for field in fields} == {expected}
    cleared = await svc.upsert_source_sync_state(db, source_id=72, webhook_metadata='"legacy"', webhook_expires_at=None)
    assert cleared["webhook_expires_at"] is None and cleared["last_bootstrap_at"] == expected


CASES = [
    sync_lifecycle,
    oauth_age,
    oauth_exact_expiry,
    item_timestamps,
    reference_and_ingestion,
    receipt_expiration,
    sync_state_timestamps,
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
async def test_sqlite_connector_time(case, tmp_path):
    async with aiosqlite.connect(tmp_path / "time.sqlite3") as db:
        db.row_factory = aiosqlite.Row
        await case(db)


@pytest.mark.postgres
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
async def test_postgres_connector_time(case, isolated_test_environment):
    _client, db_name = isolated_test_environment
    pool = DatabasePool()
    try:
        async with pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == db_name
            assert (
                await db.fetchval("SELECT set_config('TimeZone', 'America/Los_Angeles', false)")
                == "America/Los_Angeles"
            )
            await case(db)
    finally:
        await pool.close()
