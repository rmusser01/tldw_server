"""A persisted item's strongest comparable marker decides whether to import it again."""

import base64
from datetime import datetime
from secrets import token_bytes

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def check_change_markers(db, stored_time):
    account = await svc.create_account(db, user_id=11, provider="drive", display_name="Drive", email=None, tokens={})
    source = await svc.create_source(
        db, account_id=account["id"], provider="drive", remote_id="root", type_="folder", path="/", options={}
    )
    item = {"source_id": source["id"], "provider": "drive"}
    same_time = str(stored_time)
    later_time = "2026-03-18 12:30:00"

    assert await svc.should_ingest_item(
        db, **item, external_id="new", content_hash=None, version=None, modified_at=None
    )

    # Stored and incoming values are ordered as (hash, version, timestamp).
    cases = [
        (("A", "1", stored_time), ("B", "1", same_time), True),
        (("A", "1", stored_time), ("A", "2", later_time), False),
        ((None, "1", stored_time), ("B", "2", same_time), True),
        (("A", "1", stored_time), (None, "2", same_time), True),
        ((None, "1", stored_time), (None, "1", later_time), False),
        ((None, None, stored_time), (None, "1", same_time), False),
        ((None, "1", stored_time), (None, None, later_time), True),
        ((None, None, stored_time), (None, None, None), True),
        ((None, None, None), (None, None, same_time), True),
        ((None, None, None), (None, None, None), True),
    ]
    for index, (stored, incoming, expected) in enumerate(cases):
        identity = {**item, "external_id": str(index)}
        await svc.upsert_external_item_binding(
            db, **identity, content_hash=stored[0], version=stored[1], modified_at=stored[2], last_seen_at=stored_time
        )
        changed = await svc.should_ingest_item(
            db, **identity, content_hash=incoming[0], version=incoming[1], modified_at=incoming[2]
        )
        assert changed is expected, (stored, incoming)


async def test_sqlite_change_markers(tmp_path):
    async with aiosqlite.connect(tmp_path / "connectors.db") as db:
        db.row_factory = aiosqlite.Row
        await check_change_markers(db, "2026-03-17T12:30:00Z")


@pytest.mark.postgres
async def test_postgres_change_markers(isolated_test_environment, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(32)).decode("ascii"))
    _client, db_name = isolated_test_environment
    pool = DatabasePool()
    try:
        async with pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == db_name
            await check_change_markers(db, datetime(2026, 3, 17, 12, 30))
    finally:
        await pool.close()
