"""Account disconnect retains ingested content and dedupe receipts on each AuthNZ backend."""

from __future__ import annotations

from types import SimpleNamespace

import aiosqlite
import asyncpg
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ.database import _GuardedSQLiteConnection
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _rows(db, query):
    if isinstance(db, asyncpg.Connection):
        rows = await db.fetch(query)
    else:
        rows = await (await db.execute(query)).fetchall()
    return [tuple(row) for row in rows]


async def _seed(db, media_id):
    await svc._ensure_tables(db)
    await db.execute(
        "INSERT INTO external_accounts (id, user_id, provider) VALUES (1,7,'drive'), (2,7,'drive'), (3,9,'drive')"
    )
    await db.execute(
        """INSERT INTO external_sources (id, account_id, provider, remote_id, type) VALUES
        (10,1,'drive','root','folder'), (11,1,'drive','folder','folder'),
        (20,2,'drive','root','folder'), (30,3,'drive','root','folder')"""
    )
    await db.execute(
        """INSERT INTO external_items (id, source_id, provider, external_id, media_id)
        SELECT id+100, id, 'drive', 'remote', $1 FROM external_sources""",
        media_id,
    )
    await db.execute(
        """INSERT INTO external_reference_items (source_id, provider, provider_item_key, media_id)
        SELECT id, 'zotero', 'item', $1 FROM external_sources""",
        media_id,
    )
    await db.execute(
        "INSERT INTO external_item_events (external_item_id,event_type) SELECT id,'import' FROM external_items"
    )
    await db.execute("INSERT INTO external_source_sync_state (source_id) SELECT id FROM external_sources")
    await db.execute(
        """INSERT INTO external_file_sync_page_items (source_id,page_key,event_key)
        SELECT id,'page','event' FROM external_sources"""
    )
    await db.execute(
        """INSERT INTO external_webhook_receipts (provider, receipt_key, source_id, payload_hash)
        SELECT 'drive',CAST(id AS TEXT),id,'digest' FROM external_sources"""
    )


async def _assert_graph(db, *, disconnected):
    sources = [(20,), (30,)] if disconnected else [(10,), (11,), (20,), (30,)]
    assert await _rows(db, "SELECT id FROM external_accounts ORDER BY id") == (
        [(2,), (3,)] if disconnected else [(1,), (2,), (3,)]
    )
    for sql in (
        "SELECT id FROM external_sources ORDER BY id",
        "SELECT source_id FROM external_items ORDER BY source_id",
        "SELECT source_id FROM external_reference_items ORDER BY source_id",
        "SELECT external_item_id-100 FROM external_item_events ORDER BY external_item_id",
        "SELECT source_id FROM external_source_sync_state ORDER BY source_id",
        "SELECT source_id FROM external_file_sync_page_items ORDER BY source_id",
    ):
        assert await _rows(db, sql) == sources, sql
    assert await _rows(
        db, "SELECT receipt_key, source_id, payload_hash FROM external_webhook_receipts ORDER BY receipt_key"
    ) == [(str(sid), None if disconnected and sid < 20 else sid, "digest") for sid in (10, 11, 20, 30)]


async def _disconnect(db, media):
    media_id, _, _ = media.add_media_with_keywords(
        title="Imported file", media_type="document", content="Retained body", keywords=[]
    )
    await _seed(db, media_id)
    await db.execute("UPDATE external_items SET media_id = NULL WHERE source_id = 30")
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_login_db_connection] = lambda: db
    app.dependency_overrides[api.get_auth_principal] = lambda: SimpleNamespace(user_id=7)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for account_id in (3, 999, 1, 1):
            result = await client.delete(f"/connectors/accounts/{account_id}")
            assert result.status_code == 200, result.text
            assert result.json() == {"ok": True}
            await _assert_graph(db, disconnected=account_id == 1)
    assert not (await _rows(db, "SELECT needs_full_rescan FROM external_source_sync_state WHERE source_id = 30"))[0][0]
    assert media.get_media_by_id(media_id)["content"] == "Retained body"


@pytest.mark.parametrize("foreign_keys", [0, 1])
async def test_sqlite_disconnect(tmp_path, test_media_db_factory, foreign_keys):
    async with aiosqlite.connect(tmp_path / "connectors.db", isolation_level=None) as raw:
        await raw.execute("PRAGMA foreign_keys=ON" if foreign_keys else "PRAGMA foreign_keys=OFF")
        await _disconnect(_GuardedSQLiteConnection(raw), test_media_db_factory(tmp_path / "media.db", client_id="7"))
        assert not raw.in_transaction


@pytest.mark.postgres
async def test_postgres_disconnect(pg_temp_db, test_media_db_factory, tmp_path):
    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await _disconnect(db, test_media_db_factory(tmp_path / "media.db", client_id="7"))
    finally:
        await db.close()


async def test_sqlite_cleanup_failure_rolls_back_all_tables_and_releases_writer(tmp_path):
    async with aiosqlite.connect(tmp_path / "connectors.db", isolation_level=None) as raw:
        db = _GuardedSQLiteConnection(raw)
        await _seed(db, 42)
        await raw.execute("""CREATE TRIGGER stop_disconnect BEFORE DELETE ON external_sources
                             BEGIN SELECT RAISE(ABORT, 'stop disconnect'); END""")
        with pytest.raises(aiosqlite.IntegrityError, match="stop disconnect"):
            await svc.delete_account(db, 7, 1)
        assert not raw.in_transaction
        await _assert_graph(db, disconnected=False)
        await raw.execute("DROP TRIGGER stop_disconnect")
        assert await svc.delete_account(db, 7, 1)
        await _assert_graph(db, disconnected=True)


@pytest.mark.postgres
async def test_postgres_receipt_failure_rolls_back_disconnect(pg_temp_db):
    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await _seed(db, 42)
        await db.execute("ALTER TABLE external_webhook_receipts ALTER COLUMN source_id SET NOT NULL")
        with pytest.raises(asyncpg.NotNullViolationError):
            await svc.delete_account(db, 7, 1)
        await _assert_graph(db, disconnected=False)
    finally:
        await db.close()


async def test_legacy_orphans_repaired_once_on_partial_sqlite_schema(tmp_path):
    async with aiosqlite.connect(tmp_path / "legacy.db", isolation_level=None) as raw:
        await raw.executescript("""
            CREATE TABLE external_accounts (id INTEGER PRIMARY KEY, user_id INTEGER, provider TEXT);
            CREATE TABLE external_sources (id INTEGER PRIMARY KEY, account_id INTEGER);
            CREATE TABLE external_items (id INTEGER PRIMARY KEY, source_id INTEGER, media_id INTEGER);
            CREATE TABLE external_item_events (id INTEGER PRIMARY KEY, external_item_id INTEGER);
            CREATE TABLE external_reference_items (id INTEGER PRIMARY KEY, source_id INTEGER);
            CREATE TABLE external_source_sync_state (source_id INTEGER PRIMARY KEY, sync_mode TEXT, needs_full_rescan INTEGER);
            CREATE TABLE external_file_sync_page_items (source_id INTEGER, page_key TEXT, event_key TEXT);
            CREATE TABLE external_webhook_receipts (id INTEGER PRIMARY KEY, source_id INTEGER);
            INSERT INTO external_accounts VALUES (2,9,'drive');
            INSERT INTO external_sources VALUES (10,1), (20,2);
            INSERT INTO external_items VALUES (1,10,42),(2,20,42),(3,30,NULL);
            INSERT INTO external_item_events VALUES (1,1),(2,2),(3,3),(4,4);
            INSERT INTO external_webhook_receipts VALUES (1,10),(2,20),(3,30),(4,NULL);
            INSERT INTO external_reference_items VALUES (1,10),(2,20),(3,30);
            INSERT INTO external_source_sync_state (source_id) VALUES (10),(20),(30);
            INSERT INTO external_file_sync_page_items VALUES (10,'p','e'), (20,'p','e'), (30,'p','e');
            CREATE TRIGGER stop_repair BEFORE UPDATE ON external_webhook_receipts
            BEGIN SELECT RAISE(ABORT, 'stop repair'); END;
        """)
        db = _GuardedSQLiteConnection(raw)
        with pytest.raises(aiosqlite.IntegrityError, match="stop repair"):
            await svc._ensure_tables(db)
        assert not raw.in_transaction
        assert await _rows(db, "SELECT id FROM external_sources ORDER BY id") == [(10,), (20,)]
        assert await _rows(db, "SELECT id FROM external_items ORDER BY id") == [(1,), (2,), (3,)]
        assert await _rows(db, "SELECT source_id FROM external_webhook_receipts ORDER BY id") == [
            (10,),
            (20,),
            (30,),
            (None,),
        ]
        await raw.execute("DROP TRIGGER stop_repair")
        await svc._ensure_tables(db)
        assert await _rows(db, "SELECT id FROM external_sources") == [(20,)]
        assert await _rows(db, "SELECT id FROM external_items") == [(2,)]
        assert await _rows(db, "SELECT id FROM external_item_events") == [(2,)]
        assert await _rows(db, "SELECT source_id FROM external_webhook_receipts ORDER BY id") == [
            (None,),
            (20,),
            (None,),
            (None,),
        ]
        assert await _rows(db, "SELECT source_id FROM external_source_sync_state") == [(20,)]
        assert await _rows(db, "SELECT source_id FROM external_reference_items") == [(20,)]
        assert await _rows(db, "SELECT source_id FROM external_file_sync_page_items") == [(20,)]
        # Routine schema checks should not open a repair transaction on each read.
        statements = []
        await raw.set_trace_callback(statements.append)
        await svc._ensure_tables(db)
        await raw.set_trace_callback(None)
        assert not any(query.startswith("BEGIN") for query in statements)
        # A later operation on a different account must not repeat a global sweep.
        await db.execute("INSERT INTO external_sources VALUES (99,99)")
        await svc.delete_account(db, 9, 2)
        assert await _rows(db, "SELECT id FROM external_sources") == [(99,)]


@pytest.mark.parametrize("managed", [True, False])
async def test_sqlite_disconnect_respects_callers_transaction(tmp_path, managed):
    async with aiosqlite.connect(tmp_path / "nested.db", isolation_level=None) as raw:
        await _seed(_GuardedSQLiteConnection(raw), 42)
        db = _GuardedSQLiteConnection(raw) if managed else raw
        await raw.execute("BEGIN IMMEDIATE")
        await raw.execute("INSERT INTO org_connector_policy (org_id) VALUES (7)")
        await raw.execute("""CREATE TRIGGER stop_disconnect BEFORE DELETE ON external_sources
                             BEGIN SELECT RAISE(ABORT, 'stop disconnect'); END""")
        with pytest.raises(aiosqlite.IntegrityError, match="stop disconnect"):
            await svc.delete_account(db, 7, 1)
        await _assert_graph(db, disconnected=False)
        assert await _rows(db, "SELECT org_id FROM org_connector_policy") == [(7,)]
        await raw.execute("DROP TRIGGER stop_disconnect")
        await svc.delete_account(db, 7, 1)
        await _assert_graph(db, disconnected=True)
        assert raw.in_transaction
        await raw.rollback()
        await _assert_graph(db, disconnected=False)
