"""Connector upgrades serialize across connections and preserve sync progress."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import _GuardedSQLiteConnection
from tldw_Server_API.app.core.DB_Management.Connectors_DB import file_item_connection
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request, tmp_path: Path) -> Path | str:
    if request.param == "sqlite":
        return tmp_path / "connector.db"
    return request.getfixturevalue("pg_temp_db")["dsn"]


@asynccontextmanager
async def traced_connection(store: Path | str, statements: list[str]):
    if isinstance(store, Path):
        async with aiosqlite.connect(store, isolation_level=None) as db:
            db.row_factory = aiosqlite.Row
            await db.set_trace_callback(statements.append)
            yield db
    else:
        db = await asyncpg.connect(store)
        try:
            with db.query_logger(lambda entry: statements.append(entry.query)):
                yield db
                await asyncio.sleep(0)  # asyncpg schedules query logger callbacks
        finally:
            await db.close()


async def seed_sources(db) -> None:
    await db.execute("INSERT INTO external_accounts (id, user_id, provider) VALUES (1, 7, 'drive')")
    await db.execute("""INSERT INTO external_sources (id, account_id, provider, remote_id, type)
           VALUES (1, 1, 'drive', 'a', 'folder'), (2, 1, 'drive', 'b', 'folder')""")


async def seed_legacy(db) -> None:
    await db.execute("""CREATE TABLE external_accounts (
            id INTEGER PRIMARY KEY, user_id INTEGER, provider TEXT, display_name TEXT,
            email TEXT, created_at TEXT)""")
    await db.execute("""CREATE TABLE external_sources (
            id INTEGER PRIMARY KEY, account_id INTEGER, provider TEXT, remote_id TEXT, type TEXT)""")
    await seed_sources(db)
    await db.execute("""CREATE TABLE external_items (
            id INTEGER PRIMARY KEY, source_id INTEGER, provider TEXT, external_id TEXT,
            media_id INTEGER, UNIQUE (source_id, provider, external_id))""")
    await db.execute("""INSERT INTO external_items (id, source_id, provider, external_id, media_id)
           VALUES (1, 1, 'drive', 'missing', NULL), (2, 1, 'drive', 'kept', 10),
                  (3, 2, 'drive', 'other', 11)""")


def assert_read_only(statements: list[str]) -> None:
    sql = [" ".join(query.lower().split()) for query in statements]
    assert sql and all(query.startswith("select ") for query in sql), sql
    assert all("media_id is null" not in query and "table_info" not in query for query in sql)


async def test_competing_legacy_upgrades_repair_once_and_keep_bindings(store):
    async with traced_connection(store, []) as db:
        await seed_legacy(db)

    statements = []
    async with AsyncExitStack() as stack:
        connections = [await stack.enter_async_context(traced_connection(store, statements)) for _ in range(4)]
        await asyncio.gather(*(svc.list_accounts(db, 7) for db in connections))

    migrations = [query for query in statements if "CREATE TABLE IF NOT EXISTS external_items" in query]
    assert len(migrations) == 1
    async with traced_connection(store, []) as db:
        assert (await svc.get_source_sync_state(db, source_id=1))["needs_full_rescan"] is True
        assert await svc.get_source_sync_state(db, source_id=2) is None
        await db.execute("UPDATE external_source_sync_state SET needs_full_rescan = FALSE WHERE source_id = 1")

    warm = []
    async with traced_connection(store, warm) as db:
        assert (await svc.list_accounts(db, 7))[0]["id"] == 1
        assert (await svc.get_account_for_user(db, 7, 1))["provider"] == "drive"
        first = await svc.list_external_items_for_source(db, source_id=1)
        assert [(row["external_id"], row["media_id"]) for row in first] == [("missing", None), ("kept", 10)]
        other = await svc.get_external_item_binding(db, source_id=2, provider="drive", external_id="other")
        assert other["media_id"] == 11
        assert (await svc.get_source_sync_state(db, source_id=1))["needs_full_rescan"] is False
    assert_read_only(warm)


async def test_new_unbound_item_only_marks_its_own_source(store):
    async with traced_connection(store, []) as db:
        await svc.list_accounts(db, 7)
        await seed_sources(db)
        await db.execute(
            """INSERT INTO external_items (source_id, provider, external_id) VALUES (2, 'drive', 'legacy')"""
        )
        await svc.upsert_source_sync_state(db, source_id=1, sync_mode="hybrid", cursor="start")
        await svc.upsert_external_item_binding(db, source_id=1, provider="drive", external_id="new")
        state = await svc.get_source_sync_state(db, source_id=1)
        assert (state["needs_full_rescan"], state["sync_mode"], state["cursor"]) == (True, "hybrid", "start")
        bound = {"source_id": 2, "provider": "drive", "external_id": "bound"}
        await svc.upsert_external_item_binding(db, **bound, media_id=88)
        saved = await svc.upsert_external_item_binding(db, **bound, name="updated")
        assert saved["media_id"] == 88
        assert await svc.get_source_sync_state(db, source_id=2) is None

    warm = []
    async with traced_connection(store, warm) as db:
        await svc.get_external_item_binding(db, source_id=1, provider="drive", external_id="new")
    assert_read_only(warm)


async def test_caller_rollback_discards_schema_and_version(store):
    async with traced_connection(store, []) as db:
        transaction = db.transaction() if isinstance(db, asyncpg.Connection) else None
        if transaction is not None:
            await transaction.start()
        else:
            await db.execute("BEGIN")
        await svc.list_accounts(db, 7)
        await seed_sources(db)
        if transaction is not None:
            await transaction.rollback()
        else:
            await db.rollback()
        assert await svc.list_accounts(db, 7) == []
        await seed_sources(db)
    warm = []
    async with traced_connection(store, warm) as db:
        assert (await svc.list_accounts(db, 7))[0]["id"] == 1
    assert_read_only(warm)


async def test_failed_upgrade_rolls_back_ddl_and_retries_after_repair(store):
    async with traced_connection(store, []) as db:
        await seed_legacy(db)
        await db.execute("ALTER TABLE external_items RENAME COLUMN source_id TO broken_source_id")
        error = aiosqlite.OperationalError if isinstance(store, Path) else asyncpg.UndefinedColumnError
        with pytest.raises(error, match="source_id"):
            await svc.list_accounts(db, 7)
        # A failed installation must leave no partial columns or version.
        cursor = await db.execute("SELECT * FROM external_accounts LIMIT 0")
        if isinstance(store, Path):
            assert "provider_metadata" not in [column[0] for column in cursor.description]
        else:
            assert not await db.fetchval(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_name='external_accounts' AND column_name='provider_metadata')"
            )
        await db.execute("ALTER TABLE external_items RENAME COLUMN broken_source_id TO source_id")
        assert (await svc.get_source_sync_state(db, source_id=1))["needs_full_rescan"] is True


@pytest.mark.parametrize("nested", [False, True])
async def test_managed_sqlite_writer_preserves_file_worker_rollback(tmp_path, nested):
    async with traced_connection(tmp_path / "managed.db", []) as native:
        managed = _GuardedSQLiteConnection(native)
        if not nested:
            await svc.list_accounts(managed, 7)
        async with managed.transaction():
            await svc.list_accounts(managed, 7)
            await seed_sources(managed)
        await native.execute("BEGIN IMMEDIATE")
        worker = file_item_connection(managed, postgres=False)
        await svc.upsert_external_item_binding(worker, source_id=1, provider="drive", external_id="pending")
        assert (await svc.get_source_sync_state(worker, source_id=1))["needs_full_rescan"] is True
        await native.rollback()
        assert await svc.get_source_sync_state(managed, source_id=1) is None
        assert await svc.list_external_items_for_source(managed, source_id=1) == []


@pytest.mark.parametrize("media_id", [None, 40])
async def test_binding_write_and_rescan_roll_back_with_schema(tmp_path, media_id):
    statements = []
    async with traced_connection(tmp_path / "binding.db", statements) as db:
        await db.execute("BEGIN IMMEDIATE")
        await svc.list_accounts(db, 7)
        await seed_sources(db)
        statements.clear()
        await svc.upsert_external_item_binding(db, source_id=1, provider="drive", external_id="item", media_id=media_id)
        assert db.in_transaction
        sql = [" ".join(q.lower().split()) for q in statements]
        assert not any(q.startswith(("alter", "create", "pragma")) for q in sql)
        assert not any("select distinct source_id" in q for q in sql)
        await db.rollback()
        assert await svc.list_accounts(db, 7) == []


async def test_file_item_write_waits_for_implicit_worker_transaction(tmp_path):
    async with aiosqlite.connect(tmp_path / "implicit.db") as db:
        db.row_factory = aiosqlite.Row
        await svc.list_accounts(db, 7)
        await seed_sources(db)
        await db.commit()
        # Some worker adapters begin their transaction lazily on the first DML.
        worker = file_item_connection(db, postgres=False)
        await svc.upsert_external_item_binding(worker, source_id=1, provider="drive", external_id="pending")
        await db.rollback()
        assert await svc.list_external_items_for_source(db, source_id=1) == []
        assert await svc.get_source_sync_state(db, source_id=1) is None


async def test_ensure_connectors_tables_unwraps_pool_acquire(tmp_path):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.DB_Management.Connectors_DB import ensure_connectors_tables

    acquired = 0

    class _Pool:
        @asynccontextmanager
        async def acquire(self):
            nonlocal acquired
            acquired += 1
            async with aiosqlite.connect(tmp_path / "pool.db") as conn:
                conn.row_factory = aiosqlite.Row
                yield conn

    pool = _Pool()
    await ensure_connectors_tables(pool, is_postgres=False)
    assert acquired == 1
    async with aiosqlite.connect(tmp_path / "pool.db") as conn:
        cur = await conn.execute("SELECT version FROM external_connector_migrations ORDER BY version")
        assert await cur.fetchall() == [(1,), (2,)]


async def test_version_one_upgrade_adds_webhook_delivery_columns_and_index(store):
    from tldw_Server_API.app.core.DB_Management.Connectors_DB import (
        ensure_connectors_tables,
        reserve_webhook_receipts,
    )

    is_pg = not isinstance(store, Path)
    async with traced_connection(store, []) as db:
        await db.execute("CREATE TABLE external_connector_migrations (version INTEGER PRIMARY KEY)")
        if is_pg:
            await db.execute(
                """
                CREATE TABLE external_webhook_receipts (
                    id SERIAL PRIMARY KEY,
                    provider TEXT NOT NULL,
                    receipt_key TEXT NOT NULL,
                    source_id INTEGER NULL,
                    payload_hash TEXT,
                    received_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(provider, receipt_key)
                )
                """
            )
        else:
            await db.execute(
                """
                CREATE TABLE external_webhook_receipts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    receipt_key TEXT NOT NULL,
                    source_id INTEGER,
                    payload_hash TEXT,
                    received_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(provider, receipt_key)
                )
                """
            )
        await db.execute("INSERT INTO external_connector_migrations (version) VALUES (1)")

        await ensure_connectors_tables(db, is_postgres=is_pg)

        if is_pg:
            versions = [row["version"] for row in await db.fetch("SELECT version FROM external_connector_migrations ORDER BY version")]
        else:
            cur = await db.execute("SELECT version FROM external_connector_migrations ORDER BY version")
            versions = [row[0] for row in await cur.fetchall()]
        assert versions == [1, 2]

        reserved = await reserve_webhook_receipts(
            db,
            provider="drive",
            source_id=1,
            receipts={"r1": "h1"},
            delivery_key="deliv-1",
            postgres=is_pg,
        )
        assert reserved == {"deliv-1": 1}
        if is_pg:
            idx = await db.fetchval(
                "SELECT indexname FROM pg_indexes WHERE indexname = 'idx_external_webhook_pending'"
            )
            assert idx == "idx_external_webhook_pending"
        else:
            cur = await db.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_external_webhook_pending'"
            )
            assert await cur.fetchone() is not None
