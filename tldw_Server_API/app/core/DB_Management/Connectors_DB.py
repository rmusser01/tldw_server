from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any


async def _sqlite_column_names(db, table_name: str) -> set[str]:
    cur = await db.execute(f"PRAGMA table_info({table_name})")
    rows = await cur.fetchall()
    names: set[str] = set()
    for row in rows:
        if hasattr(row, "keys"):
            names.add(str(row["name"]))
        else:
            names.add(str(row[1]))
    return names


async def _ensure_sqlite_column(db, table_name: str, column_name: str, column_sql: str) -> None:
    if column_name in await _sqlite_column_names(db, table_name):
        return
    await db.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_sql}")


_FILE_SYNC_PAGE_ITEMS_DDL = """
CREATE TABLE IF NOT EXISTS external_file_sync_page_items (
    source_id INTEGER NOT NULL REFERENCES external_sources(id) ON DELETE CASCADE,
    page_key TEXT NOT NULL,
    event_key TEXT NOT NULL,
    PRIMARY KEY (source_id, page_key, event_key)
)
"""


async def _ensure_sqlite_item_columns(db) -> None:
    await _ensure_sqlite_column(db, "external_accounts", "provider_metadata", "provider_metadata TEXT")
    await _ensure_sqlite_column(db, "external_oauth_state", "metadata", "metadata TEXT")
    await _ensure_sqlite_column(db, "external_items", "media_id", "media_id INTEGER")
    await _ensure_sqlite_column(db, "external_items", "sync_status", "sync_status TEXT")
    await _ensure_sqlite_column(db, "external_items", "current_version_number", "current_version_number INTEGER")
    await _ensure_sqlite_column(db, "external_items", "remote_parent_id", "remote_parent_id TEXT")
    await _ensure_sqlite_column(db, "external_items", "remote_path", "remote_path TEXT")
    await _ensure_sqlite_column(db, "external_items", "last_seen_at", "last_seen_at TEXT")
    await _ensure_sqlite_column(db, "external_items", "last_content_sync_at", "last_content_sync_at TEXT")
    await _ensure_sqlite_column(db, "external_items", "last_metadata_sync_at", "last_metadata_sync_at TEXT")
    await _ensure_sqlite_column(db, "external_items", "remote_deleted_at", "remote_deleted_at TEXT")
    await _ensure_sqlite_column(db, "external_items", "access_revoked_at", "access_revoked_at TEXT")
    await _ensure_sqlite_column(db, "external_items", "provider_metadata", "provider_metadata TEXT")


async def _mark_sources_needing_rescan(db, *, is_postgres: bool) -> None:
    if is_postgres:
        await db.execute(
            """
            INSERT INTO external_source_sync_state (
                source_id,
                sync_mode,
                needs_full_rescan
            )
            SELECT DISTINCT source_id, 'manual', TRUE
            FROM external_items
            WHERE media_id IS NULL
            ON CONFLICT (source_id) DO UPDATE SET
                needs_full_rescan = TRUE
            """
        )
        return
    await db.execute(
        """
        INSERT OR IGNORE INTO external_source_sync_state (
            source_id,
            sync_mode,
            needs_full_rescan
        )
        SELECT DISTINCT source_id, 'manual', 1
        FROM external_items
        WHERE media_id IS NULL
        """
    )
    await db.execute(
        """
        UPDATE external_source_sync_state
        SET needs_full_rescan = 1
        WHERE source_id IN (
            SELECT DISTINCT source_id
            FROM external_items
            WHERE media_id IS NULL
        )
        """
    )


async def fetch_owner_source_health(db: Any, user_id: int, *, is_postgres: bool) -> list[dict[str, Any]]:
    """Read owner sources, optional sync state and binding counts in one snapshot."""
    sql = """
        WITH owned AS (
            SELECT s.id, s.account_id, s.provider, s.remote_id, s.type, s.path,
                   s.options, s.enabled, s.last_synced_at
            FROM external_sources s JOIN external_accounts a ON a.id = s.account_id
            WHERE a.user_id = $1
        ), items AS (
            SELECT source_id, COUNT(*) AS tracked,
                   COUNT(CASE WHEN sync_status = 'degraded' THEN 1 END) AS degraded
            FROM external_items WHERE source_id IN (SELECT id FROM owned)
            GROUP BY source_id
        ), refs AS (
            SELECT source_id, COUNT(*) AS tracked,
                   COUNT(CASE WHEN media_id IS NOT NULL AND dedupe_match_reason IS NOT NULL THEN 1 END) AS duplicates,
                   COUNT(CASE WHEN media_id IS NULL AND dedupe_match_reason IS NOT NULL THEN 1 END) AS metadata_only
            FROM external_reference_items WHERE source_id IN (SELECT id FROM owned)
            GROUP BY source_id
        )
        SELECT o.*, st.source_id AS sync_source_id, st.sync_mode, st.last_sync_succeeded_at,
               st.last_sync_failed_at, st.last_error, st.webhook_status, st.needs_full_rescan, st.active_job_id,
               COALESCE(items.tracked, 0) + COALESCE(refs.tracked, 0) AS tracked_item_count,
               COALESCE(items.degraded, 0) AS degraded_item_count,
               COALESCE(refs.duplicates, 0) AS duplicate_count,
               COALESCE(refs.metadata_only, 0) AS metadata_only_count
        FROM owned o
        LEFT JOIN external_source_sync_state st ON st.source_id = o.id
        LEFT JOIN items ON items.source_id = o.id
        LEFT JOIN refs ON refs.source_id = o.id
        ORDER BY o.id DESC
    """
    if is_postgres:
        return [dict(row) for row in await db.fetch(sql, user_id)]
    cursor = await db.execute(sql.replace("$1", "?"), (user_id,))
    columns = [column[0] for column in cursor.description]
    return [
        dict(row) if hasattr(row, "keys") else dict(zip(columns, row, strict=True))
        for row in await cursor.fetchall()
    ]


_CONNECTOR_VERSION = 2
_READ_VERSION = "SELECT MAX(version) AS version FROM external_connector_migrations"


async def _connector_version(db: Any, *, is_postgres: bool) -> int:
    """Probe only committed or caller-visible versions, including after rollback."""
    if is_postgres:
        if not await db.fetchval(
            "SELECT 1 FROM pg_catalog.pg_class "
            "WHERE relname = 'external_connector_migrations' AND pg_catalog.pg_table_is_visible(oid)"
        ):
            return 0
        return int(await db.fetchval(_READ_VERSION) or 0)
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_connector_migrations'"
    )
    if not await cursor.fetchone():
        return 0
    cursor = await db.execute(_READ_VERSION)
    row = await cursor.fetchone()
    return int((row["version"] if hasattr(row, "keys") else row[0]) or 0)


@asynccontextmanager
async def _connector_write(db: Any, *, is_postgres: bool) -> AsyncIterator[None]:
    """Serialize standalone SQLite writers and respect existing caller transactions."""
    if is_postgres:
        async with db.transaction():
            yield
        return

    if isinstance(db, _FileItemSQLiteConnection):
        db = db._connection
        # A lazy worker transaction still owns the eventual commit with its receipt.
        if not db.in_transaction:
            await db.execute("BEGIN IMMEDIATE")
    if not db.in_transaction:
        if hasattr(db, "transaction"):
            # Managed AuthNZ connections own BEGIN IMMEDIATE and cancellation cleanup.
            async with db.transaction():
                yield
        else:
            await db.execute("BEGIN IMMEDIATE")
            try:
                yield
                await db.commit()
            except BaseException:
                await db.rollback()
                raise
        return

    # Use the managed savepoint API where the AuthNZ SQL guard requires it.
    managed = hasattr(db, "create_savepoint")
    if managed:
        await db.create_savepoint("connector_write")
    else:
        await db.execute("SAVEPOINT connector_write")
    try:
        yield
    except BaseException:
        if managed:
            await db.rollback_savepoint("connector_write")
        else:
            await db.execute("ROLLBACK TO connector_write")
        raise
    finally:
        if managed:
            await db.release_savepoint("connector_write")
        else:
            await db.execute("RELEASE connector_write")


async def ensure_connectors_tables(db: Any, *, is_postgres: bool) -> None:
    """Apply each connector upgrade once, recording its version in the same transaction."""
    if hasattr(db, "acquire"):
        async with db.acquire() as connection:
            await ensure_connectors_tables(connection, is_postgres=is_postgres)
        return
    if await _connector_version(db, is_postgres=is_postgres) >= _CONNECTOR_VERSION:
        return
    async with _connector_write(db, is_postgres=is_postgres):
        if is_postgres:
            await db.execute("SELECT pg_advisory_xact_lock(hashtextextended('tldw.connectors.schema', 0))")
        # A competing initializer may have committed while this connection waited.
        version = await _connector_version(db, is_postgres=is_postgres)
        if version < 1:
            await db.execute("CREATE TABLE IF NOT EXISTS external_connector_migrations (version INTEGER PRIMARY KEY)")
            await _install_version_one(db, is_postgres=is_postgres)
            await db.execute("INSERT INTO external_connector_migrations (version) VALUES (1)")
        if version < 2:
            await _install_version_two(db, is_postgres=is_postgres)
            await db.execute("INSERT INTO external_connector_migrations (version) VALUES (2)")


async def _install_version_two(db: Any, *, is_postgres: bool) -> None:
    if is_postgres:
        await db.execute(
            "ALTER TABLE external_webhook_receipts ADD COLUMN IF NOT EXISTS delivery_key TEXT, "
            "ADD COLUMN IF NOT EXISTS submitted_job_id TEXT"
        )
    else:
        await _ensure_sqlite_column(db, "external_webhook_receipts", "delivery_key", "delivery_key TEXT")
        await _ensure_sqlite_column(db, "external_webhook_receipts", "submitted_job_id", "submitted_job_id TEXT")
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_external_webhook_pending ON external_webhook_receipts(delivery_key) "
        "WHERE delivery_key IS NOT NULL AND submitted_job_id IS NULL"
    )


async def execute_binding_upsert(
    db: Any,
    statement: str,
    *args: Any,
    is_postgres: bool,
    unbound_key: tuple[int, str, str] | None,
) -> None:
    """Flag only the changed item if it still lacks media after the upsert."""
    if unbound_key is None and (is_postgres or getattr(db, "in_transaction", False)):
        await db.execute(statement, *args)
        return
    if hasattr(db, "acquire"):
        async with db.acquire() as connection:
            await execute_binding_upsert(
                connection, statement, *args, is_postgres=is_postgres, unbound_key=unbound_key
            )
        return
    sql = """
        INSERT INTO external_source_sync_state (source_id, sync_mode, needs_full_rescan)
        SELECT source_id, 'manual', TRUE FROM external_items
        WHERE source_id = $1 AND provider = $2 AND external_id = $3 AND media_id IS NULL
        ON CONFLICT (source_id) DO UPDATE SET needs_full_rescan = TRUE
    """
    async with _connector_write(db, is_postgres=is_postgres):
        await db.execute(statement, *args)
        if unbound_key is None:
            return
        if is_postgres:
            await db.execute(sql, *unbound_key)
        else:
            await db.execute(sql.replace("$1", "?").replace("$2", "?").replace("$3", "?"), unbound_key)


async def _install_version_one(db: Any, *, is_postgres: bool) -> None:
    if is_postgres:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_accounts (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                display_name TEXT,
                email TEXT,
                access_token TEXT,
                refresh_token TEXT,
                token_expires_at TIMESTAMP NULL,
                scopes TEXT,
                provider_metadata JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_sources (
                id SERIAL PRIMARY KEY,
                account_id INTEGER NOT NULL REFERENCES external_accounts(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                remote_id TEXT NOT NULL,
                type TEXT NOT NULL,
                path TEXT,
                options JSONB,
                enabled BOOLEAN DEFAULT TRUE,
                last_synced_at TIMESTAMP NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_items (
                id SERIAL PRIMARY KEY,
                source_id INTEGER NOT NULL REFERENCES external_sources(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                external_id TEXT NOT NULL,
                name TEXT,
                mime TEXT,
                size BIGINT,
                modified_at TIMESTAMP NULL,
                version TEXT,
                hash TEXT,
                last_ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source_id, provider, external_id)
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_reference_items (
                id SERIAL PRIMARY KEY,
                source_id INTEGER NOT NULL REFERENCES external_sources(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                provider_item_key TEXT NOT NULL,
                provider_library_id TEXT,
                collection_key TEXT,
                collection_name TEXT,
                provider_version TEXT,
                provider_updated_at TIMESTAMP NULL,
                media_id INTEGER,
                dedupe_match_reason TEXT,
                raw_reference_metadata JSONB,
                first_imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source_id, provider, provider_item_key)
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS org_connector_policy (
                org_id INTEGER PRIMARY KEY,
                enabled_providers TEXT,
                allowed_export_formats TEXT,
                allowed_file_types TEXT,
                max_file_size_mb INTEGER,
                account_linking_role TEXT,
                allowed_account_domains TEXT,
                allowed_remote_paths TEXT,
                denied_remote_paths TEXT,
                allowed_notion_workspaces TEXT,
                denied_notion_workspaces TEXT,
                quotas_per_role JSONB,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_oauth_state (
                state TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                metadata JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (state, user_id)
            )
            """
        )
        await db.execute("ALTER TABLE external_accounts ADD COLUMN IF NOT EXISTS provider_metadata JSONB")
        await db.execute("ALTER TABLE external_oauth_state ADD COLUMN IF NOT EXISTS metadata JSONB")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS media_id INTEGER")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS sync_status TEXT")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS current_version_number INTEGER")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS remote_parent_id TEXT")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS remote_path TEXT")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMP NULL")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS last_content_sync_at TIMESTAMP NULL")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS last_metadata_sync_at TIMESTAMP NULL")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS remote_deleted_at TIMESTAMP NULL")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS access_revoked_at TIMESTAMP NULL")
        await db.execute("ALTER TABLE external_items ADD COLUMN IF NOT EXISTS provider_metadata JSONB")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_source_sync_state (
                source_id INTEGER PRIMARY KEY REFERENCES external_sources(id) ON DELETE CASCADE,
                sync_mode TEXT NOT NULL DEFAULT 'manual',
                cursor TEXT,
                cursor_kind TEXT,
                bootstrap_cursor TEXT,
                last_bootstrap_at TIMESTAMP NULL,
                last_sync_started_at TIMESTAMP NULL,
                last_sync_succeeded_at TIMESTAMP NULL,
                last_sync_failed_at TIMESTAMP NULL,
                last_error TEXT,
                retry_backoff_count INTEGER DEFAULT 0,
                webhook_status TEXT,
                webhook_subscription_id TEXT,
                webhook_expires_at TIMESTAMP NULL,
                webhook_metadata JSONB,
                needs_full_rescan BOOLEAN DEFAULT FALSE,
                active_job_id TEXT,
                active_job_started_at TIMESTAMP NULL
            )
            """
        )
        await db.execute("ALTER TABLE external_source_sync_state ADD COLUMN IF NOT EXISTS webhook_metadata JSONB")
        await db.execute("ALTER TABLE external_source_sync_state ADD COLUMN IF NOT EXISTS bootstrap_cursor TEXT")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_item_events (
                id SERIAL PRIMARY KEY,
                external_item_id INTEGER NOT NULL REFERENCES external_items(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                job_id TEXT,
                payload_json JSONB,
                occurred_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_webhook_receipts (
                id SERIAL PRIMARY KEY,
                provider TEXT NOT NULL,
                receipt_key TEXT NOT NULL,
                source_id INTEGER NULL REFERENCES external_sources(id) ON DELETE SET NULL,
                payload_hash TEXT,
                received_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(provider, receipt_key)
            )
            """
        )
    else:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                display_name TEXT,
                email TEXT,
                access_token TEXT,
                refresh_token TEXT,
                token_expires_at TEXT,
                scopes TEXT,
                provider_metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                remote_id TEXT NOT NULL,
                type TEXT NOT NULL,
                path TEXT,
                options TEXT,
                enabled INTEGER DEFAULT 1,
                last_synced_at TEXT
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                external_id TEXT NOT NULL,
                name TEXT,
                mime TEXT,
                size INTEGER,
                modified_at TEXT,
                version TEXT,
                hash TEXT,
                last_ingested_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source_id, provider, external_id)
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_reference_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                provider_item_key TEXT NOT NULL,
                provider_library_id TEXT,
                collection_key TEXT,
                collection_name TEXT,
                provider_version TEXT,
                provider_updated_at TEXT,
                media_id INTEGER,
                dedupe_match_reason TEXT,
                raw_reference_metadata TEXT,
                first_imported_at TEXT DEFAULT CURRENT_TIMESTAMP,
                last_imported_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source_id, provider, provider_item_key)
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS org_connector_policy (
                org_id INTEGER PRIMARY KEY,
                enabled_providers TEXT,
                allowed_export_formats TEXT,
                allowed_file_types TEXT,
                max_file_size_mb INTEGER,
                account_linking_role TEXT,
                allowed_account_domains TEXT,
                allowed_remote_paths TEXT,
                denied_remote_paths TEXT,
                allowed_notion_workspaces TEXT,
                denied_notion_workspaces TEXT,
                quotas_per_role TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_oauth_state (
                state TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                provider TEXT NOT NULL,
                metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (state, user_id)
            )
            """,
        )
        await _ensure_sqlite_item_columns(db)
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_source_sync_state (
                source_id INTEGER PRIMARY KEY,
                sync_mode TEXT NOT NULL DEFAULT 'manual',
                cursor TEXT,
                cursor_kind TEXT,
                bootstrap_cursor TEXT,
                last_bootstrap_at TEXT,
                last_sync_started_at TEXT,
                last_sync_succeeded_at TEXT,
                last_sync_failed_at TEXT,
                last_error TEXT,
                retry_backoff_count INTEGER DEFAULT 0,
                webhook_status TEXT,
                webhook_subscription_id TEXT,
                webhook_expires_at TEXT,
                webhook_metadata TEXT,
                needs_full_rescan INTEGER DEFAULT 0,
                active_job_id TEXT,
                active_job_started_at TEXT
            )
            """,
        )
        await _ensure_sqlite_column(db, "external_source_sync_state", "webhook_metadata", "webhook_metadata TEXT")
        await _ensure_sqlite_column(db, "external_source_sync_state", "bootstrap_cursor", "bootstrap_cursor TEXT")
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_item_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                external_item_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                job_id TEXT,
                payload_json TEXT,
                occurred_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """,
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS external_webhook_receipts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                receipt_key TEXT NOT NULL,
                source_id INTEGER,
                payload_hash TEXT,
                received_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(provider, receipt_key)
            )
            """,
        )

    await db.execute(_FILE_SYNC_PAGE_ITEMS_DDL)
    await _mark_sources_needing_rescan(db, is_postgres=is_postgres)


async def reserve_webhook_receipts(
    db: Any,
    *,
    provider: str,
    source_id: int,
    receipts: dict[str, str | None],
    delivery_key: str,
    postgres: bool,
) -> dict[str, int]:
    """Keep a source batch together on concurrent retries, even with different input order."""
    # One insert per source. A second statement sees any concurrent winner after
    # ON CONFLICT has waited for its commit. Legacy rows have no delivery key.
    document = json.dumps(receipts)
    if postgres:
        await db.execute(
            """
            INSERT INTO external_webhook_receipts
                (provider, source_id, delivery_key, receipt_key, payload_hash, received_at)
            SELECT $1, $2, $3, key, value, CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
            FROM jsonb_each_text($4::jsonb) ORDER BY key
            ON CONFLICT (provider, receipt_key) DO NOTHING
            """,
            provider,
            source_id,
            delivery_key,
            document,
        )
        rows = await db.fetch(
            """
            SELECT delivery_key, count(*) FROM external_webhook_receipts
            WHERE provider=$1 AND source_id=$2 AND receipt_key IN (SELECT jsonb_object_keys($3::jsonb))
              AND delivery_key IS NOT NULL AND submitted_job_id IS NULL
            GROUP BY delivery_key
            """,
            provider,
            source_id,
            document,
        )
    else:
        await db.execute(
            """
            INSERT INTO external_webhook_receipts (provider, source_id, delivery_key, receipt_key, payload_hash)
            SELECT ?, ?, ?, key, value FROM json_each(?) WHERE true
            ON CONFLICT (provider, receipt_key) DO NOTHING
            """,
            (provider, source_id, delivery_key, document),
        )
        await db.commit()
        cursor = await db.execute(
            """
            SELECT delivery_key, count(*) FROM external_webhook_receipts
            WHERE provider=? AND source_id=? AND receipt_key IN (SELECT key FROM json_each(?))
              AND delivery_key IS NOT NULL AND submitted_job_id IS NULL
            GROUP BY delivery_key
            """,
            (provider, source_id, document),
        )
        rows = await cursor.fetchall()
    return {row[0]: row[1] for row in rows}


async def acknowledge_webhook_delivery(
    db: Any, *, source_id: int, delivery_key: str, job_id: str, postgres: bool
) -> bool:
    """Only one callback can claim acceptance for a batch of pending receipts."""
    if postgres:
        return bool(
            await db.fetchrow(
                """
            UPDATE external_webhook_receipts SET submitted_job_id=$1
            WHERE source_id=$2 AND delivery_key=$3 AND submitted_job_id IS NULL
            RETURNING id
            """,
                job_id,
                source_id,
                delivery_key,
            )
        )
    cursor = await db.execute(
        """
        UPDATE external_webhook_receipts SET submitted_job_id=?
        WHERE source_id=? AND delivery_key=? AND submitted_job_id IS NULL
        """,
        (job_id, source_id, delivery_key),
    )
    await db.commit()
    return bool(cursor.rowcount > 0)


async def retry_superseded_delivery(
    db: Any, *, source_id: int, delivery_key: str, retry_key: str, postgres: bool
) -> None:
    """Replace the key of a cancelled admission only while the batch is still pending."""
    if postgres:
        await db.execute(
            """
            UPDATE external_webhook_receipts SET delivery_key=$1
            WHERE source_id=$2 AND delivery_key=$3 AND submitted_job_id IS NULL
            """,
            retry_key,
            source_id,
            delivery_key,
        )
        return
    await db.execute(
        """
        UPDATE external_webhook_receipts SET delivery_key=?
        WHERE source_id=? AND delivery_key=? AND submitted_job_id IS NULL
        """,
        (retry_key, source_id, delivery_key),
    )
    await db.commit()


class _FileItemSQLiteConnection:
    """Keep legacy connector writes inside the enclosing file-item transaction."""

    _is_sqlite = True

    def __init__(self, connection):
        self._connection = connection

    async def execute(self, statement, parameters=()):
        return await self._connection.execute(statement, parameters)

    async def commit(self) -> None:
        """The caller commits the binding, event and receipt together."""


def file_item_connection(db, *, postgres: bool):
    return db if postgres else _FileItemSQLiteConnection(db)


async def read_file_page_items(db, source_id: int, page_key: str, *, postgres: bool) -> set[str]:
    """Prepare the file-worker ledger and read this page's completed effects."""
    if postgres:
        ready = await db.fetchval("SELECT to_regclass('external_file_sync_page_items') IS NOT NULL")
    else:
        probe = await db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_file_sync_page_items'")
        ready = await probe.fetchone()
    if not ready:
        await db.execute(_FILE_SYNC_PAGE_ITEMS_DDL)
    if postgres:
        rows = await db.fetch(
            "SELECT event_key FROM external_file_sync_page_items WHERE source_id=$1 AND page_key=$2",
            source_id, page_key,
        )
    else:
        cursor = await db.execute(
            "SELECT event_key FROM external_file_sync_page_items WHERE source_id=? AND page_key=?",
            (source_id, page_key),
        )
        rows = await cursor.fetchall()
    return {row[0] for row in rows}


async def acknowledge_file_page_item(db, source_id: int, page_key: str, event_key: str, *, postgres: bool) -> None:
    """Record a terminal page effect in the caller's connector transaction."""
    if postgres:
        await db.execute(
            "INSERT INTO external_file_sync_page_items (source_id,page_key,event_key) "
            "VALUES ($1,$2,$3) ON CONFLICT DO NOTHING",
            source_id, page_key, event_key,
        )
    else:
        await db.execute(
            "INSERT INTO external_file_sync_page_items (source_id,page_key,event_key) "
            "VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (source_id, page_key, event_key),
        )


async def clear_file_page_items(db, source_id: int, page_key: str, *, postgres: bool) -> None:
    """Remove the page's receipts in the transaction that replaces its checkpoint."""
    if postgres:
        await db.execute(
            "DELETE FROM external_file_sync_page_items WHERE source_id=$1 AND page_key=$2",
            source_id, page_key,
        )
    else:
        await db.execute(
            "DELETE FROM external_file_sync_page_items WHERE source_id=? AND page_key=?",
            (source_id, page_key),
        )


async def update_owned_tokens(
    db: Any, *, is_postgres: bool, account_id: int, user_id: int, values: tuple[Any, ...],
) -> bool:
    """Recheck ownership in the update, after any token preparation or refresh."""
    args = (*values, account_id, user_id)
    if is_postgres:
        row = await db.fetchrow(
            """UPDATE external_accounts SET access_token = $1,
               refresh_token = COALESCE($2, refresh_token), scopes = COALESCE($3, scopes),
               provider_metadata = COALESCE($4, provider_metadata), updated_at = CURRENT_TIMESTAMP
               WHERE id = $5 AND user_id = $6 RETURNING id""",
            *args,
        )
        return row is not None
    cursor = await db.execute(
        """UPDATE external_accounts SET access_token = ?,
           refresh_token = COALESCE(?, refresh_token), scopes = COALESCE(?, scopes),
           provider_metadata = COALESCE(?, provider_metadata), updated_at = CURRENT_TIMESTAMP
           WHERE id = ? AND user_id = ?""",
        args,
    )
    await db.commit()
    return bool(cursor.rowcount == 1)


async def insert_owned_source(
    db: Any, *, is_postgres: bool, user_id: int, account_id: int,
    provider: str, remote_id: str, type_: str, path: str | None, options: Any, enabled: bool,
) -> Any:
    """Create a source only from the exact account authorized by the request."""
    args = (provider, remote_id, type_, path, options, enabled, account_id, user_id)
    if is_postgres:
        row = await db.fetchrow(
            """INSERT INTO external_sources (account_id, provider, remote_id, type, path, options, enabled)
               SELECT id, $1, $2, $3, $4, $5, $6 FROM external_accounts
               WHERE id = $7 AND user_id = $8 AND lower(provider) = lower($1)
               RETURNING id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at""",
            *args,
        )
    else:
        cursor = await db.execute(
            """INSERT INTO external_sources (account_id, provider, remote_id, type, path, options, enabled)
               SELECT id, ?, ?, ?, ?, ?, ? FROM external_accounts
               WHERE id = ? AND user_id = ? AND lower(provider) = lower(?)
               RETURNING id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at""",
            (*args, provider),
        )
        row = await cursor.fetchone()
        await cursor.close()
        await db.commit()
    if row is None:
        raise PermissionError("Connector account unavailable")
    return row


_SYNC_STATE_FIELDS = (
    "sync_mode",
    "cursor",
    "cursor_kind",
    "bootstrap_cursor",
    "last_bootstrap_at",
    "last_sync_started_at",
    "last_sync_succeeded_at",
    "last_sync_failed_at",
    "last_error",
    "retry_backoff_count",
    "webhook_status",
    "webhook_subscription_id",
    "webhook_expires_at",
    "webhook_metadata",
    "needs_full_rescan",
    "active_job_id",
    "active_job_started_at",
)


async def patch_source_sync_state(
    db: Any, source_id: int, updates: dict[str, Any], *, is_postgres: bool
) -> Any:
    """Apply a partial state write without reading or replacing concurrent changes."""
    # The only identifiers interpolated into either SQL fragment are drawn from
    # _SYNC_STATE_FIELDS. All caller values use positional parameters. Missing
    # fields use schema defaults on creation and keep their values on conflict.
    fields = [name for name in _SYNC_STATE_FIELDS if name in updates]
    values = [source_id, *(updates[name] for name in fields)]
    columns = ", ".join(["source_id", *fields])
    markers = ", ".join(f"${i}" if is_postgres else "?" for i in range(1, len(values) + 1))
    assignments = ", ".join(f"{name} = excluded.{name}" for name in fields)
    action = f"UPDATE SET {assignments}" if assignments else "NOTHING"  # nosec B608
    sql = (
        f"INSERT INTO external_source_sync_state ({columns}) VALUES ({markers}) "  # nosec B608
        f"ON CONFLICT (source_id) DO {action} RETURNING *"
    )
    if is_postgres:
        row = await db.fetchrow(sql, *values)
        if row is None:
            return await db.fetchrow("SELECT * FROM external_source_sync_state WHERE source_id = $1", source_id)
        return row

    cursor = await db.execute(sql, values)
    row = await cursor.fetchone()
    if row is None:
        cursor = await db.execute("SELECT * FROM external_source_sync_state WHERE source_id = ?", (source_id,))
        return await cursor.fetchone()
    return row
