"""AuthNZ pool bootstrap for workspace installations and Telegram state."""

from __future__ import annotations

import sqlite3
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import _COLUMNS_SQL, _INDEXES_SQL
from tldw_Server_API.app.core.exceptions import SchemaReadinessError


def _workspace_statements(*, postgres: bool) -> tuple[str, ...]:
    """Preserve installation identity, per-organization uniqueness and legacy timestamps."""
    schema = "public." if postgres else ""
    primary = "BIGSERIAL PRIMARY KEY" if postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
    number = "BIGINT" if postgres else "INTEGER"
    timestamp = "TIMESTAMPTZ" if postgres else "TEXT"
    disabled = "BOOLEAN NOT NULL DEFAULT FALSE" if postgres else "INTEGER NOT NULL DEFAULT 0"
    constraint = "CONSTRAINT uq_workspace_provider_installations " if postgres else ""
    return (
        f"""CREATE TABLE IF NOT EXISTS {schema}workspace_provider_installations (
            id {primary},
            org_id {number} NOT NULL,
            provider TEXT NOT NULL,
            external_id TEXT NOT NULL,
            display_name TEXT NULL,
            installed_by_user_id {number} NULL,
            disabled {disabled},
            created_at {timestamp} NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at {timestamp} NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_health_status TEXT NULL,
            last_health_checked_at {timestamp} NULL,
            metadata_json TEXT NULL,
            {constraint}UNIQUE (org_id, provider, external_id)
        )""",
        "CREATE INDEX IF NOT EXISTS idx_workspace_provider_installations_org_provider "
        f"ON {schema}workspace_provider_installations (org_id, provider)",
        "CREATE INDEX IF NOT EXISTS idx_workspace_provider_installations_external_id "
        f"ON {schema}workspace_provider_installations (external_id)",
    )


def _telegram_statements(*, postgres: bool) -> tuple[str, ...]:
    """Keep active lookups and ordered retention scans on separate indexes."""
    schema = "public." if postgres else ""
    primary = "BIGSERIAL PRIMARY KEY" if postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
    number = "BIGINT" if postgres else "INTEGER"
    timestamp = "TIMESTAMP WITHOUT TIME ZONE" if postgres else "TEXT"
    expiry = "expires_at" if postgres else "datetime(expires_at)"
    return (
        f"""CREATE TABLE IF NOT EXISTS {schema}telegram_webhook_receipts (
            id {primary},
            dedupe_key TEXT NOT NULL UNIQUE,
            scope_type TEXT NOT NULL,
            scope_id {number} NOT NULL,
            update_id {number} NOT NULL,
            expires_at {timestamp} NOT NULL,
            created_at {timestamp} NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_telegram_webhook_receipts_expiry "
        f"ON {schema}telegram_webhook_receipts (expires_at)",
        f"""CREATE TABLE IF NOT EXISTS {schema}telegram_pairing_codes (
            id {primary},
            pairing_code TEXT NOT NULL UNIQUE,
            scope_type TEXT NOT NULL,
            scope_id {number} NOT NULL,
            auth_user_id {number} NOT NULL,
            created_at {timestamp} NOT NULL,
            expires_at {timestamp} NOT NULL,
            consumed_at {timestamp} NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_telegram_pairing_codes_active "
        f"ON {schema}telegram_pairing_codes (pairing_code, consumed_at, expires_at)",
        f"""CREATE TABLE IF NOT EXISTS {schema}telegram_actor_links (
            id {primary},
            scope_type TEXT NOT NULL,
            scope_id {number} NOT NULL,
            telegram_user_id {number} NOT NULL,
            auth_user_id {number} NOT NULL,
            telegram_username TEXT NULL,
            created_at {timestamp} NOT NULL,
            updated_at {timestamp} NOT NULL,
            UNIQUE (scope_type, scope_id, telegram_user_id)
        )""",
        f"""CREATE TABLE IF NOT EXISTS {schema}telegram_pending_approvals (
            id {primary},
            approval_token TEXT NOT NULL UNIQUE,
            scope_type TEXT NOT NULL,
            scope_id {number} NOT NULL,
            approval_policy_id INTEGER NULL,
            context_key TEXT NOT NULL,
            conversation_id TEXT NULL,
            tool_name TEXT NOT NULL,
            scope_key TEXT NOT NULL,
            initiating_auth_user_id {number} NOT NULL,
            expires_at {timestamp} NOT NULL,
            consumed_at {timestamp} NULL,
            created_at {timestamp} NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_telegram_pending_approvals_active "
        f"ON {schema}telegram_pending_approvals (approval_token, consumed_at, expires_at)",
        "CREATE INDEX IF NOT EXISTS idx_telegram_webhook_receipts_retention "
        f"ON {schema}telegram_webhook_receipts ({expiry}, id)",
        "CREATE INDEX IF NOT EXISTS idx_telegram_pairing_codes_retention "
        f"ON {schema}telegram_pairing_codes ({expiry}, id)",
        "CREATE INDEX IF NOT EXISTS idx_telegram_pending_approvals_retention "
        f"ON {schema}telegram_pending_approvals ({expiry}, id)",
    )


async def ensure_workspace_integration_schema(conn: Any, *, postgres: bool) -> None:
    """Install all integration tables inside the pool owner's startup transaction."""
    try:
        if postgres:
            # Other owners can start simultaneously. SQLite already holds BEGIN IMMEDIATE.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('workspace_integrations', 0))")
        for statement in _workspace_statements(postgres=postgres) + _telegram_statements(postgres=postgres):
            await conn.execute(statement)
    except (sqlite3.Error, asyncpg.PostgresError, asyncpg.InterfaceError, OSError, RuntimeError, ValueError) as exc:
        # Permissive legacy SQLite startup must also retry a failed transaction.
        logger.bind(exception_type=type(exc).__name__).error("Workspace integration schema setup failed")
        raise DatabaseError("Workspace integration schema setup failed") from None


_WORKSPACE_INTEGRATION_COLUMNS: dict[str, frozenset[str]] = {
    "workspace_provider_installations": frozenset(
        {
            "id",
            "org_id",
            "provider",
            "external_id",
            "display_name",
            "installed_by_user_id",
            "disabled",
            "created_at",
            "updated_at",
            "last_health_status",
            "last_health_checked_at",
            "metadata_json",
        }
    ),
    "telegram_webhook_receipts": frozenset(
        {"id", "dedupe_key", "scope_type", "scope_id", "update_id", "expires_at", "created_at"}
    ),
    "telegram_pairing_codes": frozenset(
        {"id", "pairing_code", "scope_type", "scope_id", "auth_user_id", "created_at", "expires_at", "consumed_at"}
    ),
    "telegram_actor_links": frozenset(
        {
            "id",
            "scope_type",
            "scope_id",
            "telegram_user_id",
            "auth_user_id",
            "telegram_username",
            "created_at",
            "updated_at",
        }
    ),
    "telegram_pending_approvals": frozenset(
        {
            "id",
            "approval_token",
            "scope_type",
            "scope_id",
            "approval_policy_id",
            "context_key",
            "conversation_id",
            "tool_name",
            "scope_key",
            "initiating_auth_user_id",
            "expires_at",
            "consumed_at",
            "created_at",
        }
    ),
}

_WORKSPACE_INTEGRATION_INDEXES: dict[str, tuple[str, tuple[str, ...]]] = {
    "idx_workspace_provider_installations_org_provider": ("workspace_provider_installations", ("org_id", "provider")),
    "idx_workspace_provider_installations_external_id": ("workspace_provider_installations", ("external_id",)),
    "idx_telegram_webhook_receipts_expiry": ("telegram_webhook_receipts", ("expires_at",)),
    "idx_telegram_pairing_codes_active": ("telegram_pairing_codes", ("pairing_code", "consumed_at", "expires_at")),
    "idx_telegram_pending_approvals_active": (
        "telegram_pending_approvals",
        ("approval_token", "consumed_at", "expires_at"),
    ),
    "idx_telegram_webhook_receipts_retention": ("telegram_webhook_receipts", ("expires_at", "id")),
    "idx_telegram_pairing_codes_retention": ("telegram_pairing_codes", ("expires_at", "id")),
    "idx_telegram_pending_approvals_retention": ("telegram_pending_approvals", ("expires_at", "id")),
}


_WORKSPACE_INTEGRATION_UNIQUE_KEYS: dict[str, tuple[str, ...]] = {
    "workspace_provider_installations": ("org_id", "provider", "external_id"),
    "telegram_webhook_receipts": ("dedupe_key",),
    "telegram_pairing_codes": ("pairing_code",),
    "telegram_actor_links": ("scope_type", "scope_id", "telegram_user_id"),
    "telegram_pending_approvals": ("approval_token",),
}


async def validate_workspace_integration_schema_pg(conn: Any) -> None:
    """Validate owner-provisioned workspace integration and Telegram tables/indexes without DDL."""
    columns_by_table: dict[str, set[str]] = {}
    for row in await conn.fetch(_COLUMNS_SQL):
        table = row["table_name"]
        if table in _WORKSPACE_INTEGRATION_COLUMNS:
            columns_by_table.setdefault(table, set()).add(row["column_name"])

    for table, required_cols in _WORKSPACE_INTEGRATION_COLUMNS.items():
        if not required_cols.issubset(columns_by_table.get(table, set())):
            raise SchemaReadinessError(f"PostgreSQL {table} table requires owner migration")

    ready_indexes: dict[str, tuple[str, tuple[str, ...]]] = {}
    ready_uniques: dict[str, set[tuple[str, ...]]] = {}
    for row in await conn.fetch(_INDEXES_SQL):
        if row["ready"] and row.get("predicate") is None:
            cols = tuple(row["columns"])
            ready_indexes[row["index_name"]] = (row["table_name"], cols)
            if row.get("is_unique"):
                ready_uniques.setdefault(row["table_name"], set()).add(cols)

    for index_name, expected in _WORKSPACE_INTEGRATION_INDEXES.items():
        if ready_indexes.get(index_name) != expected:
            raise SchemaReadinessError(f"PostgreSQL {index_name} index requires owner migration")

    for table, required_unique in _WORKSPACE_INTEGRATION_UNIQUE_KEYS.items():
        if required_unique not in ready_uniques.get(table, set()):
            raise SchemaReadinessError(f"PostgreSQL {table} unique key requires owner migration")
