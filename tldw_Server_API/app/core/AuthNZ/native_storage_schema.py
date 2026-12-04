"""Permanent AuthNZ pool identities for frozen chat erasure receipts."""

from __future__ import annotations

import re
import sqlite3
from typing import Any
from uuid import uuid4


def native_storage_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Return the permanent pool catalog and guards for this backend."""
    deferred = " DEFERRABLE INITIALLY DEFERRED" if postgres else ""
    statements: tuple[str, ...] = (
        f"""CREATE TABLE IF NOT EXISTS native_storage_pools (
            pool_id TEXT NOT NULL PRIMARY KEY CHECK (length(pool_id) > 0),
            kind TEXT NOT NULL CHECK (kind IN ('user','team','org')),
            original_entity_id BIGINT NOT NULL CHECK (original_entity_id >= 1),
            user_id BIGINT REFERENCES users(id) ON DELETE SET NULL{deferred},
            team_id BIGINT REFERENCES teams(id) ON DELETE SET NULL{deferred},
            org_id BIGINT REFERENCES organizations(id) ON DELETE SET NULL{deferred},
            retired_at TEXT,
            CHECK ((kind='user' AND team_id IS NULL AND org_id IS NULL) OR
                   (kind='team' AND user_id IS NULL AND org_id IS NULL) OR
                   (kind='org' AND user_id IS NULL AND team_id IS NULL)),
            CHECK ((user_id IS NULL OR user_id=original_entity_id) AND
                   (team_id IS NULL OR team_id=original_entity_id) AND
                   (org_id IS NULL OR org_id=original_entity_id)),
            CHECK (retired_at IS NULL OR (user_id IS NULL AND team_id IS NULL AND org_id IS NULL))
        )""",
        "CREATE UNIQUE INDEX IF NOT EXISTS native_storage_live_user ON native_storage_pools(user_id) WHERE user_id IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS native_storage_live_team ON native_storage_pools(team_id) WHERE team_id IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS native_storage_live_org ON native_storage_pools(org_id) WHERE org_id IS NOT NULL",
    )
    if not postgres:
        statements = tuple(
            sql.replace(
                "CHECK (original_entity_id >= 1)",
                "CHECK (typeof(original_entity_id)='integer' AND original_entity_id>=1)",
            )
            for sql in statements
        )

    def different(fields: tuple[str, ...]) -> str:
        comparator = "IS DISTINCT FROM" if postgres else "IS NOT"
        return " OR ".join(f"NEW.{field} {comparator} OLD.{field}" for field in fields)

    pool_identity = different(("pool_id", "kind", "original_entity_id"))
    detach_checks = []
    for field, parent_absent in (
        ("user_id", "NOT EXISTS (SELECT 1 FROM users WHERE id=OLD.user_id)"),
        ("team_id", "NOT EXISTS (SELECT 1 FROM teams WHERE id=OLD.team_id)"),
        ("org_id", "NOT EXISTS (SELECT 1 FROM organizations WHERE id=OLD.org_id)"),
    ):
        changed = different((field,))
        # FK SET NULL is legal after the parent disappeared; ordinary retirement
        # detaches in the same UPDATE that records retired_at. Neither can reattach.
        detach_checks.append(f"""(({changed}) AND NOT (OLD.{field} IS NOT NULL AND NEW.{field} IS NULL
            AND (NEW.retired_at IS NOT NULL OR {parent_absent})))""")
    pool_condition = f"({pool_identity}) OR " + " OR ".join(detach_checks)
    pool_condition += f" OR (OLD.retired_at IS NOT NULL AND ({different(('retired_at',))}))"
    statements += _guard("native_storage_pools", "UPDATE", pool_condition, postgres=postgres)
    statements += _guard("native_storage_pools", "DELETE", "TRUE" if postgres else "1", postgres=postgres)
    if postgres:
        statements += ("REVOKE ALL ON TABLE native_storage_pools FROM PUBLIC",)
        return tuple(_postgres_sql(query) for query in statements)
    return statements + _guard(
        "native_storage_pools",
        "INSERT",
        "EXISTS (SELECT 1 FROM native_storage_pools WHERE pool_id=NEW.pool_id "
        "OR user_id=NEW.user_id OR team_id=NEW.team_id OR org_id=NEW.org_id)",
        postgres=False,
        name_suffix="_conflict",
    )


def _postgres_sql(query: str) -> str:
    """Bind the fixed AuthNZ relations to the same public bootstrap namespace."""
    relations = "native_storage_pools|users|teams|organizations"
    return re.sub(rf"(?<![\w.])({relations})\b", r"public.\1", query)


def _guard(table: str, event: str, condition: str, *, postgres: bool, name_suffix: str = "") -> tuple[str, ...]:
    """Install a named immutable-row guard from internal fixed schema identifiers."""
    name = f"{table}_{event.lower()}{name_suffix}_guard"
    if postgres:
        return (
            f"""CREATE OR REPLACE FUNCTION public.{name}() RETURNS TRIGGER AS $$
                BEGIN IF {condition} THEN RAISE EXCEPTION 'native_storage_immutable'; END IF;
                RETURN NEW; END; $$ LANGUAGE plpgsql""",
            f"DROP TRIGGER IF EXISTS {name} ON {table}",
            f"CREATE TRIGGER {name} BEFORE {event} ON {table} FOR EACH ROW EXECUTE FUNCTION public.{name}()",
        )
    return (
        f"""CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON {table}
        WHEN {condition} BEGIN SELECT RAISE(ABORT,'native_storage_immutable'); END""",
    )


def chat_pool_namespace_statements(*, postgres: bool) -> tuple[str, ...]:
    """Add permanent configured-chat identity without rewriting deployed native guards."""
    table = "public.native_storage_pools" if postgres else "native_storage_pools"
    column = "chat_owner_namespace_id"
    valid = f"{column} ~ '^[0-9a-f]{{32}}$'" if postgres else f"length({column})=32 AND {column} NOT GLOB '*[^0-9a-f]*'"
    add = f"ALTER TABLE {table} ADD COLUMN " + ("IF NOT EXISTS " if postgres else "")
    add += f"{column} TEXT CONSTRAINT native_storage_chat_namespace_check CHECK ({column} IS NULL OR (kind='user' AND {valid}))"
    comparator = "IS DISTINCT FROM" if postgres else "IS NOT"
    changed = f"NEW.{column} {comparator} OLD.{column}"
    condition = (
        f"(OLD.{column} IS NOT NULL AND ({changed})) OR "
        f"(OLD.{column} IS NULL AND NEW.{column} IS NOT NULL AND (NEW.user_id IS NULL OR NEW.retired_at IS NOT NULL)) OR "
        f"(NEW.{column} IS NOT NULL AND EXISTS (SELECT 1 FROM {table} p "
        f"WHERE p.{column}=NEW.{column} AND p.pool_id!=OLD.pool_id))"  # nosec B608 # fixed DDL identifiers
    )
    statements: tuple[str, ...] = (
        add,
        f"CREATE UNIQUE INDEX IF NOT EXISTS native_storage_chat_namespace ON {table}({column}) WHERE {column} IS NOT NULL",
    )
    statements += (
        _guard(table, "UPDATE", condition, postgres=postgres, name_suffix="_chat_namespace")
        if not postgres
        else _guard("native_storage_pools", "UPDATE", condition, postgres=True, name_suffix="_chat_namespace")
    )
    insert_condition = (
        f"NEW.{column} IS NOT NULL AND (NEW.user_id IS NULL OR NEW.retired_at IS NOT NULL "
        f"OR EXISTS (SELECT 1 FROM {table} p WHERE p.{column}=NEW.{column}))"  # nosec B608 # fixed DDL identifiers
    )
    statements += _guard(
        "native_storage_pools", "INSERT", insert_condition, postgres=postgres, name_suffix="_chat_namespace"
    )
    return tuple(_postgres_sql(query) for query in statements) if postgres else statements


def ensure_chat_pool_namespace_sqlite(conn: sqlite3.Connection) -> None:
    """Apply the additive namespace upgrade in the existing migration transaction."""
    statements = chat_pool_namespace_statements(postgres=False)
    columns = {row[1] for row in conn.execute("PRAGMA main.table_info(native_storage_pools)")}
    for query in statements[1 if "chat_owner_namespace_id" in columns else 0 :]:
        conn.execute(query)


def install_subject_pools_sqlite(conn: sqlite3.Connection) -> None:
    """Backfill existing users once while migration 112 owns the database write lock."""
    for query in native_storage_schema_statements(postgres=False):
        conn.execute(query)
    conn.execute(
        """INSERT INTO native_storage_pools(pool_id,kind,original_entity_id,user_id)
        SELECT lower(hex(randomblob(16))),'user',id,id FROM main.users"""
    )


# Account creation is also used against standalone profile stores. Only a fresh
# successful users INSERT may create a pool. Missing halves of an installed
# protocol always fail the owning transaction instead of downgrading the write.
_SQLITE_CATALOG = """SELECT name FROM main.sqlite_master
    WHERE type='table' AND name IN ('native_storage_pools','dsr_execution_receipts','schema_migrations')"""
_PG_CATALOG = """SELECT relname AS name FROM pg_catalog.pg_class
    WHERE relnamespace='public'::regnamespace AND relkind='r'
    AND relname IN ('native_storage_pools','dsr_execution_receipts')
    UNION ALL SELECT 'protocol_installed' WHERE
    to_regprocedure('public.native_storage_pools_update_guard()') IS NOT NULL"""
_ACCOUNT_INSTALL_LOCK = "LOCK TABLE public.users IN SHARE ROW EXCLUSIVE MODE"
_MIGRATION_MARKER = "SELECT 1 AS installed FROM main.schema_migrations WHERE version=112"
_POOL_TABLES = {"native_storage_pools", "dsr_execution_receipts"}
_SQLITE_INSERT = """INSERT INTO main.native_storage_pools(pool_id,kind,original_entity_id,user_id)
    VALUES (?,'user',?,?) RETURNING pool_id,kind,original_entity_id,user_id"""
_PG_INSERT = """INSERT INTO public.native_storage_pools(pool_id,kind,original_entity_id,user_id)
    VALUES ($1, 'user', $2, $2) RETURNING pool_id,kind,original_entity_id,user_id"""


def _pool_catalog_installed(names: set[str], *, marker: bool) -> bool:
    """Refuse partial catalogs and disappearance after a recorded migration."""
    installed = names & _POOL_TABLES
    if installed == _POOL_TABLES:
        return True
    if installed or marker:
        raise RuntimeError("partial_native_storage_schema")
    return False


def _require_inserted_pool(rows: list[dict[str, Any]], pool_id: str, user_id: int) -> None:
    """Account commit requires positive evidence of the exact new pool incarnation."""
    from .dsr_execution_types import DsrExecutionError

    if rows != [{"pool_id": pool_id, "kind": "user", "original_entity_id": user_id, "user_id": user_id}]:
        raise DsrExecutionError("native_subject_pool_write_failed")


async def subject_pool_catalog_installed(conn: Any, *, postgres: bool) -> bool:
    """Distinguish an explicitly pre-protocol profile store from a damaged installation."""
    from .repos._dual_backend import fetch_all, fetch_value

    rows = await fetch_all(conn, postgres, _PG_CATALOG if postgres else _SQLITE_CATALOG, (), ("name",))
    names = {row["name"] for row in rows}
    marker = "protocol_installed" in names
    if "schema_migrations" in names and not (names & _POOL_TABLES):
        marker = await fetch_value(conn, False, _MIGRATION_MARKER) == 1
    return _pool_catalog_installed(names, marker=marker)


async def provision_inserted_user_pool(conn: Any, *, postgres: bool, user_id: int) -> None:
    """Create a fresh opaque pool inside the transaction that inserted this user."""
    from .dsr_execution_schema import require_chat_pool_catalog
    from .repos._dual_backend import fetch_all

    if await subject_pool_catalog_installed(conn, postgres=postgres):
        await require_chat_pool_catalog(conn, postgres=postgres)
        pool_id = uuid4().hex
        if postgres:
            returned = [dict(row) for row in await conn.fetch(_PG_INSERT, pool_id, user_id)]
        else:
            returned = await fetch_all(
                conn,
                False,
                _SQLITE_INSERT,
                (pool_id, user_id, user_id),
                ("pool_id", "kind", "original_entity_id", "user_id"),
            )
        _require_inserted_pool(returned, pool_id, user_id)


def provision_inserted_user_pool_sync(executor: Any, conn: Any, *, postgres: bool, user_id: int) -> None:
    """Apply the same identity allocation for synchronous account creation/import."""
    from .dsr_execution_schema import require_chat_pool_catalog_sync

    rows = executor.execute(_PG_CATALOG if postgres else _SQLITE_CATALOG, (), connection=conn).rows
    names = {row["name"] for row in rows}
    marker = "protocol_installed" in names
    if "schema_migrations" in names and not (names & _POOL_TABLES):
        marker = bool(executor.execute(_MIGRATION_MARKER, (), connection=conn).rows)
    if _pool_catalog_installed(names, marker=marker):
        require_chat_pool_catalog_sync(executor, conn, postgres=postgres)
        pool_id = uuid4().hex
        sql = _PG_INSERT.replace("$1", "%s").replace("$2", "%s") if postgres else _SQLITE_INSERT
        returned = executor.execute(sql, (pool_id, user_id, user_id), connection=conn).rows
        _require_inserted_pool(returned, pool_id, user_id)
