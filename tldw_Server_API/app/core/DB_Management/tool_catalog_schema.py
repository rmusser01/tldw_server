"""Database invariants for MCP catalogs and the exact nullable organization/team pair."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.exceptions import SchemaReadinessError, ToolCatalogScopeInUse

# Null flags keep absent scopes distinct from every legal integer, including zero.
CATALOG_KEY = """(lower(name), (org_id IS NULL), (coalesce(org_id, 0)),
                  (team_id IS NULL), (coalesce(team_id, 0)))"""
_SCOPE_INDEX = "CREATE UNIQUE INDEX IF NOT EXISTS uq_tool_catalogs_exact_name ON tool_catalogs " + CATALOG_KEY
_DUPLICATES = """
    SELECT min(id), max(id) FROM tool_catalogs
    GROUP BY lower(name), org_id, team_id HAVING count(*) > 1
    ORDER BY min(id) LIMIT 1
"""


def _reject_duplicates(pair: Any) -> None:
    """Never silently rename or combine catalogs with potentially different tool grants."""
    if pair:
        message = (
            f"Tool catalog IDs {pair[0]} and {pair[1]} have the same name and scope. "
            "Resolve duplicate names before upgrading. See Docs/AuthNZ/AUTHNZ_DATABASE_CONFIG.md."
        )
        logger.error(message)
        raise SchemaReadinessError(message)


def migrate_sqlite_catalogs(conn: sqlite3.Connection) -> None:
    """Install exact uniqueness and prevent SET NULL promotion without rebuilding either table."""
    _reject_duplicates(conn.execute(_DUPLICATES).fetchone())
    conn.execute(_SCOPE_INDEX)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS restrict_organization_tool_catalogs
        BEFORE DELETE ON organizations
        WHEN EXISTS (SELECT 1 FROM tool_catalogs WHERE org_id = OLD.id)
          OR EXISTS (SELECT 1 FROM tool_catalogs c JOIN teams t ON c.team_id = t.id WHERE t.org_id = OLD.id)
        BEGIN
            SELECT RAISE(ABORT, 'tool_catalog_scope_in_use');
        END
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS restrict_team_tool_catalogs
        BEFORE DELETE ON teams
        WHEN EXISTS (SELECT 1 FROM tool_catalogs WHERE team_id = OLD.id)
        BEGIN
            SELECT RAISE(ABORT, 'tool_catalog_scope_in_use');
        END
    """)


async def postgres_catalogs_ready(conn: Any) -> bool | None:
    """Return None for an uninstalled catalog and reject incomplete upgrades."""
    ready: bool | None = await conn.fetchval("""
        SELECT CASE WHEN to_regclass('public.tool_catalogs') IS NULL THEN NULL ELSE
            to_regclass('public.tool_catalog_entries') IS NOT NULL
            AND EXISTS (
                SELECT 1 FROM pg_index WHERE indrelid = to_regclass('public.tool_catalogs')
                  AND indexrelid = to_regclass('public.uq_tool_catalogs_exact_name')
                  AND indisunique AND indisvalid AND indnkeyatts = 5 AND indpred IS NULL
            )
            AND 2 = (
                SELECT count(*) FROM pg_constraint WHERE conrelid = to_regclass('public.tool_catalogs')
                  AND conname IN ('tool_catalogs_org_id_fkey', 'tool_catalogs_team_id_fkey')
                  AND contype = 'f' AND confdeltype = 'r' AND convalidated
            )
        END
    """)
    return ready


async def migrate_postgres_catalogs(conn: Any) -> None:
    """Replace both legacy SET NULL keys under the caller's atomic DDL transaction."""
    # The first ALTER takes the table lock before duplicate preflight.
    await conn.execute("ALTER TABLE tool_catalogs DROP CONSTRAINT IF EXISTS tool_catalogs_org_id_fkey")
    await conn.execute("ALTER TABLE tool_catalogs DROP CONSTRAINT IF EXISTS tool_catalogs_team_id_fkey")
    _reject_duplicates(await conn.fetchrow(_DUPLICATES))
    await conn.execute(
        "ALTER TABLE tool_catalogs ADD CONSTRAINT tool_catalogs_org_id_fkey "
        "FOREIGN KEY (org_id) REFERENCES organizations(id) ON DELETE RESTRICT"
    )
    await conn.execute(
        "ALTER TABLE tool_catalogs ADD CONSTRAINT tool_catalogs_team_id_fkey "
        "FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE RESTRICT"
    )
    await conn.execute(_SCOPE_INDEX)
    if not await postgres_catalogs_ready(conn):
        raise SchemaReadinessError("Tool catalog constraints are incomplete")


@asynccontextmanager
async def guard_catalog_scope_deletion() -> AsyncIterator[None]:
    """Translate only catalog restrictions before the AuthNZ transaction wraps database errors."""
    try:
        yield
    except sqlite3.IntegrityError as exc:
        if str(exc) != "tool_catalog_scope_in_use":
            raise
        raise ToolCatalogScopeInUse() from None
    except (asyncpg.RestrictViolationError, asyncpg.ForeignKeyViolationError) as exc:
        if exc.constraint_name not in {"tool_catalogs_org_id_fkey", "tool_catalogs_team_id_fkey"}:
            raise
        raise ToolCatalogScopeInUse() from None
