"""Read-only queries shared by admin usage reports on the current transaction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import as_dict, dollar, fetch_all

UsageTable = Literal["usage_daily", "llm_usage_log", "api_keys"]


async def report_rows(db: Any, sql: str, params: Sequence[Any], columns: tuple[str, ...]) -> list[dict[str, Any]]:
    """Handle a pool, asyncpg connection or SQLite transaction without reacquiring."""
    if isinstance(db, DatabasePool):
        rows = await db.fetch(sql, tuple(params))
    elif callable(getattr(db, "fetch", None)):
        rows = await db.fetch(sql, *params)
    else:
        cursor = await db.execute(sql, tuple(params))
        rows = await cursor.fetchall()
    return [as_dict(row, columns) for row in rows]


async def report_columns(db: Any, postgres: bool, table: UsageTable) -> set[str]:
    """Inspect the resolved table, including temporary schemas, before the data query.

    An undefined-column error would abort a caller-owned PostgreSQL transaction.
    Avoid cross-connection caches so a migration or search path change is visible.
    """
    sql = (
        "SELECT attname AS name FROM pg_catalog.pg_attribute "
        "WHERE attrelid = pg_catalog.to_regclass($1::text) AND attnum > 0 AND NOT attisdropped"
        if postgres
        else "SELECT name FROM pragma_table_info(?)"
    )
    # Keep SQLite catalog reads on the transaction cursor when available.
    # Read-only reporting adapters may expose only fetch().
    if not postgres and callable(getattr(db, "execute", None)) and not callable(getattr(db, "acquire", None)):
        rows = await fetch_all(db, False, sql, [table], ("name",))
    else:
        rows = await report_rows(db, sql, [table], ("name",))
    return {row["name"] for row in rows}


def usage_filter(
    postgres: bool,
    org_ids: list[int] | None,
    predicates: Sequence[tuple[str, Any]],
) -> tuple[str, list[Any]]:
    """Filter each outer usage row once, regardless of its user's membership count."""
    conditions = []
    params = []
    for predicate, value in predicates:
        if value is not None:
            conditions.append(predicate)
            params.append(value)
    if org_ids is not None:
        if not org_ids:
            conditions.append("1=0")
        else:
            if postgres:
                scope = "om.org_id = ANY(?)"
                params.append(org_ids)
            else:
                scope = "om.org_id IN (" + ",".join("?" for _ in org_ids) + ")"
                params.extend(org_ids)
            conditions.append(
                "EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = u.user_id AND " + scope + ")"  # nosec B608 - bound org IDs
            )
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return (dollar(where) if postgres else where), params
