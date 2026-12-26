"""Owner-only queries and paged Sandbox usage aggregation for SQLite and PostgreSQL."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

_OWNERS = """
    SELECT user_id FROM sandbox_usage WHERE user_id IS NOT NULL
    UNION
    SELECT user_id FROM sandbox_runs WHERE user_id <> ''
"""
_FILTERED_OWNERS = """
    SELECT user_id FROM sandbox_usage WHERE user_id = {param}
    UNION
    SELECT user_id FROM sandbox_runs WHERE user_id = {param}
"""
_COUNT = "SELECT COUNT(*) AS total FROM ({owners}) AS owners"
_PAGE = """
    WITH owners AS ({owners}), page AS (
        SELECT user_id FROM owners ORDER BY user_id {order} LIMIT {param} OFFSET {param}
    )
    SELECT page.user_id, COUNT(r.user_id) AS runs_count,
           COALESCE(SUM({log_bytes}), 0) AS log_bytes,
           COALESCE(u.artifact_bytes, 0) AS artifact_bytes
    FROM page
    LEFT JOIN sandbox_usage u ON u.user_id = page.user_id
    LEFT JOIN sandbox_runs r ON r.user_id = page.user_id
    GROUP BY page.user_id, u.artifact_bytes
    ORDER BY page.user_id {order}
"""
# Mirror the historical Python integer check, including True as one byte.
_SQLITE_LOG_BYTES = """
    CASE WHEN json_valid(r.resource_usage) THEN
        CASE WHEN json_type(r.resource_usage, '$.log_bytes') IN ('integer', 'true')
             THEN json_extract(r.resource_usage, '$.log_bytes') END
    END
"""
_POSTGRES_LOG_BYTES = """
    CASE WHEN jsonb_typeof(r.resource_usage -> 'log_bytes') = 'number'
              AND (r.resource_usage ->> 'log_bytes') ~ '^-?[0-9]+$'
         THEN (r.resource_usage ->> 'log_bytes')::numeric
         WHEN (r.resource_usage -> 'log_bytes') = 'true'::jsonb THEN 1 END
"""


def ensure_usage_index(cursor: Any) -> None:
    """Keep page joins and filtered counts indexed on fresh and upgraded stores."""
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sandbox_runs_user_id ON sandbox_runs(user_id)")


def _sqlite_log_bytes(payload: str | None) -> int:
    """Decode only selected runs when SQLite lacks JSON1."""
    try:
        usage = json.loads(payload) if payload else None
    except (ValueError, TypeError):
        return 0
    value = usage.get("log_bytes") if isinstance(usage, dict) else None
    return int(value) if isinstance(value, int) else 0


def usage_owner_ids(connection: Any) -> set[str]:
    """Read each owner ID once without selecting run payloads."""
    return {row["user_id"] for row in connection.execute(_OWNERS)}


def count_usage(connection: Any, user_id: str | None) -> int:
    """Count distinct owners, including owners with only artifact usage."""
    param = "?" if isinstance(connection, sqlite3.Connection) else "%s"
    sql = _COUNT.format(owners=_FILTERED_OWNERS.format(param=param) if user_id else _OWNERS)
    row = connection.execute(sql, (user_id, user_id) if user_id else ()).fetchone()
    return int(row["total"])


def list_usage(connection: Any, user_id: str | None, limit: int, offset: int, sort_desc: bool) -> list[dict[str, Any]]:
    """Page the distinct IDs before joining runs. Bind all caller-supplied values."""
    sqlite = isinstance(connection, sqlite3.Connection)
    param = "?" if sqlite else "%s"
    order = "DESC" if sort_desc else "ASC"
    if not sqlite:
        order = 'COLLATE "C" ' + order
    params = (user_id, user_id, limit, offset) if user_id else (limit, offset)
    sql = _PAGE.format(
        owners=_FILTERED_OWNERS.format(param=param) if user_id else _OWNERS,
        param=param,
        order=order,
        log_bytes=_SQLITE_LOG_BYTES if sqlite else _POSTGRES_LOG_BYTES,
    )
    try:
        rows = connection.execute(sql, params)
    except sqlite3.OperationalError as exc:
        if "no such function: json_" not in str(exc).lower():
            raise
        connection.create_function("sandbox_log_bytes", 1, _sqlite_log_bytes)
        rows = connection.execute(sql.replace(_SQLITE_LOG_BYTES, "sandbox_log_bytes(r.resource_usage)"), params)
    return [
        {
            "user_id": row["user_id"],
            "runs_count": int(row["runs_count"]),
            "log_bytes": int(row["log_bytes"]),
            "artifact_bytes": int(row["artifact_bytes"]),
        }
        for row in rows
    ]
