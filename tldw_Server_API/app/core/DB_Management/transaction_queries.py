"""Query helpers for repositories that run on a request transaction connection.

``get_db_transaction`` yields an asyncpg connection on PostgreSQL (``fetch``/``execute``
with ``$n`` placeholders and positional args) and an aiosqlite-style connection on
SQLite (``execute(sql, params)`` returning a cursor). Queries are written once with
``?`` placeholders; ``dollar`` rewrites them for asyncpg.
"""

from __future__ import annotations

from typing import Any

from loguru import logger


def dollar(sql: str) -> str:
    """Rewrite ``?`` placeholders as ``$1..$n``. The SQL must not contain a literal ``?``."""
    parts = sql.split("?")
    return "".join(part + (f"${i}" if i < len(parts) else "") for i, part in enumerate(parts, start=1))


def affected_rows(result: Any) -> int:
    """Normalize a SQLite cursor or an asyncpg status string ("UPDATE 3") to an affected-row count."""
    rowcount = getattr(result, "rowcount", None)
    if isinstance(rowcount, int):
        return rowcount
    if isinstance(result, str):
        parts = result.strip().split()
        if parts and parts[-1].isdigit():
            return int(parts[-1])
    return 0


def row_dict(row: Any) -> dict[str, Any]:
    """Copy a driver row (dict, sqlite3/aiosqlite Row, asyncpg Record) into a plain dict.

    ``None`` becomes ``{}``. A row that cannot be materialized raises rather than
    silently turning into an empty record.
    """
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    try:
        # Driver rows iterate over values, so use the column names explicitly.
        columns = row.keys()
        return {key: row[key] for key in columns}
    except (AttributeError, LookupError, RuntimeError, TypeError, ValueError) as row_keys_error:
        logger.bind(error_type=type(row_keys_error).__name__).debug(
            "AuthNZ row key materialization failed; falling back to dict(row)"
        )
    # sqlite3.Row and asyncpg.Record both expose the mapping protocol.
    return dict(row)


def as_dict(row: Any, columns: tuple[str, ...]) -> dict[str, Any]:
    """Materialize a mapping row or name the fields of a positional result."""
    if row is None or hasattr(row, "keys"):
        return row_dict(row)
    return {key: row[idx] if idx < len(row) else None for idx, key in enumerate(columns)}


async def fetch_all(
    conn: Any, is_postgres: bool, sql: str, args: tuple[Any, ...] | list[Any], columns: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Fetch mappings through the caller-owned connection."""
    if is_postgres:
        rows = await conn.fetch(dollar(sql), *args)
    else:
        cursor = await conn.execute(sql, tuple(args))
        rows = await cursor.fetchall()
    return [as_dict(row, columns) for row in rows or []]


async def fetch_one(
    conn: Any, is_postgres: bool, sql: str, args: tuple[Any, ...] | list[Any], columns: tuple[str, ...]
) -> dict[str, Any] | None:
    """Return one mapping or None for a query without a match."""
    rows = await fetch_all(conn, is_postgres, sql, args, columns)
    return rows[0] if rows else None


async def execute(conn: Any, is_postgres: bool, sql: str, args: tuple[Any, ...] | list[Any] = ()) -> None:
    """Run a parameterized statement without committing the transaction."""
    if is_postgres:
        await conn.execute(dollar(sql), *args)
    else:
        await conn.execute(sql, tuple(args))


async def fetch_value(conn: Any, is_postgres: bool, sql: str, args: tuple[Any, ...] | list[Any] = ()) -> Any:
    """The first column of the first row, or None."""
    if is_postgres:
        return await conn.fetchval(dollar(sql), *args)
    cursor = await conn.execute(sql, tuple(args))
    row = await cursor.fetchone()
    if not row:
        return None
    return next(iter(row.values())) if isinstance(row, dict) else row[0]
