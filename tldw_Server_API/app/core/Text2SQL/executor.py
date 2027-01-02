"""Execution interfaces for Text2SQL backends."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import AsyncExitStack
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, Protocol
from urllib.parse import quote

import aiosqlite

from .result_budget import normalize_budgeted_row

MAX_RESULT_BYTES = 1024 * 1024
MAX_SQLITE_VALUE_BYTES = 8 * 1024 * 1024


class SqlResultTooLarge(ValueError):
    """A SQLite value or the selected column labels exceed the hard limit."""


class _BoundedConnection(sqlite3.Connection):
    """Set the native value limit on the owning aiosqlite thread."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_SQLITE_VALUE_BYTES)


class SqlExecutor(Protocol):
    """Async SQL executor contract used by Text2SQL service orchestration."""

    async def execute(self, sql: str, *, timeout_ms: int, max_rows: int) -> dict[str, Any]:
        """Execute SQL and return structured rows."""


def _unique_columns(labels: list[str]) -> list[str]:
    """Keep the first spelling of each label and avoid all original names when numbering repeats."""
    reserved = set(labels)
    next_suffix: dict[str, int] = {}
    columns = []
    for label in labels:
        if label not in next_suffix:
            columns.append(label)
            next_suffix[label] = 2
            continue
        suffix = next_suffix[label]
        while (name := f"{label}_{suffix}") in reserved:
            suffix += 1
        columns.append(name)
        reserved.add(name)
        next_suffix[label] = suffix + 1
    return columns


class SqliteReadOnlyExecutor:
    """Reference read-only executor used in tests and local internal targets."""

    dialect = "sqlite"

    def __init__(self, db_path: str) -> None:
        self._db_path = str(Path(db_path))

    def _readonly_uri(self) -> str:
        absolute_path = Path(self._db_path).resolve()
        return f"file:{quote(str(absolute_path))}?mode=ro"

    async def execute(self, sql: str, *, timeout_ms: int, max_rows: int) -> dict[str, Any]:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")

        timeout_seconds = timeout_ms / 1000.0
        deadline = monotonic() + timeout_seconds
        stopped = Event()

        def should_stop() -> int:
            # interrupt() can race a statement still queued on the worker.
            return int(stopped.is_set() or monotonic() >= deadline)

        # The deadline includes opening the database. Unwind the cursor and
        # connection outside that timer, after interrupting any pending work.
        async with AsyncExitStack() as cleanup, asyncio.timeout(timeout_seconds):
            conn = await cleanup.enter_async_context(
                aiosqlite.connect(self._readonly_uri(), uri=True, factory=_BoundedConnection, timeout=timeout_seconds)
            )
            try:
                await conn.set_progress_handler(should_stop, 1000)
                await conn.execute("PRAGMA query_only = ON")
                cursor = await conn.execute(sql)
                cleanup.push_async_callback(cursor.close)
                return await _read_rows(cursor, max_rows)
            except asyncio.CancelledError:
                stopped.set()
                await conn.interrupt()
                raise
            except sqlite3.Error as exc:
                code = getattr(exc, "sqlite_errorcode", None)
                if code == sqlite3.SQLITE_INTERRUPT or (code == sqlite3.SQLITE_BUSY and should_stop()):
                    raise TimeoutError("SQL execution timed out") from exc
                if code == sqlite3.SQLITE_TOOBIG:
                    raise SqlResultTooLarge("SQLite value exceeds the size limit") from exc
                raise


def _remaining_json_bytes(value: Any, remaining: int) -> int:
    """Count ASCII-escaped JSON incrementally, stopping at the first excess."""
    for part in json.JSONEncoder(ensure_ascii=True).iterencode(value):
        remaining -= len(part)
        if remaining < 0:
            break
    return remaining


async def _read_rows(cursor: aiosqlite.Cursor, max_rows: int) -> dict[str, Any]:
    """Keep whole rows within the JSON budget, reading at most one extra row."""
    columns = _unique_columns([column[0] for column in cursor.description or ()])
    # Match RAG's ASCII escaping, which also bounds UTF-8 REST serialization.
    remaining = _remaining_json_bytes({"columns": columns, "rows": []}, MAX_RESULT_BYTES)
    if remaining < 0:
        raise SqlResultTooLarge("Selected column labels exceed the size limit")

    rows: list[dict[str, Any]] = []
    cells_truncated = 0
    rows_truncated = False
    while columns and (raw := await cursor.fetchone()) is not None:
        if len(rows) == max_rows:
            rows_truncated = True
            break
        row, trimmed = normalize_budgeted_row(dict(zip(columns, raw, strict=True)))
        del raw
        # Include the JSON comma and space between consecutive rows.
        remaining = _remaining_json_bytes(row, remaining - (2 if rows else 0))
        if remaining < 0:
            rows_truncated = True
            break
        rows.append(row)
        cells_truncated += trimmed

    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "rows_truncated": rows_truncated,
        "cells_truncated": cells_truncated,
        "truncated": rows_truncated or cells_truncated > 0,
    }
