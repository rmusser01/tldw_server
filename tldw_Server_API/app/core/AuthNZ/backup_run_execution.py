"""Database-backed execution guards and durable results for scheduled backups."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

BACKUP_RUN_STATE_DDL = """
    CREATE TABLE IF NOT EXISTS backup_schedule_run_state (
        run_id TEXT PRIMARY KEY REFERENCES backup_schedule_runs(id) ON DELETE CASCADE,
        dispatch_queue TEXT,
        result_json TEXT
    )
"""


@asynccontextmanager
async def backup_execution_guard(pool: DatabasePool, schedule_id: str) -> AsyncIterator[Any]:
    """Serialize archive work per schedule, including across processes and Jobs leases.

    SQLite locks a stable sidecar instead of the AuthNZ database. The PostgreSQL
    session remains available to the owner for short run-history transactions.
    Both locks are released when the owning connection or process exits.
    """
    key = "admin-backup-schedule:" + schedule_id
    if pool.pool is not None:
        while True:
            async with pool.acquire() as conn:
                if await conn.fetchval("SELECT pg_try_advisory_lock(hashtextextended($1, 0))", key):
                    try:
                        yield conn
                    finally:
                        await conn.fetchval("SELECT pg_advisory_unlock(hashtextextended($1, 0))", key)
                    return
            await asyncio.sleep(0.05)

    # Keep the sidecar name stable across deliveries without accepting a path
    # from a schedule ID. One file serves every occurrence of the schedule.
    digest = hashlib.sha256(key.encode()).hexdigest()
    db_path = pool._sqlite_fs_path
    if not db_path or db_path == ":memory:":
        memory = True
        lock_path = f"file:backup-schedule-{digest}?mode=memory&cache=shared"
    else:
        memory = False
        lock_path = str(Path(db_path).with_name(f".{Path(db_path).name}.backup-{digest}.lock"))
    async with aiosqlite.connect(lock_path, uri=memory, timeout=0) as guard:
        while True:
            try:
                await guard.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as exc:
                if (getattr(exc, "sqlite_errorcode", 0) & 255) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                await asyncio.sleep(0.05)
        yield None  # Connection close releases the guard independently of AuthNZ.
