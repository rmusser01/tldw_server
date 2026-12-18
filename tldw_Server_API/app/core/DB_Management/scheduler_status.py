"""Read-only Scheduler schema probes that never run backend initialization."""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path


def _sqlite_task_count(path: Path) -> int | None:
    """Read a SQLite snapshot without creating the database, schema or journal."""
    try:
        path = path.resolve()
        before = path.stat()
    except FileNotFoundError:
        return None

    uri = path.as_uri() + "?mode=ro"
    wal = Path(f"{path}-wal")
    # Opening an idle WAL database with mode=ro alone creates -wal and -shm.
    # Never ignore a live WAL, which may hold the newest committed tasks.
    with path.open("rb") as source:
        wal_format = source.read(20)[18:20] == b"\x02\x02"
    idle_wal = wal_format and not wal.exists()
    if idle_wal:
        uri += "&immutable=1"
    elif wal_format and not Path(f"{path}-shm").exists():
        # Even a read-only connection can rebuild this index on disk.
        raise sqlite3.OperationalError("Scheduler WAL index is missing")

    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks' COLLATE NOCASE").fetchone()
        count = db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] if table else None

    if idle_wal and (wal.exists() or path.stat().st_mtime_ns != before.st_mtime_ns):
        raise sqlite3.OperationalError("Scheduler database changed during the status check")
    return count


async def _postgres_task_count(url: str) -> int | None:
    """Inspect the current search path using one read-only PostgreSQL transaction."""
    import asyncpg

    try:
        conn = await asyncpg.connect(url)
    except asyncpg.InvalidCatalogNameError:
        return None
    try:
        async with conn.transaction(readonly=True):
            exists = await conn.fetchval(
                "SELECT 1 FROM pg_catalog.pg_class "
                "WHERE oid = pg_catalog.to_regclass('tasks') AND relkind IN ('r', 'p')"
            )
            if not exists:
                return None
            count: int = await conn.fetchval("SELECT COUNT(*) FROM tasks")
            return count
    finally:
        await conn.close()


async def scheduler_task_count(url: str) -> int | None:
    """Return the task count, or None only when the database or tasks table is absent."""
    if url.startswith("sqlite:///"):
        filename = url.removeprefix("sqlite:///")
        if filename == ":memory:":
            return None
        return await asyncio.to_thread(_sqlite_task_count, Path(filename))
    if url.startswith(("postgres://", "postgresql://")):
        return await _postgres_task_count(url)
    if url in {":memory:", "memory://"}:
        return None
    raise ValueError("Unsupported Scheduler database URL")
