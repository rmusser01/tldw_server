"""Short-lived, read-only snapshots of an existing audit database."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite


@asynccontextmanager
async def audit_snapshot(path: Path) -> AsyncIterator[aiosqlite.Connection]:
    """Keep all health aggregates on one committed version, independent of the writer."""
    async with aiosqlite.connect(path.absolute().as_uri() + "?mode=ro", uri=True) as db:
        await db.execute("BEGIN")
        yield db
