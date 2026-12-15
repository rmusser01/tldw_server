"""Borrow a single AuthNZ transaction for repositories that accept a pool."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

from .database import _convert_question_mark_to_dollar, _flatten_params


class TransactionBoundPool:
    """Run DatabasePool repository operations on a caller-owned transaction connection."""

    def __init__(self, conn: Any, *, postgres: bool) -> None:
        self._conn = conn
        self.pool = object() if postgres else None
        self.backend_type = "postgres" if postgres else "sqlite"

    @contextlib.asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        """Borrow the connection without releasing or committing it."""
        yield self._conn

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """Join the owning transaction; only its outer context commits."""
        yield self._conn

    async def execute(self, query: str, *args: Any) -> Any:
        """Write on the owning connection without committing it."""
        params = _flatten_params(args)
        if self.pool is not None:
            return await self._conn.execute(_convert_question_mark_to_dollar(query, params), *params)
        return await self._conn.execute(query, params)

    async def fetchone(self, query: str, *args: Any) -> dict[str, Any] | None:
        """Read a row without opening an independent connection."""
        params = _flatten_params(args)
        if self.pool is not None:
            row = await self._conn.fetchrow(_convert_question_mark_to_dollar(query, params), *params)
            return dict(row) if row else None
        cursor = await self._conn.execute(query, params)
        async with cursor:
            row = await cursor.fetchone()
            return dict(zip((col[0] for col in cursor.description), row)) if row else None

    async def fetchall(self, query: str, *args: Any) -> list[Any]:
        """Read override rows on the owning connection, preserving native row shapes."""
        params = _flatten_params(args)
        if self.pool is not None:
            rows = await self._conn.fetch(_convert_question_mark_to_dollar(query, params), *params)
            return [dict(row) for row in rows]
        cursor = await self._conn.execute(query, params)
        async with cursor:
            return list(await cursor.fetchall())
