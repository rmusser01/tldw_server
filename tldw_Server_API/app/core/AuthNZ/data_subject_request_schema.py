"""Coordinate data subject request readiness for one AuthNZ pool generation."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.exceptions import SchemaReadinessError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


def _prepare_sqlite(path: str | None, target: str | None, uri: bool) -> None:
    """Run synchronous migrations and check the actual request table off the event loop."""
    from tldw_Server_API.app.core.AuthNZ.migrations import (
        ensure_authnz_tables,
        migration_059_create_data_subject_requests_table,
    )

    if not path or not target:
        raise SchemaReadinessError("SQLite data_subject_requests target is unavailable")
    try:
        if path != ":memory:":
            ensure_authnz_tables(Path(path))
        with closing(sqlite3.connect(target, uri=uri)) as connection:
            if path == ":memory:":
                # A path-based migration would open a different transient store.
                migration_059_create_data_subject_requests_table(connection)
            connection.execute(
                """SELECT id, client_request_id, requester_identifier, resolved_user_id,
                          request_type, status, selected_categories, preview_summary,
                          coverage_metadata, requested_by_user_id, requested_at, notes
                   FROM main.data_subject_requests LIMIT 0"""
            )
            unique = connection.execute(
                """SELECT 1 FROM pragma_index_list('data_subject_requests') AS idx
                   WHERE idx."unique" AND NOT idx.partial
                     AND (SELECT count(*) FROM pragma_index_info(idx.name)) = 1
                     AND EXISTS (SELECT 1 FROM pragma_index_info(idx.name) WHERE name = 'client_request_id')"""
            ).fetchone()
            if unique is None:
                raise SchemaReadinessError("SQLite data_subject_requests requires a unique client_request_id")
    except sqlite3.Error:
        raise SchemaReadinessError("SQLite data_subject_requests schema is unavailable") from None


class DataSubjectRequestSchema:
    """Share a successful first setup across repositories, never across pool generations."""

    def __init__(self) -> None:
        self._ready = False
        self._lock = threading.Lock()
        self._inflight: Future[None] | None = None

    async def ensure(self, pool: DatabasePool) -> None:
        """Share one setup attempt between loops. Failed or cancelled attempts allow retry."""
        while True:
            with self._lock:
                if hasattr(pool, "_initialized") and not pool._initialized:
                    raise SchemaReadinessError("AuthNZ database pool is not initialized")
                if self is not pool.data_subject_requests_schema:
                    raise SchemaReadinessError("data_subject_requests target changed during initialization")
                if self._ready:
                    return
                pending = self._inflight
                if pending is None:
                    pending = self._inflight = Future()
                    break
            # Each loop owns its wrapper. A cancelled waiter must not cancel the shared signal.
            await asyncio.shield(asyncio.wrap_future(pending))

        try:
            await self._prepare(pool)
            if (hasattr(pool, "_initialized") and not pool._initialized) or (
                self is not pool.data_subject_requests_schema
            ):
                raise SchemaReadinessError("data_subject_requests target changed during initialization")
            with self._lock:
                self._ready = True
        except BaseException as exc:
            with self._lock:
                self._inflight = None
            if isinstance(exc, asyncio.CancelledError):
                # Allow a surviving waiter to retry when the leader was cancelled.
                pending.set_result(None)
            else:
                # Propagate the same failure to coalesced waiters instead of N serial retries.
                pending.set_exception(exc)
            raise
        else:
            with self._lock:
                self._inflight = None
            pending.set_result(None)

    @staticmethod
    async def _prepare(pool: DatabasePool) -> None:
        """Only the initializer performs schema work."""
        if pool.pool is not None:
            from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                ensure_data_subject_requests_table_pg,
            )

            if not await ensure_data_subject_requests_table_pg(pool):
                raise SchemaReadinessError("PostgreSQL data_subject_requests schema is unavailable")
        else:
            from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup

            # Cancelling a waiter cannot stop work already running on a thread.
            await await_cancellation_safe_cleanup(
                asyncio.to_thread(_prepare_sqlite, pool._sqlite_fs_path, pool.db_path, pool._sqlite_uri)
            )
