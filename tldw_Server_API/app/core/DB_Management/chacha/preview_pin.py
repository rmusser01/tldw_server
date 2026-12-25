"""Request-owned pin preparation for the dormant Workspace preview."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from threading import BoundedSemaphore, Lock, Thread
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import (
    PostgreSQLBackend,
    PostgreSQLConnectionPool,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    attach_prepared_checkout,
    current_connection_state,
    current_operation_is_open,
)
from tldw_Server_API.app.core.DB_Management.content_backend import is_published_content_backend

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

_PREPARATION_SECONDS = 3.0
# One newly pinned preview per process leaves a second slot for its reader in a two-slot pool.
_PREPARATION_SLOTS = BoundedSemaphore(1)


class _PinLease:
    """The lease, not the awaiter, owns checkin to the original pool."""

    def __init__(self, pool: PostgreSQLConnectionPool) -> None:
        self.pool = pool
        self.lock = Lock()
        self.connection: Any = None
        self.finished = False
        self.slots = _PREPARATION_SLOTS

    def acquire(self, backend: PostgreSQLBackend, owner_id: str) -> None:
        connection = None
        discard = False
        published = False
        try:
            with self.lock:
                if self.finished:
                    return
            connection = self.pool.get_connection(timeout=1.0)
            with self.lock:
                if self.finished or self.pool.closed:
                    return
            discard = True
            backend.apply_and_verify_scope(connection, fallback_user_id=owner_id)
            discard = connection.closed or connection.info.transaction_status.name != "IDLE"
            if not discard:
                with self.lock:
                    if not self.finished:
                        self.connection = connection
                        published = True
                        return
        except DatabaseError:
            logger.debug("Workspace preview pin checkout or scope unavailable")
        finally:
            if not published:
                self._checkin(connection, discard=discard)

    def _checkin(self, connection: Any, *, discard: bool = False) -> None:
        try:
            if connection is not None:
                if discard:
                    self.pool.discard_connection(connection)
                else:
                    self.pool.return_connection(connection)
        except Exception as exc:  # noqa: BLE001 - redact cleanup failures and do not retain the permit
            logger.warning("Workspace preview pin cleanup failed ({})", type(exc).__name__)
        finally:
            self.slots.release()

    def release(self) -> None:
        with self.lock:
            self.finished = True
            connection, self.connection = self.connection, None
        if connection is not None:
            try:
                # At most one reset worker here; it must survive the request loop stopping.
                Thread(target=self._checkin, args=(connection,), name="workspace-preview-pin-return").start()
            except RuntimeError:
                # If a worker cannot start, discard without running SQL reset on the loop.
                self._checkin(connection, discard=True)


async def prepare_workspace_preview_pin(
    db: CharactersRAGDB, *, owner_id: str, can_attach: Callable[[], bool],
) -> PostgreSQLConnectionPool | None:
    """Prepare a pin only from the current initialized shared pool, never by refreshing a store."""
    backend = db._backend
    pool = backend.initialized_pool
    if not isinstance(backend, PostgreSQLBackend) or not isinstance(pool, PostgreSQLConnectionPool):
        return None

    def still_current() -> bool:
        return (
            db.owner_user_id == owner_id and db._uses_shared_content_backend and db._backend is backend
            and is_published_content_backend(backend) and backend.initialized_pool is pool
            and not pool.closed and can_attach()
        )

    if pool.config.pool_size < 2 or not current_operation_is_open() or not still_current():
        return None
    state = current_connection_state(db)
    if (
        state is None or state.conn is not None or state.borrowed or state.retiring or state.tx_depth
        or state.tx_owner is not None
    ):
        return None

    loop = asyncio.get_running_loop()
    lease = _PinLease(pool)
    if not lease.slots.acquire(blocking=False):
        return None
    try:
        work = loop.run_in_executor(None, copy_context().run, lease.acquire, backend, owner_id)
    except BaseException:
        lease.slots.release()
        raise

    attached = False
    try:
        async with asyncio.timeout(_PREPARATION_SECONDS):
            await asyncio.shield(work)
        if lease.connection is not None and still_current():
            attached = attach_prepared_checkout(db, state, backend, lease.connection, return_pin=lease.release)
            if attached and not still_current():
                state.release()
                return None
        return pool if attached else None
    except TimeoutError:
        return None
    finally:
        if not attached:
            lease.release()
