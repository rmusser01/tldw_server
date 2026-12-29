"""Run synchronous retrieval phases without outliving the caller's database scope."""

import asyncio
from collections.abc import Callable, Coroutine
from contextvars import ContextVar
from functools import wraps
from typing import Any, Concatenate, ParamSpec, TypeVar

import anyio

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.media_db.api import MediaDbSession

_P = ParamSpec("_P")
_T = TypeVar("_T")
_R = TypeVar("_R")


async def run_database_read(db: Any, call: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Keep transactions and private SQLite databases on their owning thread."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    session = db if isinstance(db, MediaDbSession) else None
    if session is None and isinstance(getattr(db, "_txn_conn_var", None), ContextVar):
        # Direct MediaDatabase handles also need the request wrapper's worker cleanup.
        session = MediaDbSession(str(db.db_path), db.client_id, db)
    if session is not None and not session.can_offload_read():
        return call(*args, **kwargs)

    notes = isinstance(db, CharactersRAGDB)
    if notes:
        state = db._connection_state()
        if db.backend_type == BackendType.SQLITE:
            conn = getattr(state, "conn", None)
            if db.is_memory_db or (conn is not None and conn.in_transaction):
                return call(*args, **kwargs)
        else:
            conn = getattr(state, "conn", None)
            tx_depth = getattr(state, "tx_depth", 0)
            backend = getattr(db, "backend", None)
            tx_depth_fn = getattr(backend, "_tx_depth", None)
            backend_tx_depth = tx_depth_fn(conn) if conn is not None and callable(tx_depth_fn) else 0
            tx_status = getattr(getattr(getattr(conn, "info", None), "transaction_status", None), "name", "IDLE")
            if tx_depth or backend_tx_depth or tx_status != "IDLE":
                return call(*args, **kwargs)

    def read() -> _T:
        if session is not None:
            with session.worker_connection_scope():
                return call(*args, **kwargs)
        if notes:
            with chacha_operation(independent=True):
                local = db.backend_type == BackendType.SQLITE and getattr(db._connection_state(), "conn", None) is None
                try:
                    return call(*args, **kwargs)
                finally:
                    if local:
                        db.close_connection(checkpoint=False)
        return call(*args, **kwargs)

    # Allow cancellation while queued. Once admitted, drain even on repeated
    # Task.cancel() so the enclosing request cannot retire a checkout mid-read.
    async with anyio.to_thread.current_default_thread_limiter():
        with anyio.CancelScope(shield=True):
            result: _T = await await_cancellation_safe_cleanup(asyncio.to_thread(read))
            return result
        # If the scope itself suppressed cancellation, there is no read result.
        raise asyncio.CancelledError


def offload_read(
    method: Callable[Concatenate[_R, _P], _T],
) -> Callable[Concatenate[_R, _P], Coroutine[Any, Any, _T]]:
    """Keep a synchronous retriever phase and all its cursor consumption together."""
    @wraps(method)
    async def wrapper(self: _R, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        return await run_database_read(getattr(self, "_db_adapter", None), method, self, *args, **kwargs)

    return wrapper
