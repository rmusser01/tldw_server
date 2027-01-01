"""Test guard: a write on a second connection while this task holds the AuthNZ write lock (TASK-15682).

On SQLite a pool transaction is ``BEGIN IMMEDIATE`` on its own connection, the database's only write lock, and
every other ``DatabasePool.transaction()``, ``acquire()`` and ``execute()`` opens a new connection. A write through
``execute()`` or an acquired connection waits out the busy timeout and fails; a second ``pool.transaction()`` on the
same file in the holding task fails at once with ``DatabaseLockError`` (the pool refuses it). Many callers swallow
that failure. The recorder notes three forms while the current task holds a pool transaction:

1. a write statement on another guarded connection (``pool.execute``, an acquired connection);
2. a second ``pool.transaction()``: refused before it connects, or (another task, another file) its
   ``BEGIN IMMEDIATE`` runs on the raw connection, so no statement reaches a guarded connection;
3. ``connection.transaction()`` on another guarded connection.

Nothing is blocked or changed: the second write fails, or waits, as it does without the recorder.

Not covered: code that opens SQLite itself instead of going through the pool; routes that are only tested in
other directories (the fixtures below are imported by ``tests/AuthNZ_SQLite/conftest.py`` only); a statement that
begins with a comment or a ``WITH``. ``CREATE TABLE IF NOT EXISTS`` on an existing table is recorded although it
may take no lock. An empty ``holder`` means the transaction was opened by test or fixture code.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import pytest

from tldw_Server_API.app.core.AuthNZ import database

_WRITE = re.compile(r"^\s*(INSERT|UPDATE|DELETE|REPLACE|CREATE|ALTER|DROP|BEGIN\s+IMMEDIATE)\b", re.IGNORECASE)
_APP = "tldw_Server_API/app/"
_POOL_MODULE = "/core/AuthNZ/database.py"


@dataclass(frozen=True)
class SecondConnectionWrite:
    """One recorded write: the statement, and who wrote and who held the lock (``path:line function``)."""

    statement: str
    writer: tuple[str, ...]
    holder: tuple[str, ...]


class _Holder:
    """The transaction the current task holds. ``live`` ends with it, so a task spawned meanwhile is not blamed."""

    __slots__ = ("conn_id", "frames", "live")

    def __init__(self, conn_id: int, frames: tuple[str, ...]) -> None:
        self.conn_id = conn_id
        self.frames = frames
        self.live = True


# A ContextVar, not a module global: the app's background tasks run in the same loop as a request.
_HELD: ContextVar[_Holder | None] = ContextVar("authnz_second_connection_guard_holder", default=None)


def _app_frames(limit: int = 12) -> tuple[str, ...]:
    """Application frames of the current stack, innermost first, without the pool's own module."""
    frames: list[str] = []
    frame = sys._getframe(1)
    while frame is not None and len(frames) < limit:
        name = frame.f_code.co_filename.replace("\\", "/")  # Windows paths, as the release's Windows shard sees them
        if _APP in name and _POOL_MODULE not in name:
            frames.append(f"{name.split(_APP)[1]}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    return tuple(frames)


def _live_holder() -> _Holder | None:
    holder = _HELD.get()
    return holder if holder is not None and holder.live else None


def holds_write_transaction() -> bool:
    """Whether the current task holds a pool write transaction (always False where nothing is recorded).

    For stubs of mail and provider calls, instead of timing them. A commit made inside the transaction is not
    seen, so there it can only be stricter than the real lock. Blind spot: it knows only holders opened by
    ``pool.transaction()``. It does not see the implicit transaction a deferred-mode ``pool.acquire()`` connection
    keeps after a write, nor ``conn.transaction()`` on an acquired connection (the patched ``transaction`` records
    it as a second-connection write, but sets no holder).
    """
    return _live_holder() is not None


@contextmanager
def record_second_connection_writes() -> Iterator[list[SecondConnectionWrite]]:
    """Record the three forms for the duration; the pool's methods are put back afterwards."""
    hits: list[SecondConnectionWrite] = []
    pool_cls = database.DatabasePool
    conn_cls = database._GuardedSQLiteConnection
    original_context = pool_cls._transaction_context
    original_guard = conn_cls._guard
    original_transaction = conn_cls.transaction

    def record(statement: str, holder: _Holder) -> None:
        hits.append(SecondConnectionWrite(" ".join(statement.split())[:160], _app_frames(), holder.frames))

    @asynccontextmanager
    async def transaction_context(self, acquire_timeout_seconds, *, read_only, repeatable_read):
        # PostgreSQL has no single write lock; a read-only SQLite snapshot (BEGIN with query_only) takes none.
        if self.pool is not None or read_only:
            async with original_context(
                self, acquire_timeout_seconds, read_only=read_only, repeatable_read=repeatable_read,
            ) as conn:
                yield conn
            return
        holder = _live_holder()
        if holder is not None:
            record("BEGIN IMMEDIATE (a second pool.transaction)", holder)
        async with original_context(
            self, acquire_timeout_seconds, read_only=read_only, repeatable_read=repeatable_read,
        ) as conn:
            previous = _HELD.get()
            mine = _Holder(id(conn), _app_frames())
            _HELD.set(mine)
            try:
                yield conn
            finally:
                mine.live = False
                _HELD.set(previous)

    def guard(self, query, *, operation):
        # Called first and exactly once: a protected statement is a single-use object, and only the text the
        # original returns is SQL.
        sql = original_guard(self, query, operation=operation)
        holder = _live_holder()
        if holder is not None and holder.conn_id != id(self) and _WRITE.match(str(sql)):
            record(str(sql), holder)
        return sql

    @asynccontextmanager
    async def transaction(self):
        holder = _live_holder()
        if holder is not None and holder.conn_id != id(self):
            record("BEGIN IMMEDIATE (transaction on a second connection)", holder)
        async with original_transaction(self) as conn:
            yield conn

    pool_cls._transaction_context = transaction_context
    conn_cls._guard = guard
    conn_cls.transaction = transaction
    try:
        yield hits
    finally:
        pool_cls._transaction_context = original_context
        conn_cls._guard = original_guard
        conn_cls.transaction = original_transaction


def assert_no_second_connection_writes(hits: list[SecondConnectionWrite]) -> None:
    """Fail with every recorded write, its writer and the holder of the lock."""
    if not hits:
        return
    lines = [
        f"  {hit.statement}\n    written by: {' <- '.join(hit.writer[:5]) or '(test code)'}"
        f"\n    lock held by: {' <- '.join(hit.holder[:3]) or '(test or fixture code)'}"
        for hit in hits
    ]
    raise AssertionError(
        "write on a second connection while this task held the AuthNZ write lock "
        "(it waits out the busy timeout and fails; pass the connection or defer the write):\n" + "\n".join(lines)
    )


@pytest.fixture(autouse=True)
def _second_connection_recording(request) -> Iterator[list[SecondConnectionWrite]]:
    """Every test is recorded; one that did not ask for ``second_connection_writes`` fails on a recorded write."""
    with record_second_connection_writes() as hits:
        yield hits
    if "second_connection_writes" not in request.fixturenames:
        assert_no_second_connection_writes(hits)


@pytest.fixture
def second_connection_writes(_second_connection_recording) -> list[SecondConnectionWrite]:
    """The test's own recording, for a test that provokes such a write on purpose and asserts it."""
    return _second_connection_recording
