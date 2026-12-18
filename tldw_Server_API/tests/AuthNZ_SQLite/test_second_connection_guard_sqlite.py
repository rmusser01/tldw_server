"""The guard against writes on a second connection under the AuthNZ write lock (TASK-15682): its own controls."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_db_transaction
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseLockError
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.settings import Settings, reset_settings
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import holds_write_transaction

pytest_plugins = ["pytester"]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _delete(tag: str) -> str:
    return f"DELETE FROM failed_attempts WHERE identifier = '{tag}'"


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path, monkeypatch, fresh_services) -> DatabasePool:
    """A fresh SQLite AuthNZ database and its pool, no app."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-jwt-key-please-change-1234567890")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    return pool


@pytest.mark.asyncio
async def test_guard_records_the_three_forms(sqlite_pool, second_connection_writes) -> None:
    """Each form fails and is recorded (``execute()`` and ``acquire()`` after the busy timeout, a second
    ``pool.transaction()`` at once); the holder's own work is not."""
    pool = sqlite_pool
    await pool.execute(_delete("no-transaction-held"))
    assert holds_write_transaction() is False
    async with pool.transaction() as conn:
        assert holds_write_transaction() is True
        await conn.execute(_delete("holder-statement"))
        async with conn.transaction():
            await conn.execute(_delete("holder-join"))
        async with pool.transaction(read_only=True) as snapshot:  # BEGIN with query_only: no write lock
            await snapshot.execute("SELECT 1")
        assert second_connection_writes == []

        with pytest.raises(sqlite3.OperationalError, match="locked"):
            await pool.execute(_delete("guard-execute"))
        with pytest.raises(DatabaseLockError):
            async with pool.transaction():
                pass
        with pytest.raises((sqlite3.OperationalError, DatabaseLockError)):
            async with pool.acquire() as other:
                async with other.transaction():
                    pass

    statements = [hit.statement for hit in second_connection_writes]
    assert statements == [
        _delete("guard-execute"),
        "BEGIN IMMEDIATE (a second pool.transaction)",
        "BEGIN IMMEDIATE (transaction on a second connection)",
    ]


@pytest.mark.asyncio
async def test_guard_records_a_write_inside_a_route(sqlite_pool, second_connection_writes) -> None:
    """A route that holds the request transaction and writes through the pool: one hit, held by the dependency."""
    app = FastAPI()

    @app.post("/own")
    async def own(db=Depends(get_db_transaction)):  # noqa: B008 - FastAPI dependency
        await db.execute(_delete("route-own"))
        return {"outcome": "ok"}

    @app.post("/second")
    async def second(db=Depends(get_db_transaction)):  # noqa: B008 - FastAPI dependency
        try:
            await (await get_db_pool()).execute(_delete("route-second"))
        except sqlite3.OperationalError:
            return {"outcome": "locked"}
        return {"outcome": "ok"}

    with TestClient(app) as client:
        answers = [client.post("/own").json(), client.post("/second").json()]

    assert answers == [{"outcome": "ok"}, {"outcome": "locked"}]
    assert [hit.statement for hit in second_connection_writes] == [_delete("route-second")]
    assert second_connection_writes[0].holder[0].endswith("get_db_transaction")


async def _insert_attempt(pool: DatabasePool, identifier: str) -> None:
    async with pool.transaction() as conn:
        await conn.execute(
            "INSERT INTO failed_attempts (identifier, attempt_type, window_start) VALUES (?, 'login', CURRENT_TIMESTAMP)",
            identifier,
        )


@pytest.mark.asyncio
async def test_a_second_write_transaction_in_the_holding_task_fails_at_once(
    sqlite_pool, tmp_path, monkeypatch, second_connection_writes
) -> None:
    """The holding task's own second write transaction on the file can never get the lock: refused at once, one
    error line naming the caller. A transaction on another file, a snapshot and a task spawned meanwhile go on; on
    another file held by a real competing writer, ``BEGIN IMMEDIATE`` still fails with ``DatabaseLockError``."""
    pool = sqlite_pool
    other = DatabasePool(
        Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'other.db'}", JWT_SECRET_KEY="x" * 32)
    )
    await other.initialize()  # here, not inside the held transaction, where its writes would be recorded
    original_configure = database.configure_sqlite_connection_async

    async def short_busy_timeout(conn, **kwargs):
        await original_configure(conn, **{**kwargs, "busy_timeout_ms": 50})

    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        async with pool.transaction():
            async with other.transaction() as conn:  # another file shares no lock; first, so its end is seen too
                await conn.execute("SELECT 1")
            held = database._HOLDER.get()
            competitor = sqlite3.connect(other.db_path)
            try:
                competitor.execute("BEGIN IMMEDIATE")
                with monkeypatch.context() as patch, pytest.raises(DatabaseLockError):
                    patch.setattr(database, "configure_sqlite_connection_async", short_busy_timeout)
                    async with other.transaction():
                        pass
            finally:
                competitor.rollback()
                competitor.close()
            assert held is not None
            assert database._HOLDER.get() is held  # the failed BEGIN IMMEDIATE set no holder and reset none
            with pytest.raises(DatabaseLockError):
                async with pool.transaction():
                    pass
            async with pool.transaction(read_only=True) as snapshot:
                await snapshot.execute("SELECT 1")
            spawned = asyncio.create_task(_insert_attempt(pool, "spawned"))
            await asyncio.sleep(0)  # the task enters pool.transaction() while this one holds the lock
        assert database._HOLDER.get() is None
        await spawned
    finally:
        logger.remove(sink)
        await other.close()

    assert len(errors) == 1
    assert "second write transaction" in errors[0]
    assert "test_a_second_write_transaction_in_the_holding_task_fails_at_once" in errors[0]
    assert await pool.fetchval("SELECT COUNT(*) FROM failed_attempts WHERE identifier = ?", "spawned") == 1
    # The guard records every second pool.transaction() whatever the file: other file twice, refused, spawned.
    assert [hit.statement for hit in second_connection_writes] == ["BEGIN IMMEDIATE (a second pool.transaction)"] * 4


@pytest.mark.asyncio
async def test_nested_cross_file_holder_chain_and_private_memory_skip(
    sqlite_pool, tmp_path, second_connection_writes
) -> None:
    """Re-entering an outer file through a nested transaction on another file still fails at once; plain ``:memory:``
    (``_sqlite_uri=False``) connections are independent databases and are not refused."""
    pool = sqlite_pool
    other = DatabasePool(
        Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'other_chain.db'}", JWT_SECRET_KEY="x" * 32)
    )
    private_mem = DatabasePool(
        Settings(AUTH_MODE="multi_user", DATABASE_URL="sqlite:///:memory:", JWT_SECRET_KEY="x" * 32)
    )
    await other.initialize()
    private_mem._initialized = True
    private_mem.db_path = ":memory:"
    private_mem._sqlite_uri = False
    try:
        async with pool.transaction():
            async with other.transaction():
                with pytest.raises(DatabaseLockError):
                    async with pool.transaction():
                        pass
        async with private_mem.transaction() as outer_mem:
            assert database._HOLDER.get() is None
            await outer_mem.execute("SELECT 1")
            async with private_mem.transaction() as inner_mem:
                await inner_mem.execute("SELECT 1")
        assert database._HOLDER.get() is None
    finally:
        await other.close()
        await private_mem.close()


_INNER_CONFTEST = """
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import (  # noqa: F401
    _second_connection_recording,
    second_connection_writes,
)
"""

_INNER_TESTS = """
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import SecondConnectionWrite

MADE_UP = SecondConnectionWrite("DELETE FROM made_up", ("writer.py:1 write",), ("holder.py:2 hold",))


def test_that_did_not_ask(_second_connection_recording):
    _second_connection_recording.append(MADE_UP)


def test_that_asked(second_connection_writes):
    second_connection_writes.append(MADE_UP)
    assert second_connection_writes == [MADE_UP]
"""


def test_guard_fails_only_a_test_that_did_not_ask_for_the_list(pytester, monkeypatch) -> None:
    """The autouse fixture turns a recorded write into an error at teardown, unless the test took the list."""
    monkeypatch.setenv("PYTHONPATH", str(_REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(test_inner=_INNER_TESTS)

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")

    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*write on a second connection while this task held the AuthNZ write lock*"])
    result.stdout.fnmatch_lines(["*DELETE FROM made_up*"])
