"""The guard against writes on a second connection under the AuthNZ write lock (TASK-15682): its own controls."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_db_transaction
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseLockError
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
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
    """Each form waits out the busy timeout and fails, and each is recorded; the holder's own work is not."""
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
