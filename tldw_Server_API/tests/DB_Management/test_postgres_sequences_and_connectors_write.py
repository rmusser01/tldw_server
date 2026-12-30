"""Unit tests for postgres_sequences schema qualification and Connectors_DB write/upsert safety."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import QueryResult
from tldw_Server_API.app.core.DB_Management.backends.postgres_sequences import advance_postgres_serial
from tldw_Server_API.app.core.DB_Management.Connectors_DB import _connector_write, execute_binding_upsert

pytestmark = pytest.mark.unit


def test_advance_postgres_serial_qualifies_non_public_table_schema() -> None:
    executed: list[tuple[str, tuple[object, ...] | None]] = []

    class FakeConn:
        @contextmanager
        def transaction(self, *, force_rollback: bool = False):
            assert force_rollback is True
            yield self

    class FakeBackend:
        def escape_identifier(self, identifier: str) -> str:
            return f'"{identifier}"'

        def execute(
            self,
            query: str,
            params: tuple[object, ...] | None = None,
            *,
            connection: object,
        ) -> QueryResult:
            executed.append((query, params))
            if query.startswith("SELECT last_value"):
                return QueryResult(rows=[{"last_value": 1, "is_called": True}], rowcount=1)
            if query.startswith("SELECT COALESCE(MAX"):
                return QueryResult(rows=[{"max_id": 7}], rowcount=1)
            return QueryResult(rows=[], rowcount=0)

    advance_postgres_serial(
        FakeBackend(),
        FakeConn(),
        table_name="watchlist_identities",
        column_name="id",
        sequence_schema="custom_schema",
        sequence_name="watchlist_identities_id_seq",
        table_schema="custom_schema",
    )

    max_queries = [sql for sql, _ in executed if sql.startswith("SELECT COALESCE(MAX")]
    assert max_queries == ['SELECT COALESCE(MAX("id"), 0) AS max_id FROM "custom_schema"."watchlist_identities"']
    setval_calls = [(sql, params) for sql, params in executed if sql.startswith("SELECT setval")]
    assert setval_calls == [("SELECT setval(%s, %s)", ('"custom_schema"."watchlist_identities_id_seq"', 7))]


@pytest.mark.asyncio
async def test_connector_write_preserves_primary_exception_when_savepoint_cleanup_fails() -> None:
    class FailingSavepointConn:
        in_transaction = True

        async def create_savepoint(self, name: str) -> None:
            return None

        async def rollback_savepoint(self, name: str) -> None:
            raise RuntimeError("savepoint rollback failed")

        async def release_savepoint(self, name: str) -> None:
            raise RuntimeError("savepoint release failed")

    with pytest.raises(ValueError, match="primary failure"):
        async with _connector_write(FailingSavepointConn(), is_postgres=False):
            raise ValueError("primary failure")


@pytest.mark.asyncio
async def test_connector_write_rolls_back_on_commit_failure_and_raw_savepoint_cleanup() -> None:
    class RawBeginCommitFailsConn:
        in_transaction = False

        def __init__(self) -> None:
            self.rolled_back: list[str] = []

        async def execute(self, sql: str) -> None:
            return None

        async def commit(self) -> None:
            raise OSError("SQLITE_BUSY on commit")

        async def rollback(self) -> None:
            self.rolled_back.append("commit_rollback")

    conn = RawBeginCommitFailsConn()
    with pytest.raises(OSError, match="SQLITE_BUSY on commit"):
        async with _connector_write(conn, is_postgres=False):
            pass
    assert conn.rolled_back == ["commit_rollback"]

    class RawSavepointFailsConn:
        in_transaction = True

        async def execute(self, sql: str) -> None:
            if sql.startswith(("ROLLBACK TO", "RELEASE")):
                raise RuntimeError(f"failed {sql}")

    with pytest.raises(ValueError, match="raw primary"):
        async with _connector_write(RawSavepointFailsConn(), is_postgres=False):
            raise ValueError("raw primary")


@pytest.mark.asyncio
async def test_execute_binding_upsert_unwraps_acquire_before_unbound_key_short_circuit() -> None:
    class RecordingConn:
        in_transaction = True

        def __init__(self) -> None:
            self.executed: list[tuple[str, tuple[Any, ...]]] = []

        async def execute(self, statement: str, *args: Any) -> None:
            self.executed.append((statement, args))

    class RecordingPool:
        def __init__(self, conn: RecordingConn) -> None:
            self.acquired = 0
            self._conn = conn

        @asynccontextmanager
        async def acquire(self):
            self.acquired += 1
            yield self._conn

        async def execute(self, statement: str, *args: Any) -> None:
            raise AssertionError("execute must be called on acquired connection, not pool directly")

    conn = RecordingConn()
    pool = RecordingPool(conn)
    await execute_binding_upsert(
        pool,
        "INSERT INTO external_items VALUES ($1)",
        123,
        is_postgres=True,
        unbound_key=None,
    )
    assert pool.acquired == 1
    assert conn.executed == [("INSERT INTO external_items VALUES ($1)", (123,))]
