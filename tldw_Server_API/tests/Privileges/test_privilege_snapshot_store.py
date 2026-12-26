from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_privilege_snapshots_table_pg
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.PrivilegeMaps.db_utils import _question_marks_to_dollar_params
from tldw_Server_API.app.core.PrivilegeMaps.snapshots import (
    DETAIL_INSERT_BATCH_SIZE,
    MAX_SNAPSHOT_DETAIL_ROWS,
    PrivilegeSnapshotStore,
)


class _FakePostgresConnection:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> str:
        if "?" in query:
            raise AssertionError("raw question-mark placeholder reached PostgreSQL transaction")
        self.executed.append((query, args))
        return "OK"

    async def executemany(self, query: str, rows: list[tuple[Any, ...]]) -> None:
        assert "VALUES ($1, $2, $3, $4)" in query  # nosec B101
        self.executed.extend((query, row) for row in rows)


class _FakePostgresPool:
    backend_type = "postgres"

    def __init__(self) -> None:
        self.pool = object()
        self.connection = _FakePostgresConnection()

    @asynccontextmanager
    async def transaction(self):
        yield self.connection


def test_question_mark_conversion_ignores_sql_literals_identifiers_and_comments() -> None:
    query = (
        "SELECT '?' AS literal, \"column?name\" "
        "FROM privilege_snapshots "
        "WHERE snapshot_id = ? AND generated_by = ? -- ? comment\n"
        "AND catalog_version = ?"
    )

    assert _question_marks_to_dollar_params(query, 3) == (
        "SELECT '?' AS literal, \"column?name\" "
        "FROM privilege_snapshots "
        "WHERE snapshot_id = $1 AND generated_by = $2 -- ? comment\n"
        "AND catalog_version = $3"
    )


def test_question_mark_conversion_returns_original_on_placeholder_count_mismatch() -> None:
    query = "SELECT '?' AS literal FROM privilege_snapshots WHERE snapshot_id = ?"

    assert _question_marks_to_dollar_params(query, 2) == query


@pytest.mark.asyncio
async def test_snapshot_store_transactions_normalize_postgres_placeholders() -> None:
    pool = _FakePostgresPool()
    store = PrivilegeSnapshotStore(pool=pool)  # type: ignore[arg-type]
    store._initialized = True  # noqa: SLF001 - keep this unit test scoped to write SQL

    await store.add_snapshot(
        {
            "snapshot_id": "snap-unit",
            "generated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "generated_by": "user-1",
            "target_scope": "user",
            "org_id": None,
            "team_id": None,
            "catalog_version": "unit",
            "summary": {"users": 1, "scopes": 1, "scope_ids": ["media.ingest"]},
        },
        detail_items=[
            {
                "user_id": "user-1",
                "endpoint": "/api/v1/media/process",
                "method": "POST",
                "privilege_scope_id": "media.ingest",
                "status": "allowed",
            }
        ],
    )

    assert any("$1" in query for query, _args in pool.connection.executed)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_snapshots_passes_datetime_objects_when_timestamp_header_enabled() -> None:
    """When PG generated_at is TIMESTAMPTZ, date_from/date_to must be passed as UTC datetime objects."""
    captured_params: list[tuple[Any, ...]] = []

    class FakePGPool:
        pool = object()

        async def fetchone(self, sql: str, params: tuple[Any, ...] = ()):
            captured_params.append(params)
            return {"total": 0}

        async def fetchall(self, sql: str, params: tuple[Any, ...] = ()):
            captured_params.append(params)
            return []

    store = PrivilegeSnapshotStore(pool=FakePGPool())  # type: ignore[arg-type]  # unit test double
    store._initialized = True
    store._timestamp_header = True
    naive_start = datetime(2026, 2, 1, 12, 0, 0)
    aware_end = datetime(2026, 2, 2, 12, 0, 0, tzinfo=timezone.utc)
    await store.list_snapshots(
        page=1,
        page_size=10,
        date_from=naive_start,
        date_to=aware_end,
        generated_by=None,
        org_id=None,
        team_id=None,
        catalog_version=None,
        scope=None,
        include_counts=False,
    )
    assert len(captured_params) == 2
    for params in captured_params:
        assert isinstance(params[0], datetime) and params[0].tzinfo == timezone.utc
        assert isinstance(params[1], datetime) and params[1].tzinfo == timezone.utc

    # ISO string inputs (including Z suffix) must succeed without AttributeError and return normalized filters
    captured_params.clear()
    res = await store.list_snapshots(
        page=1,
        page_size=10,
        date_from="2026-02-01T12:00:00Z",
        date_to="2026-02-02T12:00:00Z",
        generated_by=None,
        org_id=None,
        team_id=None,
        catalog_version=None,
        scope=None,
        include_counts=False,
    )
    assert res["filters"]["date_from"] == "2026-02-01T12:00:00+00:00"
    assert res["filters"]["date_to"] == "2026-02-02T12:00:00+00:00"
    assert isinstance(captured_params[0][0], datetime) and captured_params[0][0].tzinfo == timezone.utc

    # Text-header mode normalizes Z -> +00:00 for SQLite lexical comparisons and rejects invalid timestamps
    store._timestamp_header = False
    captured_params.clear()
    await store.list_snapshots(
        page=1,
        page_size=10,
        date_from="2026-02-01T12:00:00Z",
        date_to=None,
        generated_by=None,
        org_id=None,
        team_id=None,
        catalog_version=None,
        scope=None,
        include_counts=False,
    )
    assert captured_params[0][0] == "2026-02-01T12:00:00+00:00"
    with pytest.raises(ValueError, match="Invalid timestamp"):
        await store.list_snapshots(
            page=1,
            page_size=10,
            date_from="not-a-timestamp",
            date_to=None,
            generated_by=None,
            org_id=None,
            team_id=None,
            catalog_version=None,
            scope=None,
            include_counts=False,
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_snapshots_date_filter_roundtrip_on_real_pool(snapshot_pool: DatabasePool) -> None:
    store = PrivilegeSnapshotStore(pool=snapshot_pool)
    ts = datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc)
    await store.add_snapshot(
        {
            "snapshot_id": "snap-ts-filter",
            "generated_at": ts.isoformat(),
            "generated_by": "audit",
            "target_scope": "global",
            "org_id": None,
            "team_id": None,
            "catalog_version": "v1",
            "summary": {"total_users": 1},
        },
        detail_items=[],
    )
    res = await store.list_snapshots(
        page=1,
        page_size=10,
        date_from="2026-02-01T12:00:00Z",
        date_to="2026-02-01T12:00:00+00:00",
        generated_by="audit",
        org_id=None,
        team_id=None,
        catalog_version=None,
        scope=None,
        include_counts=False,
    )
    assert res["total_items"] == 1
    assert res["items"][0]["snapshot_id"] == "snap-ts-filter"


def _observe_batches(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, *, fail_second: bool = False) -> list[int]:
    """Count detail batches at the real driver boundary and reject single-row calls."""
    batches: list[int] = []
    transaction = pool.transaction

    @asynccontextmanager
    async def observed_transaction() -> AsyncIterator[SimpleNamespace]:
        async with transaction() as conn:

            async def execute(sql: str, *params: Any) -> Any:
                if "INSERT INTO privilege_snapshot_details" in sql:
                    pytest.fail("unexpected individual detail insert")
                return await conn.execute(sql, *params)

            async def executemany(sql: str, rows: list[tuple[Any, ...]]) -> Any:
                if "INSERT INTO privilege_snapshot_details" in sql:
                    batches.append(len(rows))
                    if fail_second and len(batches) == 2:
                        # Force a real primary key violation after one successful batch.
                        rows = [*rows, rows[0]]
                return await conn.executemany(sql, rows)

            yield SimpleNamespace(execute=execute, executemany=executemany)

    monkeypatch.setattr(pool, "transaction", observed_transaction)
    return batches


@pytest_asyncio.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=pytest.mark.postgres),
        pytest.param("postgres-startup", marks=pytest.mark.postgres),
    ]
)
async def snapshot_pool(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[DatabasePool]:
    """Use the repository's temporary Postgres database or an isolated SQLite file."""
    if request.param != "sqlite":
        settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        settings = Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}")
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        assert (pool.pool is not None) == (request.param != "sqlite")  # nosec B101
        if request.param == "postgres-startup":
            assert await ensure_privilege_snapshots_table_pg(pool)  # nosec B101
        yield pool
    finally:
        await pool.close()


_SNAPSHOT = {
    "snapshot_id": "batch",
    "generated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    "generated_by": "original",
    "catalog_version": "v1",
}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_snapshot_detail_batches_and_order(snapshot_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """One call per slice, including a partial final slice and the full cap."""
    store = PrivilegeSnapshotStore(pool=snapshot_pool)
    batches = _observe_batches(snapshot_pool, monkeypatch)
    size = DETAIL_INSERT_BATCH_SIZE
    for count in (0, 1, size - 1, size, size + 1, 2 * size + 3, MAX_SNAPSHOT_DETAIL_ROWS, MAX_SNAPSHOT_DETAIL_ROWS + 1):
        batches.clear()
        details = [{"id": i} for i in range(count)]
        await store.add_snapshot(_SNAPSHOT, details)
        expected = details[:MAX_SNAPSHOT_DETAIL_ROWS]
        full, remainder = divmod(len(expected), size)
        assert batches == [size] * full + ([remainder] if remainder else [])  # nosec B101
        exported = await store.export_snapshot(snapshot_id="batch")
        assert exported["generated_at"] == _SNAPSHOT["generated_at"]  # nosec B101
        assert exported["detail_items"] == expected  # nosec B101
        assert exported["total_items"] == len(expected)  # nosec B101
        if expected:
            bounds = await snapshot_pool.fetchone(
                "SELECT MIN(row_index) AS first_idx, MAX(row_index) AS last_idx "
                "FROM privilege_snapshot_details WHERE snapshot_id = ?",
                ("batch",),
            )
            assert (bounds["first_idx"], bounds["last_idx"]) == (0, len(expected) - 1)  # nosec B101
        assert exported["etag"] == f'W/"batch-v{len(expected)}"'  # nosec B101
        page = await store.get_snapshot(snapshot_id="batch", page=2, page_size=size)
        assert page["detail"]["items"] == expected[size : 2 * size]  # nosec B101


@pytest.mark.integration
@pytest.mark.asyncio
async def test_late_batch_failure_preserves_snapshot(
    snapshot_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed replacement rolls back the header upsert, deletion, and earlier inserts."""
    store = PrivilegeSnapshotStore(pool=snapshot_pool)
    await store.add_snapshot(_SNAPSHOT, [{"id": "previous"}])
    before = await store.export_snapshot(snapshot_id="batch")
    batches = _observe_batches(snapshot_pool, monkeypatch, fail_second=True)
    replacement = [{"id": i} for i in range(DETAIL_INSERT_BATCH_SIZE + 1)]
    with pytest.raises(TransactionError):
        await store.add_snapshot({**_SNAPSHOT, "generated_by": "new"}, replacement)
    assert batches == [DETAIL_INSERT_BATCH_SIZE, 1]  # nosec B101
    assert await store.export_snapshot(snapshot_id="batch") == before  # nosec B101
