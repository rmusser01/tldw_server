"""SQLite UTC usage correctness and planner regressions."""

from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.tests.helpers.usage_day_ranges import (
    pin_session,
    run_day_queries,
    verify_boundaries,
    verify_legacy_http,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def usage_pool(tmp_path: Path) -> AsyncIterator[DatabasePool]:
    """Initialize a migrated, file-backed AuthNZ database."""
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'usage.db'}"))
    await pool.initialize()
    try:
        yield pool
    finally:
        await pool.close()


async def test_sqlite_utc_day_boundaries(usage_pool: DatabasePool) -> None:
    await verify_boundaries(usage_pool, owner=1, other=2, key=9)


async def test_sqlite_historical_day_plans(usage_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    async with aiosqlite.connect(usage_pool.db_path) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.executescript("""
            WITH RECURSIVE hours(h) AS (VALUES(0) UNION ALL SELECT h+1 FROM hours WHERE h<8759)
            INSERT INTO llm_usage_log (ts,user_id,key_id,total_tokens,total_cost_usd)
            SELECT datetime('2023-09-01', '+' || h || ' hours'), 1, 9, 1, 0.25 FROM hours;
            INSERT INTO usage_log (ts,user_id,bytes) SELECT ts,user_id,total_tokens FROM llm_usage_log;
            ANALYZE;
        """)
        pin_session(usage_pool, conn, monkeypatch)
        statements: list[str] = []
        await conn.set_trace_callback(statements.append)
        await run_day_queries(usage_pool, owner=1, key=9)
        await conn.set_trace_callback(None)
        queries = [sql for sql in statements if sql.strip().upper().startswith(("SELECT", "INSERT"))]
        for query in queries:
            plan = await conn.execute_fetchall("EXPLAIN QUERY PLAN " + query)
            details = [row["detail"] for row in plan]
            assert any("SEARCH" in line and "ts>? AND ts<?" in line for line in details), details
        assert len(queries) == 4, queries


async def test_sqlite_legacy_rollup(usage_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    async with aiosqlite.connect(usage_pool.db_path) as conn:
        conn.row_factory = aiosqlite.Row
        pin_session(usage_pool, conn, monkeypatch)
        await verify_legacy_http(usage_pool, owner=1)
