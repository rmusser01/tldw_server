"""PostgreSQL UTC usage correctness and planner regressions."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user, unmanaged_authnz_pg_connection
from tldw_Server_API.tests.helpers.usage_day_ranges import (
    is_daily_query,
    pin_session,
    run_day_queries,
    verify_boundaries,
    verify_legacy_http,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def usage_session(
    test_db_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, int, int, int]]:
    """Pin the fixture pool to a non-UTC session for tracing and EXPLAIN."""
    owner = await ensure_test_user(test_db_pool, "usage-owner")
    other = await ensure_test_user(test_db_pool, "usage-other")
    async with unmanaged_authnz_pg_connection() as conn:
        key = await conn.fetchval(
            """INSERT INTO api_keys (user_id,key_hash,key_prefix,scope,status)
               VALUES ($1, 'usage-day-hash', 'usage-day', 'read', 'active') RETURNING id""",
            owner,
        )
        await conn.execute("SET TIME ZONE 'Pacific/Honolulu'")
        pin_session(test_db_pool, conn, monkeypatch)
        yield conn, owner, other, key


async def test_postgres_utc_day_boundaries(test_db_pool: DatabasePool, usage_session: Any) -> None:
    _, owner, other, key = usage_session
    await verify_boundaries(test_db_pool, owner, other, key)


async def test_postgres_historical_day_plans(test_db_pool: DatabasePool, usage_session: Any) -> None:
    conn, owner, _, key = usage_session
    await conn.execute(
        """INSERT INTO llm_usage_log (ts,user_id,key_id,total_tokens,total_cost_usd)
           SELECT timestamp '2023-09-01' + h * interval '1 hour', $1, $2, 1, 0.25
           FROM generate_series(0,8759) AS h""",
        owner, key,
    )
    await conn.execute("""
        INSERT INTO usage_log (ts,user_id,bytes) SELECT ts,user_id,total_tokens FROM llm_usage_log;
        ANALYZE llm_usage_log;
        ANALYZE usage_log;
    """)
    statements = []
    with conn.query_logger(statements.append):
        await run_day_queries(test_db_pool, owner, key)
    # The driver schedules its query logger callbacks on the event loop.
    await conn.fetchval("SELECT 1")
    statements = [entry for entry in statements if is_daily_query(entry.query)]
    for entry in statements:
        records = await conn.fetch("EXPLAIN " + entry.query, *entry.args)
        plan = [r[0] for r in records]
        assert any("Index Cond:" in line and "ts >=" in line and "ts <" in line for line in plan), plan
    assert len(statements) == 4, [entry.query for entry in statements]


async def test_postgres_legacy_rollup(test_db_pool: DatabasePool, usage_session: Any) -> None:
    _, owner, _, _ = usage_session
    await verify_legacy_http(test_db_pool, owner)
