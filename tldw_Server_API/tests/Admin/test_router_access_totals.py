"""Router access populations must describe the whole filtered usage ledger."""

from datetime import datetime, timezone

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management import router_access
from tldw_Server_API.app.services import admin_router_analytics_service as router


@pytest.fixture
def access(monkeypatch):
    """Fix the one-hour reporting window and apply every supported filter."""
    now = datetime(2026, 3, 1, 11, tzinfo=timezone.utc)
    monkeypatch.setattr(router, "_utcnow", lambda: now)
    principal = AuthPrincipal(kind="user", user_id=1, is_admin=True, roles=["admin"])

    async def read(conn):
        return await router.get_router_analytics_access(
            principal=principal,
            db=conn,
            range_value="1h",
            org_id=10,
            provider="A",
            model="M",
            token_id=8,
            granularity=None,
        )

    return read


def _totals(summary):
    """Compare every population measure, including requests whose IP is unknown."""
    return summary.token_names_total, summary.remote_ips_total, summary.user_agents_total, summary.anonymous_requests


async def _seed_excluded_requests(conn):
    """Exclude requests just outside each of the six filter boundaries."""
    await conn.execute("CREATE TEMP TABLE org_members (org_id INTEGER, user_id INTEGER)")
    await conn.execute("INSERT INTO org_members VALUES (10,1), (20,1), (20,2)")
    await conn.execute(
        "CREATE TEMP TABLE llm_usage_log (ts TIMESTAMP DEFAULT '2026-03-01 10:30:00',"
        " user_id INTEGER DEFAULT 1, key_id INTEGER DEFAULT 8, provider TEXT DEFAULT 'a',"
        " model TEXT DEFAULT 'm', status INTEGER DEFAULT 200, latency_ms INTEGER,"
        " prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,"
        " token_name TEXT, remote_ip TEXT, user_agent TEXT)"
    )
    await conn.execute(
        "INSERT INTO llm_usage_log (ts, user_id, key_id, provider, model) VALUES"
        " ('2026-03-01 09:59:59',1,8,'a','m'), ('2026-03-01 11:00:01',1,8,'a','m'),"
        " ('2026-03-01 10:30:00',2,8,'a','m'), ('2026-03-01 10:30:00',1,9,'a','m'),"
        " ('2026-03-01 10:30:00',1,8,'b','m'), ('2026-03-01 10:30:00',1,8,'a','n')"
    )


async def _check_populations(conn, access):
    """Exercise the same query on real PostgreSQL and SQLite transactions."""
    await _seed_excluded_requests(conn)
    empty = await access(conn)
    assert _totals(empty.summary) == (0, 0, 0, 0)

    await conn.execute(
        "WITH RECURSIVE seq(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM seq WHERE i<120)"
        " INSERT INTO llm_usage_log (token_name, remote_ip, user_agent)"
        " SELECT 'key-' || i, 'ip-' || i, 'agent-' || i FROM seq CROSS JOIN (SELECT 1 UNION ALL SELECT 2) copies"
    )
    await conn.execute("INSERT INTO llm_usage_log DEFAULT VALUES")
    report = await access(conn)
    for page in (report.token_names, report.remote_ips, report.user_agents):
        assert len(page) == 100
        assert all(row.key != "unknown" and row.requests == 2 for row in page)
    assert _totals(report.summary) == (121, 121, 121, 1)

    await conn.execute(
        "INSERT INTO llm_usage_log (token_name, remote_ip, user_agent) VALUES"
        " (' key-1 ', ' ', 'extra'), ('key-1', ' unknown ', 'another')"
    )
    mixed = await access(conn)
    assert _totals(mixed.summary) == (121, 121, 123, 3)
    assert (mixed.remote_ips[0].key, mixed.remote_ips[0].requests) == ("unknown", 3)

    # An older ledger may expose only one of the optional dimensions.
    await conn.execute("DROP TABLE llm_usage_log")
    await conn.execute("CREATE TEMP TABLE llm_usage_log (user_agent TEXT)")
    await conn.execute("INSERT INTO llm_usage_log VALUES ('a'), ('b'), ('a')")
    sql = router_access.access_summary_sql({"user_agent"}, "", "")
    if isinstance(conn, aiosqlite.Connection):
        async with conn.execute(sql) as cursor:
            legacy = await cursor.fetchone()
    else:
        legacy = await conn.fetchrow(sql)
    assert tuple(legacy) == (1, 1, 2, 3)


@pytest.mark.asyncio
async def test_access_populations_sqlite(access):
    async with aiosqlite.connect(":memory:") as conn:
        await _check_populations(conn, access)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_access_populations_postgres(pg_temp_db, access):
    conn = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        async with conn.transaction():
            await _check_populations(conn, access)
    finally:
        await conn.close()
