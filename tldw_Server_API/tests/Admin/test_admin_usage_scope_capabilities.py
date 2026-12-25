"""Mounted admin reports and schema discovery on real request transactions."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import aiosqlite
import asyncpg
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_usage
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_router_analytics_service as router
from tldw_Server_API.app.services import admin_scope_service, admin_usage_service

PRINCIPAL = AuthPrincipal(kind="user", user_id=1, is_admin=True, roles=["admin"])


@pytest.fixture
def scope(monkeypatch):
    lookup = AsyncMock(return_value=[10, 20])
    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", lookup)
    monkeypatch.setattr(admin_scope_service, "enforce_admin_user_scope", AsyncMock())
    monkeypatch.setattr(router, "_utcnow", lambda: datetime(2026, 3, 1, 11, tzinfo=timezone.utc))
    return lookup


async def seed(conn, modern):
    """Temporary ledgers shadow permanent tables, including their newer columns."""
    for sql in (
        "CREATE TEMP TABLE org_members (org_id INTEGER, user_id INTEGER, status TEXT)",
        "INSERT INTO org_members VALUES (10,1,'active'), (20,1,'active'), (20,2,'active'), (30,3,'active')",
        "CREATE TEMP TABLE usage_daily (day DATE, user_id INTEGER, requests INTEGER, errors INTEGER,"
        " bytes_total INTEGER, latency_avg_ms REAL)",
        "INSERT INTO usage_daily VALUES ('2026-03-01',1,5,1,20,10), ('2026-03-01',2,1,0,10,5),"
        " ('2026-03-01',3,40,6,80,9)",
        "CREATE TEMP TABLE api_keys (id INTEGER, name TEXT, user_id INTEGER)",
        "INSERT INTO api_keys VALUES (8,'key eight',1), (9,'outside scope',3)",
        "CREATE TEMP TABLE llm_usage_log (id INTEGER, ts TIMESTAMP, user_id INTEGER, key_id INTEGER,"
        " provider TEXT, model TEXT, endpoint TEXT, operation TEXT, status INTEGER, latency_ms INTEGER,"
        " prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER, total_cost_usd REAL,"
        " currency TEXT, estimated BOOLEAN, request_id TEXT)",
        "INSERT INTO llm_usage_log VALUES (9,'2026-03-01 10:30:00',1,8,'A','M','/chat','chat',200,20,2,5,7,2.5,'USD',FALSE,'r1'),"
        " (10,'2026-03-01 10:31:00',3,9,'A','M','/chat','chat',200,20,7,5,12,9.5,'USD',FALSE,'r2')",
    ):
        await conn.execute(sql)
    if modern:
        await conn.execute("ALTER TABLE usage_daily ADD COLUMN bytes_in_total INTEGER")
        await conn.execute("UPDATE usage_daily SET bytes_in_total = user_id * 10")
        for statement in (
            "ALTER TABLE llm_usage_log ADD COLUMN cached_input_tokens INTEGER DEFAULT 3",
            "ALTER TABLE llm_usage_log ADD COLUMN cache_read_input_tokens INTEGER",
            "ALTER TABLE llm_usage_log ADD COLUMN cache_write_input_tokens INTEGER",
            "ALTER TABLE llm_usage_log ADD COLUMN billable_input_tokens INTEGER",
            "ALTER TABLE llm_usage_log ADD COLUMN estimate_source TEXT",
        ):
            await conn.execute(statement)


async def assert_reports(conn, scope, modern):
    app = FastAPI()
    app.include_router(admin_usage.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_usage.get_db_transaction] = lambda: conn
    app.dependency_overrides[admin_usage.get_auth_principal] = lambda: PRINCIPAL
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test/api/v1/admin/"
    ) as client:

        async def get(path):
            response = await client.get(path)
            assert response.status_code == 200, response.text
            return response.json() if ".csv" not in path else list(csv.DictReader(io.StringIO(response.text)))

        daily = await get("usage/daily?start=2026-03-01&end=2026-03-01&limit=1")
        assert daily["total"] == daily["pagination"]["total"] == 2
        assert daily["items"][0]["bytes_in_total"] == (10 if modern else None)
        assert (await get("usage/daily?user_id=1"))["total"] == 1
        assert (await get("usage/daily?org_id=30"))["total"] == 0
        top = await get("usage/top?metric=bytes_in_total")
        assert [item["user_id"] for item in top["items"]] == ([2, 1] if modern else [1, 2])
        assert sum(item["requests"] for item in top["items"]) == 6
        for path in ("usage/daily/export.csv", "usage/top/export.csv?metric=bytes_in_total"):
            rows = await get(path)
            assert sorted(row["user_id"] for row in rows) == ["1", "2"]
            assert sum(int(row["requests"]) for row in rows) == 6
            if not modern:
                assert all(row["bytes_in_total"] == "" for row in rows)

        llm = await get("llm-usage?user_id=1&provider=a&start=2026-03-01T09:00:00")
        assert llm["total"] == len(llm["items"]) == 1
        assert llm["items"][0]["cached_input_tokens"] == (3 if modern else 0)
        summary = await get("llm-usage/summary?group_by=user&group_by=provider")
        assert [(row["requests"], row["total_tokens"]) for row in summary["items"]] == [(1, 7)]
        spenders = await get("llm-usage/top-spenders?end=2026-03-01T11:00:00")
        assert spenders["items"] == [{"user_id": 1, "requests": 1, "total_cost_usd": 2.5}]
        assert [row["request_id"] for row in await get("llm-usage/export.csv")] == ["r1"]
        assert await get("llm-usage/export.csv?org_id=30") == []
        scope.return_value = []
        assert (await get("usage/top"))["items"] == []
        assert (await get("llm-usage"))["total"] == 0
        scope.return_value = None
        assert (await get("usage/daily"))["total"] == 3
        assert (await get("llm-usage"))["total"] == 2


async def assert_legacy_router(conn):
    args = {
        "db": conn,
        "principal": PRINCIPAL,
        "range_value": "1h",
        **dict.fromkeys(("org_id", "provider", "model", "token_id", "granularity")),
    }
    breakdown = await router.get_router_analytics_status_breakdowns(**args)
    assert [(row.key, row.requests) for row in breakdown.remote_ips] == [("unknown", 1)]
    access = await router.get_router_analytics_access(**args)
    assert access.token_names[0].key == "unknown"
    network = await router.get_router_analytics_network(**args)
    assert network.remote_ips[0].key == "unknown"
    log = await router.get_router_analytics_log(**args)
    assert log.partial and log.items[0].conversation_id == "unknown"
    assert log.warnings == ["legacy_llm_usage_log_schema_missing_router_dimensions"]
    assert (await router.get_router_analytics_conversations(**args)).items[0].conversation_id == "unknown"
    quota = await router.get_router_analytics_quota(**args)
    assert [(item.key_id, item.requests) for item in quota.items] == [(8, 1)]
    meta = await router.get_router_analytics_meta(db=conn, principal=PRINCIPAL)
    assert meta.tokens[0].key_id == 8
    # Both users are in scope, but another member cannot inherit the usage.
    await conn.execute("UPDATE api_keys SET user_id = 2 WHERE id = 8")
    assert (await router.get_router_analytics_quota(**args)).items == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["current", "legacy", "router", "failure"])
async def test_sqlite_usage_transaction(tmp_path, scope, mode):
    async with aiosqlite.connect(tmp_path / "usage.db") as conn:
        await conn.execute("BEGIN")
        await seed(conn, mode == "current")
        if mode == "router":
            await assert_legacy_router(conn)
        elif mode == "failure":
            await conn.execute("ALTER TABLE usage_daily RENAME COLUMN requests TO unavailable")
            with pytest.raises(sqlite3.OperationalError, match="requests"):
                await admin_usage_service.fetch_usage_top(
                    conn, start=None, end=None, limit=10, metric="requests", org_ids=[10]
                )
        else:
            await assert_reports(conn, scope, mode == "current")


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["current", "legacy", "router"])
async def test_postgres_usage_transaction(pg_temp_db, scope, mode):
    conn = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        async with conn.transaction():
            await seed(conn, mode == "current")
            if mode == "router":
                await assert_legacy_router(conn)
            else:
                await assert_reports(conn, scope, mode == "current")
            assert await conn.fetchval("SELECT 1") == 1
    finally:
        await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("org_ids", [[10, 20], [10]])
async def test_database_pool_single_array_bind_is_not_flattened(org_ids):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.AuthNZ.admin_usage_reads import report_rows
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

    seen: list[tuple[str, tuple]] = []

    class _FakePGConn:
        async def fetch(self, query, *args):
            seen.append((query, args))
            return [{"n": 1}]

        async def fetchval(self, query, *args):
            seen.append((query, args))
            return 1

    class _FakePGPool(DatabasePool):
        def __init__(self):
            self.pool = object()

        @asynccontextmanager
        async def acquire(self):
            yield _FakePGConn()

    pool = _FakePGPool()
    await report_rows(pool, "SELECT $1::int[] AS n", [org_ids], ("n",))
    await admin_usage_service._report_count(pool, True, "SELECT COUNT(*) FROM t WHERE id = ANY($1)", [org_ids])
    await router._fetch_rows(pool, "SELECT * FROM api_keys WHERE id = ANY($1)", [org_ids])
    await router._fetch_value(pool, "SELECT COUNT(*) FROM api_keys WHERE id = ANY($1)", [org_ids])

    assert [args for _, args in seen] == [(org_ids,), (org_ids,), (org_ids,), (org_ids,)]
