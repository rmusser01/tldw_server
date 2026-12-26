"""Real router analytics windows, query work and HTTP outcome semantics."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_router_analytics_service as service

NOW = datetime(2026, 3, 1, 11, tzinfo=timezone.utc)


class MeasuredSQLite:
    """Run the service's SQL directly and measure VM work without timing assertions."""

    _is_sqlite = True

    def __init__(self, conn):
        self.conn = conn
        self.plans = []
        self.steps = 0

    def count(self):
        self.steps += 1
        return 0

    async def fetch(self, sql, *params):
        plan = self.conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
        # Only pure schema introspection is exempt from the ledger range-search check.
        if not (len(plan) == 1 and "pragma_table_info" in plan[0][3]):
            self.plans.append([row[3] for row in plan])
        self.conn.set_progress_handler(self.count, 100)
        try:
            return self.conn.execute(sql, params).fetchall()
        finally:
            self.conn.set_progress_handler(None, 0)


@pytest.fixture
def options(monkeypatch):
    monkeypatch.setattr(service, "_utcnow", lambda: NOW)
    monkeypatch.setattr(service.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))
    return {
        "principal": AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True),
        "range_value": "1h",
        **dict.fromkeys(("org_id", "provider", "model", "token_id", "granularity")),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("filtered", [False, True])
async def test_sqlite_router_range_search_and_work(tmp_path, options, filtered):
    path = tmp_path / "router.sqlite"
    ensure_authnz_tables(path)
    with closing(sqlite3.connect(path)) as conn:
        expected = {"idx_llm_usage_log_router_time", "idx_llm_usage_log_router_key_time"}
        assert expected <= {row[1] for row in conn.execute("PRAGMA index_list(llm_usage_log)")}
        # Represent a pre-upgrade database (before Migration 115) with mixed timestamp encodings.
        conn.execute("DROP INDEX IF EXISTS idx_llm_usage_log_router_time")
        conn.execute("DROP INDEX IF EXISTS idx_llm_usage_log_router_key_time")
        conn.execute("DELETE FROM schema_migrations WHERE version = 115")
        conn.execute("INSERT INTO org_members (org_id, user_id) VALUES (4, 5)")
        conn.executemany(
            "INSERT INTO llm_usage_log (ts, user_id, key_id, provider, model, status) VALUES (?,5,6,'Groq','Chat',200)",
            [
                (ts,)
                for ts in (
                    "2026-03-01 09:59:59.500",
                    "2026-03-01 10:00:00",
                    "2026-03-01T10:01:00.001Z",
                    "2026-03-01T12:30:00.401+02:00",
                    "2026-03-01T09:00:00-02:00",
                    "2026-03-01 11:00:00.500",
                    "2026-03-01 11:00:01",
                    "2026-03-01T12:01:00+01:00",
                    "malformed",
                    "now",
                    "subsec",
                )
            ],
        )
        conn.executemany(
            "INSERT INTO llm_usage_log (ts, user_id, key_id, provider, model) VALUES ('2026-03-01 10:12:00',?,?,?,?)",
            [(7, 6, "Groq", "Chat"), (5, 7, "Groq", "Chat"), (5, 6, "other", "Chat"), (5, 6, "Groq", "other")],
        )
        conn.execute(
            "WITH RECURSIVE history(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM history WHERE n<20000)"
            " INSERT INTO llm_usage_log (ts, user_id, key_id, provider, model)"
            " SELECT '2021-01-01',5,6,'Groq','Chat' FROM history"
        )
        conn.commit()
        ensure_authnz_tables(path)
        ensure_authnz_tables(path)
        # Refresh this connection's schema after the separate readiness connection adds indexes.
        assert expected <= {row[1] for row in conn.execute("PRAGMA index_list(llm_usage_log)")}
        if filtered:
            options.update(org_id=4, provider=" groq ", model="CHAT", token_id=6)
        db = MeasuredSQLite(conn)
        # Schema capability reads count towards VM work but cannot use a ledger index.
        assert ("ts",) in await db.fetch("SELECT name FROM pragma_table_info(?)", "llm_usage_log")
        status = await service.get_router_analytics_status(db=db, **options)
        breakdowns = await service.get_router_analytics_status_breakdowns(db=db, **options)
        # SQLite datetime() includes the complete end second, even for fractional values.
        assert status.kpis.requests == (5 if filtered else 9)
        assert sum(group.requests for group in breakdowns.providers) == status.kpis.requests
        assert len(db.plans) == 8
        for plan in db.plans:
            assert any("SEARCH llm_usage_log" in step and ">?" in step and "<?" in step for step in plan), plan
        assert db.steps < 300  # fewer than 30k VM instructions including schema reads


OUTCOMES = [
    ("limited", 429),
    ("mixed", 204),
    ("mixed", 401),
    ("mixed", 503),
    ("redirect", 302),
    ("unknown", None),
    ("unknown", 0),
    ("partial", 200),
    ("partial", None),
]


async def check_outcomes(db, options):
    status = await service.get_router_analytics_status(db=db, **options)
    providers = await service.get_router_analytics_providers(db=db, **options)
    models = await service.get_router_analytics_models(db=db, **options)
    conversations = await service.get_router_analytics_conversations(db=db, **options)
    for response, key in ((providers, "provider"), (models, "model"), (conversations, "conversation_id")):
        rows = {getattr(row, key): row for row in response.items}
        assert rows["limited"].requests == rows["limited"].errors == 1
        assert rows["limited"].success_rate_pct == 0
        assert rows["mixed"].errors == 2
        assert rows["mixed"].success_rate_pct == pytest.approx(100 / 3)
        assert rows["redirect"].success_rate_pct == 100
        assert rows["unknown"].success_rate_pct == rows["unknown"].errors == 0
        assert rows["partial"].success_rate_pct == 50
        if response is not conversations:
            assert rows["limited"].online
            assert not rows["unknown"].online
    assert status.providers_online == providers.summary.providers_online == models.summary.models_online == 4
    assert conversations.summary.active_conversations == 4
    assert providers.summary.failover_events == 1


@pytest.mark.asyncio
async def test_sqlite_router_outcomes(tmp_path, options):
    path = tmp_path / "events.sqlite"
    ensure_authnz_tables(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.executemany(
            "INSERT INTO llm_usage_log (ts, provider, model, conversation_id, status)"
            " VALUES ('2026-03-01 10:30:00',?,?,?,?)",
            [(key, key, key, status) for key, status in OUTCOMES],
        )
        await check_outcomes(MeasuredSQLite(conn), options)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_router_outcomes_and_exact_window(pg_temp_db, options):
    conn = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await conn.execute("""
            CREATE TEMP TABLE llm_usage_log (
                ts TIMESTAMP, provider TEXT, model TEXT, conversation_id TEXT, status INTEGER,
                user_id INTEGER, key_id INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER,
                total_tokens INTEGER, total_cost_usd DOUBLE PRECISION, latency_ms INTEGER,
                remote_ip TEXT, user_agent TEXT, token_name TEXT
            );
            CREATE TEMP TABLE org_members (org_id INTEGER, user_id INTEGER);
            INSERT INTO org_members VALUES (4,5);
        """)
        await conn.executemany(
            "INSERT INTO llm_usage_log (ts, provider, model, conversation_id, status, user_id, key_id)"
            " VALUES ('2026-03-01 10:30:00',$1,$1,$1,$2,5,6)",
            OUTCOMES,
        )
        await check_outcomes(conn, options)
        await conn.execute("""
            INSERT INTO llm_usage_log (ts, provider, model, user_id, key_id) VALUES
              ('2026-03-01 09:59:59.999','Groq','Chat',5,6),
              ('2026-03-01 10:00:00','Groq','Chat',5,6),
              ('2026-03-01 11:00:00','Groq','Chat',5,6),
              ('2026-03-01 11:00:00.001','Groq','Chat',5,6),
              ('2026-03-01 10:11:00','Groq','Chat',7,6),
              ('2026-03-01 10:11:00','Groq','Chat',5,7)
        """)
        options.update(org_id=4, provider=" groq ", model="CHAT", token_id=6)
        status = await service.get_router_analytics_status(db=conn, **options)
        breakdowns = await service.get_router_analytics_status_breakdowns(db=conn, **options)
        assert status.kpis.requests == sum(row.requests for row in breakdowns.providers) == 2
    finally:
        await conn.close()
