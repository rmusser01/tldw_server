"""Admin LLM usage reads against the live llm_usage_log table (perf plan A, stage 2).

get_system_stats tokens-today and get_cost_attribution previously read a
``llm_usage_v2`` table that is never created anywhere in the repo, so both
reads silently no-oped (empty stats / HTTP 503). These tests pin both reads to
the real, indexed ``llm_usage_log`` table using a real SQLite AuthNZ database,
and verify sargable date filtering via EXPLAIN QUERY PLAN. PostgreSQL dialect
branches are covered by SQL-shape stubs following the existing backend-selection
test conventions.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_scope_service
from tldw_Server_API.app.services.admin_system_service import get_system_stats
from tldw_Server_API.app.services.admin_usage_service import get_cost_attribution

_INSERT_USAGE = (
    "INSERT INTO llm_usage_log (ts, user_id, prompt_tokens, completion_tokens, total_tokens)" " VALUES (?, ?, ?, ?, ?)"
)


def _utc_iso(delta_days: int = 0) -> str:
    moment = datetime.now(timezone.utc) + timedelta(days=delta_days)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


async def _make_authnz_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provision a real SQLite AuthNZ database and return its DatabasePool."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "unit-test-api-key")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'admin_llm_usage_reads.db'}")

    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    return pool


def _seed_users(conn: sqlite3.Connection, user_ids: range) -> None:
    conn.executemany(
        "INSERT INTO users (id, username, email, password_hash) VALUES (?, ?, ?, ?)",
        [(uid, f"user{uid}", f"user{uid}@example.test", "x") for uid in user_ids],
    )


def _admin_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        permissions=[],
        is_admin=True,
        org_ids=[],
        team_ids=[],
    )


class _RecordingSqliteDb:
    """Proxy over a live managed SQLite connection that records executed SQL."""

    _is_sqlite = True

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, params: Any = ()) -> Any:
        recorded = tuple(params) if isinstance(params, (list, tuple)) else ()
        self.queries.append((str(query), recorded))
        if recorded:
            return await self._inner.execute(query, recorded)
        return await self._inner.execute(query)


def _find_query(queries: list[tuple[str, tuple[Any, ...]]], needles: tuple[str, ...]) -> str:
    for sql, _params in queries:
        if all(needle in sql for needle in needles):
            return sql
    raise AssertionError(
        f"No captured query containing all of {needles}; captured: {[sql for sql, _ in queries]}"
    )


def _assert_sqlite_uses_ts_index(db_path: Path, sql: str, params: tuple[Any, ...]) -> str:
    """The ts filter must be an indexed range scan, never a llm_usage_log SCAN."""
    with sqlite3.connect(db_path) as conn:
        plan = conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
    detail = " | ".join(str(row[-1]) for row in plan)
    assert "SCAN llm_usage_log" not in detail, f"full table scan, plan: {detail}"
    usage_parts = [part for part in detail.split(" | ") if "llm_usage_log" in part]
    assert usage_parts, f"llm_usage_log missing from plan: {detail}"
    assert any(
        "INDEX idx_llm_usage_log" in part and "ts" in part for part in usage_parts
    ), f"no indexed ts range scan on llm_usage_log, plan: {detail}"
    return detail


@pytest.mark.asyncio
async def test_tokens_today_reads_llm_usage_log(tmp_path, monkeypatch, fresh_services) -> None:
    """tokens_today must sum only rows stamped today from llm_usage_log."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 2))
        conn.execute(_INSERT_USAGE, (_utc_iso(), 1, 100, 50, 150))
        conn.execute(_INSERT_USAGE, (_utc_iso(-3), 1, 999, 998, 1997))
    async with pool.acquire() as db:
        stats = await get_system_stats(db)
    assert stats.tokens_today is not None
    assert stats.tokens_today.model_dump() == {"prompt": 100, "completion": 50, "total": 150}


@pytest.mark.asyncio
async def test_tokens_today_query_is_sargable(tmp_path, monkeypatch, fresh_services) -> None:
    """The tokens-today WHERE clause must not wrap ts in date()/datetime()."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 2))
        conn.execute(_INSERT_USAGE, (_utc_iso(), 1, 10, 5, 15))
    async with pool.acquire() as inner:
        recorder = _RecordingSqliteDb(inner)
        await get_system_stats(recorder)
    tokens_sql = _find_query(recorder.queries, ("SUM(prompt_tokens)",))
    assert "FROM llm_usage_log" in tokens_sql
    assert "llm_usage_v2" not in tokens_sql
    # The column side must stay bare; transforming only the literal keeps it sargable.
    where_clause = tokens_sql.split("WHERE", 1)[1] if "WHERE" in tokens_sql else ""
    compact = where_clause.replace(" ", "").lower()
    assert compact.startswith("ts>="), f"expected bare ts range filter, got: {where_clause!r}"
    assert "date(ts)" not in compact and "datetime(ts)" not in compact
    plan_detail = _assert_sqlite_uses_ts_index(Path(pool.db_path), tokens_sql, ())
    assert "idx_llm_usage_log_ts" in plan_detail


@pytest.mark.asyncio
async def test_cost_attribution_groups_by_user(tmp_path, monkeypatch, fresh_services) -> None:
    """group_by=user aggregates per-user sums from llm_usage_log, ordered, limited."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    now = _utc_iso()
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 61))
        rows = [
            (now, 1, 100, 50, 150),
            (now, 1, 10, 5, 15),
            (now, 2, 300, 200, 500),
            (_utc_iso(-10), 2, 999, 999, 1998),
            (now, 3, 30, 20, 50),
        ]
        # 57 filler users (one small row each) so the hardcoded LIMIT 50 is exercised.
        rows.extend((now, filler, 1, 0, 1) for filler in range(4, 61))
        conn.executemany(_INSERT_USAGE, rows)
        # Legacy rows can lack prices. A partial sum is unknown, a free call is zero.
        conn.execute("UPDATE llm_usage_log SET total_cost_usd = 1.25 WHERE user_id = 1 AND total_tokens = 15")
        conn.execute("UPDATE llm_usage_log SET total_cost_usd = 0 WHERE user_id = 3")

    async def _superadmin_org_ids(_principal: AuthPrincipal) -> list[int] | None:
        return None

    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", _superadmin_org_ids)

    async with pool.acquire() as db:
        result = await get_cost_attribution(principal=_admin_principal(), db=db, group_by="user", range_days=7)
    items = result["items"]
    assert len(items) == 50, "hardcoded LIMIT 50 must cap grouped results"
    assert [int(item["entity_id"]) for item in items[:3]] == [2, 1, 3]
    assert items[0]["request_count"] == 1
    assert items[0]["prompt_tokens"] == 300
    assert items[0]["completion_tokens"] == 200
    assert items[0]["total_tokens"] == 500
    assert items[0]["estimated_cost_usd"] is None
    assert items[1]["request_count"] == 2
    assert items[1]["prompt_tokens"] == 110
    assert items[1]["completion_tokens"] == 55
    assert items[1]["total_tokens"] == 165
    assert items[1]["estimated_cost_usd"] is None
    assert items[2]["total_tokens"] == 50
    assert items[2]["estimated_cost_usd"] == 0


@pytest.mark.asyncio
async def test_cost_attribution_uses_billed_org_for_both_groupings(tmp_path, monkeypatch, fresh_services) -> None:
    """Only the billed org sees a call, even if a user belongs to both orgs."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 3))
        conn.executemany(
            "INSERT INTO organizations (id, name, slug) VALUES (?, ?, ?)",
            [(10, "Org Ten", "org-ten"), (20, "Org Twenty", "org-twenty")],
        )
        conn.executemany(
            "INSERT INTO org_members (org_id, user_id) VALUES (?, ?)",
            [(10, 1), (20, 1), (10, 2)],
        )
        conn.execute(
            "INSERT INTO api_keys (id, user_id, key_hash, key_prefix, org_id) VALUES (7, 1, 'test', 'test', 20)"
        )
        conn.executemany(
            """INSERT INTO llm_usage_log
               (user_id, billing_org_id, key_id, total_tokens, total_cost_usd, operation)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [
                (1, 10, 7, 10, 0.001, "chat"),
                (1, None, 7, 20, 0.02, "chat"),
                (1, None, 7, 30, 0.3, "mcp_model_completion"),
                (1, None, None, 40, 4.0, "chat"),
                (2, 20, None, 50, 0.05, "mcp_model_completion"),
            ],
        )

    scope = [10]

    async def org_ids(_principal: AuthPrincipal) -> list[int]:
        return scope

    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", org_ids)
    async with pool.acquire() as inner:
        recorder = _RecordingSqliteDb(inner)

        async def report(group: str) -> dict:
            result = await get_cost_attribution(principal=_admin_principal(), db=recorder, group_by=group)
            return {
                row["entity_id"]: (row["request_count"], row["total_tokens"], row["estimated_cost_usd"])
                for row in result["items"]
            }

        assert await report("user") == {1: (1, 10, 0.001)}
        assert await report("org") == {10: (1, 10, 0.001)}
        scope.append(20)
        assert await report("user") == {1: (2, 30, pytest.approx(0.021)), 2: (1, 50, 0.05)}
        assert await report("org") == {10: (1, 10, 0.001), 20: (2, 70, pytest.approx(0.07))}

    for sql, params in recorder.queries:
        _assert_sqlite_uses_ts_index(Path(pool.db_path), sql, params)


class _PgTokensDb:
    """Stub capturing PostgreSQL fetchrow SQL for get_system_stats."""

    _is_sqlite = False

    def __init__(self) -> None:
        self.fetchrow_queries: list[str] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.fetchrow_queries.append(str(query))
        q = str(query).lower()
        if "count(*) as total_users" in q:
            return {"total_users": 1, "active_users": 1, "verified_users": 1, "admin_users": 0, "new_users_30d": 1}
        if "native_chat_quota_reservations" in q and "as total_used_mb" in q:
            return {"total_used_mb": 1.0, "avg_used_mb": 1.0, "max_used_mb": 1.0}
        if "count(distinct user_id) as unique_users" in q:
            return {"active_sessions": 0, "unique_users": 0}
        if "sum(prompt_tokens)" in q:
            return {"prompt": 1, "completion": 2, "total": 3}
        raise AssertionError(f"Unexpected query: {query!r}")


@pytest.mark.asyncio
async def test_tokens_today_pg_dialect_uses_llm_usage_log() -> None:
    db = _PgTokensDb()
    stats = await get_system_stats(db)
    tokens_sql = _find_query(
        [(sql, ()) for sql in db.fetchrow_queries], ("SUM(prompt_tokens)",)
    )
    assert "FROM llm_usage_log" in tokens_sql
    assert "llm_usage_v2" not in tokens_sql
    assert "AT TIME ZONE 'UTC'" in tokens_sql
    assert "date(created_at)" not in tokens_sql
    assert stats.tokens_today is not None
    assert stats.tokens_today.model_dump() == {"prompt": 1, "completion": 2, "total": 3}


class _PgCostDb:
    """Stub capturing PostgreSQL fetch SQL for get_cost_attribution."""

    _is_sqlite = False

    def __init__(self) -> None:
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((str(query), args))
        return [
            {
                "entity_id": 1,
                "request_count": 1,
                "total_tokens": 10,
                "prompt_tokens": 6,
                "completion_tokens": 4,
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("group_by", ["user", "org"])
async def test_cost_attribution_pg_dialect_scopes_billed_usage(monkeypatch: pytest.MonkeyPatch, group_by: str) -> None:
    db = _PgCostDb()

    async def org_ids(_principal: AuthPrincipal) -> list[int]:
        return [10]

    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", org_ids)
    result = await get_cost_attribution(principal=_admin_principal(), db=db, group_by=group_by, range_days=7)
    assert len(result["items"]) == 1
    sql, params = db.fetch_calls[0]
    assert "FROM llm_usage_log" in sql
    assert "AT TIME ZONE 'UTC'" in sql
    assert "billing_org_id" in sql
    assert "org_members" not in sql
    assert params == (7, [10])


@pytest.mark.asyncio
async def test_tokens_today_uses_utc_for_iso_offsets(tmp_path, monkeypatch, fresh_services) -> None:
    """The ledger can contain offsets on either side of a UTC day boundary."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 2))
        yesterday, today, tomorrow = conn.execute(
            "SELECT date('now', '-1 day'), date('now'), date('now', '+1 day')"
        ).fetchone()
        conn.executemany(
            _INSERT_USAGE,
            [
                (f"{yesterday}T22:00:00-02:00", 1, 2, 1, 3),
                (f"{tomorrow}T01:00:00+02:00", 1, 4, 2, 6),
                (f"{today}T01:00:00+02:00", 1, 8, 4, 12),
                (f"{today}T22:00:00-02:00", 1, 16, 8, 24),
            ],
        )
    async with pool.acquire() as db:
        stats = await get_system_stats(db)
    assert stats.tokens_today.model_dump() == {"prompt": 6, "completion": 3, "total": 9}


@pytest.mark.asyncio
async def test_cost_window_uses_utc_for_iso_offsets(tmp_path, monkeypatch, fresh_services) -> None:
    """ISO midnight belongs in the rolling window and a stale offset row does not."""
    pool = await _make_authnz_pool(tmp_path, monkeypatch)
    with sqlite3.connect(Path(pool.db_path)) as conn:
        _seed_users(conn, range(1, 2))
        start, today = conn.execute("SELECT date('now', '-7 days'), date('now')").fetchone()
        conn.executemany(
            "INSERT INTO llm_usage_log (ts, user_id, total_tokens, total_cost_usd) VALUES (?, 1, ?, ?)",
            [(f"{start}T01:00:00+02:00", 99, 5.0), (f"{today}T00:00:00Z", 3, 0.25)],
        )

    async def all_orgs(_principal: AuthPrincipal) -> None:
        return None

    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", all_orgs)
    async with pool.acquire() as db:
        result = await get_cost_attribution(principal=_admin_principal(), db=db, group_by="user", range_days=7)
    (item,) = result["items"]
    assert item["total_tokens"] == 3
    assert item["estimated_cost_usd"] == 0.25
