"""Shared real-database cases for UTC usage day boundaries and indexed plans."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _GuardedSQLiteConnection
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

DAY = date(2024, 2, 29)


def pin_session(pool: DatabasePool, conn: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the repository on the session with our time zone and query tracing."""
    @asynccontextmanager
    async def acquire() -> AsyncIterator[Any]:
        yield conn

    @asynccontextmanager
    async def transaction(*, repeatable_read: bool = False) -> AsyncIterator[Any]:
        """Keep rollup writes on the same session as the temporary tables and plan capture."""
        if pool.pool is not None:
            async with conn.transaction(isolation="repeatable_read" if repeatable_read else None):
                yield conn
        else:
            guarded = _GuardedSQLiteConnection(conn)
            async with guarded.transaction():
                yield guarded

    monkeypatch.setattr(pool, "acquire", acquire)
    monkeypatch.setattr(pool, "transaction", transaction)


def is_daily_query(sql: str) -> bool:
    """Trace the two summaries and two upserts, excluding transaction and retention bookkeeping."""
    return sql.lstrip().upper().startswith((
        "SELECT COALESCE(SUM(TOTAL_TOKENS)", "INSERT INTO USAGE_DAILY", "INSERT INTO LLM_USAGE_DAILY",
    ))


async def verify_boundaries(pool: DatabasePool, owner: int, other: int, key: int) -> None:
    """Check offset carry, sub-millisecond precision, shared keys and reruns."""
    postgres = pool.pool is not None
    day = DAY if postgres else DAY.isoformat()
    for ts, user, key_id, count in (
        ("2024-02-28 23:59:59.999999", owner, key, 100),
        ("2024-02-29T05:29:59.999999+05:30", owner, key, 200),
        ("2024-02-29 00:00:00", owner, key, 1),
        ("2024-02-28T17:00:00-07:00", owner, key, 2),
        ("2024-02-29T23:59:59.999999Z", owner, key, 4),
        ("2024-03-01T05:29:59.999999+05:30", owner, key, 8),
        ("2024-02-29T12:00:00Z", other, key, 16),
        ("2024-02-29 10:00:00", owner, None, 32),
        ("2024-02-29 12:00:00", owner, key, None),
        ("2024-02-29 17:00:00-07:00", owner, key, 400),
        ("2024-03-01T00:00:00Z", owner, key, 800),
    ):
        # PostgreSQL stores wall-clock UTC, SQLite retains the original encoding.
        stamp = datetime.fromisoformat(ts)
        if stamp.tzinfo:
            stamp = stamp.astimezone(timezone.utc).replace(tzinfo=None)
        timestamp = stamp if postgres else ts
        await pool.execute(
            "INSERT INTO llm_usage_log (ts,user_id,key_id,total_tokens,total_cost_usd) VALUES (?,?,?,?,?)",
            timestamp, user, key_id, count, count / 4 if count else None,
        )
        await pool.execute(
            "INSERT INTO usage_log (ts,user_id,bytes,bytes_in) VALUES (?,?,?,?)",
            timestamp, user, count, count,
        )

    repo = AuthnzUsageRepo(pool)
    assert await repo.summarize_key_day(key_id=key, day=DAY) == {"tokens": 31, "usd": 7.75}
    assert await repo.summarize_user_day(user_id=owner, day=DAY) == {"tokens": 47, "usd": 11.75}
    assert await repo.summarize_user_day(user_id=0, day=DAY) == {"tokens": 0, "usd": 0.0}
    await pool.execute(
        "INSERT INTO llm_usage_log (ts,user_id,key_id) VALUES (?,?,?)",
        datetime(2024, 3, 5) if postgres else "2024-03-05 00:00:00", owner, key,
    )
    assert await repo.summarize_key_day(key_id=key, day=date(2024, 3, 5)) == {"tokens": 0, "usd": 0.0}
    for _ in range(2):
        await repo.aggregate_usage_daily_for_day(day=DAY)
        await repo.aggregate_llm_usage_daily_for_day(day=DAY)
        http = await pool.fetchall(
            "SELECT requests, bytes_total, bytes_in_total FROM usage_daily WHERE day = ? AND user_id = ?",
            day, owner,
        )
        assert [dict(row) for row in http] == [{"requests": 6, "bytes_total": 47, "bytes_in_total": 47}]
        llm = await pool.fetchall(
            "SELECT requests, total_tokens, total_cost_usd FROM llm_usage_daily WHERE day = ? AND user_id = ?",
            day, owner,
        )
        assert [dict(row) for row in llm] == [{"requests": 6, "total_tokens": 47, "total_cost_usd": 11.75}]


async def run_day_queries(pool: DatabasePool, owner: int, key: int) -> None:
    """Run all four production queries against a year of hourly usage."""
    repo = AuthnzUsageRepo(pool)
    expected = {"tokens": 24, "usd": 6.0}
    assert await repo.summarize_key_day(key_id=key, day=DAY) == expected
    assert await repo.summarize_user_day(user_id=owner, day=DAY) == expected
    await repo.aggregate_usage_daily_for_day(day=DAY)
    await repo.aggregate_llm_usage_daily_for_day(day=DAY)


async def verify_legacy_http(pool: DatabasePool, owner: int) -> None:
    """An HTTP log and rollup without inbound bytes still use the same UTC interval."""
    await pool.execute(
        "CREATE TEMP TABLE usage_log (ts TIMESTAMP, user_id INTEGER, bytes INTEGER, status INTEGER, latency_ms INTEGER)"
    )
    await pool.execute(
        """CREATE TEMP TABLE usage_daily (
            user_id INTEGER, day DATE, requests INTEGER, errors INTEGER, bytes_total INTEGER,
            latency_avg_ms REAL, PRIMARY KEY (user_id, day)
        )"""
    )
    await pool.execute(
        """INSERT INTO usage_log (ts,user_id,bytes,status,latency_ms)
           VALUES ('2024-02-29 00:00:00', ?, 10, 500, 50), ('2024-03-01 00:00:00', ?, 30, 200, 30)""",
        owner, owner,
    )
    repo = AuthnzUsageRepo(pool)
    await repo.aggregate_usage_daily_for_day(day=DAY)
    totals = await pool.fetchone(
        "SELECT requests, errors, bytes_total, latency_avg_ms FROM usage_daily WHERE user_id = ? AND day = ?",
        owner, DAY if pool.pool is not None else DAY.isoformat(),
    )
    assert totals == {"requests": 1, "errors": 1, "bytes_total": 10, "latency_avg_ms": 50}
