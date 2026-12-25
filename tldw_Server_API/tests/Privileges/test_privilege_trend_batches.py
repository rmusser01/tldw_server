"""Native statement counts and baseline behavior for privilege reports."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.PrivilegeMaps.trends import PrivilegeTrendStore

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

START = datetime(2026, 1, 10, tzinfo=timezone.utc)
END = START + timedelta(days=5)


def _count_driver_calls(monkeypatch: pytest.MonkeyPatch, postgres: bool) -> list[str]:
    """Observe real driver calls, including SQL sent on transaction connections."""
    calls: list[str] = []
    driver = asyncpg.Connection if postgres else aiosqlite.Connection

    def count(method: Any) -> Any:
        @wraps(method)
        def traced(connection: Any, query: str, *args: Any, **kwargs: Any) -> Any:
            if "privilege_trend_history" in query and not query.lstrip().startswith("CREATE"):
                calls.append(query.split()[0])
            return method(connection, query, *args, **kwargs)

        return traced

    for name in ("execute", "fetchrow", "fetch") if postgres else ("execute",):
        monkeypatch.setattr(driver, name, count(getattr(driver, name)))
    return calls


async def _check_volume(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    store = PrivilegeTrendStore(pool)
    calls = _count_driver_calls(monkeypatch, pool.pool is not None)
    measurements = []
    for size in (1, 1000):
        keys = [f"bucket-{i}" for i in range(size)]
        calls.clear()
        await store.record_snapshot(
            scope="org",
            group_by="role",
            generated_at=END,
            catalog_version="v1",
            buckets=[{"key": key, "users": i + 1} for i, key in enumerate(keys)],
        )
        writes = len(calls)
        calls.clear()
        trends = await store.compute_trends(
            scope="org",
            group_by="role",
            window_start=START,
            window_end=END,
            bucket_counts={key: {"users": 0} for key in reversed(keys)},
        )
        measurements.append((size, writes, len(calls)))
        assert [(t["key"], t["delta_users"]) for t in trends] == [(keys[i], -i - 1) for i in reversed(range(size))]
    print("Privilege trend (buckets, writes, reads)", measurements)
    assert measurements[0] == (1, 1, 1)
    _, writes, reads = measurements[1]
    assert 0 < writes <= 12
    assert 0 < reads <= 2

    # Overflow a native integer in a later batch after replacing earlier rows.
    with pytest.raises(TransactionError):
        await store.record_snapshot(
            scope="org",
            group_by="role",
            generated_at=END,
            catalog_version="v2",
            buckets=[{"key": key, "users": 0} for key in keys] + [{"key": "overflow", "users": 2**70}],
        )
    assert (
        await pool.fetchval(
            "SELECT COUNT(*) FROM privilege_trend_history WHERE catalog_version = 'v1' AND scope = 'org'"
        )
        == 1000
    )


async def _check_history(pool: DatabasePool) -> None:
    store = PrivilegeTrendStore(pool)

    async def save(day: int, *keys: str, users: int, org: str = "42", team: str = "3") -> None:
        await store.record_snapshot(
            scope="team",
            group_by="role",
            org_id=org,
            team_id=team,
            generated_at=START + timedelta(days=day),
            catalog_version="v1",
            buckets=[{"key": key, "users": users} for key in keys],
        )

    await save(-3, "before", "exact", users=1)
    await save(-1, "before", "exact", users=2)
    await save(0, "exact", users=3)
    await save(2, "before", "exact", "after", users=4)
    await save(1, "after", users=5)
    await save(6, "beyond", users=6)
    await save(0, "before", "missing", users=99, org="43")
    await save(0, "after", "missing", users=98, team="4")
    await store.record_snapshot(
        scope="team",
        group_by="role",
        org_id="42",
        team_id="3",
        generated_at=START.astimezone(timezone(timedelta(hours=-8))),
        catalog_version="v2",
        buckets=[
            {"key": " ", "users": 10},
            {"key": "exact", "users": 9},
            {"key": " exact ", "users": 8, "endpoints": 2, "scopes": 3, "note": "updated"},
        ],
    )
    rows = await pool.fetchall(
        "SELECT catalog_version, metadata_json FROM privilege_trend_history "
        "WHERE org_bucket = ? AND team_bucket = ? AND generated_at = ?",
        ("42", "3", START.isoformat()),
    )
    assert len(rows) == 1
    assert rows[0]["catalog_version"] == "v2"
    assert json.loads(rows[0]["metadata_json"]) == {"note": "updated"}

    expected = [("after", 1, 5), ("missing", 0, 0), ("before", -1, 2), ("exact", 0, 8), ("beyond", 6, 6)]
    trends = await store.compute_trends(
        scope="team",
        group_by="role",
        org_id="42",
        team_id="3",
        window_start=START,
        window_end=END,
        bucket_counts={key: {"users": 7} for key, _, _ in expected},
    )
    assert trends == [
        {
            "key": key,
            "window": {"start": (START + timedelta(days=day)).isoformat(), "end": END.isoformat()},
            "delta_users": 7 - users,
            "delta_endpoints": -2 if key == "exact" else 0,
            "delta_scopes": -3 if key == "exact" else 0,
        }
        for key, day, users in expected
    ]


async def test_sqlite_trend_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'trends.db'}"})
    pool = DatabasePool(config)
    try:
        await pool.initialize()
        assert pool.pool is None
        await _check_history(pool)
        await _check_volume(pool, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.postgres
async def test_postgres_trend_history(isolated_test_environment: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, db_name = isolated_test_environment
    pool = DatabasePool()
    try:
        assert await pool.fetchval("SELECT current_database()") == db_name
        await _check_history(pool)
        await _check_volume(pool, monkeypatch)
    finally:
        await pool.close()
