"""Dashboard activity coverage and UTC windows through the admin HTTP route."""

from datetime import datetime, timedelta, timezone

import aiosqlite
import asyncpg
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry, MetricValue
from tldw_Server_API.app.services import admin_system_service


async def activity(db, **params):
    app = FastAPI()
    app.include_router(admin_system.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_system.get_db_read_transaction] = lambda: db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/admin/activity", params=params)
    assert response.status_code == 200
    return response.json()


class DashboardClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 1, 1, 0, 27, tzinfo=timezone.utc).astimezone(tz)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("days", "granularity", "step", "count"),
    [
        (2, "hour", timedelta(hours=1), 48),
        (30, "hour", timedelta(hours=1), 720),
        (1, "auto", timedelta(hours=1), 24),
        (1, "day", timedelta(days=1), 1),
        (7, "auto", timedelta(days=1), 7),
    ],
)
async def test_selected_utc_buckets(monkeypatch, days, granularity, step, count):
    monkeypatch.setattr(admin_system_service, "datetime", DashboardClock)
    end = datetime(2026, 1, 1, tzinfo=timezone.utc)
    expected = [end - i * step for i in reversed(range(count))]
    registry = MetricsRegistry()
    monkeypatch.setattr(admin_system_service, "get_metrics_registry", lambda: registry)
    registry.values["http_requests_total"].extend(
        [
            MetricValue(5, expected[0].timestamp() - 1),
            MetricValue(2, expected[0].timestamp()),
            MetricValue(3, end.timestamp() + 1),
        ]
    )
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE sessions (user_id INTEGER, created_at TEXT)")
        await db.executemany(
            "INSERT INTO sessions VALUES (?, ?)",
            [
                (1, expected[0].isoformat()),
                (1, expected[0].isoformat()),
                (2, (expected[0] - timedelta(seconds=1)).isoformat()),
            ],
        )
        result = await activity(db, days=days, granularity=granularity)

    points = result["points"]
    assert result["days"] == days
    assert result["granularity"] == ("hour" if step == timedelta(hours=1) else "day")
    assert [datetime.fromisoformat(p["bucket_start"]) for p in points] == expected
    assert [p["date"] for p in points] == [start.date().isoformat() for start in expected]
    assert [p["users"] for p in points] == [1] + [0] * (count - 1)
    assert sum(p["requests"] for p in points) == 5
    assert points[0]["requests"] == (5 if count == 1 else 2)
    assert points[-1]["requests"] == (5 if count == 1 else 3)


@pytest.mark.asyncio
async def test_postgres_sessions_use_utc_buckets_with_non_utc_connection(monkeypatch, pg_temp_db):
    monkeypatch.setattr(admin_system_service, "datetime", DashboardClock)
    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await db.execute("SET TIME ZONE 'Asia/Kathmandu'")
        # The AuthNZ PostgreSQL migration stores session timestamps without a time zone.
        await db.execute("CREATE TABLE sessions (user_id INTEGER, created_at TIMESTAMP)")
        await db.execute("INSERT INTO sessions VALUES (1, '2025-12-31 23:59'), (2, '2026-01-01 00:00')")
        for granularity in ("hour", "day"):
            result = await activity(db, days=2, granularity=granularity)
            assert [p["users"] for p in result["points"][-2:]] == [1, 1]
            assert "user_metrics_unavailable" not in (result["warnings"] or [])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_request_history_reports_worker_retention_and_restart(monkeypatch):
    monkeypatch.setenv("METRICS_RING_BUFFER_MAXLEN_OR_UNBOUNDED", "3")
    async with aiosqlite.connect(":memory:") as db:
        await db.execute("CREATE TABLE sessions (user_id INTEGER, created_at TEXT)")
        for emitted, retained in [(6, 3), (2, 2), (0, 0)]:
            registry = MetricsRegistry()
            monkeypatch.setattr(admin_system_service, "get_metrics_registry", lambda registry=registry: registry)
            for _ in range(emitted):
                registry.increment("http_requests_total", labels={"method": "GET", "endpoint": "/x", "status": "200"})
            result = await activity(db, days=1)
            assert sum(point["requests"] for point in result["points"]) == retained
            assert result["warnings"] == ["request_metrics_partial"]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_error", [False, True])
async def test_unavailable_session_history_preserves_independent_request_warning(monkeypatch, request_error):
    def unavailable_registry():
        raise RuntimeError("metrics offline")

    monkeypatch.setattr(
        admin_system_service,
        "get_metrics_registry",
        unavailable_registry if request_error else MetricsRegistry,
    )
    async with aiosqlite.connect(":memory:") as db:
        result = await activity(db)
    request_warning = "request_metrics_unavailable" if request_error else "request_metrics_partial"
    assert result["warnings"] == [request_warning, "user_metrics_unavailable"]
