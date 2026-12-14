from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from tldw_Server_API.app.services.admin_uptime_history_service import AdminUptimeHistoryService

pytestmark = pytest.mark.unit


class _FetchAllStubPool:
    def __init__(self, *, is_sqlite: bool, rows: list[dict[str, Any]] | None = None) -> None:
        self.pool = None if is_sqlite else object()
        self.fetchall_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []
        self._rows = list(rows or [])

    async def fetchall(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        self.fetchall_calls.append((str(query), tuple(params)))
        return list(self._rows)

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> Any:
        self.execute_calls.append((str(query), tuple(params)))
        return type("Result", (), {"rowcount": 0})()


@pytest.mark.asyncio
async def test_get_uptime_history_sqlite_uses_bucket_hours_expression() -> None:
    pool = _FetchAllStubPool(
        is_sqlite=True,
        rows=[{"service_name": "db", "bucket": "2026-03-01T00:00:00Z", "probes": 2, "healthy_count": 1}],
    )
    svc = AdminUptimeHistoryService(db_pool=pool)

    result = await svc.get_uptime_history("db", range_days=7, bucket_hours=6)

    assert result == [{"bucket": "2026-03-01T00:00:00Z", "uptime_pct": 50.0, "probes": 2}]
    query, params = pool.fetchall_calls[0]
    assert "strftime('%s', substr(checked_at, 1, 19))" in query
    assert params[:2] == ("db", 21600)
    assert datetime.fromisoformat(params[2]).tzinfo is None


@pytest.mark.asyncio
async def test_get_uptime_history_postgres_uses_date_bin_and_pg_placeholders() -> None:
    pool = _FetchAllStubPool(
        is_sqlite=False,
        rows=[
            {
                "service_name": "cache",
                "bucket": datetime(2026, 3, 1, tzinfo=timezone.utc),
                "probes": 4,
                "healthy_count": 3,
            }
        ],
    )
    svc = AdminUptimeHistoryService(db_pool=pool)

    result = await svc.get_uptime_history("cache", range_days=14, bucket_hours=12)

    assert result == [{"bucket": "2026-03-01 00:00:00", "uptime_pct": 75.0, "probes": 4}]
    query, params = pool.fetchall_calls[0]
    assert "DATE_BIN" in query
    assert "$1" in query
    assert params[:2] == ("cache", timedelta(hours=12))
    assert params[2].tzinfo == timezone.utc


@pytest.mark.asyncio
async def test_live_response_does_not_await_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the report reaches the caller before any storage attempts."""
    from unittest.mock import AsyncMock

    from fastapi import BackgroundTasks

    from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.services import admin_uptime_history_service as history

    report = {"status": "healthy", "dependencies": [], "checked_at": "2026-05-20T12:00:00+00:00"}
    monkeypatch.setattr(
        admin_system.admin_system_service, "get_all_dependencies_health", AsyncMock(return_value=report)
    )
    save = AsyncMock()
    monkeypatch.setattr(history, "record_health_report", save)
    background = BackgroundTasks()
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"])
    assert await admin_system.get_all_dependencies_health(background, principal) == report
    save.assert_not_awaited()
    await background()
    save.assert_awaited_once_with(report)
