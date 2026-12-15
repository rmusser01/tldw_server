"""Verify the public cost-unit helper against both native daily ledgers."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.Resource_Governance import cost_units
from tldw_Server_API.app.core.Utils.app_services import app_services

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def exercise_events(pool, monkeypatch):
    monkeypatch.setattr(database, "get_settings", lambda: pool.settings)
    monkeypatch.setattr(app_services(), "db_pool", pool)
    monkeypatch.setenv("RG_COST_UNITS_REQUESTS_PER_UNIT", "1")
    when = datetime(2026, 11, 23, 11, 41, 2, tzinfo=timezone.utc)
    scope = {"entity_scope": "org", "entity_value": "241", "occurred_at": when}
    ledger = ResourceDailyLedger(pool)
    await ledger.initialize()
    assert await cost_units.record_cost_units_for_entity(**scope, requests=2) == 2
    assert await cost_units.record_cost_units_for_entity(**scope, requests=3) == 3
    day = when.date().isoformat()
    assert await ledger.total_for_day("org", "241", "cost_units", day) == 5
    for event, units in (("server-event-a", 7), ("server-event-b", 11)):
        results = await asyncio.gather(
            *(cost_units.record_cost_units_for_entity(**scope, requests=units, op_id=event) for _ in range(2))
        )
        assert sorted(results) == [0, units]
    assert await ledger.total_for_day("org", "241", "cost_units", day) == 23
    assert (
        await cost_units.remaining_daily_cost_units(
            entity_scope="org", entity_value="241", daily_cap_units=25, day_utc=day
        )
        == 2
    )

    from tldw_Server_API.app.api.v1.API_Deps import billing_deps
    from tldw_Server_API.app.api.v1.endpoints import chat
    from tldw_Server_API.app.core.Chat.completion_execution import _build_streaming_commit_cb

    cache = MagicMock()
    cache.apply_usage_delta.return_value = True
    monkeypatch.setattr(billing_deps, "get_billing_enforcer", lambda: cache)
    monkeypatch.setattr(billing_deps, "billing_checks_active", AsyncMock(return_value=False))
    monkeypatch.setattr(billing_deps, "enforcement_enabled", lambda: True)
    monkeypatch.setenv("RG_COST_UNITS_TOKENS_PER_UNIT", "100")
    clock = [when]

    class Clock:
        @staticmethod
        def now(tz):
            return clock[0].astimezone(tz)

    monkeypatch.setattr(billing_deps, "datetime", Clock)
    req = MagicMock()
    req.headers = {"X-Request-ID": "shared-trace"}
    for request_id in ("execution-a", "execution-b"):
        clock[0] = when
        billing = await chat._enter_the_hosted_plans_enforcer(241, 200, request_id)
        callback = _build_streaming_commit_cb(None, req, billing, 241)
        await callback(200)
        clock[0] += timedelta(days=1)
        await callback(200)
        await billing.__aexit__(None, None, None)
    assert cache.apply_usage_delta.call_count == 2
    assert await ledger.total_for_day("org", "241", "cost_units", day) == 27
    assert await ledger.total_for_day("org", "241", "cost_units", clock[0].date().isoformat()) == 0


async def test_cost_unit_events_sqlite(tmp_path, monkeypatch):
    pool = database.DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'ledger.db'}"))
    await pool.initialize()
    try:
        await exercise_events(pool, monkeypatch)
    finally:
        await pool.close()


async def test_cost_unit_events_postgres(test_db_pool, monkeypatch):
    await exercise_events(test_db_pool, monkeypatch)
