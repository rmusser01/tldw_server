"""LLM accounting preserves completed calls and exports only bounded dimensions."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import date
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import asyncpg
import pytest
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Usage import llm_accounting, usage_tracker
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context
from tldw_Server_API.tests.LLM_Calls.test_usage_accounting import REQUEST, USAGE, _FakeProvider
from tldw_Server_API.tests.Usage.test_usage_tracker_sqlite import _ensure_llm_cache_columns, _ensure_llm_tables

pytestmark = pytest.mark.asyncio
_FAILURES = "llm_usage_failures_total"
_PRIVATE = "private-accounting-credential"
_STAGES = ("pool", "write", "ledger_init", "ledger_add")


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> metrics_manager.MetricsRegistry:
    """Capture real Prometheus exports without sharing process metrics."""
    monkeypatch.setenv("LLM_USAGE_ENABLED", "true")
    monkeypatch.setenv("METRICS_CUMULATIVE_SERIES_MAX_PER_METRIC", "8")
    instance = metrics_manager.MetricsRegistry()
    monkeypatch.setattr(metrics_manager, "_metrics_registry", instance)
    monkeypatch.setattr(usage_tracker, "compute_costs", Mock(return_value=(0.125, 0.125, 0.25, False)))
    return instance


async def _record(user_id: int = 10001, prompt_tokens: int = 3) -> None:
    await usage_tracker.log_llm_usage(
        user_id=user_id,
        key_id=None,
        provider="example",
        model="fixed",
        operation="chat",
        endpoint="internal",
        status=200,
        latency_ms=1,
        prompt_tokens=prompt_tokens,
        completion_tokens=2,
        token_name=f"{_PRIVATE}-{user_id}",
        request_id=f"request-{user_id}",
    )


def _inject_failure(monkeypatch: pytest.MonkeyPatch, stage: str, error: BaseException) -> AsyncMock:
    """Fail the driver calls beneath the production repository and optional ledger."""
    primary = SimpleNamespace(execute=AsyncMock())
    get_pool = AsyncMock(return_value=primary)
    monkeypatch.setattr(usage_tracker, "get_db_pool", get_pool)

    ledger_pool = SimpleNamespace(
        pool=object() if isinstance(error, asyncpg.PostgresError) else None,
        initialize=AsyncMock(),
        transaction=MagicMock(),
        execute=AsyncMock(),
    )
    ledger = ResourceDailyLedger(db_pool=ledger_pool)
    monkeypatch.setattr(usage_tracker, "ResourceDailyLedger", lambda: ledger)
    monkeypatch.setattr(usage_tracker, "_tokens_daily_ledger", None)
    driver = {
        "pool": get_pool,
        "write": primary.execute,
        "ledger_init": ledger_pool.transaction.return_value.__aenter__,
        "ledger_add": ledger_pool.execute,
    }[stage]
    driver.side_effect = error
    return driver


@pytest.mark.unit
@pytest.mark.parametrize("error_type", [sqlite3.OperationalError, asyncpg.UndefinedTableError])
@pytest.mark.parametrize("stage", _STAGES)
async def test_database_failure_is_observable_without_disclosing_data(
    monkeypatch: pytest.MonkeyPatch,
    registry: metrics_manager.MetricsRegistry,
    stage: str,
    error_type: type[Exception],
) -> None:
    monkeypatch.setattr(llm_accounting, "_accounting_loop", asyncio.get_running_loop())
    driver = _inject_failure(monkeypatch, stage, error_type(_PRIVATE))
    log = StringIO()
    sink = logger.add(log, level="DEBUG", format="{message}", diagnose=False)
    try:
        await _record()
        with llm_call_context(user_id=10001):
            result = await _FakeProvider().achat(REQUEST)
        await llm_accounting.drain_accounting()
        assert result == {"choices": [{"message": {"content": "hello"}}], "usage": USAGE}
    finally:
        logger.remove(sink)
    driver.assert_awaited()
    assert _PRIVATE not in log.getvalue()
    assert "request-10001" not in log.getvalue()
    expected = "ledger" if stage.startswith("ledger") else stage
    exported = registry.export_prometheus_format()
    assert _PRIVATE not in exported and "10001" not in exported
    assert [line for line in exported.splitlines() if line.startswith(_FAILURES)] == [
        f'{_FAILURES}{{stage="{expected}"}} 2.0'
    ]


@pytest.mark.unit
@pytest.mark.parametrize("stage", _STAGES)
async def test_cancellation_propagates_without_a_failure_count(
    monkeypatch: pytest.MonkeyPatch,
    registry: metrics_manager.MetricsRegistry,
    stage: str,
) -> None:
    _inject_failure(monkeypatch, stage, asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await _record()
    assert registry.get_cumulative_counter_total(_FAILURES) == 0


@pytest.mark.unit
async def test_completed_provider_result_survives_accounting_and_metrics_outage(
    monkeypatch: pytest.MonkeyPatch,
    registry: metrics_manager.MetricsRegistry,
) -> None:
    driver = _inject_failure(monkeypatch, "write", asyncpg.UndefinedTableError(_PRIVATE))
    monkeypatch.setattr(llm_accounting, "_accounting_loop", asyncio.get_running_loop())
    monkeypatch.setattr(usage_tracker, "increment_counter", Mock(side_effect=RuntimeError(_PRIVATE)))
    with llm_call_context(user_id=10001):
        result = await _FakeProvider().achat(REQUEST)
    await llm_accounting.drain_accounting()
    driver.assert_awaited()
    assert result == {"choices": [{"message": {"content": "hello"}}], "usage": USAGE}
    # A direct await also stays best effort when the failure metric itself fails.
    await _record()


@pytest.mark.integration
async def test_user_count_does_not_grow_exports_or_lose_durable_detail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fresh_services,
    registry: metrics_manager.MetricsRegistry,
) -> None:
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'usage.sqlite'}")
    reset_settings()
    pool = await get_db_pool()
    await _ensure_llm_tables(pool)
    await _ensure_llm_cache_columns(pool)
    ledger = ResourceDailyLedger(db_pool=pool)
    await ledger.initialize()
    monkeypatch.setattr(usage_tracker, "_tokens_daily_ledger", ledger)
    count = 128
    for index in range(count):
        await _record(user_id=10001 + index, prompt_tokens=3 + index)

    from tldw_Server_API.app.services.admin_usage_service import get_llm_usage

    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True)
    async with pool.acquire() as db:
        for user_id, tokens in ((10001, 5), (10000 + count, count + 4)):
            report = await get_llm_usage(
                principal=principal,
                db=db,
                user_id=user_id,
                provider=None,
                model=None,
                operation=None,
                status_code=None,
                start=None,
                end=None,
                page=1,
                limit=10,
                org_id=None,
            )
            (row,) = report.items
            assert (row.user_id, row.total_tokens, row.total_cost_usd) == (user_id, tokens, 0.25)

    # Check the entire isolated ledger so a UTC rollover cannot split this test.
    for user_id, tokens in ((10001, 5), (10000 + count, count + 4)):
        totals = await ledger.peek_range("user", str(user_id), "tokens", date.min.isoformat(), date.max.isoformat())
        assert totals["total"] == tokens
    exported = registry.export_prometheus_format()
    series = [line for line in exported.splitlines() if line.startswith(("llm_cost_", "llm_tokens_"))]
    assert len(series) == 6
    assert _PRIVATE not in exported and "user" not in "".join(series)
    expected = {}
    for suffix, operation in (("", ""), ("_by_operation", 'operation="chat",')):
        labels = f'model="fixed",{operation}provider="example"'
        expected[f"llm_cost_dollars{suffix}{{{labels}}}"] = count * 0.25
        expected[f'llm_tokens_used_total{suffix}{{{labels},type="prompt"}}'] = sum(range(3, count + 3))
        expected[f'llm_tokens_used_total{suffix}{{{labels},type="completion"}}'] = 2 * count
    assert {key: float(value) for key, value in (line.split() for line in series)} == expected
    assert not {"llm_cost_dollars_by_user", "llm_tokens_used_total_by_user"}.intersection(registry.metrics)


@pytest.mark.unit
async def test_preparation_failure_is_counted_without_exception_text(
    monkeypatch: pytest.MonkeyPatch, registry: metrics_manager.MetricsRegistry
) -> None:
    monkeypatch.setattr(usage_tracker, "compute_costs", Mock(side_effect=ValueError(_PRIVATE)))
    await _record()
    assert registry.get_cumulative_counter(_FAILURES, {"stage": "prepare"}) == 1
    assert _PRIVATE not in registry.export_prometheus_format()


@pytest.mark.unit
async def test_optional_lookup_and_ledger_backend_fallback_do_not_log_driver_messages() -> None:
    pool = SimpleNamespace(
        pool=None,
        fetchval=AsyncMock(side_effect=sqlite3.OperationalError(_PRIVATE)),
        initialize=AsyncMock(side_effect=asyncpg.UndefinedTableError(_PRIVATE)),
    )
    log = StringIO()
    sink = logger.add(log, level="DEBUG", format="{message}", diagnose=False)
    try:
        assert await AuthnzUsageRepo(pool).get_api_key_name(key_id=1) is None
        assert await ResourceDailyLedger(pool)._using_postgres_backend() is False
    finally:
        logger.remove(sink)
    assert _PRIVATE not in log.getvalue()
