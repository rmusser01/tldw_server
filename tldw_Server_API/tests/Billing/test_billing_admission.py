"""Billing admission reads only the requested meter and caches successful data."""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
from tldw_Server_API.app.core.Billing import enforcement
from tldw_Server_API.app.core.Billing.enforcement import BillingEnforcer, LimitCategory
from tldw_Server_API.app.core.DB_Management.jobs_queue_stats_repository import JobsQueueStatsRepository
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaReservationStore,
    NativeQuotaUnavailableError,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = pytest.mark.asyncio


@pytest.fixture
def meters(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[LimitCategory, Mock]:
    """Exercise the real meter methods, replacing only their data sources."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    storage = AsyncMock(return_value=0)
    pool = SimpleNamespace(pool=object(), acquire=lambda: nullcontext(SimpleNamespace(fetchval=storage)))
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(NativeQuotaReservationStore, "org_member_usage", AsyncMock(return_value=0))
    monkeypatch.setattr(ResourceDailyLedger, "initialize", AsyncMock())
    sources = {
        LimitCategory.API_CALLS_DAY: (AuthnzUsageRepo, "sum_org_api_requests", 0),
        LimitCategory.LLM_TOKENS_MONTH: (AuthnzUsageRepo, "read_org_token_exposure", 0),
        LimitCategory.TEAM_MEMBERS: (AuthnzOrgsTeamsRepo, "list_org_members", []),
        LimitCategory.TRANSCRIPTION_MINUTES_MONTH: (ResourceDailyLedger, "peek_range", {"total": 0}),
        LimitCategory.RAG_QUERIES_DAY: (ResourceDailyLedger, "total_for_day", 0),
    }
    result = {LimitCategory.STORAGE_MB: storage}
    for category, (repo, name, empty) in sources.items():
        result[category] = AsyncMock(return_value=empty)
        monkeypatch.setattr(repo, name, result[category])
    result[LimitCategory.CONCURRENT_JOBS] = Mock(wraps=JobManager._connect)
    return result


@pytest.fixture
def enforcer(monkeypatch: pytest.MonkeyPatch) -> BillingEnforcer:
    instance = BillingEnforcer(cache_ttl=10)
    limits = {category.value: 10 for category in LimitCategory}
    monkeypatch.setattr(instance, "get_org_limits", AsyncMock(return_value=limits))
    return instance


@pytest.mark.parametrize("mode", ["closed", "open"])
@pytest.mark.parametrize("category", list(LimitCategory))
async def test_meter_outage_and_recovery(monkeypatch, meters, enforcer, category, mode):
    monkeypatch.setenv("BILLING_ENFORCEMENT_FAILURE_MODE", mode)
    source = meters[category]
    if category in (LimitCategory.STORAGE_MB, LimitCategory.CONCURRENT_JOBS):
        meters[LimitCategory.TEAM_MEMBERS].return_value = [{"user_id": 7}]
    if category == LimitCategory.CONCURRENT_JOBS:
        monkeypatch.setattr(JobManager, "_connect", lambda self: source(self))
    source.side_effect = sqlite3.OperationalError("unavailable")
    failed = await enforcer.check_limit(1, category)
    assert failed.should_block is (mode == "closed")
    assert failed.current == (2_147_483_647 if mode == "closed" else 0)
    assert source.called
    assert not enforcer._usage_cache.get(1)
    assert not enforcer.apply_usage_delta(1, category, 3)

    source.side_effect = None
    recovered = await enforcer.check_limit(1, category)
    assert not recovered.should_block and recovered.current == 0
    assert set(enforcer._usage_cache[1]) == {category}
    assert enforcer.apply_usage_delta(1, category, 3)
    assert (await enforcer.check_limit(1, category)).current == 3
    assert source.call_count == 2


@pytest.mark.parametrize("overage", ["notify_only", "degraded", "hard_block"])
async def test_closed_meter_failure_blocks_any_finite_limit(monkeypatch, meters, enforcer, overage):
    """A display fallback must not determine admission or obscure a genuine reading."""
    monkeypatch.setenv("BILLING_ENFORCEMENT_FAILURE_MODE", "closed")
    monkeypatch.setenv("BILLING_OVERAGE_MODE", overage)
    monkeypatch.setenv("BILLING_OVERAGE_GRACE_PCT", "10")
    category = LimitCategory.LLM_TOKENS_MONTH
    source = meters[category]
    source.side_effect = RuntimeError("offline")
    limits = enforcer.get_org_limits.return_value
    for limit in (5_000_000_000, 2_200_000_000, 100, -1):
        limits[category.value] = limit
        failed = await enforcer.check_limit(1, category)
        assert failed.current == 2_147_483_647
        assert failed.unlimited is (limit == -1)
        assert failed.should_block is (limit != -1)
        if limit == 100 and overage == "hard_block":
            assert failed.action == enforcement.EnforcementAction.HARD_BLOCK

    limits[category.value] = 5_000_000_000
    source.side_effect = None
    source.return_value = 2_147_483_647
    assert not (await enforcer.check_limit(1, category)).should_block


@pytest.mark.parametrize("limit", [10, -1])
async def test_api_admission_ignores_unrelated_outages(monkeypatch, meters, enforcer, limit):
    monkeypatch.setenv("BILLING_ENFORCEMENT_FAILURE_MODE", "closed")
    category = LimitCategory.API_CALLS_DAY
    enforcer.get_org_limits.return_value[category.value] = limit
    meters[category].return_value = 4
    for other, source in meters.items():
        if other != category:
            source.side_effect = RuntimeError("unavailable")
    NativeQuotaReservationStore.org_member_usage.side_effect = RuntimeError("unavailable")
    check = await enforcer.check_limit(1, category)
    assert (check.limit, check.current, check.unlimited) == (limit, 4, limit == -1)
    assert all(not mock.called for other, mock in meters.items() if other != category)
    NativeQuotaReservationStore.org_member_usage.assert_not_awaited()


@pytest.mark.parametrize("mode", ["closed", "open"])
async def test_expiry_delta_and_partial_summary(monkeypatch, meters, enforcer, mode):
    monkeypatch.setenv("BILLING_ENFORCEMENT_FAILURE_MODE", mode)
    clock = Mock(return_value=100)
    monkeypatch.setattr(enforcement, "time", SimpleNamespace(time=clock))
    api = LimitCategory.API_CALLS_DAY
    rag = LimitCategory.RAG_QUERIES_DAY
    meters[api].return_value = 2
    meters[rag].return_value = 7
    assert (await enforcer.check_limit(1, api)).current == 2
    meters[api].side_effect = RuntimeError("offline")
    clock.return_value = 109
    assert enforcer.apply_usage_delta(1, api, 1)
    assert (await enforcer.check_limit(1, api)).current == 3
    assert (await enforcer.check_limit(1, rag)).current == 7
    clock.return_value = 110
    failed = await enforcer.check_limit(1, api)
    assert failed.should_block is (mode == "closed")
    assert failed.current == (2_147_483_647 if mode == "closed" else 0)
    assert set(enforcer._usage_cache[1]) == {rag}

    summary = await enforcer.get_org_usage(1)
    assert summary.api_calls_today == failed.current
    assert summary.rag_queries_today == (2_147_483_647 if mode == "closed" else 7)
    assert (await enforcer.check_limit(1, rag)).current == 7
    assert meters[rag].call_count == 1
    meters[api].side_effect = None
    meters[api].return_value = 11
    assert (await enforcer.get_org_usage(1)).api_calls_today == 11
    assert (await enforcer.check_limit(1, api)).should_block
    enforcer.invalidate_cache(1)
    meters[api].return_value = 4
    assert (await enforcer.check_limit(1, api)).current == 4


async def test_native_storage_is_live_even_on_cache_hit(meters, enforcer):
    category = LimitCategory.STORAGE_MB
    meters[LimitCategory.TEAM_MEMBERS].return_value = [{"user_id": 7}]
    meters[category].return_value = 2
    native = NativeQuotaReservationStore.org_member_usage
    native.side_effect = [1024**2, 3 * 1024**2, RuntimeError("unknown")]
    assert (await enforcer.check_limit(1, category)).current == 3
    assert (await enforcer.check_limit(1, category)).current == 5
    with pytest.raises(NativeQuotaUnavailableError):
        await enforcer.check_limit(1, category)
    assert meters[category].call_count == 1


def _add_job(manager: JobManager, owner: str, domain: str = "embeddings", *, queued: bool = False) -> None:
    manager.create_job(domain=domain, queue="default", job_type="test", payload={}, owner_user_id=owner)
    if not queued:
        job = manager.acquire_next_job(
            domain=domain, queue="default", lease_seconds=300, worker_id="worker", owner_user_id=owner,
        )
        assert job is not None


async def _check_jobs(monkeypatch: pytest.MonkeyPatch, enforcer: BillingEnforcer) -> None:
    manager = JobManager()
    with manager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
        _add_job(manager, "1")
        _add_job(manager, "501")
        _add_job(manager, "501", queued=True)
        _add_job(manager, "1", "audio")

    members = [{"user_id": n} for n in range(1, 502)] + [{"user_id": 1}, {"user_id": None}]
    pages = []

    async def page(*, org_id, status, limit, offset):
        pages.append((org_id, status, limit, offset))
        return members[offset:offset + limit]

    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_org_members", staticmethod(page))
    original = JobsQueueStatsRepository._fetch_all
    loop_thread = threading.get_ident()
    batches = []

    def measure(repo, sql, params):
        rows = original(repo, sql, params)
        batches.append((threading.get_ident(), len(params), len(rows)))
        return rows

    monkeypatch.setattr(JobsQueueStatsRepository, "_fetch_all", measure)
    for extra in (0, 12):
        with manager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
            for n in range(extra):
                _add_job(manager, str(1000 + n))
        enforcer.invalidate_cache(1)
        check = await enforcer.check_limit(1, LimitCategory.CONCURRENT_JOBS)
        assert (check.current, check.limit) == (2, 10)
        assert pages == [(1, "active", 500, 0), (1, "active", 500, 500)]
        assert len(batches) == 2
        assert all(thread != loop_thread and params <= 502 and rows == 1 for thread, params, rows in batches)
        pages.clear()
        batches.clear()


async def test_sqlite_jobs(monkeypatch, tmp_path, enforcer):
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    await _check_jobs(monkeypatch, enforcer)


async def test_postgres_jobs(monkeypatch, isolated_test_environment: Any, enforcer):
    _, db_name = isolated_test_environment
    dsn = os.environ["TEST_DATABASE_URL"]
    assert urlsplit(dsn).path == f"/{db_name}"
    monkeypatch.setenv("JOBS_DB_URL", dsn)
    await _check_jobs(monkeypatch, enforcer)
