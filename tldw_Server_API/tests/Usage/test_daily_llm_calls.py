"""Atomic daily admission for server-funded provider calls."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.providers.base import ChatProvider
from tldw_Server_API.app.core.Usage import llm_accounting, quota_checks, quota_resolver
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context


class Provider(ChatProvider):
    """Count real dispatches, including a nested sync implementation."""

    name = "openai"
    calls = 0

    def capabilities(self):
        return {}

    def chat(self, request, **kwargs):
        self.calls += 1
        return {}

    async def achat(self, request, **kwargs):
        return self.chat(request)

    def stream(self, request, **kwargs):
        yield self.chat(request)

    async def astream(self, request, **kwargs):
        yield self.chat(request)


@pytest.fixture
async def ledger(tmp_path, monkeypatch):
    """Use the real shared SQLite ledger and a controlled profile source."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'ledger.db'}"})
    pool = DatabasePool(settings)
    store = ResourceDailyLedger(pool)
    await store.initialize()
    monkeypatch.setattr(quota_checks, "_cached_ledger", store)
    monkeypatch.setattr(llm_accounting, "_accounting_loop", asyncio.get_running_loop())

    async def limits(user_id, **kwargs):
        return {} if user_id == 10 else {"limits.llm_calls_per_day": 0 if user_id == 9 else 1}

    monkeypatch.setattr(quota_resolver, "_load_limits", limits)
    monkeypatch.setattr(quota_resolver, "_cache", {})
    try:
        yield store
    finally:
        await pool.close()


@pytest.mark.parametrize("method", ["chat", "achat", "stream", "astream"])
async def test_prechecked_calls_still_reserve_once_per_actual_call(ledger, method):
    """A request precheck cannot exempt multiple provider calls or double-charge nesting."""
    provider = Provider()

    async def invoke():
        if method == "chat":
            return await asyncio.to_thread(provider.chat, {})
        if method == "stream":
            return await asyncio.to_thread(lambda: list(provider.stream({})))
        if method == "achat":
            return await provider.achat({})
        return [item async for item in provider.astream({})]

    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        await invoke()
        with pytest.raises(LLMQuotaExceededError) as error:
            await invoke()
    assert provider.calls == 1
    assert error.value.detail["category"] == "llm_calls_day"
    assert 1 <= int(error.value.headers["Retry-After"]) <= 86400
    assert await ledger.total_for_day("user", "7", "llm_calls") == 1


async def test_concurrent_last_slot_and_independent_users(ledger):
    provider = Provider()
    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        results = await asyncio.gather(*(provider.achat({}) for _ in range(5)), return_exceptions=True)
    assert sum(isinstance(result, LLMQuotaExceededError) for result in results) == 4
    with llm_call_context(user_id=8, records_itself=True):
        await provider.achat({})
    assert provider.calls == 2


async def test_zero_unset_and_user_funding(ledger):
    provider = Provider()
    with llm_call_context(user_id=9, records_itself=True):
        with llm_call_context(credential_source="user"):
            await provider.achat({})
        with pytest.raises(LLMQuotaExceededError):
            await provider.achat({})
    with llm_call_context(user_id=10, records_itself=True):
        await provider.achat({})
        await provider.achat({})
    assert provider.calls == 3


async def test_ledger_outage_cannot_admit_limited_call(ledger, monkeypatch):
    provider = Provider()
    monkeypatch.setattr(ledger, "consume_if_within_cap", AsyncMock(side_effect=RuntimeError))
    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        with pytest.raises(HTTPException) as error:
            await provider.achat({})
    assert error.value.status_code == 503
    assert provider.calls == 0


async def test_boundary_reads_without_spending(ledger):
    assert await quota_checks.llm_quota_refusal(7) is None
    assert await ledger.total_for_day("user", "7", "llm_calls") == 0
    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        await Provider().achat({})
    refusal = await quota_checks.llm_quota_refusal(7)
    assert refusal.category == "llm_calls_day"


async def test_blocking_provider_on_accounting_thread_uses_same_database(ledger, monkeypatch):
    """A synchronous call made on the server loop cannot skip the reservation or deadlock."""
    from tldw_Server_API.app.core.AuthNZ import database

    monkeypatch.setattr(database, "get_settings", lambda: ledger.db_pool.settings)
    provider = Provider()
    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        provider.chat({})
        with pytest.raises(LLMQuotaExceededError):
            await provider.achat({})
    assert provider.calls == 1


async def test_failed_profile_lookup_does_not_mean_unlimited(ledger, monkeypatch):
    monkeypatch.setattr(quota_resolver, "_load_limits", AsyncMock(side_effect=RuntimeError))
    provider = Provider()
    with llm_call_context(user_id=7, prechecked=True, records_itself=True):
        with pytest.raises(HTTPException) as error:
            await provider.achat({})
    assert error.value.status_code == 503
    assert provider.calls == 0
