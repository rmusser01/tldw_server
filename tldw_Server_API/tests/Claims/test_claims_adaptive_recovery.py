"""Adaptive admission across extraction, verification, and ingestion."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction import claims_engine as engine
from tldw_Server_API.app.core.Claims_Extraction import ingestion_claims as ingestion
from tldw_Server_API.app.core.Claims_Extraction import monitoring
from tldw_Server_API.app.core.Claims_Extraction.budget_guard import ClaimsJobBudget

pytestmark = pytest.mark.unit
KEY = {"provider": "openai", "model": "model"}
CLAIM = "The team released its latest report on Monday."


@pytest.fixture
def clock(monkeypatch):
    """Exercise real admission with metrics disabled and a controlled monotonic clock."""
    now = SimpleNamespace(seconds=0)
    monkeypatch.setattr(monitoring, "monotonic", lambda: now.seconds, raising=False)
    monkeypatch.setattr(monitoring, "_CLAIMS_PROVIDER_STATS", {})
    monkeypatch.setattr(monitoring, "_register_claims_metrics", pytest.fail)
    for name, value in {
        "MONITORING_ENABLED": False,
        "ADAPTIVE_THROTTLE_ENABLED": True,
        "ADAPTIVE_THROTTLE_LATENCY_MS": 100,
        "ADAPTIVE_THROTTLE_ERROR_RATE": 0.25,
        "ADAPTIVE_THROTTLE_BUDGET_RATIO": 0.1,
    }.items():
        monkeypatch.setitem(config.settings, f"CLAIMS_{name}", value)
    return now


@pytest.mark.parametrize(("latency", "error", "reason"), [(3, None, "latency"), (0, "offline", "error_rate")])
def test_one_concurrent_probe_then_retry_and_fresh_health(clock, latency, error, reason):
    monitoring.record_claims_provider_request(**KEY, mode="verify", latency_s=latency, error=error)
    check = monitoring.should_throttle_claims_provider
    clock.seconds = 29
    assert check(**KEY) == (True, reason)
    assert check(provider="openai", model="other") == (False, None)
    clock.seconds = 30
    assert check(**KEY, budget_ratio=0.1) == (True, "budget_ratio")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: check(**KEY), range(32)))
    assert results.count((False, None)) == 1
    monitoring.record_claims_provider_request(**KEY, mode="extract", error="offline")
    clock.seconds = 59
    assert check(**KEY) == (True, "error_rate")
    clock.seconds = 60
    assert check(**KEY) == (False, None)
    monitoring.record_claims_provider_request(**KEY, mode="extract", latency_s=0.01)
    stats = monitoring.get_claims_provider_stats(**KEY)
    assert (stats.requests, stats.errors, stats.latency_ewma_ms) == (1, 0, 10)
    assert [check(**KEY) for _ in range(3)] == [(False, None)] * 3
    assert check(**KEY, budget_ratio=0) == (True, "budget_ratio")


def test_old_successes_age_out_of_provider_health(clock):
    for _ in range(20):
        monitoring.record_claims_provider_request(**KEY, mode="extract", latency_s=0.01)
    clock.seconds = 301
    assert monitoring.get_claims_provider_stats(**KEY).requests == 0
    monitoring.record_claims_provider_request(**KEY, mode="ingestion", error="offline")
    assert monitoring.should_throttle_claims_provider(**KEY) == (True, "error_rate")


def test_ingestion_fallback_and_budget_denial_leave_probe_available(clock, monkeypatch):
    calls = []

    def provider(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError
        return '{"claims":[{"text":"' + CLAIM + '"}]}'

    monkeypatch.setattr(ingestion, "resolve_claims_llm_config", lambda *a, **kw: ("openai", "model", 0))
    monkeypatch.setattr(ingestion, "chat_api_call", provider, raising=False)

    def extract(budget=None):
        return ingestion.extract_claims_for_chunks([{"text": CLAIM}], extractor_mode="openai", budget=budget)

    assert extract()[0]["extractor_mode"] == "heuristic"
    assert extract()[0]["extractor_mode"] == "heuristic"
    clock.seconds = 30
    assert extract(ClaimsJobBudget(max_tokens=1, strict=True))[0]["extractor_mode"] == "heuristic"

    def unavailable(**kwargs):
        raise RuntimeError("reservation service unavailable")

    budget = ClaimsJobBudget(max_tokens=1000)
    monkeypatch.setattr(budget, "reserve", unavailable)
    assert extract(budget)[0]["extractor_mode"] == "heuristic"
    assert len(calls) == 1
    assert extract()[0]["extractor_mode"] == "llm"
    assert len(calls) == 2
    assert monitoring.should_throttle_claims_provider(**KEY) == (False, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["extract", "verify"])
async def test_engine_cancelled_and_denied_probes_can_be_retried(clock, monkeypatch, mode):
    calls = []

    def analyze(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise asyncio.CancelledError
        if len(calls) == 2:
            raise RuntimeError
        return '{"label":"supported","confidence":0.95}'

    monkeypatch.setattr(engine, "_resolve_claims_llm_config", lambda: ("openai", "model", 0))

    async def dispatch(budget=None):
        if mode == "verify":
            return await engine.HybridClaimVerifier(analyze).verify(
                engine.Claim("1", CLAIM),
                "query",
                [SimpleNamespace(id="1", content=CLAIM, score=1.0)],
                mode="llm",
                budget=budget,
            )
        usage = engine._ClaimsProviderCall("extract", "openai", "model", CLAIM, budget, None)
        return await usage.extract(analyze)

    monitoring.record_claims_provider_request(**KEY, mode="ingestion", error="offline")
    assert monitoring.should_throttle_claims_provider(**KEY) == (True, "error_rate")
    clock.seconds = 30
    budget = ClaimsJobBudget(max_tokens=1, strict=True)
    if mode == "extract":
        with pytest.raises(engine._ClaimsAdmissionDenied):
            await dispatch(budget)
    else:
        await dispatch(budget)
    assert budget.exhausted and not calls
    with pytest.raises(asyncio.CancelledError):
        await dispatch()
    if mode == "extract":
        with pytest.raises(RuntimeError):
            await dispatch()
    else:
        await dispatch()
    assert monitoring.should_throttle_claims_provider(**KEY) == (True, "error_rate")
    clock.seconds = 60
    await dispatch()
    assert len(calls) == 3
    assert monitoring.get_claims_provider_stats(**KEY).errors == 0
    assert monitoring.should_throttle_claims_provider(**KEY) == (False, None)


def test_long_idle_and_late_completions_cannot_bypass_pending_probe(clock):
    old, probe = object(), object()
    monitoring.record_claims_provider_request(**KEY, mode="extract", error="offline")
    clock.seconds = 450
    assert monitoring.should_throttle_claims_provider(**KEY, attempt=probe) == (False, None)
    monitoring.record_claims_provider_request(**KEY, mode="verify", latency_s=0.01, attempt=old)
    monitoring.release_claims_provider_probe(**KEY, attempt=old)
    assert monitoring.should_throttle_claims_provider(**KEY) == (True, "error_rate")
    monitoring.record_claims_provider_request(**KEY, mode="extract", latency_s=0.01, attempt=probe)
    assert monitoring.should_throttle_claims_provider(**KEY) == (False, None)


def test_disabled_adaptation_and_monitoring_require_no_control_state(clock, monkeypatch):
    monkeypatch.setitem(config.settings, "CLAIMS_ADAPTIVE_THROTTLE_ENABLED", False)
    monitoring.record_claims_provider_request(**KEY, mode="extract", error="offline")
    assert monitoring.get_claims_provider_stats(**KEY).requests == 0
    assert monitoring.should_throttle_claims_provider(**KEY, budget_ratio=0) == (False, None)
