"""Verify Resource Governor counters independently of other tests' traffic."""

import pytest

from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RGRequest

pytestmark = pytest.mark.rate_limit


@pytest.mark.asyncio
async def test_rg_metrics_cardinality_and_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count every observed outcome without depending on spare history capacity."""
    monkeypatch.setenv("METRICS_RING_BUFFER_MAXLEN_OR_UNBOUNDED", "0")
    monkeypatch.delenv("METRICS_CUMULATIVE_SERIES_MAX_PER_METRIC", raising=False)
    monkeypatch.setattr(metrics_manager, "_metrics_registry", None)
    reg = metrics_manager.get_metrics_registry()
    pols = {"p": {"requests": {"rpm": 1}, "tokens": {"per_min": 1}, "scopes": ["global", "user"]}}
    rg = MemoryResourceGovernor(policies=pols, time_source=lambda: 0.0)

    e = "user:card"
    # Allow one request
    d1, h1 = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}}, tags={"policy_id": "p"}))
    assert d1.allowed and h1
    # Deny next request
    d2, _ = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}}, tags={"policy_id": "p"}))
    assert not d2.allowed
    # Refund path via tokens: reserve then commit fewer
    d3, h3 = await rg.reserve(RGRequest(entity=e, categories={"tokens": {"units": 1}}, tags={"policy_id": "p"}))
    assert d3.allowed and h3
    await rg.commit(h3, actuals={"tokens": 0})

    # A shared ring can already be full, masking new events or retaining unrelated labels.
    for name, expected in (("rg_decisions_total", 3), ("rg_denials_total", 1), ("rg_refunds_total", 1)):
        stats = reg.get_metric_stats(name)
        assert stats["count"] == expected
        assert stats["sum"] == expected
        assert reg.get_cumulative_counter_total(name) == expected
        assert all("entity" not in event.labels for event in reg.values[name])
    assert reg.get_metric_stats("rg_decisions_total", {"result": "allow"})["count"] == 2
    assert reg.get_metric_stats("rg_decisions_total", {"result": "deny"})["count"] == 1
