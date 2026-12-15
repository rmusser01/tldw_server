"""Unified RAG diagnostics using real telemetry backends and an offline provider."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints import rag_health
from tldw_Server_API.app.core.exceptions import ChatAPIError
from tldw_Server_API.app.core.RAG.rag_service import (
    metrics_collector,
    observability,
    performance_monitor,
    profiles,
    quick_wins,
)
from tldw_Server_API.app.core.RAG.rag_service import (
    unified_pipeline as up,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class _Provider:
    """Report the resolved provider and model, including for requests with no model override."""

    def __init__(self, **kwargs: Any) -> None:
        self.provider = "anthropic"
        self.model = "claude-haiku-4.5"

    async def generate(self, query: str, **kwargs: Any) -> dict[str, str]:
        await asyncio.sleep(0)
        if query == "refused":
            raise ChatAPIError("private provider details")
        if query == "failed":
            raise RuntimeError("private provider details")
        return {"provider": self.provider, "model": self.model, "answer": f"Answer for {query}"}


@pytest.fixture
def backends(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Isolate the process-wide diagnostics, including the collector the health API reads."""
    doc = Document(id="d1", content="Research evidence", metadata={}, source=DataSource.MEDIA_DB, score=0.9)
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[doc]))
    monkeypatch.setattr(up, "MultiDatabaseRetriever", lambda *args, **kwargs: retriever)
    monkeypatch.setattr(up, "AnswerGenerator", _Provider)
    monkeypatch.setattr(quick_wins.tiktoken, "encoding_for_model", lambda _: SimpleNamespace(encode=str.split))
    monkeypatch.setattr(quick_wins, "_cost_tracker", quick_wins.CostTracker())
    monkeypatch.setattr(observability, "OTEL_AVAILABLE", False)
    obs = observability.ObservabilitySystem(enable_monitoring=False, enable_alerting=False)
    monkeypatch.setattr(observability, "_observability", obs)
    monitor = performance_monitor.PerformanceMonitor(enable_resource_monitoring=False)
    monkeypatch.setattr(performance_monitor, "_global_monitor", monitor)
    collector = metrics_collector.MetricsCollector(window_size=2)
    monkeypatch.setattr(metrics_collector, "_metrics_collector", collector)
    return SimpleNamespace(cost=quick_wins.get_cost_tracker(), tracer=obs.tracer, monitor=monitor, collector=collector)


async def _search(query: str, **options: Any) -> Any:
    """Use the public kwargs entry point and only local retrieval/generation."""
    kwargs = {
        "enable_cache": False,
        "enable_reranking": False,
        "enable_resilience": False,
        "enable_generation": True,
        "fallback_on_error": True,
        "search_mode": "fts",
        **options,
    }
    return await up.unified_rag_pipeline(query=query, **kwargs)


_FLAGS = ("track_cost", "enable_observability", "enable_performance_analysis", "enable_monitoring")


def _research_flags() -> dict[str, bool]:
    """Use the research profile's diagnostics without unrelated external services."""
    profile = profiles.get_profile_kwargs("research")
    return {name: profile[name] for name in _FLAGS}


@pytest.mark.parametrize("flag", [*_FLAGS, "research"])
async def test_diagnostics_preserve_answer_and_record_once(backends: SimpleNamespace, flag: str) -> None:
    """Diagnostics work alone and together, including their serialized metadata."""
    flags = _research_flags() if flag == "research" else {flag: True}
    result = await _search("the question", trace_id="trace-1", **flags)
    assert result.generated_answer == "Answer for the question"
    assert result.documents[0]["id"] == "d1"
    assert result.errors == []
    metadata = json.loads(result.model_dump_json())["metadata"]
    assert "telemetry_errors" not in metadata
    assert len(backends.cost.costs) == int(flags.get("track_cost", False))
    if flags.get("track_cost"):
        cost = backends.cost.costs[0]
        assert (cost.provider, cost.model) == ("anthropic", "claude-haiku-4.5")
        assert metadata["estimated_cost"] == pytest.approx((2 * 0.001 + 4 * 0.005) / 1000)
        assert metadata["cost"] == {"total": cost.total_cost, "input_tokens": 2, "output_tokens": 4}
    assert len(backends.tracer.completed_spans) == int(flags.get("enable_observability", False))
    if flags.get("enable_observability"):
        assert metadata["trace_id"] == "trace-1"
        (span,) = backends.tracer.get_trace("trace-1")
        assert span.span_id == metadata["span_id"]
        assert span.operation == "unified_rag_pipeline"
        assert span.status == "ok"
        assert span.end_time is not None
        assert not backends.tracer.active_spans
    assert backends.monitor.total_queries == int(flags.get("enable_performance_analysis", False))
    if flags.get("enable_performance_analysis"):
        summary = metadata["performance_analysis"]
        assert summary["total_queries"] == 1
        assert summary["avg_query_time"] == result.total_time
    assert len(backends.collector.query_metrics) == int(flags.get("enable_monitoring", False))


async def test_concurrent_searches_publish_distinct_bounded_metrics(backends: SimpleNamespace) -> None:
    """Both active searches reach health metrics, without counting the unmonitored one."""
    collector = backends.collector
    other = collector.start_query("independent collector client", "other")
    one, two = await asyncio.gather(_search("first", **_research_flags()), _search("second", **_research_flags()))
    await _search("unmonitored")
    summary = await rag_health.get_metrics_summary()
    assert summary["last_hour"]["query_count"] == 2
    assert summary["current"]["recent_queries"] == 2
    assert summary["current"]["counters"]["queries.completed"] == 2
    assert summary["last_hour"]["avg_duration"] == pytest.approx((one.total_time + two.total_time) / 2)
    assert collector.current_query is other
    assert len({record.query_id for record in collector.query_metrics}) == 2
    assert {record.query for record in collector.query_metrics} == {"first", "second"}
    assert {cost.metadata["query_id"] for cost in backends.cost.costs} == {
        record.query_id for record in collector.query_metrics
    }
    assert one.metadata["trace_id"] != two.metadata["trace_id"]
    assert all(span.parent_span_id is None for span in backends.tracer.completed_spans)
    await _search("third", enable_monitoring=True)
    assert len(collector.query_metrics) == 2
    assert collector.query_metrics[-1].query == "third"
    assert len(collector.timers["query.total_duration"]) == 2


@pytest.mark.parametrize("query", ["refused", "failed"])
async def test_provider_failure_attribution(backends: SimpleNamespace, query: str) -> None:
    """Both propagated and handled provider errors count once and retain their original behavior."""
    await _search("success", **_research_flags())
    if query == "refused":
        with pytest.raises(ChatAPIError):
            await _search(query, **_research_flags())
    else:
        result = await _search(query, **_research_flags())
        assert "answer_generation_failed" in result.errors
    summary = await rag_health.get_metrics_summary()
    assert summary["last_hour"]["query_count"] == 2
    assert summary["last_hour"]["error_rate"] == 0.5
    success, failed = backends.collector.query_metrics
    assert not success.errors
    assert failed.query == query
    assert len(failed.errors) == 1
    assert "private" not in str(failed.errors)
    assert failed.total_duration > 0
    assert backends.monitor.total_errors == 1
    assert len(backends.cost.costs) == 1
    assert [span.status for span in backends.tracer.completed_spans] == ["ok", "error"]


@pytest.mark.parametrize(
    ("backend", "method"),
    [
        ("cost", "track_cost"),
        ("tracer", "start_span"),
        ("tracer", "end_span"),
        ("monitor", "record_query"),
        ("collector", "end_query"),
    ],
)
async def test_telemetry_failure_isolated(
    backends: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, backend: str, method: str
) -> None:
    """Diagnostics can fail independently and never expose exception details in the response."""

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("private telemetry details")

    monkeypatch.setattr(getattr(backends, backend), method, fail)
    result = await _search("question", **_research_flags())
    assert result.generated_answer == "Answer for question"
    assert result.documents[0]["id"] == "d1"
    assert not result.errors
    assert result.metadata["telemetry_errors"] == [backend]
    assert "private" not in result.model_dump_json()
    if backend != "collector":
        assert len(backends.collector.query_metrics) == 1
    if backend != "monitor":
        assert backends.monitor.total_queries == 1


async def test_telemetry_errors_preserve_both_startup_and_cost_failures(
    backends: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata merge after generation must not overwrite earlier telemetry errors."""

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("private telemetry details")

    monkeypatch.setattr(backends.tracer, "start_span", fail)
    monkeypatch.setattr(backends.cost, "track_cost", fail)
    result = await _search("question", **_research_flags())
    assert result.generated_answer == "Answer for question"
    assert not result.errors
    assert result.metadata["telemetry_errors"] == ["tracer", "cost"]


@pytest.mark.parametrize("options", [{"enable_generation": False}, {"strict_extractive": True}])
async def test_no_provider_no_cost(backends: SimpleNamespace, options: dict[str, bool]) -> None:
    """Retrieval and local extraction have no paid generation to estimate."""
    result = await _search("question", track_cost=True, **options)
    assert result.documents
    assert not backends.cost.costs
    assert "estimated_cost" not in result.metadata


async def test_research_profile_tracks_selected_synthesis_once(
    backends: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the full profile with other retrieval and verification providers turned off."""
    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl

    monkeypatch.setattr(sgl, "analyze", lambda **kwargs: "Critique")
    options = profiles.get_profile_kwargs("research")
    for key, value in options.items():
        if value is True and key not in (*_FLAGS, "enable_generation", "enable_multi_turn_synthesis"):
            options[key] = False
    options["search_mode"] = "fts"
    result = await _search("question", **options)
    assert result.generated_answer == "Answer for question"
    assert result.metadata["synthesis"]["aborted"] is False
    assert len(backends.cost.costs) == 1
    assert len(backends.tracer.completed_spans) == 1
    assert len(backends.collector.query_metrics) == 1
    assert backends.monitor.total_queries == 1


async def test_adaptive_rerun_belongs_to_outer_search(
    backends: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An internal verification pass must not appear as a second user query."""
    low_confidence = SimpleNamespace(
        unsupported_ratio=1.0, total_claims=1, unsupported_count=1, fixed=False, reason="low_confidence"
    )
    verifier = SimpleNamespace(verify_and_maybe_fix=AsyncMock(return_value=low_confidence))
    monkeypatch.setattr(up, "PostGenerationVerifier", lambda **kwargs: verifier)
    monkeypatch.setattr(up, "multi_strategy_expansion", AsyncMock(return_value=["question"]))
    result = await _search(
        "question",
        enable_post_verification=True,
        adaptive_rerun_on_low_confidence=True,
        **_research_flags(),
    )
    assert result.metadata["adaptive_rerun"]["performed"] is True
    assert len(backends.collector.query_metrics) == 1
    assert len(backends.tracer.completed_spans) == 1
    assert backends.monitor.total_queries == 1
    assert len(backends.cost.costs) == 1


async def test_metrics_setup_failure_is_optional(backends: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating a metrics record should be as optional as publishing one."""

    def fail(**kwargs: Any) -> None:
        raise ValueError("private details")

    monkeypatch.setattr(up, "QueryMetrics", fail)
    result = await _search("question", **_research_flags())
    assert result.generated_answer == "Answer for question"
    assert result.metadata["telemetry_errors"] == ["collector"]
    assert not backends.collector.query_metrics
    assert backends.monitor.total_queries == 1
