"""Optional diagnostics for one unified RAG run."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

if TYPE_CHECKING:
    from ..observability import Tracer, TraceSpan
    from .run_state import PipelineState


@contextmanager
def _optional(state: PipelineState, component: str) -> Iterator[None]:
    """Report a failed diagnostic separately from query errors, without provider details."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - each optional sink must fail independently
        up.logger.warning("RAG {} unavailable ({})", component, type(exc).__name__)
        previous = state.result.metadata.get("telemetry_errors")
        state.result.metadata["telemetry_errors"] = [
            *(previous if isinstance(previous, list) else []),
            component,
        ]


async def record_generation_cost(state: PipelineState, payload: Any) -> None:
    """Estimate the selected model answer before verification can replace it with a decline."""
    if not state.rcfg.observability.track_cost or state.rcfg.verification._adaptive_rerun:
        return
    with _optional(state, "cost"):
        info = payload if isinstance(payload, dict) else {}
        response = info.get("answer") if isinstance(payload, dict) else payload
        generation = {
            "provider": info.get("provider")
            or getattr(state.generator, "provider", None)
            or state.rcfg.generation.generation_provider
            or "unknown",
            "model": info.get("model")
            or getattr(state.generator, "model", None)
            or state.rcfg.generation.generation_model
            or "unknown",
        }
        context = SimpleNamespace(
            config={"cost_tracking": {"enabled": True}},
            query=state.query,
            response=response or "",
            metadata={
                "generation": generation,
                "query_id": state.metrics.query_id if state.metrics else None,
            },
        )
        tracked = await up.track_llm_cost(context)
        cost = tracked.metadata["cost"]
        state.result.metadata["estimated_cost"] = float(cost["total"])
        state.result.metadata["cost"] = cost


def start_diagnostics(state: PipelineState) -> tuple[Tracer, TraceSpan] | None:
    """Allocate request-local records. An adaptive retry belongs to its outer query."""
    state.metrics = None
    if state.rcfg.verification._adaptive_rerun:
        return None

    if state.rcfg.observability.enable_monitoring:
        with _optional(state, "collector"):
            state.metrics = up.QueryMetrics(
                query_id=str(uuid.uuid4()),
                query=state.query[:100],
                timestamp=state.start_time,
                total_duration=0.0,
            )

    if state.rcfg.observability.enable_observability:
        with _optional(state, "tracer"):
            tracer = up.get_observability().tracer
            span = tracer.start_span(
                "unified_rag_pipeline",
                trace_id=state.rcfg.observability.trace_id or str(uuid.uuid4()),
            )
            state.result.metadata.update(trace_id=span.trace_id, span_id=span.span_id)
            return tracer, span
    return None


def finish_diagnostics(state: PipelineState, trace: tuple[Tracer, TraceSpan] | None, failure: str | None) -> None:
    """Publish one completed request to each enabled backend, including failed requests."""
    if state.rcfg.verification._adaptive_rerun:
        return
    result = state.result
    if result.errors and not failure:
        failure = "answer_generation_failed" if "answer_generation_failed" in result.errors else "pipeline_failed"
    if trace:
        with _optional(state, "tracer"):
            tracer, span = trace
            span.status = "error" if failure else "ok"
            span.attributes.update(document_count=len(result.documents), cache_hit=result.cache_hit)
            tracer.end_span(span)

    if state.rcfg.observability.enable_performance_analysis:
        with _optional(state, "monitor"):
            monitor = up.get_monitor()
            monitor.record_query(
                query=state.query,
                total_duration=result.total_time,
                component_timings={key: value for key, value in result.timings.items() if key != "total"},
                cache_hit=result.cache_hit,
                error=failure,
            )
            result.metadata["performance_analysis"] = monitor.get_summary_stats()

    if state.metrics:
        with _optional(state, "collector"):
            metrics = state.metrics
            metrics.total_duration = result.total_time
            metrics.cache_hit = result.cache_hit
            metrics.documents_retrieved = len(result.documents)
            if failure:
                metrics.errors.append({"component": "unified_rag_pipeline", "error": failure})
            # The singleton's current_query can belong to a different in-flight client.
            up.get_metrics_collector().end_query(metrics)
