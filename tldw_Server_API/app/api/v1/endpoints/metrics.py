# metrics.py
# Metrics endpoint for Prometheus and health monitoring

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from loguru import logger

import tldw_Server_API.app.core.Chat.chat_metrics as chat_metrics
import tldw_Server_API.app.core.Metrics.metrics_manager as _metrics_manager
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequirePermission, RequireRole
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_LOGS
from tldw_Server_API.app.core.Chat.chat_metrics import get_chat_metrics

try:
    from redis.exceptions import RedisError
except ImportError:  # pragma: no cover - redis is an optional deployment dependency
    RedisError = None


async def _set_no_store_header(response: Response) -> None:
    """Prevent caching for dictionary-based diagnostic responses."""
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(
    tags=["metrics"],
    dependencies=[
        Depends(RequirePermission(SYSTEM_LOGS)),
        Depends(_set_no_store_header),
    ],
)

_METRICS_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    ImportError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
if RedisError is not None:
    _METRICS_NONCRITICAL_EXCEPTIONS = (*_METRICS_NONCRITICAL_EXCEPTIONS, RedisError)

_PROMETHEUS_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}
_STAGE_FLAG_REFRESH_INTERVAL_SECONDS = 5.0
_STAGE_FLAG_REFRESH_TIMEOUT_SECONDS = 0.5
_STAGE_FLAG_RETRY_SECONDS = 1.0
_embeddings_worker_metrics_registered = False
# Canonical list of embedding pipeline stages; kept in sync with the
# embeddings module so new stages are picked up automatically.
_EMBEDDING_STAGES = ("chunking", "embedding", "storage", "content")
_STAGE_FLAGS = tuple((stage, flag) for stage in _EMBEDDING_STAGES for flag in ("paused", "drain"))


def _ensure_embeddings_worker_metrics_registered() -> None:
    """Register embeddings worker histograms needed by the public metrics contract."""
    global _embeddings_worker_metrics_registered  # noqa: PLW0603
    if _embeddings_worker_metrics_registered:
        return
    try:
        import tldw_Server_API.app.core.Embeddings.workers.base_worker  # noqa: F401
    except _METRICS_NONCRITICAL_EXCEPTIONS:
        logger.debug("metrics: embeddings worker metrics unavailable for import")
        return
    _embeddings_worker_metrics_registered = True


@dataclass
class _StageFlagRefresh:
    """Keep the per-worker refresh schedule and its clock together."""

    clock: Callable[[], float] = time.monotonic
    timeout: float = _STAGE_FLAG_REFRESH_TIMEOUT_SECONDS
    next_refresh: float = 0.0

    async def _refresh(self) -> None:
        """Publish a complete stage snapshot or leave the previous values intact."""
        now = self.clock()
        if now < self.next_refresh:
            return
        # Suppress concurrent refreshes before the first await. Only success earns the full interval.
        self.next_refresh = now + _STAGE_FLAG_RETRY_SECONDS
        client = None
        try:
            import tldw_Server_API.app.api.v1.utils.embeddings_requests as _emb

            # Reserve part of the outer scrape deadline for client cleanup on a slow read.
            async with asyncio.timeout(self.timeout * 0.9):
                client = await _emb._get_redis_client()
                values = await client.mget([f"embeddings:stage:{stage}:{flag}" for stage, flag in _STAGE_FLAGS])
            if not isinstance(values, (list, tuple)) or len(values) != len(_STAGE_FLAGS):
                raise ValueError("Incomplete embedding stage snapshot")

            states = []
            for value in values:
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                states.append(float(str(value).lower() in ("1", "true", "yes")))
            # No intervening await while publishing the validated snapshot.
            for (stage, flag), state in zip(_STAGE_FLAGS, states, strict=True):
                _emb.embedding_stage_flag.labels(stage=stage, flag=flag).set(state)
            self.next_refresh = self.clock() + _STAGE_FLAG_REFRESH_INTERVAL_SECONDS
        except _METRICS_NONCRITICAL_EXCEPTIONS:
            logger.debug("metrics: failed to refresh stage gauges")
        finally:
            if client is not None:
                try:
                    await client.close()
                except _METRICS_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics: failed to close redis client")

    async def __call__(self) -> None:
        """Timeout-guarded wrapper so Redis I/O never stalls Prometheus scrapes."""
        try:
            await asyncio.wait_for(
                self._refresh(),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            logger.debug("metrics: stage flag refresh timed out")
        except _METRICS_NONCRITICAL_EXCEPTIONS:
            logger.debug("metrics: stage flag refresh skipped (error)")


_refresh_embeddings_stage_flags = _StageFlagRefresh()


async def build_prometheus_metrics_response(*, stage_refresh: _StageFlagRefresh | None = None) -> Response:
    """Build the canonical text-format metrics response used by all surface routes."""
    registry = _metrics_manager.get_metrics_registry()
    _ensure_embeddings_worker_metrics_registered()
    await (stage_refresh or _refresh_embeddings_stage_flags)()
    prometheus_text = registry.export_prometheus_format() or ""
    try:
        from prometheus_client import REGISTRY as PC_REGISTRY
        from prometheus_client import generate_latest as pc_generate_latest

        prometheus_text = (prometheus_text + "\n" + pc_generate_latest(PC_REGISTRY).decode("utf-8")).strip() + "\n"
    except _METRICS_NONCRITICAL_EXCEPTIONS:
        logger.debug("metrics: failed to augment with prometheus_client registry")

    return Response(
        content=prometheus_text,
        media_type="text/plain; version=0.0.4",
        headers=_PROMETHEUS_HEADERS,
    )


# Note: Avoid path conflict with the JSON metrics in main.py (`/api/v1/metrics`).
# Expose text format under `/api/v1/metrics/text`.
@router.get(
    "/metrics/text",
    summary="Get metrics in Prometheus text format",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Prometheus text-format metrics",
            "content": {"text/plain; version=0.0.4": {}},
        },
    },
)
async def get_prometheus_metrics() -> Response:
    """
    Export all metrics in Prometheus text format.

    This endpoint provides metrics for monitoring the application's performance,
    including:
    - Request rates and latencies
    - LLM API usage and costs
    - Database operations
    - Chat-specific metrics
    - System resource usage

    The format is compatible with Prometheus scrapers.
    """
    return await build_prometheus_metrics_response()


@router.get("/metrics/json", summary="Get metrics in JSON format", response_model=dict[str, Any])
async def get_json_metrics() -> dict[str, Any]:
    """
    Get all metrics in JSON format.

    This provides a more detailed view of metrics with statistics,
    useful for debugging and custom monitoring solutions.
    """
    try:
        registry = _metrics_manager.get_metrics_registry()
        chat_metrics = get_chat_metrics()

        all_metrics = registry.get_all_metrics()
        active_operations = chat_metrics.get_active_metrics()

        return {
            "metrics": all_metrics,
            "active_operations": active_operations,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
    except _METRICS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error getting metrics")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to retrieve metrics"
        ) from e


@router.get("/metrics/health", summary="Health check with metrics", response_model=dict[str, Any])
async def health_check_with_metrics() -> dict[str, Any]:
    """
    Health check endpoint with basic metrics.

    Returns the health status of the application along with
    key operational metrics.
    """
    try:
        chat_metrics = get_chat_metrics()
        active = chat_metrics.get_active_metrics()

        # Determine health status based on active operations
        status = "healthy"
        # Check higher threshold first so we can actually reach "unhealthy"
        if active["active_requests"] > 200:
            status = "unhealthy"
        elif active["active_requests"] > 100:
            status = "degraded"

        return {
            "status": status,
            "active_requests": active["active_requests"],
            "active_streams": active["active_streams"],
            "active_transactions": active["active_transactions"],
            "message": "Service is operational",
        }
    except _METRICS_NONCRITICAL_EXCEPTIONS:
        logger.error("Metrics Health check failed")
        return {
            "status": "unhealthy",
            "message": "Metrics Health check failed: ERROR - SEE LOGS",
            "active_requests": -1,
            "active_streams": -1,
            "active_transactions": -1,
        }


@router.get("/metrics/chat", summary="Get chat-specific metrics", response_model=dict[str, Any])
async def get_chat_metrics_endpoint() -> dict[str, Any]:
    """
    Get detailed chat-specific metrics.

    Counter count, sum and cumulative_total cover this process since startup
    or the last metrics reset. Histogram count and sum cover the last 256
    observations. For every series, window_count, window_sum, window_p95
    (nearest rank) and all other distribution statistics use that same window.
    """
    try:
        collector = get_chat_metrics()
        chat_stats = chat_metrics.get_endpoint_metrics_snapshot()

        active = collector.get_active_metrics()

        return {
            "active_operations": active,
            "metrics": chat_stats,
            "token_costs": collector.token_costs,  # Model pricing info
        }
    except _METRICS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error getting chat metrics")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to retrieve chat metrics"
        ) from e


@router.post(
    "/metrics/reset",
    summary="Reset registry metrics (admin only)",
    response_model=dict[str, str],
    dependencies=[Depends(RequireRole("admin"))],
)
async def reset_metrics() -> dict[str, str]:
    """
    Reset registry-backed runtime data and replay persistent metric definitions.

    WARNING: This clears in-process registry aggregates and recreates
    persistent registry definitions. It also clears the process-local chat
    counters and sample windows. It does not reset
    Prometheus client metrics or OpenTelemetry exporters.
    This endpoint should be protected with admin authentication in production.
    """
    try:
        # Reinitialize metrics
        registry = _metrics_manager.get_metrics_registry()
        collector = get_chat_metrics()

        # Clear values
        registry.reset()

        # Reset active counters
        collector.reset_active_metrics()
        chat_metrics.reset_endpoint_metrics_snapshot()

        logger.info("Metrics reset by admin")

        return {"status": "success", "message": "Registry metrics have been reset"}
    except _METRICS_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Error resetting metrics")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to reset metrics") from e
