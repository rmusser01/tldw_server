"""Process-local execution summaries for public unified RAG batches."""

from __future__ import annotations

import asyncio
import inspect
import os
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from tldw_Server_API.app.core.Utils.app_services import app_services

from .batch_processing import BatchStatus

_HISTORY_LIMIT = 20


@dataclass
class _Attempt:
    """Only counters and execution identity may survive a request."""

    id: str
    total_queries: int
    resumed: bool
    created_at: float = field(default_factory=time.time)
    status: BatchStatus = BatchStatus.RUNNING
    completed_queries: int = 0
    successful: int = 0

    def snapshot(self) -> dict[str, Any]:
        """Use the existing percentage progress and fractional success-rate scales."""
        return {
            "id": self.id,
            "resumed": self.resumed,
            "status": self.status.value,
            "progress": 100 * self.completed_queries / self.total_queries if self.total_queries else 0.0,
            "total_queries": self.total_queries,
            "completed_queries": self.completed_queries,
            "success_rate": self.successful / self.completed_queries if self.completed_queries else 0.0,
            "created_at": self.created_at,
        }


def _successful(result: Any) -> bool:
    """Interpret the unified pipeline's per-query outcome without retaining its contents."""
    if result is None or isinstance(result, BaseException):
        return False
    if isinstance(result, dict):
        return not (result.get("error") or result.get("errors"))
    return not getattr(result, "errors", None)


class BatchActivity:
    """Track all in-flight work and only the last 20 finished attempts in this worker."""

    def __init__(self) -> None:
        self.worker_id = uuid.uuid4().hex
        self._lock = Lock()
        self._active: dict[str, _Attempt] = {}
        self._history: deque[_Attempt] = deque(maxlen=_HISTORY_LIMIT)
        self._finished = 0
        self._succeeded = 0

    def get_statistics(self) -> dict[str, Any]:
        """Health only needs counts and the process-wide success rate."""
        with self._lock:
            return {
                "worker_id": self.worker_id,
                "active_jobs": len(self._active),
                "job_success_rate": self._succeeded / self._finished if self._finished else 0.0,
            }

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent view without exposing raw inputs, results or checkpoint IDs."""
        with self._lock:
            recent = sorted(
                [*self._active.values(), *self._history],
                key=lambda job: job.created_at,
                reverse=True,
            )
            return {
                "scope": "process",
                "worker_id": self.worker_id,
                "active_jobs": list(self._active),
                "total_jobs": self._finished + len(self._active),
                "jobs": [job.snapshot() for job in recent[:_HISTORY_LIMIT]],
            }

    async def run(
        self,
        pipeline: Callable[..., Awaitable[list[Any]]],
        *,
        job_id: str,
        queries: list[str],
        on_query_done: Callable[..., Any] | None,
        **kwargs: Any,
    ) -> list[Any]:
        """Observe original query indices and forward every checkpoint callback unchanged."""
        attempt = _Attempt(job_id, len(queries), resumed=kwargs.get("query_indices") is not None)
        with self._lock:
            self._active[job_id] = attempt
        seen: set[int] = set()

        async def record(index: int, query: str, result: Any, error: BaseException | None) -> None:
            if index not in seen:
                seen.add(index)
                with self._lock:
                    attempt.completed_queries += 1
                    attempt.successful += int(error is None and _successful(result))
            if on_query_done is not None:
                pending = on_query_done(index, query, result, error)
                if inspect.isawaitable(pending):
                    await pending

        status = BatchStatus.FAILED
        try:
            results = await pipeline(queries=queries, on_query_done=record, **kwargs)
            # The returned list is authoritative even if an executor omitted callbacks.
            successes = sum(_successful(result) for result in results)
            if successes == len(queries):
                status = BatchStatus.COMPLETED
            elif successes:
                status = BatchStatus.PARTIAL
            with self._lock:
                attempt.completed_queries = len(results)
                attempt.successful = successes
            return results
        except asyncio.CancelledError:
            status = BatchStatus.CANCELLED
            raise
        finally:
            with self._lock:
                attempt.status = status
                self._active.pop(job_id)
                self._history.append(attempt)
                self._finished += 1
                self._succeeded += int(status == BatchStatus.COMPLETED)


def _reset_worker() -> None:
    """A prefork server must not inherit the parent's lock, history or worker ID."""
    services = app_services()
    services.rag_batch_lock = Lock()
    services.rag_batch_activity = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_worker)


def get_batch_activity() -> BatchActivity:
    """Use one live registry for both submission and management routes in a worker."""
    services = app_services()
    with services.rag_batch_lock:
        if services.rag_batch_activity is None:
            services.rag_batch_activity = BatchActivity()
        return services.rag_batch_activity


async def run_observed_batch(
    pipeline: Callable[..., Awaitable[list[Any]]],
    *,
    on_started: Callable[[str], None],
    **kwargs: Any,
) -> list[Any]:
    """Expose a new execution ID before awaiting a batch that may fail."""
    job_id = uuid.uuid4().hex
    on_started(job_id)
    return await get_batch_activity().run(pipeline, job_id=job_id, **kwargs)
