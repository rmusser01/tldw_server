"""Incremental, original-index progress for both fresh and resumed RAG requests."""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

from .checkpoint import CheckpointData, CheckpointManager
from .streaming_executor import classify_rag_provider_error

_CHECKPOINT_QUERY_FAILURE = "batch_query_failed"


def _checkpoint_error_codes(
    *,
    error: BaseException | None = None,
    result: Any = None,
) -> list[str]:
    """Return bounded error codes for persisted checkpoint results."""
    raw_errors: list[Any]
    if error is None and isinstance(result, BaseException):
        error = result
    if error is not None:
        # Cancellation interrupts the attempt, so the original index remains resumable.
        if not isinstance(error, Exception):
            raise error
        raw_errors = [error]
    else:
        errors = result.get("errors") if isinstance(result, dict) else getattr(result, "errors", None)
        raw_errors = list(errors or [])

    codes: list[str] = []
    for raw_error in raw_errors:
        classified = classify_rag_provider_error(raw_error) if isinstance(raw_error, BaseException) else None
        code = classified[0] if classified is not None else _CHECKPOINT_QUERY_FAILURE
        if code not in codes:
            codes.append(code)
    return codes


def _record(index: int, query: str, result: Any, error: BaseException | None) -> dict[str, Any]:
    errors = _checkpoint_error_codes(error=error, result=result)
    item = {"query_index": index, "query": query, "status": "error" if errors else "ok"}
    if errors:
        item["errors"] = errors
    return item


class BatchProgress:
    """Own checkpoint writes through cancellation, while the batch execution lock is held."""

    def __init__(self, manager: CheckpointManager, checkpoint: CheckpointData) -> None:
        self.manager = manager
        self.checkpoint = checkpoint
        self.saved = {row["query_index"] for row in checkpoint.results}
        self.pending: dict[int, dict[str, Any]] = {}

    async def record(self, query_index: int, query_text: str, result: Any, error: BaseException | None) -> None:
        """The pipeline reports original indices even when duplicate queries share a result."""
        if query_index in self.saved:
            return
        record = self.pending.setdefault(query_index, _record(query_index, query_text, result, error))
        try:
            await await_owned_worker(asyncio.to_thread(self.manager.save_progress, self.checkpoint, record))
        except (OSError, RuntimeError, ValueError):
            logger.warning("RAG checkpoint progress write deferred until batch finalization")
        else:
            self.saved.add(query_index)
            self.pending.pop(query_index, None)

    async def finish(self, indices: list[int], results: list[Any]) -> int:
        """Fill missing callbacks and count the committed failures for this request."""
        queries = self.checkpoint.config["queries"]
        for index, result in zip(indices, results, strict=False):
            if index not in self.saved and index not in self.pending:
                self.pending[index] = _record(index, queries[index], result, None)
        if self.pending:
            await await_owned_worker(
                asyncio.to_thread(self.manager.save_batch_progress, self.checkpoint, list(self.pending.values()))
            )
        final = await asyncio.to_thread(self.manager.load_by_id, self.checkpoint.checkpoint_id)
        states = {entry["query_index"]: entry["status"] for entry in final.results}
        if not states.keys() >= set(indices):
            raise RuntimeError("Incomplete RAG checkpoint results")
        return sum(states[index] == "error" for index in indices)
