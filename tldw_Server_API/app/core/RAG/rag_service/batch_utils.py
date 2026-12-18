"""Batch execution utilities with semaphore-based rate limiting.

Provides reusable patterns for running batch operations concurrently
with configurable concurrency limits, cancel-on-error support, and
ordered result collection.

Key patterns:
- ``run_batch``: Execute async callables with semaphore-based concurrency
- Cancel event for fail_fast early termination

Ported from RAGnarok-AI's concurrent evaluation pattern, adapted for tldw_server2.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from loguru import logger

T = TypeVar("T")


@dataclass
class BatchResult:
    """Result of a batch operation.

    Attributes:
        results: Successfully completed results (in original order if indexed).
        results_by_index: Mapping of original index to result for successful items.
        errors: List of (index, exception) tuples for failed items.
        total: Total items attempted.
        completed: Number successfully completed.
        cancelled: Whether the batch was cancelled early.
    """

    results: list[Any] = field(default_factory=list)
    results_by_index: dict[int, Any] = field(default_factory=dict)
    errors: list[tuple[int, Exception]] = field(default_factory=list)
    total: int = 0
    completed: int = 0
    cancelled: bool = False

    @property
    def success_rate(self) -> float:
        """Fraction of items that completed successfully."""
        return self.completed / self.total if self.total > 0 else 0.0

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    def ordered_results_with_errors(self, default: Any = None) -> list[Any]:
        """Return results in original order with errors slotted in.

        For each index 0..total-1, returns the successful result if
        available, the Exception if the item failed, or *default* if
        the item was skipped (e.g. due to cancellation).
        """
        err_map = dict(self.errors)
        out: list[Any] = []
        if self.results_by_index:
            for idx in range(self.total):
                if idx in err_map:
                    out.append(err_map[idx])
                elif idx in self.results_by_index:
                    out.append(self.results_by_index[idx])
                else:
                    out.append(default)
            return out

        success_iter = iter(self.results)
        for idx in range(self.total):
            if idx in err_map:
                out.append(err_map[idx])
            else:
                out.append(next(success_iter, default))
        return out


async def run_batch(
    items: list[Any],
    func: Callable[[Any], Awaitable[T]],
    max_concurrency: int = 5,
    fail_fast: bool = False,
    on_progress: Callable[[int, int], Any] | None = None,
) -> BatchResult:
    """Execute an async function over a batch of items with concurrency control.

    Args:
        items: List of items to process.
        func: Async function to apply to each item.
        max_concurrency: Maximum concurrent tasks. Defaults to 5.
        fail_fast: If True, cancel remaining tasks on first error.
        on_progress: Optional callback(completed, total) after each success.
            Notification failures are logged and do not affect the batch.

    Returns:
        BatchResult with ordered results and any errors.

    Example::

        async def embed_doc(doc):
            return await embedding_model.embed(doc.content)

        result = await run_batch(
            items=documents,
            func=embed_doc,
            max_concurrency=10,
            fail_fast=False,
        )
        print(f"Embedded {result.completed}/{result.total} documents")
    """
    async def process(_index: int, item: Any) -> T:
        return await func(item)

    return await run_batch_indexed(items, process, max_concurrency, fail_fast, on_progress)


async def run_batch_indexed(
    items: list[Any],
    func: Callable[[int, Any], Awaitable[T]],
    max_concurrency: int = 5,
    fail_fast: bool = False,
    on_progress: Callable[[int, int], Any] | None = None,
) -> BatchResult:
    """Run a batch with the original zero-based index passed to each worker.

    A work failure can stop queued items. Already-running items finish normally.
    Progress is observational and runs only after a successful result is stored.
    """
    total = len(items)
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    cancelled = False
    results: dict[int, T] = {}
    errors: list[tuple[int, Exception]] = []

    async def process_item(index: int, item: Any) -> None:
        nonlocal cancelled
        async with semaphore:
            if cancelled:
                return
            try:
                value = await func(index, item)
            except Exception as exc:
                errors.append((index, exc))
                if fail_fast:
                    cancelled = True
                    logger.warning(f"Batch item {index} failed (fail_fast=True), cancelling remaining")
                else:
                    logger.warning(f"Batch item {index} failed")
                return

            # No suspension between storing a success and taking its progress count.
            results[index] = value
            if on_progress is not None:
                try:
                    notification = on_progress(len(results), total)
                    if inspect.isawaitable(notification):
                        await notification
                except Exception:  # noqa: BLE001 - a failed observer cannot invalidate completed work
                    logger.warning("Batch progress notification failed for item {}", index)

    await asyncio.gather(
        *(process_item(index, item) for index, item in enumerate(items)),
        return_exceptions=True,
    )
    return BatchResult(
        results=[results[i] for i in range(total) if i in results],
        results_by_index=results,
        errors=errors,
        total=total,
        completed=len(results),
        cancelled=cancelled,
    )
