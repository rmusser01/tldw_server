"""Meter completed checkpoint work by original query index, even on interrupted batches."""

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

from .transport import log_rag_queries_for_org_context


async def run_metered_batch(
    pipeline: Callable[..., Awaitable[list[Any]]],
    request: Any,
    user: Any,
    checkpoint_id: str | None,
    *,
    queries: list[str],
    on_query_done: Callable[..., Awaitable[None]] | None,
    **kwargs: Any,
) -> list[Any]:
    """Settle work before publishing progress. Preserve the aggregate path for ordinary batches."""
    if checkpoint_id is None:
        return await pipeline(queries=queries, on_query_done=on_query_done, **kwargs)

    indices = kwargs.get("query_indices", range(len(queries)))
    pending = set(indices)
    ledger = ResourceDailyLedger()
    org_id = getattr(request.state, "rag_billing_org_id", None)
    prefix = f"rag:batch:{user.id}:{org_id}:{checkpoint_id}"

    async def settle(index: int) -> None:
        if index in pending:
            pending.remove(index)
            # Same UTC bucket and operation ID on both attempts. A partial write can be replayed.
            now = datetime.now(timezone.utc)
            for _ in range(2):
                if await log_rag_queries_for_org_context(
                    request_like=request,
                    current_user=user,
                    operation_id=f"{prefix}:{index}",
                    ledger=ledger,
                    occurred_at=now,
                ):
                    return
            logger.warning("RAG checkpoint usage could not be recorded after retry")

    async def completed(index: int, query: str, result: Any, error: BaseException | None) -> None:
        await settle(index)
        if on_query_done is not None:
            await on_query_done(index, query, result, error)

    async def record(index: int, query: str, result: Any, error: BaseException | None) -> None:
        await await_owned_worker(completed(index, query, result, error))

    results = await pipeline(queries=queries, on_query_done=record, **kwargs)
    # Other executors may return their results without firing every progress callback.
    for index, _ in zip(indices, results, strict=False):
        if index in pending:
            await await_owned_worker(settle(index))
    return results
