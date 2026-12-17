"""Read-only delivery metrics for the embeddings Redis Streams workers."""

import os
import time
from typing import Any, NamedTuple

from loguru import logger
from redis.exceptions import RedisError, ResponseError

from tldw_Server_API.app.core.Embeddings.redis_pipeline import load_queues, next_stream_id
from tldw_Server_API.app.core.testing import is_truthy

_READ_ERRORS = (RedisError, ConnectionError, OSError, RuntimeError, AttributeError, KeyError, TypeError, ValueError)
_PAGE_SIZE = 128


class QueueMetrics(NamedTuple):
    """Depth and oldest outstanding age by stream, with optional per-stage priority totals."""

    depths: dict[str, int]
    ages: dict[str, float]
    priority: dict[str, dict[str, int]]


def _text(value: str | bytes) -> str:
    """Redis stream identifiers may arrive as bytes or decoded strings."""
    return value.decode() if isinstance(value, bytes) else value


async def _unread_suffix(client: Any, stream: str, after: str, stop_at: int | None) -> tuple[int, str | None]:
    """Count only undelivered entries when Redis cannot supply group lag.

    Redis 6 lacks lag and later versions can report null after trimming.
    Fix the upper bound before paging so producers cannot prolong this read.
    """
    first = None
    total = 0
    try:
        tail = await client.xrevrange(stream, count=1)
        if not tail:
            return 0, None
        upper = _text(tail[0][0])
        while after != upper and (stop_at is None or total < stop_at):
            page = await client.xrange(stream, min=next_stream_id(after), max=upper, count=_PAGE_SIZE)
            if not page:
                break
            first = first or _text(page[0][0])
            total += len(page)
            after = _text(page[-1][0])
            if len(page) < _PAGE_SIZE:
                break
    except _READ_ERRORS as exc:
        logger.debug("Incomplete embedding queue suffix ({})", type(exc).__name__)
    return total, first


async def _first_entry(client: Any, stream: str, start: str) -> str | None:
    """An unavailable age must not discard an already measured depth."""
    try:
        entries = await client.xrange(stream, min=start, max="+", count=1)
        return _text(entries[0][0]) if entries else None
    except _READ_ERRORS as exc:
        logger.debug("Embedding queue age unavailable ({})", type(exc).__name__)
        return None


async def _outstanding(client: Any, stream: str, group: str, stop_at: int | None) -> tuple[int, str | None]:
    """Return pending plus unread work and the earliest outstanding stream ID."""
    info = getattr(client, "xinfo_groups", None)
    try:
        groups = await info(stream) if info is not None else []
    except ResponseError as exc:
        if "no such key" in str(exc).lower():
            return 0, None
        raise
    state = next((g for g in groups if _text(g["name"]) == group), None)
    if state is None:
        # Workers create their group at ID 0. Before then every entry is unread.
        depth = await client.xlen(stream)
        return depth, await _first_entry(client, stream, "-")

    pending = int(state["pending"])
    oldest = None
    if pending:
        try:
            summary = await client.xpending(stream, group)
            # Deliveries after XINFO were already included in its lag.
            pending = min(pending, int(summary["pending"]))
            if summary["min"] is not None:
                oldest = _text(summary["min"])
        except _READ_ERRORS as exc:
            # XINFO still supplies a pending count even if XPENDING fails.
            logger.debug("Embedding pending age unavailable ({})", type(exc).__name__)

    after = _text(state["last-delivered-id"])
    if state.get("lag") is None:
        # A request can stop counting once the depth threshold is met.
        # Admin snapshots always ask for the full count.
        remaining = None if stop_at is None else stop_at - pending
        if remaining is not None and remaining <= 0:
            return pending, oldest
        unread, first = await _unread_suffix(client, stream, after, remaining)
        return pending + unread, oldest or first

    unread = int(state["lag"])
    if unread and oldest is None:
        oldest = await _first_entry(client, stream, next_stream_id(after))
    return pending + unread, oldest


async def queue_metrics(client: Any, now: float | None = None, *, stop_at: int | None = None) -> QueueMetrics:
    """Measure each configured stream against its stage's consumer group."""
    queues = load_queues()
    now = time.time() if now is None else now
    depths: dict[str, int] = {}
    ages: dict[str, float] = {}
    priority: dict[str, dict[str, int]] = {}
    priorities = ("high", "normal", "low") if is_truthy(os.getenv("EMBEDDINGS_PRIORITY_ENABLED", "false")) else ()
    for stage, base in queues.streams.items():
        for level in ("", *priorities):
            stream = f"{base}:{level}" if level else base
            try:
                depth, first = await _outstanding(client, stream, queues.groups[stage], stop_at)
                age = max(0.0, now - int(first.split("-", 1)[0]) / 1000) if first else 0.0
            except _READ_ERRORS as exc:
                logger.debug("Embedding queue metrics unavailable for {} ({})", stage, type(exc).__name__)
                depth, age = 0, 0.0
            # Independent consumer groups may read the same stream. Its
            # busiest group and oldest outstanding entry govern admission.
            depths[stream] = max(depths.get(stream, 0), depth)
            ages[stream] = max(ages.get(stream, 0.0), age)
            if level:
                priority.setdefault(stage, {})[level] = depth
    return QueueMetrics(depths, ages, priority)


async def orchestrator_depth_and_age(client: Any, *, stop_at: int | None = None) -> tuple[int, float]:
    """Use the busiest and oldest outstanding queues for request admission."""
    metrics = await queue_metrics(client, stop_at=stop_at)
    return max(metrics.depths.values(), default=0), max(metrics.ages.values(), default=0.0)


async def dlq_depths(client: Any) -> dict[str, int]:
    """Dead-letter queues retain inventory and are independent of worker delivery."""
    queues = load_queues()
    depths = {}
    for stage in queues.streams:
        stream = queues.dlq_stream(stage)
        try:
            depths[stream] = await client.xlen(stream)
        except _READ_ERRORS as exc:
            logger.debug("Embedding DLQ metrics unavailable for {} ({})", stage, type(exc).__name__)
            depths[stream] = 0
    return depths
