"""Batched admission probes for outstanding embeddings work."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from loguru import logger
from redis.asyncio import Redis
from redis.exceptions import RedisError

from tldw_Server_API.app.core.config_sections.embeddings import priority_queues_enabled
from tldw_Server_API.app.core.Embeddings.redis_pipeline import load_queues, next_stream_id


@dataclass
class _Probe:
    """Group snapshot and positions of its dependent reads in the second batch."""

    stream: str
    pending: int = 0
    lag: int | None = None
    after: str | None = None
    summary: int | None = None
    first: int | None = None


def _stream_id(value: str | bytes | None) -> str:
    """Read the identifier in either redis-py response mode."""
    if value is None:
        raise ValueError("Missing Redis stream entry ID")
    return value.decode("ascii") if isinstance(value, bytes) else value


async def _legacy_suffix(client: Redis, stream: str, after: str, remaining: int) -> tuple[int, str | None]:
    """Redis 6 and trimmed streams can lack lag. Never chase a moving tail."""
    try:
        tail = await client.xrevrange(stream, count=1)
    except (RedisError, OSError) as exc:
        logger.debug("Ingest queue tail unavailable ({})", type(exc).__name__)
        return 0, None
    if not tail:
        return 0, None
    upper = _stream_id(tail[0][0])
    total = 0
    first = None
    while after != upper and total < remaining:
        size = min(128, remaining - total)
        try:
            page = await client.xrange(stream, min=next_stream_id(after), max=upper, count=size)
        except (RedisError, OSError) as exc:
            logger.debug("Partial ingest queue count ({})", type(exc).__name__)
            break
        if not page:
            break
        first = first or _stream_id(page[0][0])
        total += len(page)
        after = _stream_id(page[-1][0])
        if len(page) < size:
            break
    return total, first


async def _measure(client: Redis, probe: _Probe, replies: list[Any], stop_at: int) -> tuple[int, str | None]:
    """Count each entry once, including deliveries between the two reads."""
    pending = probe.pending
    oldest = None
    unread = probe.lag
    if probe.summary is not None:
        result = replies[probe.summary]
        if isinstance(result, (RedisError, OSError)):
            # XINFO already counted pending deliveries even when XPENDING fails.
            logger.debug("Ingest queue summary unavailable ({})", type(result).__name__)
        elif probe.after is None:
            unread = int(result)
        else:
            pending = min(pending, int(result["pending"]))
            oldest = _stream_id(result["min"]) if result["min"] is not None else None
    if unread is None and probe.after is not None and pending < stop_at:
        unread, first = await _legacy_suffix(client, probe.stream, probe.after, stop_at - pending)
        oldest = oldest or first
    if probe.first is not None and not oldest:
        rows = replies[probe.first]
        if isinstance(rows, (RedisError, OSError)):
            logger.debug("Ingest queue age unavailable ({})", type(rows).__name__)
        elif rows:
            oldest = _stream_id(rows[0][0])
    return pending + (unread or 0), oldest


async def orchestrator_depth_and_age(client: Redis, *, stop_at: int) -> tuple[int, float]:
    """Batch group snapshots, then request only the additional counts and IDs needed."""
    queues = load_queues()
    suffixes = ["", ":high", ":normal", ":low"] if priority_queues_enabled() else [""]
    targets = [(base + suffix, queues.groups[stage]) for stage, base in queues.streams.items() for suffix in suffixes]
    streams = dict.fromkeys(stream for stream, _ in targets)
    async with client.pipeline(transaction=False) as pipe:
        for stream in streams:
            pipe.xinfo_groups(stream)
        groups = dict(zip(streams, await pipe.execute(raise_on_error=False), strict=True))

    probes = []
    async with client.pipeline(transaction=False) as pipe:
        for stream, group in targets:
            states = groups[stream]
            if isinstance(states, (RedisError, OSError)):
                # XINFO GROUPS returns an error for an absent stream.
                continue
            try:
                state = next((row for row in states if _stream_id(row["name"]) == group), None)
                probe = _Probe(stream)
                if state is None:
                    # Workers start at ID 0, so all entries are unread before group creation.
                    probe.summary = len(pipe)
                    pipe.xlen(stream)
                    probe.first = len(pipe)
                    pipe.xrange(stream, count=1)
                    probes.append(probe)
                    continue
                probe.after = _stream_id(state["last-delivered-id"])
                raw_lag = state.get("lag")
                probe.lag = int(raw_lag) if raw_lag is not None else None
                probe.pending = int(state["pending"])
                if probe.pending:
                    probe.summary = len(pipe)
                    pipe.xpending(stream, group)
                if probe.lag:
                    probe.first = len(pipe)
                    pipe.xrange(stream, min=next_stream_id(probe.after), count=1)
                probes.append(probe)
            except (RedisError, OSError, ValueError, TypeError, KeyError) as exc:
                logger.debug("Ingest pressure group state invalid ({})", type(exc).__name__)
        count = len(pipe)
        try:
            replies = await pipe.execute(raise_on_error=False) if count else []
        except (RedisError, OSError) as exc:
            # Keep the first batch's group counts when all dependent reads fail.
            replies = [exc] * count

    depth, age = 0, 0.0
    now = time.time()
    for probe in probes:
        try:
            count, first = await _measure(client, probe, replies, stop_at)
            depth = max(depth, count)
            if first:
                age = max(age, now - int(first.split("-", 1)[0]) / 1000)
        except (RedisError, ValueError, TypeError, KeyError) as exc:
            logger.debug("Ingest pressure probe unavailable ({})", type(exc).__name__)
    return depth, age
