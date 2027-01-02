"""Read bounded, newest-first embedding DLQ pages without returning raw records."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from loguru import logger
from redis.exceptions import RedisError

from tldw_Server_API.app.core.Embeddings.dlq_crypto import MAX_PREVIEW_BYTES, decrypt_payload_if_present

# Share this limit across event loops. A cancelled request cannot free a worker
# until the underlying derivation has actually returned.
_DECODERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dlq-preview")
_SCAN_LIMIT = 1000
_BATCH = 100
Entry = tuple[str, dict[str, str]]


def error_category(message: str | None) -> str | None:
    """Expose recognized exception types without reflecting provider or operator text."""
    if not message:
        return None
    category = message[:64].partition(":")[0]
    if category in {
        "TimeoutError",
        "ConnectionError",
        "ValueError",
        "ValidationError",
        "NetworkError",
        "EmbeddingsJobError",
        "RateLimitError",
        "RetryExhaustedError",
        "PermissionError",
    }:
        return category
    return "***REDACTED***"


async def matching_entries(
    client: Any, stream: str, job_id: str | None, count: int, cursor: str | None
) -> tuple[list[Entry], str | None]:
    """Return matches and the first unseen ID, inclusive for Redis 6.0 compatibility."""
    upper = cursor or "+"
    matches: list[Entry] = []
    remaining = _SCAN_LIMIT
    while remaining and len(matches) < count:
        size = min(_BATCH, remaining)
        if not job_id:
            size = min(size, count - len(matches))
        page = await client.xrevrange(stream, upper, "-", count=size + 1)
        for entry_id, fields in page[:size]:
            if len(matches) == count:
                return matches, entry_id
            if not job_id or fields.get("job_id") == job_id:
                matches.append((entry_id, fields))
        if len(page) <= size:
            return matches, None
        upper = page[-1][0]
        remaining -= size
    return matches, upper


async def read_states(client: Any, stream: str, entries: list[Entry]) -> list[dict[str, str]]:
    """Fetch the selected sidecars in one pipeline. Inline state is a display fallback."""
    if not entries:
        return []
    try:
        pipe = client.pipeline(transaction=False)
        for entry_id, _ in entries:
            pipe.hgetall(f"dlqstate:{stream}:{entry_id}")
        raw_states = await pipe.execute(raise_on_error=False)
        if not isinstance(raw_states, list) or len(raw_states) != len(entries):
            return [{} for _ in entries]
        return [state if isinstance(state, dict) else {} for state in raw_states]
    except (AttributeError, OSError, RedisError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("DLQ preview sidecars unavailable ({})", type(exc).__name__)
        return [{} for _ in entries]


def _decode(raw: str | None, encrypted: str | None) -> dict[str, Any] | None:
    """Keep malformed, oversized or non-object payloads out of the preview."""
    if not raw:
        return decrypt_payload_if_present(encrypted)
    if len(raw) > MAX_PREVIEW_BYTES or len(raw.encode("utf-8")) > MAX_PREVIEW_BYTES:
        return None
    try:
        obj = json.loads(raw)
    except (RecursionError, TypeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


async def decode(fields: dict[str, str]) -> dict[str, Any] | None:
    """Submit at most one record per caller at a time, skipping direct worker entries."""
    raw, encrypted = fields.get("payload"), fields.get("payload_enc")
    if not raw and not encrypted:
        return None
    return await asyncio.get_running_loop().run_in_executor(_DECODERS, _decode, raw, encrypted)
