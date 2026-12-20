"""
Utility helpers for TTS modules.

Currently includes:
- parse_bool: robust conversion of common string/numeric values to boolean.
- estimate_max_new_tokens: heuristic sizing for TTS generation.
- resolve_qwen3_runtime_name: shared Qwen3 runtime selection logic.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import hmac
import inspect
import json
import math
import os
import platform
import re
import unicodedata
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

from tldw_Server_API.app.core.testing import is_truthy

FALSY_STRINGS = {"0", "false", "no", "n", "off", "none", "null", ""}
_TTS_TEXT_WS_RE = re.compile(r"\s+", flags=re.UNICODE)
_REASONING_BLOCK_RE = re.compile(
    r"<(?:think|thinking|reasoning)>[\s\S]*?</(?:think|thinking|reasoning)>\s*",
    flags=re.IGNORECASE,
)
_REASONING_TAG_RE = re.compile(r"</?(?:think|thinking|reasoning)>", flags=re.IGNORECASE)
_TTS_CREDENTIAL_FIELD_NAMES = frozenset(
    {
        "accesstoken",
        "authorization",
        "authtoken",
        "bearertoken",
        "clientsecret",
        "providercredentials",
        "provideroverrides",
        "refreshtoken",
        "secret",
        "secretkey",
        "token",
    }
)


def contains_tts_credential_fields(value: Any) -> bool:
    """Return whether nested request data contains a credential-shaped key."""
    if isinstance(value, dict):
        for key, nested_value in value.items():
            compact_key = re.sub(r"[^a-z0-9]", "", str(key).strip().lower())
            if compact_key.endswith("apikey") or compact_key in _TTS_CREDENTIAL_FIELD_NAMES:
                return True
            if contains_tts_credential_fields(nested_value):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(contains_tts_credential_fields(item) for item in value)
    return False


def tts_jobs_queue() -> str:
    """The Jobs queue for long-form TTS jobs, shared by the enqueueing endpoint and the TTS worker.

    Reserve the pipeline queues for conversion and transcription. The worker
    drains old speech rows on default separately during upgrades.
    """
    queue = (os.getenv("TTS_JOBS_QUEUE") or "").strip() or "tts"
    if queue in {"default", "transcribe"}:
        raise ValueError(
            f"TTS_JOBS_QUEUE must not be {queue!r}: reserved for the audio pipeline"
        )
    return queue


def parse_bool(value: Any, default: bool | None = False) -> bool:
    """Parse a value into a boolean in a tolerant, explicit way.

    Behavior:
    - bool -> returned as-is
    - int/float -> 0 is False, non-zero True
    - str -> case-insensitive check against common truthy/falsy tokens;
             unknown strings return `default`
    - None -> returns `default` (defaults to False)
    - other types -> bool(value) if default is None else default
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default) if default is not None else False
    if isinstance(value, (int, float)):
        try:
            return int(value) != 0
        except (ValueError, TypeError, OverflowError):
            return bool(default) if default is not None else False
    if isinstance(value, str):
        s = value.strip().lower()
        if is_truthy(s):
            return True
        if s in FALSY_STRINGS:
            return False
        # Unknown string token
        return bool(default) if default is not None else False
    # Fallback for other types
    return bool(value) if default is None else bool(default)


async def run_tts_blocking_call(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a synchronous local TTS runtime call without blocking the event loop."""
    return await asyncio.to_thread(func, *args, **kwargs)


async def run_tts_blocking_next(iterator: Iterator[Any], sentinel: Any) -> Any:
    """Fetch the next item from a synchronous iterator without blocking the event loop."""
    def _next_item() -> Any:
        """Return the next iterator item or the sentinel when exhausted."""
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    return await asyncio.to_thread(_next_item)


@contextlib.asynccontextmanager
async def open_tts_stream(
    lock: asyncio.Lock, factory: Callable[[], Any],
) -> AsyncIterator[AsyncIterator[Any]]:
    """Open and pull one model stream on demand, retaining the lock through native cleanup."""
    source = None

    def start() -> Any:
        nonlocal source
        stream = factory()
        source = stream if hasattr(stream, "__aiter__") else iter(stream)
        return source

    async def close() -> None:
        # A cancelled factory can still publish its iterator after the caller leaves.
        if source is None:
            return
        if hasattr(source, "__aiter__"):
            aclose = getattr(source, "aclose", None)
            if callable(aclose):
                await aclose()
        else:
            closer = getattr(source, "close", None)
            if callable(closer):
                await run_tts_blocking_call(closer)

    async with hold_tts_engine(lock, close=close) as run:
        stream = await run(start)
        if hasattr(stream, "__aiter__"):
            yield stream
            return

        async def pull() -> AsyncIterator[Any]:
            sentinel = object()
            while (item := await run(next, stream, sentinel)) is not sentinel:
                yield item

        yield pull()


@contextlib.asynccontextmanager
async def hold_tts_engine(
    lock: asyncio.Lock, *, close: Callable[[], None | Awaitable[None]] | None = None
) -> AsyncIterator[Callable[..., Awaitable[Any]]]:
    """Hold a local TTS engine's lock, yielding ``run``, which makes one engine call on a worker thread.

    ``asyncio.to_thread`` cannot stop a thread, so when the holder is cancelled mid-call (a client
    disconnect), the lock passes to the next caller only once that call returns. Waiting for the
    thread inside the cancelled holder does not work: anyio re-cancels the wait. A stream holds the
    lock across chunks by pulling each one with ``await run(next, iterator, sentinel)``.
    The engine owns cleanup through completion. Synchronous closers run on a worker and
    async closers run on the owning event loop, even if the request is cancelled.
    """
    await lock.acquire()
    last_call: asyncio.Future | None = None

    async def run(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Wait for a thread call without cancelling the engine's owned work."""
        nonlocal last_call
        last_call = asyncio.ensure_future(run_tts_blocking_call(func, *args, **kwargs))
        if not last_call.done():
            # The lock owner handles late failures; shield would also log them raw.
            await asyncio.wait({last_call})
        return last_call.result()

    try:
        yield run
    finally:
        if close is not None:
            # The disconnected request can return immediately while its call and closer retain the lock.
            async def finish(previous: asyncio.Future | None) -> None:
                if previous is not None:
                    await asyncio.wait({previous})
                    if not previous.cancelled():
                        previous.exception()
                result = close() if inspect.iscoroutinefunction(close) else await run_tts_blocking_call(close)
                if inspect.isawaitable(result):
                    await result

            closer = asyncio.create_task(finish(last_call))
            closer.add_done_callback(functools.partial(_release_engine_lock, lock))
            if last_call is None or last_call.done():
                await asyncio.wait({closer})
                closer.result()
        elif last_call is None:
            lock.release()
        elif last_call.done():
            _release_engine_lock(lock, last_call)
        else:
            # ponytail: a cancelled model load's result is discarded, so the next holder loads again
            # (after it, not alongside it); store the model from the thread if that cost matters.
            last_call.add_done_callback(functools.partial(_release_engine_lock, lock))


_MODEL_LOAD_LOCKS: weakref.WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str, str], asyncio.Lock] = (
    weakref.WeakValueDictionary()
)


def tts_model_load_lock(provider: str, model_key: str) -> asyncio.Lock:
    """The lock every adapter instance takes, through hold_tts_engine, to load ``model_key`` for ``provider``.

    Shared across instances, so a load on a new adapter (a request-owned override adapter, a
    re-registration, a registry retry) waits for another instance's load thread, even one whose caller
    was cancelled. Keyed by event loop too, as an asyncio.Lock serves one loop. An entry lives only
    while a holder or waiter keeps its lock.
    """
    key = (asyncio.get_running_loop(), provider, model_key)
    lock = _MODEL_LOAD_LOCKS.get(key)
    if lock is None:
        lock = _MODEL_LOAD_LOCKS[key] = asyncio.Lock()
    return lock


def _release_engine_lock(lock: asyncio.Lock, call: asyncio.Future) -> None:
    """Release a cancelled holder's engine lock once its engine call returns."""
    lock.release()
    if not call.cancelled():
        call.exception()  # its caller is gone; don't let asyncio log the error as never retrieved


def estimate_max_new_tokens(
    text: str,
    tokens_per_char: float = 2.5,
    safety: float = 1.3,
    min_tokens: int = 256,
    max_cap: int = 4096,
) -> int:
    """Estimate a safe max_new_tokens based on text length."""
    try:
        length = len(text or "")
    except (TypeError, ValueError):
        length = 0
    try:
        est = math.ceil(length * float(tokens_per_char) * float(safety))
    except (OverflowError, TypeError, ValueError):
        est = min_tokens
    try:
        min_tokens = int(min_tokens)
    except (OverflowError, TypeError, ValueError):
        min_tokens = 0
    try:
        max_cap = int(max_cap)
    except (OverflowError, TypeError, ValueError):
        max_cap = 4096
    if max_cap <= 0:
        max_cap = 4096
    if min_tokens < 0:
        min_tokens = 0
    return max(min_tokens, min(est, max_cap))


def resolve_qwen3_runtime_name(configured_runtime: Any) -> str:
    """Resolve the effective Qwen3 runtime for the current host."""
    normalized = str(configured_runtime or "auto").strip().lower()
    if normalized in {"upstream", "mlx", "remote"}:
        return normalized
    if platform.system() == "Darwin" and platform.machine().lower() == "arm64":
        return "mlx"
    return "upstream"


def clean_text_for_tts(text: str | None) -> str:
    """Normalize text for more natural TTS output.

    This helper applies conservative speech-focused cleanup:
    - remove common reasoning blocks/tags
    - flatten line breaks
    - replace symbols that are often read awkwardly
    - collapse excess whitespace
    """
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)

    cleaned = _REASONING_BLOCK_RE.sub("", text)
    cleaned = _REASONING_TAG_RE.sub("", cleaned)
    # Some upstream adapters may pass escaped newlines as literal "\\n".
    cleaned = cleaned.replace("\\r\\n", " ").replace("\\r", " ").replace("\\n", " ")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\n", " ")
    cleaned = cleaned.replace("+", " plus ")
    cleaned = cleaned.replace("&", " and ")
    cleaned = cleaned.replace("\u2014", ", ")
    cleaned = cleaned.replace("\u2013", ", ")
    cleaned = _TTS_TEXT_WS_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_tts_history_text(text: str | None) -> str:
    """Normalize text for stable TTS history hashing.

    Steps:
    - Unicode NFKC normalization
    - Normalize newlines to LF
    - Trim leading/trailing whitespace
    - Collapse internal whitespace to single spaces
    """
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.strip()
    normalized = _TTS_TEXT_WS_RE.sub(" ", normalized).strip()
    return normalized


def tts_history_text_length(text: str | None) -> int:
    """Return length of the normalized text (Unicode codepoints)."""
    return len(normalize_tts_history_text(text))


def compute_tts_history_text_hash(text: str | None, secret: str | None = None) -> str:
    """Return HMAC-SHA256 of normalized text for TTS history hashing."""
    key = secret or os.getenv("TTS_HISTORY_HASH_KEY")
    if not key:
        raise ValueError("TTS_HISTORY_HASH_KEY is required to compute TTS history text hash")
    normalized = normalize_tts_history_text(text)
    return hmac.new(key.encode("utf-8"), normalized.encode("utf-8"), hashlib.sha256).hexdigest()


def build_tts_segments_payload(
    raw_segments: Any,
    *,
    max_bytes: int = 64 * 1024,
) -> dict[str, Any] | None:
    """Build normalized segments payload with summary + truncation policy."""
    if not raw_segments or not isinstance(raw_segments, list):
        return None
    segments: list[dict[str, Any]] = [s for s in raw_segments if isinstance(s, dict)]
    if not segments:
        return None

    success = sum(1 for seg in segments if seg.get("status") == "success")
    failed = sum(1 for seg in segments if seg.get("status") == "failed")
    attempts_vals = [
        int(seg.get("attempts"))
        for seg in segments
        if isinstance(seg.get("attempts"), (int, float))
    ]
    max_attempts = max(attempts_vals) if attempts_vals else None
    durations = [
        int(seg.get("duration_ms"))
        for seg in segments
        if isinstance(seg.get("duration_ms"), (int, float))
    ]
    total_duration_ms = sum(durations) if durations else None

    payload: dict[str, Any] = {
        "segments": segments,
        "summary": {
            "total": len(segments),
            "success": success,
            "failed": failed,
            "total_duration_ms": total_duration_ms,
            "max_attempts": max_attempts,
        },
        "truncated": False,
    }
    return _truncate_segments_payload(payload, max_bytes=max_bytes)


def _truncate_segments_payload(payload: dict[str, Any], *, max_bytes: int) -> dict[str, Any]:
    """Budget compact Media DB JSON without serializing a list for every candidate."""
    segments = payload.get("segments")
    if not isinstance(segments, list):
        return payload

    def _size_bytes(obj: dict[str, Any]) -> int:
        try:
            # ASCII escapes match create_tts_history_entry, so every character is one byte.
            return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=True))
        except (OverflowError, TypeError, UnicodeError, ValueError):
            return max_bytes + 1

    sizes = [_size_bytes(segment) for segment in segments]
    overhead = _size_bytes({**payload, "segments": []})
    if overhead + sum(sizes) + max(0, len(sizes) - 1) <= max_bytes:
        return payload

    candidate: dict[str, Any] = {"segments": [], "summary": payload.get("summary"), "truncated": True}
    remaining = max_bytes - _size_bytes(candidate)
    kept: set[int] = set()

    def _try_keep(index: int) -> bool:
        nonlocal remaining
        cost = sizes[index] + (1 if kept else 0)  # comma between entries
        if cost > remaining:
            return False
        remaining -= cost
        kept.add(index)
        return True

    failures = [i for i, segment in enumerate(segments) if segment.get("status") == "failed"]
    for i in reversed(failures[-256:]):
        if not _try_keep(i):
            # Overflow keeps only a contiguous suffix of the latest failures.
            break
    else:
        # A large success can be skipped in favor of an older, smaller one.
        for i in reversed(range(len(segments))):
            if segments[i].get("status") != "failed":
                _try_keep(i)

    candidate["segments"] = [segment for i, segment in enumerate(segments) if i in kept]
    return candidate
