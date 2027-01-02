"""
Common streaming helpers for LLM providers.

These utilities standardize how we iterate provider streams and normalize
their output into OpenAI-compatible SSE chunks. They intentionally suppress
forwarding a provider's own [DONE] line; callers should append a single
final sentinel using sse_done()/finalize_stream to avoid duplicates.
"""

import asyncio
import os
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Iterable, Iterator
from contextlib import suppress
from typing import Any, Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    DaemonCapacityError,
    await_owned_worker,
    start_bounded_stream_cleanup_daemon,
    start_bounded_stream_daemon,
)
from tldw_Server_API.app.core.LLM_Calls.error_utils import is_chunked_encoding_error, log_provider_failure
from tldw_Server_API.app.core.LLM_Calls.provider_results import (
    normalize_provider_stream_error,
)

from .sse import finalize_stream, is_done_line, normalize_provider_line, sse_data, sse_done

_DEFAULT_SYNC_STREAM_QUEUE_SIZE = 16
_PROVIDER_STREAM_ERROR_CODE = "provider_unavailable"
_PROVIDER_STREAM_ERROR_MESSAGE = "The chat service provider is currently unavailable."


def close_before_first_read(iterator: Iterator[Any], *resources: Any) -> Iterator[Any]:
    """Forward reads, including close() when a caller abandons an eager stream before reading.

    Python skips an unstarted generator's finally block. Prime only this guard so
    close() can release the owners without pulling a provider frame or running a quota check.
    After the first read the iterator takes over its normal cleanup.
    """

    def guarded() -> Iterator[Any]:
        try:
            yield None
        except BaseException:
            for resource in resources:
                close = getattr(resource, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()
            raise
        yield from iterator

    stream = guarded()
    next(stream)
    return stream


def _bounded_provider_name(value: Any) -> str:
    """Return a bounded provider label safe for public error types and logs."""
    normalized = "".join(
        char
        for char in str(value or "").strip().lower()
        if char.isalnum() or char in ".-_"
    )[:64]
    return normalized or "provider"


def provider_stream_error_frame(provider: Any) -> str:
    """Build the shared bounded SSE error emitted by low-level adapters."""
    provider_name = _bounded_provider_name(provider)
    return sse_data(
        {
            "error": {
                "code": _PROVIDER_STREAM_ERROR_CODE,
                "message": _PROVIDER_STREAM_ERROR_MESSAGE,
                "type": f"{provider_name}_stream_error",
            }
        }
    )


def _log_provider_stream_error(provider: Any, exc: BaseException) -> None:
    """Record an upstream stream failure at error level, with bounded metadata only.

    Clients get an error frame either way; this is the operator's only record of
    which provider failed mid-stream and how (log_provider_failure logs no URLs,
    bodies or exception text).
    """
    log_provider_failure(
        _bounded_provider_name(provider),
        exc,
        phase="stream_connection" if is_chunked_encoding_error(exc) else "stream_iteration",
    )


def iter_sse_lines_requests(
    response: Any,
    *,
    decode_unicode: bool = True,
    provider: str = "provider",
    provider_control_passthru: Optional[bool] = None,
    control_filter: Optional[Callable[[str, str], Optional[tuple[str, str]]]] = None,
) -> Iterator[str]:
    """Yield normalized SSE lines from a Response-like stream.

    - Skips blank/control lines and suppresses provider [DONE] frames
      (caller should append a final sentinel once).
    - Wraps unexpected payloads as OpenAI delta chunks.
    - Converts common transport errors into SSE error payloads rather than
      raising mid-stream.
    """
    try:
        try:
            raw_lines = response.iter_lines(decode_unicode=decode_unicode)
        except TypeError:
            # httpx.Response.iter_lines() takes no arguments and already yields str.
            raw_lines = response.iter_lines()
        for raw_line in raw_lines:
            if not raw_line:
                continue
            # raw_line can be bytes when decode_unicode=False
            line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
            if not line:
                continue
            if is_done_line(line):
                # Suppress forwarding provider's [DONE]; caller will append one.
                continue
            if normalize_provider_stream_error(line) is not None:
                raise RuntimeError("Provider returned an error event")
            passthru = (
                provider_control_passthru
                if provider_control_passthru is not None
                else os.getenv("STREAM_PROVIDER_CONTROL_PASSTHRU", "0") == "1"
            )
            normalized = normalize_provider_line(
                line,
                provider_control_passthru=passthru,
                control_filter=control_filter,
            )
            if normalized is None:
                continue
            yield normalized
    except Exception as e_stream:
        _log_provider_stream_error(provider, e_stream)
        yield provider_stream_error_frame(provider)


def iter_sse_lines_raising(response: Any, *, provider: str) -> Iterator[str]:
    """Yield normalized SSE lines for adapters that surface failures as exceptions.

    Unlike iter_sse_lines_requests, nothing is swallowed: an in-band SSE error
    raises the status-aware sanitized ChatAPIError and transport errors
    propagate, so the adapter's own handler can map them. The first provider
    DONE is forwarded in place, later ones are dropped, and one DONE is
    appended (and the response closed) if the provider never sent one.
    """
    from tldw_Server_API.app.core.LLM_Calls.providers.base import (
        raise_if_in_band_provider_error,
    )

    seen_done = False
    for raw in response.iter_lines():
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        raise_if_in_band_provider_error(provider, line, phase="stream_response")
        if is_done_line(line):
            if not seen_done:
                seen_done = True
                yield sse_done()
            continue
        normalized = normalize_provider_line(line)
        if normalized is not None:
            yield normalized
    yield from finalize_stream(response=response, done_already=seen_done)


async def aiter_sse_lines_httpx(
    resp: Any,
    *,
    provider: str = "provider",
    provider_control_passthru: Optional[bool] = None,
    control_filter: Optional[Callable[[str, str], Optional[tuple[str, str]]]] = None,
) -> AsyncIterator[str]:
    """Async iterator of normalized SSE lines for an httpx streaming response.

    - Skips provider [DONE] frames; callers should append one final sentinel.
    - Wraps unexpected payloads as OpenAI delta chunks.
    - Converts transport errors during iteration into SSE error payloads.
    """
    try:
        async for line in resp.aiter_lines():
            if not line:
                continue
            if is_done_line(line):
                continue
            if normalize_provider_stream_error(line) is not None:
                raise RuntimeError("Provider returned an error event")
            passthru = (
                provider_control_passthru
                if provider_control_passthru is not None
                else os.getenv("STREAM_PROVIDER_CONTROL_PASSTHRU", "0") == "1"
            )
            normalized = normalize_provider_line(
                line,
                provider_control_passthru=passthru,
                control_filter=control_filter,
            )
            if normalized is None:
                continue
            yield normalized
    except Exception as e_stream:
        _log_provider_stream_error(provider, e_stream)
        yield provider_stream_error_frame(provider)


async def wrap_sync_stream(
    sync_iter: Iterable[str],
    *,
    max_queue_size: int = _DEFAULT_SYNC_STREAM_QUEUE_SIZE,
) -> AsyncGenerator[str, None]:
    """Bound unread chunks across the worker, scheduled callbacks and async queue.

    Reserve one slot before pulling from the source. Only consumption returns a
    slot, so even a paused event loop cannot accumulate unbounded callbacks.
    """
    max_queue_size = max(1, int(max_queue_size or _DEFAULT_SYNC_STREAM_QUEUE_SIZE))
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=max_queue_size)
    slots = threading.Semaphore(max_queue_size)
    sentinel = object()
    stop_event = threading.Event()
    close_lock = threading.Lock()
    closed = False
    worker_released = threading.Event()

    def _close_sync_iter() -> None:
        nonlocal closed
        with close_lock:
            if closed:
                return
            closed = True
        try:
            close_fn = getattr(sync_iter, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception as close_error:
            logger.debug(
                "Sync stream iterator close failed during cleanup error_type={}",
                type(close_error).__name__,
            )

    def _worker() -> None:
        iterator: Iterator[str] | None = None
        try:
            while True:
                slots.acquire()
                if stop_event.is_set():
                    return
                try:
                    if iterator is None:
                        iterator = iter(sync_iter)
                    item = next(iterator, sentinel)
                except BaseException as exc:  # Every worker outcome must reach the reader.
                    item = exc
                if stop_event.is_set():
                    return
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError as error:
                    logger.debug("Sync stream dispatch failed error_type={}", type(error).__name__)
                    return
                if item is sentinel or isinstance(item, BaseException):
                    return
        finally:
            if iterator is not None and iterator is not sync_iter:
                close = getattr(iterator, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as close_error:
                        logger.debug(
                            "Distinct sync stream iterator close failed during cleanup error_type={}",
                            type(close_error).__name__,
                        )
            _close_sync_iter()

    def _close_unstarted_sync_stream_bounded() -> None:
        """Close an unstarted iterator without using saturated worker capacity."""

        try:
            start_bounded_stream_cleanup_daemon(
                _close_sync_iter,
                name="llm-sync-stream-admission-close",
            )
        except DaemonCapacityError:
            logger.warning(
                "Unstarted LLM sync stream close skipped: cleanup capacity exhausted"
            )

    try:
        start_bounded_stream_daemon(
            _worker,
            name="llm-sync-stream-bridge",
            released_event=worker_released,
        )
    except DaemonCapacityError:
        _close_unstarted_sync_stream_bounded()
        raise

    try:
        while True:
            item = await queue.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            slots.release()
            yield item
    finally:
        stop_event.set()
        # Wake the producer even if the consumer left a full queue behind.
        slots.release()

        async def _await_worker_release() -> None:
            while not worker_released.is_set():
                await asyncio.sleep(0.001)

        await await_owned_worker(_await_worker_release())
