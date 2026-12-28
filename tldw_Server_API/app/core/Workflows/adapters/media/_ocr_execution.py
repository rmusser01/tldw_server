"""Bound workflow OCR across event loops without releasing capacity on task cancellation."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.ocr_concurrency import ocr_page_concurrency

# A worker process can host multiple workflow loops. Only the counters share this condition.
_COND = threading.Condition()
_ACTIVE: dict[str, int] = {}
_POLL_SECONDS = 0.05
_CANCEL_POLL_SECONDS = 0.25
_GLOBAL = "workflow-ocr"


def _provider_limit(backend: Any, global_limit: int) -> int:
    """Resolve the provider's actual capability, including automatically selected engines."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.runtime_support import effective_page_concurrency

    describe = getattr(backend, "describe", None)
    try:
        info = describe() if callable(describe) else None
        if isinstance(info, dict):
            for name in ("backend_concurrency_cap", "max_page_concurrency", "page_concurrency"):
                if info.get(name) is not None:
                    return effective_page_concurrency(global_limit, max(1, int(info[name])))
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError, ImportError):
        logger.debug("OCR provider concurrency unavailable")
        return 1
    return global_limit


def _admit(key: str, limit: int) -> bool:
    with _COND:
        active = _ACTIVE.get(key, 0)
        if active >= limit:
            return False
        _ACTIVE[key] = active + 1
        return True


def _release(key: str) -> None:
    with _COND:
        _ACTIVE[key] -= 1
        if not _ACTIVE[key]:
            del _ACTIVE[key]
        _COND.notify_all()


def infer(
    backend: Any,
    cancelled: Callable[[], bool],
    operation: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Hold the backend slot until the synchronous provider has finished its cleanup."""
    key = f"provider:{getattr(backend, 'name', type(backend).__name__)}"
    limit = _provider_limit(backend, ocr_page_concurrency())
    while not _admit(key, limit):
        if cancelled():
            return {"__status__": "cancelled"}
        with _COND:
            if _ACTIVE.get(key, 0) >= limit:
                _COND.wait(timeout=_CANCEL_POLL_SECONDS)
    try:
        return {"__status__": "cancelled"} if cancelled() else operation()
    finally:
        _release(key)


async def run_bounded(
    operation: Callable[[Callable[[], bool]], dict[str, Any]],
    is_cancelled: Callable[[], bool],
) -> dict[str, Any]:
    """Queue asynchronously. Once dispatched, the worker owns release, even after a step timeout."""
    limit = ocr_page_concurrency()
    stopped = threading.Event()
    started: Future[None] = Future()

    def cancelled() -> bool:
        return stopped.is_set() or is_cancelled()

    def invoke() -> dict[str, Any]:
        if not started.set_running_or_notify_cancel():
            return {"__status__": "cancelled"}
        try:
            return {"__status__": "cancelled"} if cancelled() else operation(cancelled)
        finally:
            _release(_GLOBAL)

    next_cancel_check = time.monotonic() + _CANCEL_POLL_SECONDS
    while not _admit(_GLOBAL, limit):
        await asyncio.sleep(_POLL_SECONDS)
        now = time.monotonic()
        if now >= next_cancel_check:
            next_cancel_check = now + _CANCEL_POLL_SECONDS
            if await asyncio.to_thread(is_cancelled):
                return {"__status__": "cancelled"}
    try:
        return await asyncio.to_thread(invoke)
    finally:
        stopped.set()
        # The executor may cancel queued work before invoke ever gets control.
        if started.cancel():
            _release(_GLOBAL)
