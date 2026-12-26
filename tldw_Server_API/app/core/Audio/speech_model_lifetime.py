"""Bound cold WebSocket speech loads and hand late results to the owning cleanup task."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Chat.streaming_utils import await_bounded_owned_operation


def release_speech_resource(resource: Any, method: str) -> None:
    """Dispose a model or reset a turn detector, including adapters without a teardown hook."""
    release = getattr(resource, method, None)
    if callable(release):
        try:
            release()
        except Exception as exc:  # noqa: BLE001 - a broken adapter must not prevent socket teardown
            logger.warning("Speech resource cleanup failed error_type={}", type(exc).__name__)


async def prepare_speech_resource(
    factory: Callable[[], Any],
    *,
    initialize: bool,
    timeout: float,
    pending: threading.Event | None = None,
) -> Any:
    """Return a ready resource or dispose it once after its loader has actually stopped."""
    resource = None
    cleanup_claimed = threading.Event()

    def load() -> Any:
        nonlocal resource
        resource = factory()
        if initialize:
            resource.initialize()
        return resource

    async def dispose() -> None:
        try:
            await asyncio.to_thread(release_speech_resource, resource, "cleanup" if initialize else "reset")
        finally:
            if pending is not None:
                pending.clear()

    if pending is not None:
        pending.set()
    try:
        result = await await_bounded_owned_operation(
            asyncio.to_thread(load),
            timeout_seconds=timeout,
            timeout_message="Streaming speech initialization timed out",
            on_abandoned=dispose,
            cleanup_claimed=cleanup_claimed,
        )
    except BaseException:
        if not cleanup_claimed.is_set():
            await dispose()
        raise
    if pending is not None:
        pending.clear()
    return result
