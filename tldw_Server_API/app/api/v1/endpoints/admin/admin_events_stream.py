"""Process-local admin SSE stream for ACP session lifecycle notifications."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Callable, Set
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from starlette.types import Receive, Scope, Send

from tldw_Server_API.app.api.v1.utils.streaming_response import DisconnectAwareStreamingResponse

router = APIRouter(tags=["admin-events"])

_HEARTBEAT_SECONDS = 15.0
_EventQueue = asyncio.Queue[dict[str, Any] | None]

_NONCRITICAL = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    ImportError,
    KeyError,
    RuntimeError,
    TypeError,
    ValueError,
)


# ---------------------------------------------------------------------------
# In-memory event bus
# ---------------------------------------------------------------------------


class AdminEventBus:
    """Simple pub/sub event bus for admin dashboard events.

    Subscribers receive events as dicts via an asyncio.Queue.
    """

    def __init__(self, maxsize: int = 256) -> None:
        self._subscribers: dict[_EventQueue, frozenset[str]] = {}
        self._lock = asyncio.Lock()
        self._maxsize = maxsize

    async def subscribe(self, categories: Set[str] | None = None) -> _EventQueue:
        """Snapshot the requested categories. An empty filter accepts every event."""
        queue: _EventQueue = asyncio.Queue(maxsize=self._maxsize)
        async with self._lock:
            self._subscribers[queue] = frozenset(categories or ())
        return queue

    async def unsubscribe(self, queue: _EventQueue) -> None:
        """Release a subscription, including its filter."""
        async with self._lock:
            self._subscribers.pop(queue, None)

    async def publish(self, event: dict[str, Any]) -> None:
        """Evict the oldest matching event only when admitting a newer one."""
        event.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        category = event.get("category", "system")
        async with self._lock:
            for queue, categories in self._subscribers.items():
                if categories and category not in categories:
                    continue
                # No await between checking capacity and updating the queue.
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(event)

    async def stream(
        self,
        categories: Set[str],
        *,
        clock: Callable[[], float] = time.monotonic,
        heartbeat_seconds: float = _HEARTBEAT_SECONDS,
    ) -> AsyncGenerator[str, None]:
        """Yield filtered SSE frames and heartbeats on a monotonic deadline."""
        queue = await self.subscribe(categories)
        try:
            deadline = clock() + heartbeat_seconds
            yield _sse_format("connected", {"subscriber_count": self.subscriber_count})
            while True:
                remaining = deadline - clock()
                if remaining <= 0:
                    deadline = clock() + heartbeat_seconds
                    yield ": heartbeat\n\n"
                    # A slow send can consume another interval. Give one
                    # buffered event a turn before checking the deadline again.
                    try:
                        event = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        continue
                else:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=remaining)
                    except asyncio.TimeoutError:
                        continue
                if event is None:
                    break
                yield _sse_format(event.get("event", "update"), event)
        finally:
            await self.unsubscribe(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


# Module-level singleton
_event_bus: AdminEventBus | None = None
_event_bus_lock = asyncio.Lock()


async def get_admin_event_bus() -> AdminEventBus:
    global _event_bus
    if _event_bus is None:
        async with _event_bus_lock:
            if _event_bus is None:
                _event_bus = AdminEventBus()
    return _event_bus


async def emit_admin_event(
    event_type: str,
    data: dict[str, Any],
    *,
    category: str = "system",
) -> None:
    """Convenience function to publish an admin event from anywhere in the app."""
    try:
        bus = await get_admin_event_bus()
        await bus.publish(
            {
                "event": event_type,
                "category": category,
                "data": data,
            }
        )
    except _NONCRITICAL as exc:
        logger.warning("Admin event publication failed ({})", type(exc).__name__)


# ---------------------------------------------------------------------------
# SSE Endpoint
# ---------------------------------------------------------------------------


class _AdminEventResponse(DisconnectAwareStreamingResponse):
    """Close the generator even if the transport stops while sending a frame."""

    def __init__(self, frames: AsyncGenerator[str, None]) -> None:
        self._frames = frames
        super().__init__(
            frames,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._frames.aclose()


@router.get(
    "/events/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Live ACP session events from this worker process",
            "content": {"text/event-stream": {}},
        },
    },
)
async def admin_events_stream(
    request: Request,
    categories: str | None = Query(
        default=None,
        description=(
            "Comma-separated category filters, case-insensitive. Only acp currently has publishers. "
            "Omit or leave empty for all events. Unknown categories match no built-in events."
        ),
    ),
) -> StreamingResponse:
    """Stream live admin events from this API worker process.

    The only built-in category is `acp`. The session creation and close
    endpoints emit `acp_session_created` and `acp_session_closed` respectively.
    Both carry the session ID and user ID. Creation also includes the agent
    type and session name.

    Each stream starts with `connected` and sends heartbeat comments every
    15 seconds regardless of the filter. Other workers' events are invisible.
    Delivery is best effort with no replay. Each subscriber buffers up to
    256 matching events and drops the oldest on overflow.
    """
    bus = await get_admin_event_bus()
    category_filter = {c.strip().lower() for c in (categories or "").split(",") if c.strip()}

    # The response owns disconnect detection, so there is only one ASGI reader.
    return _AdminEventResponse(bus.stream(category_filter))


def _sse_format(event: str, data: dict[str, Any]) -> str:
    """Format a dict as an SSE frame."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"
