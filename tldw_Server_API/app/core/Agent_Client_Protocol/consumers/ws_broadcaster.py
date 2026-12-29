"""WSBroadcaster -- fan-out events to WebSocket connections with verbosity filtering."""
from __future__ import annotations

import asyncio
import json
from typing import Awaitable, Callable

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.base import EventConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.replay_utils import replay_events
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import SessionEventBus
from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind

# Verbosity level -> set of event kinds that pass the filter
_SUMMARY_KINDS: frozenset[AgentEventKind] = frozenset({
    AgentEventKind.COMPLETION,
    AgentEventKind.ERROR,
    AgentEventKind.PERMISSION_REQUEST,
    AgentEventKind.PERMISSION_RESPONSE,
    AgentEventKind.STATUS_CHANGE,
})

_STRUCTURED_KINDS: frozenset[AgentEventKind] = _SUMMARY_KINDS | frozenset({
    AgentEventKind.TOOL_CALL,
    AgentEventKind.TOOL_RESULT,
    AgentEventKind.FILE_CHANGE,
    AgentEventKind.LIFECYCLE,
})

SendCallback = Callable[[str], Awaitable[None]]


class _ConnectionInfo:
    """Internal bookkeeping for a single WebSocket connection."""

    __slots__ = ("conn_id", "send_callback", "verbosity", "ready", "replay_through")

    def __init__(self, conn_id: str, send_callback: SendCallback, verbosity: str) -> None:
        self.conn_id = conn_id
        self.send_callback = send_callback
        self.verbosity = verbosity
        self.ready = asyncio.Event()
        self.replay_through = 0


class WSBroadcaster(EventConsumer):
    """Broadcasts agent events to multiple WebSocket connections.

    Each connection has an independent verbosity level that controls which
    event kinds it receives.  Supported levels:

    - ``"full"``: all events
    - ``"summary"``: completion, error, permission_request, permission_response,
      status_change
    - ``"structured"``: summary + tool_call, tool_result, file_change, lifecycle
    """

    consumer_id: str = "ws_broadcaster"

    def __init__(self, consumer_id: str | None = None) -> None:
        """Initialize the broadcaster.

        Args:
            consumer_id: Optional unique identifier used when subscribing to
                the session event bus. Defaults to the class-level
                ``"ws_broadcaster"``. Pass a unique value (e.g. per
                reconnect-replay connection) so concurrent broadcasters on the
                same bus do not overwrite each other's subscriptions.
        """
        self.consumer_id = consumer_id or self.consumer_id
        self._connections: dict[str, _ConnectionInfo] = {}
        self._bus: SessionEventBus | None = None
        self._queue: asyncio.Queue[AgentEvent] | None = None
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ #
    # Connection management
    # ------------------------------------------------------------------ #

    async def add_connection(
        self,
        conn_id: str,
        send_callback: SendCallback,
        verbosity: str = "full",
        from_sequence: int = 0,
    ) -> None:
        """Register a WebSocket connection for event delivery.

        If *from_sequence* > 0 and a bus is available, buffered events are
        replayed to this connection (with verbosity filtering) before it is
        added to the live broadcast set.
        """
        info = _ConnectionInfo(conn_id, send_callback, verbosity)

        # Install the target before the first await. The reader can receive a
        # new event during replay, but its send waits for this connection.
        self._connections[conn_id] = info
        if from_sequence > 0 and self._bus is not None:
            info.replay_through = self._bus.current_sequence

            async def _emit(event: AgentEvent) -> None:
                if _passes_filter(event.kind, verbosity):
                    msg = json.dumps(event.to_dict())
                    await send_callback(msg)

            try:
                await replay_events(self._bus, from_sequence, _emit)
            except (Exception, asyncio.CancelledError):
                if self._connections.get(conn_id) is info:
                    self.remove_connection(conn_id)
                raise
            finally:
                info.ready.set()
        else:
            info.ready.set()

    def remove_connection(self, conn_id: str) -> None:
        """Unregister a WebSocket connection."""
        self._connections.pop(conn_id, None)

    def set_verbosity(self, conn_id: str, verbosity: str) -> None:
        """Change the verbosity level for an existing connection."""
        info = self._connections.get(conn_id)
        if info is not None:
            info.verbosity = verbosity

    # ------------------------------------------------------------------ #
    # EventConsumer interface
    # ------------------------------------------------------------------ #

    async def on_event(self, event: AgentEvent) -> None:
        """Fan-out *event* to all connections that pass verbosity filter.

        Sends are dispatched concurrently so one slow connection does not
        block delivery to others.
        """
        targets = [
            info for info in self._connections.values()
            if (not info.replay_through or event.sequence > info.replay_through)
            and _passes_filter(event.kind, info.verbosity)
        ]
        if not targets:
            return

        msg = json.dumps(event.to_dict())

        async def _safe_send(info: _ConnectionInfo) -> None:
            try:
                await info.ready.wait()
                if self._connections.get(info.conn_id) is info:
                    await info.send_callback(msg)
            except Exception:
                logger.warning(
                    "WSBroadcaster: send failed for conn {}, removing",
                    info.conn_id,
                    exc_info=True,
                )
                self.remove_connection(info.conn_id)

        await asyncio.gather(*(_safe_send(info) for info in targets))

    async def start(
        self,
        bus: SessionEventBus,
        *,
        from_sequence: int = 0,
        replay_to: SendCallback | None = None,
    ) -> None:
        """Subscribe once and finish any dedicated replay before starting the reader."""
        self._bus = bus
        queue = bus.subscribe(self.consumer_id, from_sequence=from_sequence)
        self._queue = queue
        if replay_to is not None:
            try:
                for event in queue.initial_replay():
                    await replay_to(json.dumps(event.to_dict()))
            except BaseException:
                bus.unsubscribe(self.consumer_id)
                self._bus = None
                self._queue = None
                raise
        self._task = asyncio.create_task(self._consume_loop())

    async def stop(self) -> None:
        """Signal the consume loop to exit and unsubscribe."""
        if self._bus is not None:
            self._bus.unsubscribe(self.consumer_id)
            self._bus = None
        self._connections.clear()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._queue = None

    async def _consume_loop(self) -> None:
        """Read directly so cancelling this task also cancels the pending get."""
        if self._queue is None:
            return
        while True:
            await self.on_event(await self._queue.get())


def _passes_filter(kind: AgentEventKind, verbosity: str) -> bool:
    """Return True if *kind* should be sent at *verbosity* level."""
    if verbosity == "full":
        return True
    if verbosity == "structured":
        return kind in _STRUCTURED_KINDS
    if verbosity == "summary":
        return kind in _SUMMARY_KINDS
    # Unknown verbosity -- default to full
    return True


async def start_reconnect_replay(
    bus: SessionEventBus,
    *,
    conn_id: str,
    send_callback: SendCallback,
    from_sequence: int,
) -> WSBroadcaster:
    """Create and start a dedicated broadcaster that replays missed events.

    Used on WebSocket reconnect: a per-connection broadcaster (unique
    ``consumer_id`` so concurrent reconnects don't clobber each other's bus
    subscriptions) is subscribed to *bus* and replays buffered events from
    *from_sequence* to *send_callback*. Callers must pair this with
    :func:`stop_reconnect_replay` on disconnect. If registration or replay
    fails after the broadcaster started, the broadcaster is stopped before
    the error propagates, so no bus subscription leaks.

    Args:
        bus: Session event bus to subscribe the replay broadcaster to.
        conn_id: Unique connection identifier; also seeds the broadcaster's
            ``consumer_id`` (``ws_broadcaster:<conn_id>``).
        send_callback: Awaitable callback that delivers each serialized event
            to the reconnected WebSocket.
        from_sequence: First sequence number (inclusive) whose events are
            replayed to the new connection.

    Returns:
        The started :class:`WSBroadcaster`, already registered with the
        connection and mid-replay/live on the bus.

    Raises:
        Exception: Whatever :meth:`WSBroadcaster.start` or
            :meth:`WSBroadcaster.add_connection` raises; the broadcaster is
            stopped (best-effort) first.
    """
    broadcaster = WSBroadcaster(consumer_id=f"ws_broadcaster:{conn_id}")
    try:
        await broadcaster.add_connection(conn_id=conn_id, send_callback=send_callback)
        await broadcaster.start(bus, from_sequence=from_sequence, replay_to=send_callback)
    except (Exception, asyncio.CancelledError):
        # replay/send can fail mid-registration; without this stop() the
        # bus subscription and consume task would leak (caller never gets
        # the broadcaster reference to clean up)
        try:
            await broadcaster.stop()
        except Exception as stop_exc:
            logger.bind(conn_id=conn_id, consumer_id=broadcaster.consumer_id).warning(
                "Failed to stop reconnect replay broadcaster after registration error: {}",
                stop_exc,
            )
        raise
    return broadcaster


async def stop_reconnect_replay(broadcaster: WSBroadcaster, conn_id: str | None) -> None:
    """Tear down a reconnect-replay broadcaster created by :func:`start_reconnect_replay`.

    Cleanup failures are logged (never silently suppressed) but do not
    propagate: this runs in disconnect paths where raising would mask the
    original connection error.

    Args:
        broadcaster: The broadcaster returned by :func:`start_reconnect_replay`.
        conn_id: Connection identifier to unregister first, or ``None`` to
            skip connection removal and only stop the broadcaster.
    """
    if conn_id is not None:
        try:
            broadcaster.remove_connection(conn_id)
        except Exception as exc:
            logger.bind(
                action="reconnect_replay_cleanup",
                conn_id=conn_id,
                consumer_id=broadcaster.consumer_id,
            ).warning("Failed to remove reconnect replay connection: {}", exc)
    try:
        await broadcaster.stop()
    except Exception as exc:
        logger.bind(
            action="reconnect_replay_cleanup",
            conn_id=conn_id,
            consumer_id=broadcaster.consumer_id,
        ).warning("Failed to stop reconnect replay broadcaster: {}", exc)
