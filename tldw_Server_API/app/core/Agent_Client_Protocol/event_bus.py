"""SessionEventBus -- per-session async event fan-out with monotonic sequencing."""
from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Iterator
from itertools import islice

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind


class SessionEventQueue(asyncio.Queue[AgentEvent]):
    """Read replay pages from the ring until caught up, then accept live pushes."""

    def __init__(self, bus: SessionEventBus, from_sequence: int, maxsize: int) -> None:
        super().__init__(maxsize=maxsize)
        self.replay_bus = bus if from_sequence > 0 else None
        self._cursor = from_sequence
        if self.replay_bus is not None:
            self._fill_page(self.replay_bus)

    def get_nowait(self) -> AgentEvent:
        """Refill synchronously when the last item leaves a replay page."""
        event = super().get_nowait()
        if self.replay_bus is not None and self.empty():
            self._fill_page(self.replay_bus)
        return event

    def initial_replay(self) -> Iterator[AgentEvent]:
        """Drain the initial backlog before giving the queue to a live reader.

        Refill *after* the caller sends each page. Even a single slow send can
        span more than one page of publishes. Stop at the original tail so a
        busy session cannot postpone the WebSocket handshake indefinitely.
        """
        if self.replay_bus is None:
            return
        through = self.replay_bus.current_sequence
        while self.replay_bus is not None:
            event = super().get_nowait()
            yield event
            if self.replay_bus is not None and self.empty():
                self._fill_page(self.replay_bus)
            if event.sequence >= through:
                break

    def _fill_page(self, bus: SessionEventBus) -> None:
        """Switch to live delivery only when the cursor has reached the current tail."""
        if self._cursor > bus.current_sequence:
            self.replay_bus = None
            return

        first = bus.min_sequence or bus.current_sequence + 1
        if self._cursor < first:
            self.put_nowait(
                AgentEvent(
                    session_id=bus._session_id,
                    kind=AgentEventKind.ERROR,
                    sequence=first - 1,
                    payload={
                        "code": "replay_gap",
                        "requested_sequence": self._cursor,
                        "available_sequence": first,
                    },
                )
            )
            self._cursor = first

        # Publishing and page refill never yield. Events published while a page
        # drains are picked up by the next refill, including an exactly full page.
        for event in islice(bus._buffer, self._cursor - first, None):
            if self.full():
                break
            self.put_nowait(event)
            self._cursor = event.sequence + 1


class SessionEventBus:
    """Fan-out event bus scoped to a single agent session.

    Events are assigned monotonically increasing sequence numbers and kept in a
    bounded ring buffer for snapshot/replay.  Subscribers receive events via
    individual ``asyncio.Queue`` instances.
    """

    def __init__(
        self,
        session_id: str,
        max_buffer: int = 10_000,
        subscriber_queue_size: int = 1_000,
    ) -> None:
        self._session_id = session_id
        self._subscriber_queue_size = subscriber_queue_size
        self._sequence: int = 0
        self._buffer: deque[AgentEvent] = deque(maxlen=max_buffer)
        self._subscribers: dict[str, SessionEventQueue] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_sequence(self) -> int:
        """Last assigned sequence number (0 if nothing published yet)."""
        return self._sequence

    @property
    def min_sequence(self) -> int:
        """Lowest sequence number still available in the buffer."""
        if self._buffer:
            return self._buffer[0].sequence
        return 0

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    async def publish(self, event: AgentEvent) -> None:
        """Assign a sequence number and distribute *event* to all subscribers."""
        self._sequence += 1
        event.sequence = self._sequence
        self._buffer.append(event)
        self._distribute(event)

    async def inject(self, event: AgentEvent) -> None:
        """Alias for :meth:`publish` -- used for externally-sourced events."""
        await self.publish(event)

    # ------------------------------------------------------------------
    # Subscription
    # ------------------------------------------------------------------

    def subscribe(
        self,
        consumer_id: str,
        from_sequence: int = 0,
    ) -> SessionEventQueue:
        """Create a bounded queue for *consumer_id* and optionally replay history.

        Parameters
        ----------
        consumer_id:
            Unique identifier for the subscriber.
        from_sequence:
            Positive cursors replay inclusively in queue-sized pages. A missing
            range emits a replay_gap error before the next retained event.

        Returns
        -------
        asyncio.Queue that will receive future (and replayed) events.
        """
        queue = SessionEventQueue(self, from_sequence, self._subscriber_queue_size)
        self.unsubscribe(consumer_id)
        self._subscribers[consumer_id] = queue
        return queue

    def unsubscribe(self, consumer_id: str) -> None:
        """Remove *consumer_id* so it no longer receives events."""
        queue = self._subscribers.pop(consumer_id, None)
        if queue is not None:
            queue.replay_bus = None

    # ------------------------------------------------------------------
    # Snapshot / replay
    # ------------------------------------------------------------------

    def snapshot(self, from_sequence: int = 0) -> list[AgentEvent]:
        """Return buffered events, optionally filtered by *from_sequence*."""
        if from_sequence <= 0:
            return list(self._buffer)
        return [ev for ev in self._buffer if ev.sequence >= from_sequence]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _distribute(self, event: AgentEvent) -> None:
        """Push *event* to every subscriber queue (non-blocking)."""
        for consumer_id, queue in self._subscribers.items():
            if queue.replay_bus is not None:
                continue
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning(
                    "Event bus dropping event seq {} for subscriber {} (queue full)",
                    event.sequence,
                    consumer_id,
                )


# ---------------------------------------------------------------------------
# Per-session event bus registry (shared across SSE, WS, and ACP runtime)
# ---------------------------------------------------------------------------

_SESSION_EVENT_BUSES: dict[str, SessionEventBus] = {}
_SESSION_EVENT_BUSES_LOCK = threading.Lock()


def get_session_event_bus(session_id: str) -> SessionEventBus | None:
    """Return the event bus registered for *session_id*, or ``None``."""
    with _SESSION_EVENT_BUSES_LOCK:
        return _SESSION_EVENT_BUSES.get(session_id)


def get_or_create_session_event_bus(session_id: str) -> SessionEventBus:
    """Return the SessionEventBus for *session_id*, creating one if needed.

    Falls back to creating a standalone bus so that SSE consumers work even
    if the ACP runtime has not yet created one.
    """
    with _SESSION_EVENT_BUSES_LOCK:
        bus = _SESSION_EVENT_BUSES.get(session_id)
        if bus is None:
            bus = SessionEventBus(session_id=session_id)
            _SESSION_EVENT_BUSES[session_id] = bus
        return bus
