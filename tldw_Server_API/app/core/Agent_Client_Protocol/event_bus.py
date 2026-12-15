"""SessionEventBus -- per-session async event fan-out with monotonic sequencing."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Callable

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind


class SessionSubscription(asyncio.Queue[AgentEvent]):
    """Wake a waiting consumer on session retirement, including on Python 3.12."""

    def __init__(self, maxsize: int) -> None:
        super().__init__(maxsize=maxsize)
        self._closed = False
        self.forwarder: asyncio.Task[None] | None = None

    def close(self) -> None:
        """Discard pending references and wake a blocked get without a wire event."""
        self._closed = True
        if self.forwarder is not None:
            self.forwarder.cancel()
            self.forwarder = None
        while not self.empty():
            self.get_nowait()
        self.put_nowait(AgentEvent(session_id="", kind=AgentEventKind.LIFECYCLE, payload={}))

    async def get(self) -> AgentEvent:
        """Treat a retired subscription like cancellation of its consuming task."""
        if not self._closed:
            event = await super().get()
            if not self._closed:
                return event
        raise asyncio.CancelledError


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
        *,
        owner_id: int | None = None,
    ) -> None:
        self._session_id = session_id
        self._subscriber_queue_size = subscriber_queue_size
        self._sequence: int = 0
        self._buffer: deque[AgentEvent] = deque(maxlen=max_buffer)
        self._subscribers: dict[str, SessionSubscription] = {}
        self.owner_id = owner_id
        self.closed = False
        self._retire: Callable[[], None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def close(self) -> None:
        """Release replay state and all live subscriptions for this generation."""
        if self.closed:
            return
        self.closed = True
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                loop.call_soon_threadsafe(self._release)
                return
        self._release()

    def _release(self) -> None:
        """Touch asyncio queues and runner-owned state on the runtime loop."""
        if self._retire is not None:
            self._retire()
            self._retire = None
        self._buffer.clear()
        for queue in self._subscribers.values():
            queue.close()
        self._subscribers.clear()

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
        if self.closed:
            return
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
    ) -> SessionSubscription:
        """Create a bounded queue for *consumer_id* and optionally replay history.

        Parameters
        ----------
        consumer_id:
            Unique identifier for the subscriber.
        from_sequence:
            If > 0, replay buffered events starting at this sequence number.

        Returns
        -------
        asyncio.Queue that will receive future (and replayed) events.
        """
        queue = SessionSubscription(maxsize=self._subscriber_queue_size)
        if self.closed:
            queue.close()
            return queue
        self._subscribers[consumer_id] = queue

        if from_sequence > 0:
            for ev in self._buffer:
                if ev.sequence >= from_sequence:
                    try:
                        queue.put_nowait(ev)
                    except asyncio.QueueFull:
                        logger.warning(
                            "Replay overflow for subscriber {} at seq {}",
                            consumer_id,
                            ev.sequence,
                        )
                        break

        return queue

    def unsubscribe(self, consumer_id: str) -> None:
        """Remove *consumer_id* so it no longer receives events."""
        self._subscribers.pop(consumer_id, None)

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


def start_session_event_bus(
    bus: SessionEventBus,
    on_retire: Callable[[], None],
) -> None:
    """Register exactly one live generation, retiring the previous one outside the lock."""
    bus._loop = asyncio.get_running_loop()
    bus._retire = on_retire
    with _SESSION_EVENT_BUSES_LOCK:
        previous = _SESSION_EVENT_BUSES.get(bus._session_id)
        _SESSION_EVENT_BUSES[bus._session_id] = bus
    if previous is not None:
        previous.close()


def retire_session_event_bus(session_id: str, *, expected: SessionEventBus | None = None) -> None:
    """Forget this runtime's replay buffer and release waiting consumers."""
    with _SESSION_EVENT_BUSES_LOCK:
        if expected is not None and _SESSION_EVENT_BUSES.get(session_id) is not expected:
            return
        bus = _SESSION_EVENT_BUSES.pop(session_id, None)
    if bus is not None:
        bus.close()
