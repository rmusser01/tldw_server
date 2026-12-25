"""Track the initial sandbox workspace and safe idle file-change checkpoints."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.base import EventConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import SessionEventBus
from tldw_Server_API.app.core.Agent_Client_Protocol.events import (
    AgentEvent,
    AgentEventKind,
)

# Event kinds that represent file mutations and should trigger a checkpoint.
_FILE_MUTATION_KINDS: frozenset[AgentEventKind] = frozenset(
    {
        AgentEventKind.FILE_CHANGE,
    }
)


class CheckpointConsumer(EventConsumer):
    """Keep a bounded index for the lifetime of an ACP sandbox handle.

    The service receives the sandbox ID. Event sequences come from the ACP
    session bus. A notification is an observation, not a pre-write hook.
    Only the snapshot before starting the run precedes agent mutations.
    """

    consumer_id: str = "checkpoint"

    def __init__(
        self,
        sandbox_service: Any,
        session_id: str,
        max_checkpoints: int = 50,
    ) -> None:
        self.consumer_id = f"checkpoint_{uuid.uuid4().hex[:8]}"
        self._service = sandbox_service
        self._session_id = session_id
        self._max_checkpoints = max_checkpoints

        # sequence -> snapshot_id
        self._checkpoints: dict[int, str] = {}

        self._bus: SessionEventBus | None = None
        self._queue: asyncio.Queue[AgentEvent] | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopped: bool = False

    # ------------------------------------------------------------------ #
    # EventConsumer interface
    # ------------------------------------------------------------------ #

    def discard(self, snapshot_ids: set[str]) -> None:
        """Drop only the identified archives, preserving concurrent additions."""
        self._checkpoints = {seq: sid for seq, sid in self._checkpoints.items() if sid not in snapshot_ids}

    async def capture(self) -> str | None:
        """Attempt a guarded snapshot without blocking the ACP transport."""
        try:
            result = await asyncio.to_thread(self._service.create_snapshot, self._session_id)
            if asyncio.iscoroutine(result):
                result = await result
            if not isinstance(result, dict):
                return None
            evicted = set(result.get("evicted_snapshot_ids") or ())
            self.discard(evicted)
            snapshot_id = result.get("snapshot_id")
            if isinstance(snapshot_id, str) and snapshot_id and snapshot_id not in evicted:
                return snapshot_id
        except Exception as exc:
            # A live interactive run normally prevents a snapshot.
            logger.debug("Sandbox checkpoint skipped (error_type={})", type(exc).__name__)
        return None

    def record(self, sequence: int, snapshot_id: str) -> None:
        """Publish only a completed snapshot with an assigned bus sequence."""
        if not self._stopped and sequence > 0:
            self._checkpoints[sequence] = snapshot_id
            self._evict_oldest()

    async def on_event(self, event: AgentEvent) -> None:
        """Checkpoint an observed file change only when the sandbox is idle."""
        if event.kind in _FILE_MUTATION_KINDS:
            snapshot_id = await self.capture()
            if snapshot_id:
                self.record(event.sequence, snapshot_id)

    async def start(self, bus: SessionEventBus) -> None:
        """Subscribe to *bus* and begin consuming events."""
        self._bus = bus
        self._queue = bus.subscribe(self.consumer_id)
        self._stopped = False
        self._task = asyncio.create_task(self._consume_loop())

    async def stop(self, *, clear: bool = False) -> None:
        """Cancel the consume loop and unsubscribe from the bus."""
        self._stopped = True
        if clear:
            self._checkpoints.clear()
        if self._bus is not None:
            self._bus.unsubscribe(self.consumer_id)
            self._bus = None
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # ------------------------------------------------------------------ #
    # Public query helpers
    # ------------------------------------------------------------------ #

    def get_checkpoints(self) -> dict[int, str]:
        """Return a copy of the ``{sequence: snapshot_id}`` mapping."""
        return dict(self._checkpoints)

    def get_nearest_checkpoint(self, target_sequence: int) -> tuple[int, str] | None:
        """Find the nearest checkpoint at or before *target_sequence*.

        Returns ``(sequence, snapshot_id)`` or ``None`` if no checkpoint
        exists at or before the target.
        """
        candidates = {seq: sid for seq, sid in self._checkpoints.items() if seq <= target_sequence}
        if not candidates:
            return None
        nearest_seq = max(candidates)
        return nearest_seq, candidates[nearest_seq]

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #

    def _evict_oldest(self) -> None:
        """Remove the oldest checkpoint if the limit is exceeded."""
        while len(self._checkpoints) > self._max_checkpoints:
            oldest_seq = min(self._checkpoints)
            del self._checkpoints[oldest_seq]

    async def _consume_loop(self) -> None:
        """Read events from the queue and dispatch to :meth:`on_event`."""
        if self._queue is None:
            return
        while not self._stopped:
            try:
                event = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=30.0,
                )
                await self.on_event(event)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
