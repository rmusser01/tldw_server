"""In-memory append-only event store for chat loop runs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal

from tldw_Server_API.app.core.Chat.chat_loop_schemas import ChatLoopEvent, ChatLoopEventType


@dataclass(frozen=True)
class ChatLoopCheckpoint:
    run_id: str
    checkpoint_seq: int
    last_seq: int
    dropped_events: int


@dataclass(frozen=True)
class ChatLoopReplayState:
    run_id: str
    last_seq: int
    checkpoint_seq: int
    tail_events: list[ChatLoopEvent]


class InMemoryChatLoopStore:
    """Stores chat loop events keyed by run ID and supports cursor replay."""

    def __init__(self) -> None:
        self._events: dict[str, list[ChatLoopEvent]] = defaultdict(list)
        self._checkpoints: dict[str, ChatLoopCheckpoint] = {}
        # Checkpoints can drop the original proposal or resolution from the replay tail.
        self._approvals: dict[tuple[str, str], str | None] = {}
        self._lock = RLock()

    def append(self, run_id: str, event: ChatLoopEventType, data: dict[str, Any]) -> ChatLoopEvent:
        """Append one event and return the canonical stored envelope."""
        with self._lock:
            if self._terminal_event(run_id):
                raise ValueError("run already ended")
            checkpoint = self._checkpoints.get(run_id)
            base_seq = checkpoint.last_seq if checkpoint is not None else 0
            if self._events[run_id]:
                base_seq = self._events[run_id][-1].seq
            next_seq = base_seq + 1
            record = ChatLoopEvent(
                run_id=run_id,
                seq=next_seq,
                event=event,
                data=data,
            )
            approval_id = data.get("approval_id")
            if event in {"approval_required", "approval_resolved"}:
                if not isinstance(approval_id, str) or not approval_id:
                    raise ValueError("approval ID required")
                key = (run_id, approval_id)
                if event == "approval_required":
                    if key in self._approvals:
                        raise ValueError("approval already proposed")
                    self._approvals[key] = None
                else:
                    decision = data.get("decision")
                    if key not in self._approvals or self._approvals[key] is not None:
                        raise ValueError("approval not pending")
                    if decision not in ("approve", "reject"):
                        raise ValueError("invalid decision")
                    self._approvals[key] = decision
            self._events[run_id].append(record)
            if checkpoint is not None:
                self._checkpoints[run_id] = ChatLoopCheckpoint(
                    run_id=run_id,
                    checkpoint_seq=checkpoint.checkpoint_seq,
                    last_seq=record.seq,
                    dropped_events=checkpoint.dropped_events,
                )
            return record

    def _terminal_event(self, run_id: str) -> str | None:
        """The tail always retains the last event. Call with the store lock held."""
        events = self._events.get(run_id)
        if events and events[-1].event in {"run_complete", "run_error", "run_cancelled"}:
            return events[-1].event
        return None

    def resolve_approval(self, run_id: str, approval_id: str, decision: Literal["approve", "reject"]) -> bool:
        """Record an outstanding decision or acknowledge an identical retry."""
        with self._lock:
            key = (run_id, approval_id)
            if key not in self._approvals:
                return False
            previous = self._approvals[key]
            if previous is not None:
                return previous == decision
            if self._terminal_event(run_id):
                return False
            self.append(run_id, "approval_resolved", {"approval_id": approval_id, "decision": decision})
            return True

    def cancel(self, run_id: str) -> bool:
        """Cancel an active run once, preserving any other terminal outcome."""
        with self._lock:
            if not self._events.get(run_id):
                return False
            terminal = self._terminal_event(run_id)
            if terminal:
                return terminal == "run_cancelled"
            self.append(run_id, "run_cancelled", {})
            return True

    def finish(self, run_id: str, text: str | None) -> None:
        """Publish one complete result atomically unless cancellation already won."""
        with self._lock:
            if self._terminal_event(run_id):
                return
            if not text:
                self.append(run_id, "run_error", {"error": "Chat loop failed"})
                return
            self.append(run_id, "llm_chunk", {"text": text})
            self.append(run_id, "llm_complete", {})
            self.append(run_id, "assistant_message_committed", {"content": text})
            self.append(run_id, "run_complete", {})

    def list_after(self, run_id: str, seq: int) -> list[ChatLoopEvent]:
        """List all events for run_id where event.seq > seq."""
        with self._lock:
            return [event for event in self._events.get(run_id, []) if event.seq > seq]

    def compact(self, run_id: str, *, keep_tail: int = 200) -> ChatLoopCheckpoint | None:
        """Drop old events while preserving a checkpoint and sequence continuity."""
        if keep_tail < 1:
            keep_tail = 1

        with self._lock:
            events = self._events.get(run_id, [])
            if len(events) <= keep_tail:
                return None

            dropped_count = len(events) - keep_tail
            dropped_until_seq = events[dropped_count - 1].seq
            tail = events[-keep_tail:]
            last_seq = tail[-1].seq

            existing = self._checkpoints.get(run_id)
            total_dropped = dropped_count + (existing.dropped_events if existing else 0)
            checkpoint = ChatLoopCheckpoint(
                run_id=run_id,
                checkpoint_seq=dropped_until_seq,
                last_seq=last_seq,
                dropped_events=total_dropped,
            )

            self._events[run_id] = tail
            self._checkpoints[run_id] = checkpoint
            return checkpoint

    def replay(self, run_id: str) -> ChatLoopReplayState | None:
        """Return checkpoint + tail state that clients can use to rebuild run state."""
        with self._lock:
            events = list(self._events.get(run_id, []))
            checkpoint = self._checkpoints.get(run_id)
            if not events and checkpoint is None:
                return None

            tail_last_seq = events[-1].seq if events else 0
            checkpoint_seq = checkpoint.checkpoint_seq if checkpoint else 0
            last_seq = max(tail_last_seq, checkpoint.last_seq if checkpoint else 0)

            return ChatLoopReplayState(
                run_id=run_id,
                last_seq=last_seq,
                checkpoint_seq=checkpoint_seq,
                tail_events=events,
            )
