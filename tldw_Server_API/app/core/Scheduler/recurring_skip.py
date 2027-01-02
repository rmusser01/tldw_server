"""Skip overlapping recurring dispatches until both the queue and business run settle."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from uuid import UUID

from .base import Task, TaskStatus
from .base.exceptions import SchedulerError

if TYPE_CHECKING:
    from ..DB_Management.Workflows_Scheduler_DB import WorkflowSchedule, WorkflowsSchedulerDB
    from .base.queue_backend import QueueBackend
    from .base.registry import TaskRegistry


# Only a missing task can age out. The publishing request has a shorter timeout
# than this grace window, and a visible task or workflow never expires by age.
_PUBLISH_GRACE = timedelta(minutes=5)
_skip_run_id: ContextVar[str | None] = ContextVar("scheduler_skip_run_id", default=None)


class RecurringOverlap(SchedulerError):
    """Another occurrence owns this schedule."""


class RecurringScheduleChanged(SchedulerError):
    """The schedule was deleted, reassigned, or disabled before skip admission."""


def current_skip_run_id() -> str | None:
    """Read the worker-selected workflow identity without accepting a client-supplied run ID."""
    return _skip_run_id.get()


async def execute_task(registry: TaskRegistry, task: Task) -> Any:
    """Bind skip-mode workflow execution to its stable queue ID across lease recovery."""
    tracked = task.handler == "workflow_run" and (task.metadata or {}).get("recurring_skip") is True
    token = _skip_run_id.set(UUID(task.id).hex if tracked else None)
    try:
        return await registry.execute_handler(task.handler, task.payload)
    finally:
        _skip_run_id.reset(token)


@dataclass(frozen=True)
class RecurringSkip:
    """Reserve a schedule by comparing the prior durable receipt at publication time."""

    db: WorkflowsSchedulerDB
    schedule_id: str
    expected_schedule: WorkflowSchedule | None = None

    async def claim(self, backend: QueueBackend, task: Task) -> None:
        """Reject a live predecessor and arbitrate simultaneous fires with one conditional update."""
        expected = await asyncio.to_thread(
            self.db.get_skip_claim, self.schedule_id, expected_schedule=self.expected_schedule
        )
        if expected:
            previous = json.loads(expected)
            # The first publisher may have stopped before inserting the task.
            # A retry of that same slot is deduplicated by the queue receipt.
            if previous["task_id"] != task.id and await self._active(backend, previous):
                raise RecurringOverlap("A previous scheduled run is active")
        receipt = json.dumps({
            "task_id": task.id,
            "workflow": task.handler == "workflow_run",
            "reserved_at": datetime.now(timezone.utc).isoformat(),
        })
        if not await asyncio.to_thread(
            self.db.replace_skip_claim,
            self.schedule_id,
            expected,
            receipt,
            expected_schedule=self.expected_schedule,
        ):
            current = await asyncio.to_thread(
                self.db.get_skip_claim, self.schedule_id, expected_schedule=self.expected_schedule
            )
            if current and json.loads(current)["task_id"] == task.id:
                # Confirming a skip here could lose the slot if the winner never publishes.
                raise SchedulerError("Concurrent dispatch of the same occurrence needs a receipt")
            if current is None or current == expected:
                latest = await asyncio.to_thread(self.db.get_schedule, self.schedule_id)
                same_scope = latest is not None and (
                    self.expected_schedule is None
                    or (latest.tenant_id, latest.user_id)
                    == (self.expected_schedule.tenant_id, self.expected_schedule.user_id)
                )
                if same_scope and latest is not None and latest.enabled and (latest.concurrency_mode or "skip").lower() != "skip":
                    raise SchedulerError("Schedule switched out of skip mode during admission")
                raise RecurringScheduleChanged("Schedule is no longer active for skip admission")
            raise RecurringOverlap("Schedule changed during admission")
        task.metadata["recurring_skip"] = True

    @staticmethod
    async def _active(backend: QueueBackend, receipt: dict[str, Any]) -> bool:
        previous = await backend.get_task(receipt["task_id"])
        if previous is None:
            if datetime.now(timezone.utc) - datetime.fromisoformat(receipt["reserved_at"]) < _PUBLISH_GRACE:
                return True
        elif previous.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.DEAD, TaskStatus.CANCELLED}:
            return True
        if not receipt["workflow"]:
            return False

        return await asyncio.to_thread(RecurringSkip._workflow_active, UUID(receipt["task_id"]).hex)

    @staticmethod
    def _workflow_active(run_id: str) -> bool:
        """Follow engine status even after queue retention removes an acknowledged task."""
        # The async handler may already have acknowledged its Scheduler task.
        from .handlers.workflows import _get_wf_db

        db = _get_wf_db()
        try:
            run = db.get_run(run_id)
            return run is not None and run.status not in {"succeeded", "failed", "cancelled"}
        finally:
            if db.backend is None:
                db.close()
