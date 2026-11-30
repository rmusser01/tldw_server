"""What a take-back undoes besides the address (TASK-15683): the automations and links an intruder set up.

``sweep_account`` runs inside the take-back, under its fresh security lock and before the address is restored.
Every enabled or configured automation of the account is paused, whatever its age; Telegram links made in the
take-back's window are removed. Each kind runs on its own: a store that cannot be reached is logged and named in
``SweepReport.not_checked`` and never fails the take-back. A cancellation is not caught, so the account stays
locked and the next take-back sweeps again.

This module must not import ``account_lock`` (which imports it).
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import UserRegistrationException
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabaseError
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.exceptions import ServiceInitializationError, StoragePathValidationError

TAKE_BACK_ACTOR = "account-take-back"
_PAGE = 200

# A copy of account_lock._ACCOUNT_LOCK_NONCRITICAL_EXCEPTIONS plus what the per-user stores raise; no BaseException
# member, so a cancellation propagates.
_SWEEP_NONCRITICAL_EXCEPTIONS = (
    UserRegistrationException,  # the AuthNZ DatabaseError that get_db_pool() raises
    ServiceInitializationError,
    sqlite3.Error,
    asyncpg.PostgresError,
    asyncpg.InterfaceError,  # a closed pool; not a PostgresError
    OSError,
    RuntimeError,
    ValueError,
    TimeoutError,
    BackendDatabaseError,  # the DB_Management backends
    StoragePathValidationError,  # a per-user path that does not resolve
    MeetingsDatabaseError,
    KeyError,
    TypeError,
    AttributeError,
)


@dataclass(frozen=True)
class PausedItem:
    """One automation the sweep paused (``kind`` "workflow_run": one it cancelled)."""

    kind: str  # "workflow_schedule", "scheduled_task", "agent_trigger", "workflow_run"
    item_id: str
    name: str


@dataclass
class SweepReport:
    """What a take-back's sweep did; filled in by ``sweep_account`` across every attempt."""

    since: datetime | None = None
    paused: list[PausedItem] = field(default_factory=list)
    removed: dict[str, int] = field(default_factory=dict)  # "telegram_link", "webhook_retry", "share_link", ...
    not_checked: set[str] = field(default_factory=set)
    checked: set[str] = field(default_factory=set)

    def audit_metadata(self) -> dict[str, Any]:
        paused: dict[str, list[str]] = {}
        for item in self.paused:
            paused.setdefault(item.kind, []).append(item.item_id)
        return {"paused": paused, "removed": dict(self.removed), "not_checked": sorted(self.not_checked)}


def pause_workflow_schedules(user_id: int) -> list[PausedItem]:
    """Disable the user's enabled workflow schedules (runs in a worker thread)."""
    db = WorkflowsSchedulerDB(user_id=user_id)
    paused: list[PausedItem] = []
    try:
        offset = 0
        while True:
            page = db.list_all_schedules(user_id=str(user_id), limit=_PAGE, offset=offset)
            for schedule in page:
                if schedule.enabled and db.update_schedule(schedule.id, {"enabled": False}):
                    paused.append(PausedItem("workflow_schedule", schedule.id, schedule.name or ""))
            if len(page) < _PAGE:
                return paused
            offset += _PAGE
    finally:
        # A SQLite backend is the process-wide shared instance and is never closed.
        if db.backend.config.backend_type == BackendType.POSTGRESQL:
            db.backend.get_pool().close_all()


def pause_scheduled_tasks(user_id: int) -> list[PausedItem]:
    """Pause the user's configured scheduled-task definitions (runs in a worker thread)."""
    db = ScheduledTasksDatabase.for_user(user_id)
    if not db.db_path.exists() or not db.schema_present():
        return []
    paused: list[PausedItem] = []
    done: set[str] = set()
    while True:
        # A paused row leaves the "configured" filter, so the offset stays 0.
        rows, _total = db.list_definitions(user_id, lifecycle="configured", limit=_PAGE, offset=0)
        fresh = [row for row in rows if row.id not in done]
        for row in fresh:
            done.add(row.id)
            db.update_definition(
                owner_id=user_id,
                definition_id=row.id,
                patch={"lifecycle": "paused", "updated_by": TAKE_BACK_ACTOR},
            )
            db.create_audit_event(
                owner_id=user_id,
                definition_id=row.id,
                event_type="definition.paused",
                actor=TAKE_BACK_ACTOR,
                summary="Paused by an account take-back",
                before={"lifecycle": "configured"},
                after={"lifecycle": "paused"},
            )
            paused.append(PausedItem("scheduled_task", row.id, row.name or ""))
        if len(rows) < _PAGE or not fresh:  # no fresh row: a full page that stayed configured must not loop
            return paused


def disable_agent_triggers(user_id: int) -> list[PausedItem]:
    """Disable the user's enabled agent webhook triggers (runs in a worker thread)."""
    db = ACPSessionsDB()
    try:
        paused = []
        for trigger in db.list_webhook_triggers(user_id):
            if trigger.get("enabled") and db.update_webhook_trigger(trigger["id"], {"enabled": 0}):
                paused.append(PausedItem("agent_trigger", str(trigger["id"]), str(trigger.get("name") or "")))
        return paused
    finally:
        db.close()  # its thread-local connection is otherwise never closed


async def _sweep_kind(user_id: int, report: SweepReport, kind: str, work: Callable[[], Awaitable[None]]) -> None:
    """Run one kind; a store error is logged and, unless an earlier attempt completed the kind, reported."""
    try:
        await work()
    except _SWEEP_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Take-back sweep of user {}: {} not checked ({})", user_id, kind, type(exc).__name__)
        if kind not in report.checked:
            report.not_checked.add(kind)
        return
    report.not_checked.discard(kind)
    report.checked.add(kind)


async def sweep_account(user_id: int, *, since: datetime, report: SweepReport) -> None:
    """Pause the account's automations and remove what was bound since ``since``; see the module docstring."""

    def _paused(pause: Callable[[int], list[PausedItem]]) -> Callable[[], Awaitable[None]]:
        async def work() -> None:
            report.paused.extend(await asyncio.to_thread(pause, user_id))

        return work

    async def telegram() -> None:
        repo = TelegramRuntimeRepo(db_pool=await get_db_pool())
        count = await repo.delete_actor_links_for_user_since(auth_user_id=user_id, since=since)
        if count:
            report.removed["telegram_link"] = report.removed.get("telegram_link", 0) + count

    await _sweep_kind(user_id, report, "workflow_schedule", _paused(pause_workflow_schedules))
    await _sweep_kind(user_id, report, "scheduled_task", _paused(pause_scheduled_tasks))
    await _sweep_kind(user_id, report, "agent_trigger", _paused(disable_agent_triggers))
    await _sweep_kind(user_id, report, "telegram_link", telegram)
