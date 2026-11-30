"""What a take-back undoes besides the address (TASK-15683): the automations and links an intruder set up.

``sweep_account`` runs inside the take-back, under its fresh security lock and before the address is restored.
Every enabled or configured automation of the account is paused and every active workflow run cancelled, whatever
its age; Telegram links, share links, workspace shares and prototype collaborators made in the take-back's window
are removed or revoked, and the webhook retries the lock held are dropped (queued jobs are left alone). Each kind
runs on its own: a store that cannot be reached is logged and named in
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

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import UserRegistrationException
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase, MeetingsDatabaseError
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.exceptions import ServiceInitializationError, StoragePathValidationError
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

TAKE_BACK_ACTOR = "account-take-back"
TAKEN_BACK_ERROR = "account_taken_back"  # the last_error of a meetings dispatch the sweep failed
_PAGE = 200
_RETRY_PAGE = 100
_ACTIVE_RUN_STATUSES = ("queued", "running", "paused", "waiting_human", "waiting_approval")

# The inbox notice (NotificationKind "account_taken_back" in api/v1/schemas/reminders_schemas.py).
ACCOUNT_TAKEN_BACK_KIND = "account_taken_back"
ACCOUNT_TAKEN_BACK_TITLE = "Your account was taken back"
_NAME_LIMIT = 60
_LIST_LIMIT = 10
_REMOVED_WORDS = (
    ("telegram_link", "Telegram link(s)"),
    ("share_link", "public link(s)"),
    ("workspace_share", "workspace share(s)"),
    ("shared_actor", "prototype collaborator(s)"),
    ("webhook_retry", "pending webhook retry(ies)"),
)
_PAUSED_WORDS = (
    ("workflow_schedule", "workflow schedules"),
    ("scheduled_task", "scheduled tasks"),
    ("agent_trigger", "agent triggers"),
)
_NOT_CHECKED_WORDS = (
    *_PAUSED_WORDS,
    ("telegram_link", "Telegram links"),
    ("workflow_run", "workflow runs"),
    ("webhook_retry", "webhook retries"),
    ("share_link", "public links"),
    ("workspace_share", "workspace shares"),
    ("shared_actor", "prototype collaborators"),
)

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


def _open_workflows_db() -> Any:
    """The workflows database as the webhook retry worker opens it (imported here: DB_Manager is heavy)."""
    from tldw_Server_API.app.core.DB_Management.DB_Manager import (
        create_workflows_database,
        get_content_backend_instance,
    )

    return create_workflows_database(backend=get_content_backend_instance())


def _close_workflows_db(db: Any) -> None:
    # On PostgreSQL close() closes the shared content pool; only a SQLite handle is this call's own.
    if db.backend_type != BackendType.POSTGRESQL:
        db.close()


def drop_webhook_retries(user_id: int) -> int:
    """Delete the user's pending workflow webhook retries and fail their due meetings dispatches (worker thread).

    Reads every retry row and its run: rows exist only for failed deliveries, so the table is small.
    """
    owner = str(user_id)
    dropped = 0
    db = _open_workflows_db()
    try:
        offset = 0  # advances by the rows kept: a deleted row shifts the ones after it
        while True:
            page = db.list_webhook_dlq_all(limit=_RETRY_PAGE, offset=offset)
            for row in page:
                run = db.get_run(str(row.get("run_id") or ""))
                if run is not None and str(run.user_id) == owner:
                    db.delete_webhook_dlq(dlq_id=int(row["id"]))
                    dropped += 1
                else:
                    offset += 1
            if len(page) < _RETRY_PAGE:
                break
    finally:
        _close_workflows_db(db)
    if not DatabasePaths.get_media_db_path(user_id).exists():
        return dropped
    meetings = MeetingsDatabase.for_user(user_id)
    try:
        for status in ("queued", "retrying"):  # a "processing" dispatch is claimed by a worker and left alone
            while True:
                rows = meetings.list_integration_dispatches(status=status, user_id=user_id, limit=_PAGE, offset=0)
                failed = sum(
                    1
                    for row in rows
                    if meetings.update_integration_dispatch(
                        dispatch_id=int(row["id"]),
                        status="failed",
                        attempts=int(row.get("attempts") or 0),
                        last_error=TAKEN_BACK_ERROR,
                        user_id=user_id,
                    )
                )
                dropped += failed
                if len(rows) < _PAGE or not failed:  # a failed row leaves the filter, so the offset stays 0
                    break
    finally:
        meetings.close_connection()
    return dropped


def cancel_active_workflow_runs(user_id: int) -> list[PausedItem]:
    """Cancel the user's workflow runs that are still active (worker thread).

    A blocked owner's run is otherwise cancelled only at its next start, resume or step attempt, so a run that is
    mid-step or waiting would go on after the unlock. The reason is the lock's: the engine sends no completion
    webhook for a run cancelled with it. Only tenant "default" is read: the users table holds no tenant claim.
    """
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    db = _open_workflows_db()
    try:
        engine = WorkflowEngine(db=db)
        cancelled: list[PausedItem] = []
        offset = 0  # advances by the runs kept: a cancelled run leaves the status filter
        while True:
            runs = db.list_runs(
                tenant_id="default",
                user_id=str(user_id),
                statuses=list(_ACTIVE_RUN_STATUSES),
                limit=_RETRY_PAGE,
                offset=offset,
            )
            for run in runs:
                if engine.cancel(run.run_id, reason=blocked_owners.OWNER_BLOCKED_REASON) == "applied":
                    cancelled.append(PausedItem("workflow_run", run.run_id, run.run_id))
                else:
                    offset += 1
            if len(runs) < _RETRY_PAGE:
                return cancelled
    finally:
        _close_workflows_db(db)


async def _revoke_in_window(
    rows: list[dict[str, Any]], since: datetime, revoke: Callable[[Any], Awaitable[Any]]
) -> int:
    """Revoke the rows created after ``since`` and return how many were.

    A blank or unparseable ``created_at`` counts as inside the window: the row is revoked, not skipped. The filter is
    in Python so that both backends run the same code (a PostgreSQL datetime, SQLite ISO text).
    """
    count = 0
    for row in rows:
        created = parse_iso_utc(row.get("created_at"))
        if (created is None or created > since) and await revoke(row["id"]):
            count += 1
    return count


def _table_never_created(exc: BaseException) -> bool:
    """A store whose table does not exist holds nothing of the account (a PostgreSQL store has no prototype tables)."""
    return isinstance(exc, asyncpg.UndefinedTableError) or (
        isinstance(exc, sqlite3.OperationalError) and str(exc).startswith("no such table")
    )


async def _sweep_kind(user_id: int, report: SweepReport, kind: str, work: Callable[[], Awaitable[None]]) -> None:
    """Run one kind; a store error is logged and, unless an earlier attempt completed the kind, reported."""
    try:
        await work()
    except _SWEEP_NONCRITICAL_EXCEPTIONS as exc:
        if not _table_never_created(exc):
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

    def _removed(kind: str, count: int) -> None:
        if count:
            report.removed[kind] = report.removed.get(kind, 0) + count

    async def telegram() -> None:
        repo = TelegramRuntimeRepo(db_pool=await get_db_pool())
        _removed("telegram_link", await repo.delete_actor_links_for_user_since(auth_user_id=user_id, since=since))

    async def retries() -> None:
        _removed("webhook_retry", await asyncio.to_thread(drop_webhook_retries, user_id))

    async def share_links() -> None:
        repo = SharedWorkspaceRepo(db_pool=await get_db_pool())
        rows = [row for row in await repo.list_tokens_for_user(user_id) if not row.get("revoked_at")]
        _removed("share_link", await _revoke_in_window(rows, since, repo.revoke_token))

    async def workspace_shares() -> None:
        repo = SharedWorkspaceRepo(db_pool=await get_db_pool())
        rows = await repo.list_active_shares_for_owner(user_id)
        _removed("workspace_share", await _revoke_in_window(rows, since, repo.revoke_share))

    async def shared_actors() -> None:
        repo = PrototypeWorkspacesRepo(db_pool=await get_db_pool())
        rows = await repo.list_active_shared_actors_for_owner(owner_user_id=user_id)
        _removed("shared_actor", await _revoke_in_window(rows, since, repo.revoke_shared_actor))

    await _sweep_kind(user_id, report, "workflow_schedule", _paused(pause_workflow_schedules))
    await _sweep_kind(user_id, report, "scheduled_task", _paused(pause_scheduled_tasks))
    await _sweep_kind(user_id, report, "agent_trigger", _paused(disable_agent_triggers))
    await _sweep_kind(user_id, report, "telegram_link", telegram)
    await _sweep_kind(user_id, report, "webhook_retry", retries)
    await _sweep_kind(user_id, report, "workflow_run", _paused(cancel_active_workflow_runs))
    await _sweep_kind(user_id, report, "share_link", share_links)
    await _sweep_kind(user_id, report, "workspace_share", workspace_shares)
    await _sweep_kind(user_id, report, "shared_actor", shared_actors)


def _clean(name: str) -> str:
    """A name as the notice shows it: control characters and line breaks become spaces, cut to 60 characters."""
    return "".join(ch if ch.isprintable() else " " for ch in name)[:_NAME_LIMIT]


def _listed(names: list[str]) -> str:
    """At most ten names, then how many more there are."""
    more = len(names) - _LIST_LIMIT
    shown = ", ".join(names[:_LIST_LIMIT])
    return f"{shown}, and {more} more" if more > 0 else shown


def take_back_notice_message(report: SweepReport) -> str:
    """The inbox text that tells the owner what the take-back did. Names in it were chosen by whoever made them."""
    when = f"since {report.since:%Y-%m-%d}" if report.since is not None else "recently"
    parts = [
        "Your sessions were ended, your password was replaced (set a new one with Forgot password), and API keys "
        f"created {when} were suspended. SSO links added since then were removed."
    ]
    removed = [
        f"{report.removed[kind]} {words}"
        for kind, words in _REMOVED_WORDS
        if report.removed.get(kind) and kind not in report.not_checked
    ]
    if removed:
        parts.append(f"Also removed: {', '.join(removed)}.")
    by_kind: dict[str, list[str]] = {}
    for item in report.paused:
        by_kind.setdefault(item.kind, []).append(_clean(item.name or item.item_id))
    automations = [f"{words}: {_listed(by_kind[kind])}" for kind, words in _PAUSED_WORDS if by_kind.get(kind)]
    if automations:
        parts.append(
            f"These automations were paused; review each before you turn it back on: {'; '.join(automations)}."
        )
    else:
        parts.append("No automations were active.")
    if by_kind.get("workflow_run"):
        parts.append(f"Workflow runs cancelled: {_listed(by_kind['workflow_run'])}.")
    if automations:
        parts.append("Names are shown as they were typed.")
    if by_kind.get("agent_trigger"):
        parts.append("Change an agent trigger's secret before you turn it back on.")
    unchecked = [words for kind, words in _NOT_CHECKED_WORDS if kind in report.not_checked]
    if unchecked:
        parts.append(f"Could not check {', '.join(unchecked)}; review them yourself.")
    return " ".join(parts)


def _write_notice_in_user_db(user_id: int, message: str, dedupe_key: str) -> None:
    with CollectionsDatabase.for_user(user_id=user_id) as db:
        db.create_user_notification(
            kind=ACCOUNT_TAKEN_BACK_KIND,
            title=ACCOUNT_TAKEN_BACK_TITLE,
            message=message,
            severity="warning",
            source_domain="auth_session",
            link_type="settings_route",
            link_url="/settings/sessions",
            dedupe_key=dedupe_key,
        )


async def write_take_back_notice(user_id: int, report: SweepReport, *, valid_after: datetime) -> bool:
    """Put the notice in the owner's inbox; False, logged, when it could not be written (the take-back stands)."""
    dedupe_key = f"{ACCOUNT_TAKEN_BACK_KIND}:{user_id}:{int(valid_after.timestamp())}"
    try:
        await asyncio.to_thread(_write_notice_in_user_db, user_id, take_back_notice_message(report), dedupe_key)
    except _SWEEP_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Take-back notice of user {} not written ({})", user_id, type(exc).__name__)
        return False
    return True
