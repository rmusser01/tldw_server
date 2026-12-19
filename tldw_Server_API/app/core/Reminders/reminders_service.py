from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    CollectionsDatabase,
    ReminderTaskRow,
    UserNotificationRow,
)

MIN_SNOOZE_MINUTES = 1
MAX_SNOOZE_MINUTES = 10080
SNOOZE_TASK_TITLE_PREFIX = "Snoozed: "
SNOOZED_NOTIFICATIONS_SCAN_SIZE = 250


@dataclass(frozen=True)
class NotificationSnoozeMatch:
    task_ids: tuple[str, ...]
    run_at: str | None


def _build_snooze_task_title(title: str) -> str:
    return f"{SNOOZE_TASK_TITLE_PREFIX}{title}"


def _notification_snooze_signature(notification: UserNotificationRow) -> tuple[str, str, str, str, str]:
    return (
        str(notification.title or ""),
        str(notification.message or ""),
        str(notification.link_type or ""),
        str(notification.link_id or ""),
        str(notification.link_url or ""),
    )


def _task_snooze_signature(task: ReminderTaskRow) -> tuple[str, str, str, str, str] | None:
    title = str(task.title or "")
    if not _is_active_one_time_task(task) or not title.startswith(SNOOZE_TASK_TITLE_PREFIX):
        return None
    return (
        title[len(SNOOZE_TASK_TITLE_PREFIX) :],
        str(task.body or ""),
        str(task.link_type or ""),
        str(task.link_id or ""),
        str(task.link_url or ""),
    )


def _is_active_one_time_task(task: ReminderTaskRow) -> bool:
    """Return whether a task is an enabled one-time reminder with a fire time."""
    return task.schedule_kind == "one_time" and bool(task.enabled) and bool(task.run_at)


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _select_notification_snooze_task(
    notification: UserNotificationRow,
    candidates: Sequence[ReminderTaskRow],
) -> ReminderTaskRow:
    """Choose the nearest task from a nonempty list of historical candidates."""

    dismissed_at = _parse_iso_datetime(notification.dismissed_at)
    if dismissed_at is None:
        return min(candidates, key=lambda task: (str(task.created_at or ""), str(task.run_at or ""), task.id))

    ranked_candidates: list[tuple[float, str, str, str, ReminderTaskRow]] = []
    for task in candidates:
        created_at = _parse_iso_datetime(task.created_at) or _parse_iso_datetime(task.run_at)
        delta_seconds = abs((created_at - dismissed_at).total_seconds()) if created_at else float("inf")
        ranked_candidates.append(
            (
                delta_seconds,
                str(task.created_at or ""),
                str(task.run_at or ""),
                task.id,
                task,
            )
        )
    ranked_candidates.sort(key=lambda item: item[:-1])
    return ranked_candidates[0][-1]


class RemindersService:
    """Domain service for notification snooze reminder behavior."""

    def __init__(
        self,
        user_id: int | str,
        *,
        collections_db: CollectionsDatabase | None = None,
    ) -> None:
        self.user_id = int(user_id)
        self.collections = collections_db or CollectionsDatabase.for_user(self.user_id)

    def _resolve_snoozes(
        self, connection: Any, *, include_legacy: bool
    ) -> dict[int, tuple[UserNotificationRow, ReminderTaskRow]]:
        """Assign each active task once, reserving explicit ownership before historical matches."""
        db = self.collections
        active = {
            task.id: task
            for task in db.list_reminder_tasks(include_disabled=False, connection=connection)
            if _is_active_one_time_task(task)
        }
        if not active:
            return {}
        linked_ids = active.keys() & set(
            db.list_user_notification_snooze_task_ids(include_undismissed=True, connection=connection)
        )
        linked_rows = db.list_user_notifications_by_snooze_task_ids(
            linked_ids, include_undismissed=True, connection=connection
        )
        matches = {}
        for row in sorted(linked_rows, key=lambda row: row.id):
            # Even an old partial link (written before dismissal) owns its task.
            if row.snooze_task_id is None:
                continue
            task = active.pop(row.snooze_task_id, None)
            if task is not None:
                matches[row.id] = (row, task)
        if not include_legacy:
            return matches

        remaining = defaultdict(list)
        for task in active.values():
            signature = _task_snooze_signature(task)
            if signature is not None:
                remaining[signature].append(task)

        offset = 0
        while remaining:
            page = db.list_user_legacy_snooze_candidate_notifications(
                limit=SNOOZED_NOTIFICATIONS_SCAN_SIZE, offset=offset, connection=connection
            )
            for row in page:
                signature = _notification_snooze_signature(row)
                candidates = remaining.get(signature)
                if candidates:
                    task = _select_notification_snooze_task(row, candidates)
                    matches[row.id] = (row, task)
                    candidates.remove(task)
                    if not candidates:
                        del remaining[signature]
            if len(page) < SNOOZED_NOTIFICATIONS_SCAN_SIZE:
                break
            offset += len(page)
        return matches

    def list_notification_snoozes(
        self, *, notifications: Sequence[UserNotificationRow]
    ) -> dict[int, NotificationSnoozeMatch]:
        requested = {row.id for row in notifications if row.dismissed_at}
        if not requested:
            return {}
        with self.collections.notification_snooze_snapshot() as connection:
            matches = self._resolve_snoozes(
                connection, include_legacy=any(row.dismissed_at and row.snooze_task_id is None for row in notifications)
            )
        return {
            row.id: NotificationSnoozeMatch((task.id,), task.run_at)
            for row, task in matches.values()
            if row.id in requested and row.dismissed_at
        }

    def list_snoozed_notifications(
        self, *, limit: int = 100, offset: int = 0
    ) -> tuple[list[UserNotificationRow], dict[int, NotificationSnoozeMatch], int]:
        with self.collections.notification_snooze_snapshot() as connection:
            matches = self._resolve_snoozes(connection, include_legacy=True)
        dismissed = sorted(
            ((row, task) for row, task in matches.values() if row.dismissed_at),
            key=lambda pair: (pair[0].created_at, pair[0].id),
            reverse=True,
        )
        start = max(0, int(offset))
        page = dismissed[start : start + max(1, int(limit))]
        return (
            [row for row, _ in page],
            {row.id: NotificationSnoozeMatch((task.id,), task.run_at) for row, task in page},
            len(dismissed),
        )

    def _retire_snooze(self, source: UserNotificationRow, connection: Any) -> list[str]:
        db = self.collections
        task_id = source.snooze_task_id
        if task_id:
            owners = db.list_user_notifications_by_snooze_task_ids(
                [task_id], include_undismissed=True, connection=connection
            )
            if source.id != min(row.id for row in owners):
                return []
        elif task_id is None and source.dismissed_at:
            match = self._resolve_snoozes(connection, include_legacy=True).get(source.id)
            if match is not None:
                task_id = match[1].id
        if not task_id:
            return []
        try:
            task = db.get_reminder_task(task_id, connection=connection, for_update=True)
        except KeyError:
            return []
        if _is_active_one_time_task(task) and db.delete_reminder_task(task.id, connection=connection):
            return [task.id]
        return []

    def cancel_notification_snooze(self, *, notification_id: int) -> list[str]:
        db = self.collections
        with db.reminder_transaction(changing_snooze=True) as connection:
            source = db.get_user_notification(notification_id, connection=connection, for_update=True)
            removed = self._retire_snooze(source, connection)
            if not db.set_user_notification_snooze_task(notification_id, "", connection=connection):
                raise KeyError("user_notification_not_found")
            return removed

    def snooze_notification(self, *, notification_id: int, minutes: int = 30) -> ReminderTaskRow:
        task, _ = self.replace_notification_snooze(notification_id=notification_id, minutes=minutes)
        return task

    def replace_notification_snooze(
        self, *, notification_id: int, minutes: int = 30
    ) -> tuple[ReminderTaskRow, list[str]]:
        """Replace the timer and return both scheduler changes after commit."""
        if minutes < MIN_SNOOZE_MINUTES or minutes > MAX_SNOOZE_MINUTES:
            raise ValueError(f"minutes must be between {MIN_SNOOZE_MINUTES} and {MAX_SNOOZE_MINUTES}")

        db = self.collections
        with db.reminder_transaction(changing_snooze=True) as connection:
            source = db.get_user_notification(notification_id, connection=connection, for_update=True)
            removed = self._retire_snooze(source, connection)
            task_id = db.create_reminder_task(
                title=_build_snooze_task_title(source.title),
                body=source.message,
                schedule_kind="one_time",
                run_at=(datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat(),
                cron=None,
                timezone="UTC",
                enabled=True,
                link_type=source.link_type,
                link_id=source.link_id,
                link_url=source.link_url,
                connection=connection,
            )
            if not db.set_user_notification_snooze_task(notification_id, task_id, dismiss=True, connection=connection):
                raise KeyError("user_notification_not_found")
            return db.get_reminder_task(task_id, connection=connection), removed
