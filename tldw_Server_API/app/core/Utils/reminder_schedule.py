"""Reminder schedule parsing shared by request validation and APScheduler registration."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger


class InvalidReminderSchedule(ValueError):
    """The effective reminder schedule cannot produce a timer."""


def build_reminder_trigger(
    schedule_kind: str,
    run_at: str | None,
    cron: str | None,
    timezone_name: str | None,
    *,
    default_timezone: str = "UTC",
) -> DateTrigger | CronTrigger:
    """Build the APS trigger from the complete schedule, preserving an explicit date offset."""
    if schedule_kind == "recurring" and not timezone_name:
        raise InvalidReminderSchedule("timezone is required for recurring schedules")
    try:
        zone = ZoneInfo(timezone_name if timezone_name is not None else default_timezone)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise InvalidReminderSchedule("invalid reminder timezone") from exc

    if schedule_kind == "one_time":
        if not run_at:
            raise InvalidReminderSchedule("run_at is required for one_time schedules")
        try:
            date = datetime.fromisoformat(run_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise InvalidReminderSchedule("invalid reminder run_at") from exc
        return DateTrigger(run_date=date if date.tzinfo else date.replace(tzinfo=zone))

    if schedule_kind != "recurring":
        raise InvalidReminderSchedule("invalid reminder schedule_kind")
    if not cron:
        raise InvalidReminderSchedule("cron is required for recurring schedules")
    try:
        trigger = CronTrigger.from_crontab(cron, timezone=zone)
        next_run = trigger.get_next_fire_time(None, datetime.now(zone))
    except (ValueError, OverflowError) as exc:
        raise InvalidReminderSchedule("invalid reminder cron") from exc
    if next_run is None:
        raise InvalidReminderSchedule("reminder cron has no next run")
    return trigger
