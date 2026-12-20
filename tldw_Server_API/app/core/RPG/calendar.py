"""Advance fictional time from explicit, replayable owner actions."""

from dataclasses import replace
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from .errors import RPGValidationError
from .models import RPGSnapshotState
from .progression import Command, Identifier, Text

CALENDAR_IDS = {
    "calendar.configured": "calendar_id",
    "calendar.advanced": "advance_id",
    "calendar.scheduled": "schedule_id",
}


class Configure(Command):
    """Define equal-length months without resetting absolute deadlines."""

    calendar_id: Literal["world"]
    months: list[Annotated[str, Field(min_length=1, max_length=32)]] = Field(min_length=1, max_length=24)
    month_length: int = Field(ge=1, le=100)


class Schedule(Command):
    """A known event or a private reminder at an absolute day."""

    schedule_id: Identifier
    day: int = Field(ge=2, le=10_000_000)
    title: Text
    known: bool = True
    quest_id: Identifier | None = None


class Advance(Command):
    """Require the same starting day that the owner previewed."""

    advance_id: Identifier
    from_day: int = Field(ge=1)
    days: int = Field(ge=1, le=10000)
    reason: Literal["Travel", "Rest", "Decision"]


def reduce_calendar(state: RPGSnapshotState, kind: str, data: dict[str, Any]) -> RPGSnapshotState:
    """Resolve crossed deadlines once, in day order, in the same snapshot."""
    calendar = state.calendar or {
        "day": 1,
        "months": ["Dawn", "Highsun", "Dusk", "Frost"],
        "month_length": 30,
        "schedule": {},
    }
    day = calendar["day"]
    schedule = dict(calendar["schedule"])
    try:
        if kind == "calendar.configured":
            config = Configure.model_validate(data)
            if len(set(config.months)) != len(config.months):
                raise RPGValidationError("duplicate_month")
            return replace(state, calendar={**calendar, "months": config.months, "month_length": config.month_length})
        if kind == "calendar.scheduled":
            event = Schedule.model_validate(data)
            if event.day <= day or event.schedule_id in schedule:
                raise RPGValidationError("invalid_schedule")
            if event.quest_id and (not event.known or state.quests.get(event.quest_id, {}).get("status") != "active"):
                raise RPGValidationError("deadline_requires_active_quest")
            schedule[event.schedule_id] = event.model_dump(exclude_none=True)
            return replace(state, calendar={**calendar, "schedule": schedule})
        move = Advance.model_validate(data)
    except ValidationError as exc:
        raise RPGValidationError("invalid_calendar_command") from exc
    end = day + move.days
    if day != move.from_day or end > 10_000_000:
        raise RPGValidationError("invalid_day")
    quests = dict(state.quests)
    for key, row in sorted(schedule.items(), key=lambda x: (x[1]["day"], x[0])):
        if not day < row["day"] <= end or "resolved_day" in row:
            continue
        quest_id = row.get("quest_id")
        if quest_id and quests[quest_id]["status"] == "active":
            quests[quest_id] = {**quests[quest_id], "status": "failed"}
        schedule[key] = {**row, "resolved_day": row["day"]}
    return replace(state, calendar={**calendar, "schedule": schedule, "day": end}, quests=quests)
