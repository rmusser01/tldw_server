"""Reviewable, deterministic extracts of an owned session's committed event log."""

from typing import Any

from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSessionEvent


def validate_recap(payload: dict[str, Any], session_id: int, cursor: int, source: str) -> None:
    """Accept only human-reviewed excerpts with a valid range at this checkpoint."""
    start, end, text = payload.get("start"), payload.get("end"), payload.get("text")
    if (
        source != "user" or set(payload) != {"recap_id", "source_session_id", "start", "end", "text"}
        or type(payload["source_session_id"]) is not int or payload["source_session_id"] != session_id
        or type(start) is not int or type(end) is not int or not 1 <= start <= end <= cursor
        or end - start >= 100 or not isinstance(text, str) or not text.strip() or len(text) > 2400
    ):
        raise RPGValidationError("invalid_recap")


def _describe(event: RPGSessionEvent) -> str:
    data = event.event_payload
    if event.event_type == "calendar.scheduled" and data.get("known") is False:
        return "Private schedule updated"
    if event.event_type == "calendar.advanced":
        return f"{data['reason']} — {data['days']} days"
    if event.event_type == "roll.recorded" and isinstance(data.get("result"), dict):
        check = data["result"]
        roll = check.get("roll", check)
        if isinstance(roll, dict):
            label = check.get("check_label") or roll.get("expression") or "Roll"
            outcome = {True: "succeeded", False: "failed"}.get(check.get("success")) if type(check.get("success")) is bool else None
            return f"{label} {outcome or 'rolled'} ({roll.get('total', '?')})"
    if event.event_type == "encounter.spend":
        return f"{data['actor_id']} spent {data['amount']} {data['resource']}"
    kind = event.event_type.replace(".", " ")
    for key in ("summary", "text", "title", "name", "actor_id", "quest_id", "item_id"):
        if isinstance(data.get(key), str) and data[key].strip():
            return f"{kind} — {data[key].strip()}"
    return kind


def summarize(events: list[RPGSessionEvent]) -> str:
    """Distribute space across a bounded range and never recursively summarize other recaps."""
    lines = [f"#{event.sequence_number} {_describe(event)}" for event in events if event.event_type != "recap.accepted"]
    if not lines:
        raise RPGValidationError("recap_no_play_events")
    limit = 2400 // len(lines) - 1
    return "\n".join(line if len(line) <= limit else line[:limit - 1] + "…" for line in lines)
