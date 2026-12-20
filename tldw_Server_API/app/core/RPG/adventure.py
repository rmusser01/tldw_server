"""Import bounded, reviewed copies of passages from the owner's ingested media."""

import hashlib
import re
from dataclasses import replace
from typing import Any, Literal

from pydantic import Field, ValidationError

from .errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from .models import RPGSnapshotState
from .progression import Command
from .rules.source_validation import media_belongs_to_owner

_SECTION = re.compile(
    r"^(?:#{1,6}\s*)?(scene|map|npc|encounter|treasure|objective|quest|location|character)s?(?=$|\s|:|-)",
    re.IGNORECASE,
)
_ALIASES = {"quest": "objective", "character": "npc", "location": "map"}


class Choice(Command):
    """A deliberate visibility decision for a previewed passage."""

    index: int = Field(ge=0)
    visibility: Literal["private", "hidden", "players", "table"]


class Review(Command):
    """Publish selected source sections without accepting client-supplied text."""

    media_id: int = Field(gt=0)
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_last_event_sequence: int = Field(ge=0)
    sections: list[Choice] = Field(min_length=1, max_length=100)


def passages(text: str) -> list[dict[str, Any]]:
    """Split Markdown or labeled plain text into source-addressed passages."""
    result: list[dict[str, Any]] = []
    kind = "scene"
    lines: list[str] = []
    first = 1

    def flush() -> None:
        if lines:
            result.append({"index": len(result), "line": first, "kind": kind, "text": "\n".join(lines)})
            lines.clear()
            if len(result) > 500:
                raise RPGValidationError("adventure_too_many_sections")

    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        match = _SECTION.match(stripped)
        if match or stripped.startswith("#"):
            flush()
            name = match[1].lower() if match else "scene"
            kind = _ALIASES.get(name, name)
        for offset in range(0, len(stripped), 1500):
            part = stripped[offset : offset + 1500]
            if sum(len(s) + 1 for s in lines) + len(part) > 1500:
                flush()
            if not lines:
                first = number
            lines.append(part)
    flush()
    return result


def preview(db: Any, owner: int, media_id: int) -> dict[str, Any]:
    """Load only readable content from the existing user-scoped media repository."""
    row = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not row or not media_belongs_to_owner(media=row, owner_user_id=owner, media_db=db):
        raise RPGNotFoundError("adventure_source_unavailable")
    text = row.get("content")
    if not isinstance(text, str) or not text.strip() or len(text) > 750000:
        raise RPGValidationError("adventure_text_required_or_too_large")
    return {"media_id": media_id, "revision": hashlib.sha256(text.encode()).hexdigest(), "sections": passages(text)}


def publish(db: Any, owner: int, review: Review) -> dict[str, Any]:
    """Re-read the pinned source and assemble one atomic owner event."""
    draft = preview(db, owner, review.media_id)
    if draft["revision"] != review.revision:
        raise RPGConflictError("adventure_source_changed")
    sections = draft["sections"]
    chosen: dict[str, Any] = {}
    for item in review.sections:
        key = f"{review.media_id}-{item.index}"
        if key in chosen or item.index >= len(sections):
            raise RPGValidationError("invalid_adventure_selection")
        chosen[key] = {
            **sections[item.index],
            "media_id": review.media_id,
            "revision": review.revision,
            "visibility": item.visibility,
        }
    return {
        "event_type": "adventure.published",
        "event_payload": {"source_id": str(review.media_id), "sections": chosen},
    }


def replace_source(state: RPGSnapshotState, data: dict[str, Any]) -> RPGSnapshotState:
    """Replace this document's reviewed edition, including withdrawals."""
    retained = {k: v for k, v in state.adventure.items() if str(v["media_id"]) != data["source_id"]}
    return replace(state, adventure={**retained, **data["sections"]})


class Disclosure(Command):
    """Owner-only visibility change for a previously reviewed passage."""

    section_id: str = Field(min_length=1, max_length=100)
    visibility: Literal["private", "hidden", "players", "table"]


def disclose(state: RPGSnapshotState, data: dict[str, Any]) -> RPGSnapshotState:
    """Release or withdraw a passage without mutating the prior snapshot."""
    try:
        choice = Disclosure.model_validate(data)
    except ValidationError as exc:
        raise RPGValidationError("invalid_disclosure") from exc
    existing = state.adventure.get(choice.section_id)
    if not existing:
        raise RPGValidationError("unknown_section")
    entry = {**existing, "visibility": choice.visibility}
    return replace(state, adventure={**state.adventure, choice.section_id: entry})


def visible_passages(state: RPGSnapshotState, role: str) -> list[dict[str, Any]]:
    """Construct search candidates from disclosed text only. Never copy media identifiers."""
    allowed = ("table", "players") if role == "player" else ("table",)
    return [
        {"kind": row["kind"], "text": row["text"], "line": row["line"]}
        for row in sorted(state.adventure.values(), key=lambda r: (r["media_id"], r["index"]))
        if row.get("visibility") in allowed
    ]
