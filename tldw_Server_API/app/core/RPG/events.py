from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from tldw_Server_API.app.core.RPG.calendar import CALENDAR_IDS
from tldw_Server_API.app.core.RPG.constants import (
    MAX_RPG_EVENT_PAYLOAD_BYTES,
    RPG_EVENT_SCHEMA_VERSION,
    RPG_SOURCE_TYPES,
)
from tldw_Server_API.app.core.RPG.encounters import ENCOUNTER_FIELDS
from tldw_Server_API.app.core.RPG.equipment import EQUIPMENT
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.progression import PROGRESS_IDS

_REQUIRED_EVENT_IDS = {
    "combat.resolved": "action_id",
    "atlas.set": "atlas_id",
    "atlas.travel": "atlas_id",
    "atlas.marked": "atlas_id",
    "adventure.visibility": "section_id",
    "adventure.published": "source_id",
    **dict.fromkeys(EQUIPMENT, "item_id"),
    **PROGRESS_IDS,
    **CALENDAR_IDS,
    **dict.fromkeys(ENCOUNTER_FIELDS, "encounter_id"),
    "actor.upserted": "actor_id",
    "board.set": "board_id",
    "board.moved": "board_id",
    "clock.updated": "clock_id",
    "faction.upserted": "faction_id",
    "inventory.item.upserted": "item_id",
    "journal.upserted": "entry_id",
    "location.upserted": "location_id",
    "note.added": "note_id",
    "npc.upserted": "npc_id",
    "npc.configured": "npc_id",
    "npc.intent": "npc_id",
    "quest.upserted": "quest_id",
    "recap.accepted": "recap_id",
    "roll.recorded": "roll_id",
    "rule.reference.added": "reference_id",
    "ruling.added": "ruling_id",
    "scene.updated": "scene_id",
    "table.message": "message_id",
}

SUPPORTED_EVENT_TYPES = frozenset(_REQUIRED_EVENT_IDS)


JOURNAL_KINDS = ("Fact", "Rumor", "Promise", "Threat", "Relationship", "Milestone")


def journal_payload(
    data: dict[str, Any], session_id: int, sequence: int, owner_action: bool,
) -> dict[str, Any]:
    """Stamp reviewed world entries with their actual origin in the committed batch."""
    if (
        not owner_action or set(data) - {"publication"} != {"entry_id", "kind", "text", "resolved"}
        or ("publication" in data and (data["kind"] != "Milestone" or not isinstance(data["publication"], bool)))
        or len(data["entry_id"]) > 120 or data["kind"] not in JOURNAL_KINDS
        or not isinstance(data["resolved"], bool) or not isinstance(data["text"], str)
        or not data["text"].strip() or len(data["text"]) > 1000
    ):
        raise RPGValidationError("invalid_journal_entry")
    return {**data, "source_session_id": session_id, "sequence_number": sequence}


def _canonical_json_bytes(payload: Any) -> bytes:
    try:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must be JSON-serializable") from exc
    return encoded.encode("utf-8")


def canonical_request_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def validate_event_envelope(event: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise ValueError("event must be an object")

    event_type = str(event.get("event_type") or "").strip()
    if not event_type:
        raise ValueError("event_type is required")
    if event_type not in SUPPORTED_EVENT_TYPES:
        raise ValueError(f"Unsupported RPG event type: {event_type}")

    source_type = str(event.get("source_type") or "").strip()
    if source_type not in RPG_SOURCE_TYPES:
        raise ValueError("source_type is invalid")

    if event_type == "npc.configured" and source_type != "user":
        raise RPGValidationError("npc_profile_requires_owner")
    if event_type == "npc.intent" and source_type != "model":
        raise RPGValidationError("npc_intent_requires_review")
    if event_type in EQUIPMENT and source_type != "user":
        raise RPGValidationError("equipment_requires_owner")
    if event_type.startswith("adventure.") and source_type != "user":
        raise RPGValidationError("adventure_requires_owner")
    if event_type.startswith("atlas.") and source_type != "user":
        raise RPGValidationError("atlas_requires_owner")
    if event_type.startswith("combat.") and source_type != "user":
        raise RPGValidationError("combat_requires_owner")
    if (event_type in PROGRESS_IDS or event_type in CALENDAR_IDS) and source_type != "user":
        raise RPGValidationError("progression_requires_owner")
    payload = event.get("event_payload")
    if not isinstance(payload, Mapping):
        raise ValueError("event_payload must be an object")

    payload_copy = deepcopy(dict(payload))
    payload_size = len(_canonical_json_bytes(payload_copy))
    if payload_size > MAX_RPG_EVENT_PAYLOAD_BYTES:
        raise ValueError("event_payload is too large")

    required_id = _REQUIRED_EVENT_IDS[event_type]
    stable_id = payload_copy.get(required_id)
    if not isinstance(stable_id, str) or not stable_id.strip():
        raise ValueError(f"{required_id} is required for {event_type}")

    normalized = dict(event)
    normalized["event_type"] = event_type
    normalized["source_type"] = source_type
    normalized["event_payload"] = payload_copy
    normalized.setdefault("event_schema_version", RPG_EVENT_SCHEMA_VERSION)
    return normalized
