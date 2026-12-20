from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

from tldw_Server_API.app.core.RPG.adventure import disclose, replace_source
from tldw_Server_API.app.core.RPG.atlas import reduce_atlas
from tldw_Server_API.app.core.RPG.calendar import CALENDAR_IDS, reduce_calendar
from tldw_Server_API.app.core.RPG.combat import apply_action
from tldw_Server_API.app.core.RPG.encounters import ENCOUNTER_FIELDS, reduce_encounter
from tldw_Server_API.app.core.RPG.equipment import EQUIPMENT, check_legacy_item, reduce_inventory
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.events import validate_event_envelope
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.npc_agent import reduce_npc
from tldw_Server_API.app.core.RPG.progression import PROGRESS_IDS, reduce_progress
from tldw_Server_API.app.core.RPG.tabletop import reduce_board


def initial_snapshot() -> RPGSnapshotState:
    return RPGSnapshotState()


def _merged_mapping(
    current: dict[str, dict[str, Any]],
    stable_id: str,
    payload: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    updated = {key: deepcopy(value) for key, value in current.items()}
    updated[stable_id] = {**updated.get(stable_id, {}), **deepcopy(payload)}
    return updated


def _appended(
    current: list[dict[str, Any]],
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    return [*[deepcopy(item) for item in current], deepcopy(payload)]


def reduce_event(snapshot: RPGSnapshotState, event: dict[str, Any], *, replay: bool = False) -> RPGSnapshotState:
    """Reduce one event. Only trusted historical rebuilds may replay free-form inventory edits."""
    normalized = validate_event_envelope(event)
    event_type = normalized["event_type"]
    payload = normalized["event_payload"]

    if event_type == "combat.resolved":
        return apply_action(snapshot, payload)
    if event_type in {"board.set", "board.moved"}:
        if snapshot.encounter.get("active") and snapshot.encounter.get("tactical"):
            raise RPGValidationError("use_tactical_movement")
        return reduce_board(snapshot, event_type, payload)
    if event_type in ENCOUNTER_FIELDS:
        return reduce_encounter(snapshot, event_type, payload)
    if event_type == "journal.upserted":
        # A new revision replaces the owner decision. Omission withdraws publication consent.
        return replace(snapshot, journal={**snapshot.journal, payload["entry_id"]: deepcopy(payload)})
    if event_type == "recap.accepted":
        fields = ("source_session_id", "start", "end")
        prior = [item for item in snapshot.memory if any(item[k] != payload[k] for k in fields)]
        return replace(snapshot, memory=_appended(prior[-3:], payload))
    if event_type == "table.message":
        return replace(snapshot, table_messages=_appended(snapshot.table_messages[-49:], payload))
    if event_type == "scene.updated":
        return replace(snapshot, scene={**deepcopy(snapshot.scene), **deepcopy(payload)})
    if event_type == "actor.upserted":
        return replace(
            snapshot,
            actors=_merged_mapping(snapshot.actors, payload["actor_id"], payload),
        )
    if event_type in {"npc.configured", "npc.intent"}:
        return reduce_npc(snapshot, event_type, payload)
    if event_type == "npc.upserted":
        return replace(snapshot, npcs=_merged_mapping(snapshot.npcs, payload["npc_id"], payload))
    if event_type == "adventure.published":
        return replace_source(snapshot, payload)
    if event_type == "adventure.visibility":
        return disclose(snapshot, payload)
    if event_type.startswith("atlas."):
        return reduce_atlas(snapshot, event_type, payload)
    if event_type in CALENDAR_IDS:
        return reduce_calendar(snapshot, event_type, payload)
    if event_type in PROGRESS_IDS:
        return reduce_progress(snapshot, event_type, payload)
    if event_type == "quest.upserted":
        key = payload["quest_id"]
        if key in snapshot.quest_plans and "status" in payload and payload["status"] != snapshot.quests[key]["status"]:
            raise RPGValidationError("use_quest_steps_for_progress")
        return replace(
            snapshot,
            quests=_merged_mapping(snapshot.quests, payload["quest_id"], payload),
        )
    if event_type in EQUIPMENT:
        return reduce_inventory(snapshot, event_type, payload)
    if event_type == "inventory.item.upserted":
        if not replay:
            check_legacy_item(snapshot, payload)
        return replace(
            snapshot,
            inventory=_merged_mapping(snapshot.inventory, payload["item_id"], payload),
        )
    if event_type == "location.upserted":
        return replace(
            snapshot,
            locations=_merged_mapping(snapshot.locations, payload["location_id"], payload),
        )
    if event_type == "faction.upserted":
        return replace(
            snapshot,
            factions=_merged_mapping(snapshot.factions, payload["faction_id"], payload),
        )
    if event_type == "clock.updated":
        return replace(snapshot, clocks=_merged_mapping(snapshot.clocks, payload["clock_id"], payload))
    if event_type == "roll.recorded":
        return replace(snapshot, rolls=_appended(snapshot.rolls, payload))
    if event_type == "note.added":
        return replace(snapshot, notes=_appended(snapshot.notes, payload))
    if event_type == "rule.reference.added":
        return replace(snapshot, rules_references=_appended(snapshot.rules_references, payload))
    if event_type == "ruling.added":
        return replace(
            snapshot,
            unresolved_rulings=_merged_mapping(
                snapshot.unresolved_rulings,
                payload["ruling_id"],
                payload,
            ),
        )
    raise ValueError(f"Unsupported RPG event type: {event_type}")


def reduce_events(
    snapshot: RPGSnapshotState, events: list[dict[str, Any]], *, replay: bool = False,
) -> RPGSnapshotState:
    """Apply an ordered batch to the prior immutable state."""
    current = snapshot
    for event in events:
        current = reduce_event(current, event, replay=replay)
    return current
