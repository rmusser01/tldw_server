"""Deterministic turn and resource transitions shared by live play and historical replay."""

from copy import deepcopy
from dataclasses import replace
from typing import Any

from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState

ENCOUNTER_FIELDS = {
    "encounter.started": {"order"},
    "encounter.advanced": set(),
    "encounter.ended": set(),
    "encounter.availability": {"actor_id", "available"},
    "encounter.condition": {"actor_id", "name", "rounds"},
    "encounter.spend": {"actor_id", "resource", "amount"},
}


def _advance(state: dict[str, Any]) -> None:
    order = state["order"]
    index = order.index(state["current"])
    for offset in range(1, len(order) + 1):
        candidate = order[(index + offset) % len(order)]
        if candidate in state["unavailable"]:
            continue
        if index + offset >= len(order):
            state["round"] += 1
            state["conditions"] = [c for c in state["conditions"] if c["expires_round"] > state["round"]]
        state["current"] = candidate
        return
    raise RPGValidationError("encounter_requires_available_actor")


def _spend(snapshot: RPGSnapshotState, actor_id: str, resource: str, amount: int) -> RPGSnapshotState:
    if type(amount) is not int or amount < 1 or not isinstance(resource, str):
        raise RPGValidationError("encounter_spending_invalid")
    actor = deepcopy(snapshot.actors[actor_id])
    try:
        pool = actor["sheet"]["resources"][resource]
        current = pool["current"]
    except (KeyError, TypeError) as exc:
        raise RPGValidationError("encounter_resource_missing") from exc
    if type(current) is not int or current < amount:
        raise RPGValidationError("encounter_insufficient_resource")
    pool["current"] -= amount
    return replace(snapshot, actors={**snapshot.actors, actor_id: actor})


def reduce_encounter(snapshot: RPGSnapshotState, action: str, payload: dict[str, Any]) -> RPGSnapshotState:
    """Apply a validated command without mutating the incoming snapshot or payload."""
    if set(payload) != ENCOUNTER_FIELDS[action] | {"encounter_id"}:
        raise RPGValidationError("encounter_fields_invalid")
    state = deepcopy(snapshot.encounter)
    actor = payload.get("actor_id")
    if action == "encounter.started":
        order = payload["order"]
        if state.get("active"):
            raise RPGValidationError("encounter_in_progress")
        if (
            not isinstance(order, list) or not 1 <= len(order) <= 100
            or not all(isinstance(key, str) and key in snapshot.actors for key in order)
            or len(set(order)) != len(order)
        ):
            raise RPGValidationError("encounter_order_invalid")
        return replace(snapshot, encounter={
            "active": True, "encounter_id": payload["encounter_id"], "order": list(order),
            "current": order[0], "round": 1, "unavailable": [], "conditions": [],
        })
    if not state.get("active") or state["encounter_id"] != payload["encounter_id"]:
        raise RPGValidationError("encounter_not_active")
    if "actor_id" in payload and actor not in state["order"]:
        raise RPGValidationError("encounter_actor_unknown")
    if action == "encounter.advanced":
        _advance(state)
    elif action == "encounter.ended":
        state["active"] = False
    elif action == "encounter.availability":
        available = payload["available"]
        if type(available) is not bool:
            raise RPGValidationError("encounter_availability_invalid")
        if available and actor in state["unavailable"]:
            state["unavailable"].remove(actor)
        elif not available and actor not in state["unavailable"]:
            state["unavailable"].append(actor)
            if actor == state["current"]:
                _advance(state)
    elif action == "encounter.condition":
        name, rounds = payload["name"], payload["rounds"]
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80 or type(rounds) is not int or not 1 <= rounds <= 100:
            raise RPGValidationError("encounter_condition_invalid")
        state["conditions"] = [
            c for c in state["conditions"] if c["actor_id"] != actor or c["name"] != name.strip()
        ]
        state["conditions"].append({"actor_id": actor, "name": name.strip(), "expires_round": state["round"] + rounds})
    elif action == "encounter.spend":
        return _spend(snapshot, payload["actor_id"], payload["resource"], payload["amount"])
    return replace(snapshot, encounter=state)
