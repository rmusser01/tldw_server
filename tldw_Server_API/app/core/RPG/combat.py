"""Lightweight tactical turns. Only the command handler generates randomness."""

from dataclasses import replace
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from .constants import RPG_ADAPTER_FATE
from .custom_rules import custom_check
from .dice import DiceRoller
from .encounters import reduce_encounter
from .equipment import equipped_bonus
from .errors import RPGValidationError
from .mechanics import CheckRequest, resolve_command
from .models import RPGSnapshotState
from .progression import Command, Identifier
from .rules.adapters import RuleAdapter
from .tabletop import reduce_board


class CombatAction(Command):
    """GM intent for a single actor, with no client-supplied outcomes."""

    expected_last_event_sequence: int = Field(ge=0)
    action: Literal["move", "strike", "shot"]
    actor_id: Identifier
    target_id: Identifier | None = None
    attribute: str | None = Field(default=None, min_length=1, max_length=80)
    x: int | None = Field(default=None, ge=0, lt=20)
    y: int | None = Field(default=None, ge=0, lt=20)


def _health(state: RPGSnapshotState, actor_id: str, system: str) -> str:
    """Identify the defense pool and reject missing or exhausted sheets."""
    pools = state.actors[actor_id].get("sheet", {}).get("resources", {})
    resource = "points" if state.custom_rules else "fate_points" if system == RPG_ADAPTER_FATE else "hp"
    if not pools.get(resource, {}).get("current"):
        raise RPGValidationError("combat_defense_required")
    return resource


def _path(state: RPGSnapshotState, start: dict[str, Any], x: int, y: int, distance: int) -> None:
    """Require an orthogonal, unobstructed path on the tactical board."""
    board = state.board
    dx, dy = x - start["x"], y - start["y"]
    steps = abs(dx) + abs(dy)
    if (dx and dy) or not 1 <= steps <= distance or x >= board["width"] or y >= board["height"]:
        raise RPGValidationError("out_of_range")
    occupied = {(t["x"], t["y"]) for t in board["tokens"]}
    for i in range(1, steps + 1):
        col, row = start["x"] + i * (dx // steps), start["y"] + i * (dy // steps)
        if board["terrain"][row][col] == "#" or (i < steps and (col, row) in occupied):
            raise RPGValidationError("blocked_path")


def _attack(state: RPGSnapshotState, cmd: CombatAction, adapter: RuleAdapter, roller: DiceRoller) -> dict[str, Any]:
    """Derive the attack target server-side and use the pinned check implementation."""
    gear = equipped_bonus(state, cmd.actor_id, cmd.attribute)
    actor = state.actors[cmd.actor_id]
    fields = {"actor_id": cmd.actor_id, "attribute": cmd.attribute, "check_label": cmd.action.title()}
    if state.custom_rules:
        count, sides = map(int, state.custom_rules["dice"].split("d"))
        return custom_check(state.custom_rules, actor, {**fields, "dc": count * (sides + 1) // 2}, roller, gear=gear)
    target = {"ladder_target": 2} if adapter.adapter_key == RPG_ADAPTER_FATE else {"dc": 12}
    check = CheckRequest.model_validate(
        {**fields, **target, "expected_last_event_sequence": cmd.expected_last_event_sequence}
    )
    return resolve_command(check, adapter, roller, actor=actor, gear=gear)


def resolve_action(
    state: RPGSnapshotState, cmd: CombatAction, adapter: RuleAdapter, roller: DiceRoller
) -> dict[str, Any]:
    """Validate a turn before drawing any dice or spending resources."""
    encounter = state.encounter
    actor = cmd.actor_id
    tokens = {t["actor_id"]: t for t in state.board.get("tokens", [])}
    if (
        not encounter.get("active")
        or encounter["current"] != actor
        or actor in encounter["unavailable"]
        or actor not in tokens
    ):
        raise RPGValidationError("combat_turn_required")
    effects = {c["name"].casefold() for c in encounter["conditions"] if c["actor_id"] == actor}
    if effects.intersection({"stunned", "incapacitated", "unconscious"}):
        raise RPGValidationError("incapacitated")
    _health(state, actor, adapter.adapter_key)
    data = {
        "action_id": str(uuid4()),
        "encounter_id": encounter["encounter_id"],
        **cmd.model_dump(exclude_none=True, exclude={"expected_last_event_sequence"}),
    }
    if cmd.action == "move":
        if (
            cmd.x is None
            or cmd.y is None
            or cmd.target_id
            or cmd.attribute
            or effects.intersection({"rooted", "restrained", "immobilized"})
        ):
            raise RPGValidationError("invalid_combat_move")
        _path(state, tokens[actor], cmd.x, cmd.y, 1)
        if any(t["x"] == cmd.x and t["y"] == cmd.y for t in tokens.values()):
            raise RPGValidationError("occupied_cell")
        return data
    target = cmd.target_id
    if (
        not cmd.attribute
        or cmd.x is not None
        or cmd.y is not None
        or not target
        or target == actor
        or target not in tokens
        or target not in encounter["order"]
        or target in encounter["unavailable"]
    ):
        raise RPGValidationError("invalid_attack_target")
    ranged = cmd.action == "shot"
    _path(state, tokens[actor], tokens[target]["x"], tokens[target]["y"], 4 if ranged else 1)
    if ranged and not state.actors[actor]["sheet"]["resources"].get("ammo", {}).get("current"):
        raise RPGValidationError("ammo_required")
    pool = _health(state, target, adapter.adapter_key)
    return {**data, "pool": pool, "result": _attack(state, cmd, adapter, roller)}


def apply_action(state: RPGSnapshotState, data: dict[str, Any]) -> RPGSnapshotState:
    """Apply stored evidence through existing reducers during both commit and replay."""
    eid = data["encounter_id"]
    actor = data["actor_id"]
    if data["action"] == "move":
        state = reduce_board(
            state,
            "board.moved",
            {"actor_id": actor, "board_id": state.board["board_id"], "x": data["x"], "y": data["y"]},
        )
    else:
        if data["action"] == "shot":
            state = reduce_encounter(
                state, "encounter.spend", {"encounter_id": eid, "actor_id": actor, "resource": "ammo", "amount": 1}
            )
        result = data["result"]
        evidence = {"roll_id": data["action_id"], "result": result, "target_id": data["target_id"]}
        state = replace(state, rolls=[*state.rolls, evidence])
        if result["success"]:
            target, pool = data["target_id"], data["pool"]
            state = reduce_encounter(
                state, "encounter.spend", {"encounter_id": eid, "actor_id": target, "resource": pool, "amount": 1}
            )
            if state.actors[target]["sheet"]["resources"][pool]["current"] == 0:
                state = reduce_encounter(
                    state, "encounter.availability", {"encounter_id": eid, "actor_id": target, "available": False}
                )
    state = reduce_encounter(state, "encounter.advanced", {"encounter_id": eid})
    return replace(state, encounter={**state.encounter, "tactical": True})
