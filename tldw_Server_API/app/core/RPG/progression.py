"""Pure transitions for ordered quest plans and faction standing."""

from dataclasses import replace
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import RPGValidationError
from .models import RPGSnapshotState

Identifier = Annotated[str, Field(min_length=1, max_length=120)]
Text = Annotated[str, Field(min_length=1, max_length=200)]
PROGRESS_IDS = {
    "quest.planned": "quest_id",
    "quest.step.completed": "quest_id",
    "faction.reputation.changed": "faction_id",
}


class Command(BaseModel):
    """Reject unexpected fields and coercions in owner actions."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Plan(Command):
    """Define a single immutable reward and an ordered list of goals."""

    quest_id: Identifier
    title: Text
    steps: list[Text] = Field(min_length=1, max_length=20)
    requires: Identifier | None = None
    faction_id: Identifier | None = None
    reward: int = Field(default=0, ge=-100, le=100)


class Complete(Command):
    """The zero-based cursor must match the next unfinished step."""

    quest_id: Identifier
    step: int = Field(ge=0, lt=20)


class Standing(Command):
    """An explained, independent reputation change."""

    faction_id: Identifier
    delta: int = Field(ge=-100, le=100)
    reason: Text


def change_standing(state: RPGSnapshotState, key: str, amount: int) -> RPGSnapshotState:
    """Change only an existing faction, preserving its descriptive fields."""
    faction = state.factions.get(key)
    if not faction or not amount or type(faction.get("reputation", 0)) is not int:
        raise RPGValidationError("invalid_faction_change")
    updated = {**faction, "reputation": faction.get("reputation", 0) + amount}
    return replace(state, factions={**state.factions, key: updated})


def _plan(state: RPGSnapshotState, plan: Plan) -> RPGSnapshotState:
    """Requiring a pre-existing plan makes dependency cycles impossible."""
    key = plan.quest_id
    if key in state.quest_plans or (plan.requires and plan.requires not in state.quest_plans):
        raise RPGValidationError("invalid_quest_dependency")
    if bool(plan.reward) != bool(plan.faction_id) or (plan.faction_id and plan.faction_id not in state.factions):
        raise RPGValidationError("invalid_quest_reward")
    data = {**plan.model_dump(exclude_none=True), "completed": 0}
    quest = {**state.quests.get(key, {}), "quest_id": key, "title": plan.title, "status": "active"}
    return replace(state, quests={**state.quests, key: quest}, quest_plans={**state.quest_plans, key: data})


def _complete(state: RPGSnapshotState, action: Complete) -> RPGSnapshotState:
    """Commit a step and any final reward in the same snapshot transaction."""
    key = action.quest_id
    plan = state.quest_plans.get(key)
    if (
        not plan
        or action.step != plan["completed"]
        or action.step >= len(plan["steps"])
        or state.quests[key]["status"] != "active"
    ):
        raise RPGValidationError("invalid_quest_step")
    if plan.get("requires"):
        required = state.quest_plans[plan["requires"]]
        if required["completed"] != len(required["steps"]):
            raise RPGValidationError("unmet_quest_dependency")
    done = action.step + 1
    if done == len(plan["steps"]):
        if plan["reward"]:
            state = change_standing(state, plan["faction_id"], plan["reward"])
        quest = {**state.quests[key], "status": "completed"}
        state = replace(state, quests={**state.quests, key: quest})
    return replace(state, quest_plans={**state.quest_plans, key: {**plan, "completed": done}})


def reduce_progress(state: RPGSnapshotState, kind: str, payload: dict[str, Any]) -> RPGSnapshotState:
    """Reduce only validated quest and reputation events."""
    try:
        if kind == "quest.planned":
            return _plan(state, Plan.model_validate(payload))
        if kind == "quest.step.completed":
            return _complete(state, Complete.model_validate(payload))
        change = Standing.model_validate(payload)
        return change_standing(state, change.faction_id, change.delta)
    except ValidationError as exc:
        raise RPGValidationError("invalid_progression_command") from exc
