"""Bounded NPC knowledge and intentions. Only an approved proposal reaches committed history."""

from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import RPGValidationError
from .models import RPGSnapshotState
from .progression import Identifier

Action = Literal["speak", "act", "wait"]


class Contact(BaseModel):
    """The server checks this exact ID against the current disclosed contacts."""

    model_config = ConfigDict(extra="forbid", strict=True)
    npc_id: Identifier

    @field_validator("goal", "voice", "text", check_fields=False)
    @classmethod
    def nonempty(cls, value: str) -> str:
        """Reject instructions and replies consisting of whitespace."""
        if not value.strip():
            raise ValueError("blank_npc_field")
        return value.strip()


class Profile(Contact):
    """Owner-reviewed facts and the ceiling for a single generation."""

    goal: str = Field(min_length=1, max_length=300)
    voice: str = Field(min_length=1, max_length=120)
    memory: str = Field(max_length=700)
    actions: list[Action] = Field(min_length=1, max_length=3)
    max_tokens: int = Field(ge=64, le=512)


class Intent(Contact):
    """A single bounded attempt by one actor, without an executable event list."""

    action: Action
    text: str = Field(min_length=1, max_length=500)


def reduce_npc(state: RPGSnapshotState, kind: str, payload: dict[str, Any]) -> RPGSnapshotState:
    """Validate both when queuing an intent and when applying a reviewed proposal."""
    key = payload["npc_id"]
    npc = state.npcs.get(key, {})
    name = npc.get("name")
    if npc.get("discovered", True) is not True or not isinstance(name, str) or not name.strip() or len(name) > 200:
        raise RPGValidationError("known_npc_required")
    try:
        if kind == "npc.configured":
            profile = Profile.model_validate(payload)
            if len(set(profile.actions)) != len(profile.actions):
                raise RPGValidationError("duplicate_npc_action")
            updated = profile.model_dump()
            prior = state.npc_profiles.get(key, {})
            if "last_intent" in prior:
                updated["last_intent"] = prior["last_intent"]
        else:
            intent = Intent.model_validate(payload)
            prior = state.npc_profiles.get(key, {})
            if intent.action not in prior.get("actions", []):
                raise RPGValidationError("npc_action_forbidden")
            updated = {**prior, "last_intent": intent.model_dump(exclude={"npc_id"})}
    except ValidationError as exc:
        raise RPGValidationError("invalid_npc_command") from exc
    return replace(state, npc_profiles={**state.npc_profiles, key: updated})
