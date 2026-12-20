"""Shared, strict RPG dice and system check commands for HTTP and MCP."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.RPG.checks import resolve_check
from tldw_Server_API.app.core.RPG.constants import RPG_ADAPTER_FATE
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.oracle import Oracle, resolve_oracle
from tldw_Server_API.app.core.RPG.rules.adapters import RuleAdapter
from tldw_Server_API.app.core.RPG.sheets import attribute_modifier


class RollRequest(BaseModel):
    """One standard or Fate expression, optionally interpreting the die with a solo oracle."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    expected_last_event_sequence: int = Field(ge=0)
    expression: str = Field(min_length=1, max_length=40)
    oracle: Oracle | None = None


class CheckRequest(BaseModel):
    """The session selects the rules adapter, never the caller."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    expected_last_event_sequence: int = Field(ge=0)
    actor_id: str | None = Field(default=None, min_length=1, max_length=120)
    attribute: str | None = Field(default=None, min_length=1, max_length=80)
    check_label: str = Field(min_length=1, max_length=160)
    roll_expression: str | None = Field(default=None, min_length=1, max_length=40)
    modifier: int | None = Field(default=None, ge=-100, le=100)
    # The largest homebrew pool is 20d100 plus a modifier of 100.
    # Built-in systems enforce their own narrower targets in the adapter.
    dc: int | None = Field(default=None, ge=0, le=2100)
    skill_bonus: int | None = Field(default=None, ge=-8, le=12)
    ladder_target: int | None = Field(default=None, ge=-4, le=12)


class RollResponse(BaseModel):
    """Exactly one event or pending proposal identifies the stored result."""

    roll_id: str
    result: dict[str, Any]
    event_id: int | None
    proposal_id: int | None


def resolve_command(
    command: RollRequest | CheckRequest, adapter: RuleAdapter, roller: DiceRoller,
    *, actor: dict[str, Any] | None = None, gear: int = 0,
) -> dict[str, Any]:
    """Resolve an expression or dispatch a check after rejecting mismatched options."""
    if isinstance(command, RollRequest):
        if command.oracle is not None:
            return resolve_oracle(command.oracle, command.expression, roller)
        fate = re.fullmatch(r"(\d{1,3})dF([+-]\d{1,4})?", command.expression)
        if fate:
            return asdict(roller.roll_fate(dice_count=int(fate[1]), modifier=int(fate[2] or 0)))
        return asdict(roller.roll(command.expression))
    fields = command.model_dump(exclude={"expected_last_event_sequence"}, exclude_none=True)
    incompatible = {"dc", "modifier", "roll_expression"} if adapter.adapter_key == RPG_ADAPTER_FATE else {
        "skill_bonus", "ladder_target"
    }
    if incompatible.intersection(fields):
        raise RPGValidationError("check_fields_incompatible_with_adapter")
    if command.actor_id is None and command.attribute is None:
        return asdict(resolve_check(adapter, roller, fields))
    if not command.actor_id or not command.attribute or actor is None:
        raise RPGValidationError("sheet_actor_and_attribute_required")
    if {"modifier", "skill_bonus", "roll_expression"}.intersection(fields):
        raise RPGValidationError("sheet_check_override_forbidden")
    bonus = attribute_modifier(adapter.adapter_key, actor, command.attribute) + gear
    if adapter.adapter_key == RPG_ADAPTER_FATE:
        bonus = min(bonus, 12)
    fields["skill_bonus" if adapter.adapter_key == RPG_ADAPTER_FATE else "modifier"] = bonus
    result = asdict(resolve_check(adapter, roller, fields))
    result["details"].update(actor_id=command.actor_id, attribute=command.attribute)
    return result
