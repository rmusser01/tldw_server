"""Versioned, declarative checks. Definitions contain data only."""

import re
from dataclasses import asdict
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.models import CheckResult
from tldw_Server_API.app.core.RPG.sheets import validate_actor_sheet


class CustomDefinition(BaseModel):
    """A named dice pool and the exact ability bonuses used for a check."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    version: int = Field(ge=1, le=1_000_000)
    dice: str = Field(pattern=r"^[1-9][0-9]?d[1-9][0-9]{0,2}$")
    attributes: list[Annotated[str, Field(min_length=1, max_length=40)]] = Field(min_length=1, max_length=12)
    comparison: Literal["at_least", "at_most"]

    @field_validator("dice")
    @classmethod
    def check_dice(cls, value: str) -> str:
        """Limit custom checks to 1–20 dice of 2–100 sides."""
        count, sides = map(int, value.split("d"))
        if count > 20 or not 2 <= sides <= 100:
            raise ValueError("invalid_custom_dice")
        return value

    @field_validator("attributes")
    @classmethod
    def check_attributes(cls, fields: list[str]) -> list[str]:
        """Refuse duplicate, blank or non-displayable names."""
        if len(set(fields)) != len(fields) or any(not re.fullmatch(r"[^\x00-\x1f]+", key) for key in fields):
            raise ValueError("invalid_custom_attributes")
        return fields


def definition(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate definitions from non-HTTP callers as well."""
    try:
        validated: dict[str, Any] = CustomDefinition.model_validate(raw).model_dump()
        return validated
    except ValidationError as exc:
        raise RPGValidationError("invalid_custom_rules") from exc


def choose_rules(settings: dict[str, Any], selected: dict[str, Any] | None) -> dict[str, Any]:
    """Allow reselecting any known version but prevent mutation of an existing definition."""
    history = list(settings.get("rule_versions", []))
    if selected is not None:
        same = [d for d in history if (d["name"], d["version"]) == (selected["name"], selected["version"])]
        if same and same[0] != selected:
            raise RPGConflictError("custom_rule_version_conflict")
        if not same:
            if len(history) >= 100:
                raise RPGValidationError("custom_rule_history_full")
            history.append(selected)
    return {**settings, "rule_versions": history, "custom_rules": selected}


def custom_check(
    rules: dict[str, Any], actor: dict[str, Any] | None, fields: dict[str, Any], roller: DiceRoller, *, gear: int = 0,
) -> dict[str, Any]:
    """Resolve the pinned rule and return its identity with the original dice."""
    if "dc" not in fields or {"roll_expression", "ladder_target", "skill_bonus"}.intersection(fields):
        raise RPGValidationError("invalid_custom_check")
    bonus = fields.get("modifier", 0)
    if "actor_id" in fields or "attribute" in fields:
        if not actor or not fields.get("actor_id") or "modifier" in fields or fields.get("attribute") not in rules["attributes"]:
            raise RPGValidationError("invalid_custom_attribute")
        if "sheet" not in actor:
            raise RPGValidationError("sheet_required")
        validate_actor_sheet("custom", actor, rules)
        bonus = actor["sheet"]["attributes"][fields["attribute"]] + gear
    expression = rules["dice"] + (f"{bonus:+d}" if bonus else "")
    roll = roller.roll(expression)
    target = fields["dc"]
    margin = roll.total - target if rules["comparison"] == "at_least" else target - roll.total
    return asdict(CheckResult(
        check_label=fields["check_label"], mechanics="custom", roll=roll,
        target=target, success=margin >= 0, margin=margin,
        details={**rules, "modifier": bonus, "actor_id": fields.get("actor_id"), "attribute": fields.get("attribute")},
    ))
