"""Validation and ability modifiers for the bundled systems' player sheets."""

from typing import Any

from tldw_Server_API.app.core.RPG.constants import RPG_ADAPTER_DND5E_SRD, RPG_ADAPTER_FATE, RPG_ADAPTER_PF2E
from tldw_Server_API.app.core.RPG.errors import RPGValidationError

ABILITIES = ("str", "dex", "con", "int", "wis", "cha")
ATTRIBUTE_RANGES = {RPG_ADAPTER_DND5E_SRD: (1, 30), RPG_ADAPTER_PF2E: (-5, 10), RPG_ADAPTER_FATE: (-4, 12)}


def _within(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _name(value: Any, limit: int = 80) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and value == value.strip()


def validate_sheet(system: str, sheet: Any, rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reject invalid or incomplete replacements before they reach the log."""
    if not isinstance(sheet, dict) or set(sheet) != {"system", "level", "attributes", "resources", "abilities"}:
        raise RPGValidationError("sheet_fields_invalid")
    custom = system == "custom" and rules is not None
    if (not custom and system not in ATTRIBUTE_RANGES) or sheet["system"] != system:
        raise RPGValidationError("sheet_system_mismatch")
    fate = system == RPG_ADAPTER_FATE
    if not _within(sheet["level"], 0 if fate or custom else 1, 1000 if fate or custom else 20):
        raise RPGValidationError("sheet_level_invalid")
    attributes = sheet["attributes"]
    if not isinstance(attributes, dict) or not 1 <= len(attributes) <= 50:
        raise RPGValidationError("sheet_attributes_invalid")
    expected = rules["attributes"] if rules else ABILITIES
    if not fate and set(attributes) != set(expected):
        raise RPGValidationError("sheet_attributes_invalid")
    for name, value in attributes.items():
        if not _name(name) or not _within(value, *ATTRIBUTE_RANGES.get(system, (-20, 20))):
            raise RPGValidationError("sheet_attribute_invalid")
    resources = sheet["resources"]
    required = "points" if custom else "fate_points" if fate else "hp"
    if not isinstance(resources, dict) or required not in resources or len(resources) > 20:
        raise RPGValidationError("sheet_resources_invalid")
    for name, pool in resources.items():
        if (
            not _name(name) or not isinstance(pool, dict) or set(pool) != {"current", "maximum"}
            or not _within(pool["maximum"], 0, 100_000) or not _within(pool["current"], 0, pool["maximum"])
        ):
            raise RPGValidationError("sheet_resource_invalid")
    abilities = sheet["abilities"]
    if not isinstance(abilities, list) or len(abilities) > 50 or not all(_name(name) for name in abilities):
        raise RPGValidationError("sheet_abilities_invalid")
    return sheet


def validate_actor_sheet(system: str, payload: dict[str, Any], rules: dict[str, Any] | None = None) -> None:
    """Allow legacy partial actor edits while validating a supplied sheet as one unit."""
    if "sheet" in payload:
        if not _name(payload.get("actor_id"), 120) or ("name" in payload and not _name(payload["name"], 200)):
            raise RPGValidationError("sheet_actor_invalid")
        validate_sheet(system, payload["sheet"], rules)


def attribute_modifier(system: str, actor: dict[str, Any], attribute: str) -> int:
    """Use ability scores in 5e and the stored modifiers or skill ratings in PF2e and Fate."""
    attributes: dict[str, int] = validate_sheet(system, actor.get("sheet"))["attributes"]
    if attribute not in attributes:
        raise RPGValidationError("sheet_attribute_missing")
    score = attributes[attribute]
    return (score - 10) // 2 if system == RPG_ADAPTER_DND5E_SRD else score
