"""The reviewed player display name in saved role-play settings."""

from collections.abc import Mapping
from typing import Any
from unicodedata import category

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError


def validate_roleplay_player_name(value: object) -> str:
    """Normalize a single-line display label before including it in a saved prompt."""
    name = value.strip() if isinstance(value, str) else ""
    if (
        not isinstance(value, str)
        or not 1 <= len(name) <= 128
        or any(category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value)
    ):
        raise InputError("The player name must be 1–128 characters of single-line plain text.")
    return name


def saved_roleplay_player_name(settings: Mapping[str, Any], overrides: Mapping[str, Any]) -> str | None:
    """Read the name only when public settings and frozen behavior agree."""
    if "roleplayPlayerName" not in settings and "roleplayPlayerName" not in overrides:
        return None
    name = validate_roleplay_player_name(overrides.get("roleplayPlayerName"))
    if settings.get("roleplayPlayerName") != name or overrides["roleplayPlayerName"] != name:
        raise InputError("The player name disagrees with saved role-play behavior.")
    return name
