"""The reviewed player identity in saved role-play settings."""

from collections.abc import Mapping
from typing import Any
from unicodedata import category

from pydantic import BaseModel, Field, field_validator

from tldw_Server_API.app.core.Chat.conversation_create_idempotency import normalize_client_conversation_id
from tldw_Server_API.app.core.DB_Management.chacha.message_store import ORIGINAL_PLAYER_NAME as ORIGINAL_PLAYER_NAME
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError


def validate_roleplay_player_name(value: object) -> str:
    """Normalize a single-line display label before including it in a saved prompt."""
    if not isinstance(value, str):
        raise InputError("The player name must be 1–128 characters of single-line plain text.")
    name = value.strip()
    if not 1 <= len(name) <= 128 or any(category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value):
        raise InputError("The player name must be 1–128 characters of single-line plain text.")
    return name


def validate_roleplay_player_description(value: object) -> str:
    """Keep literal, multiline profile text with a predictable newline convention."""
    if not isinstance(value, str):
        raise InputError("The player description must be plain text.")
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > 2000 or any(char not in "\n\t" and category(char) in {"Cc", "Cf", "Cs"} for char in text):
        raise InputError("The player description must be at most 2000 characters of plain text.")
    return text


def validate_roleplay_player_id(value: object) -> str:
    """Normalize an opaque device profile link without looking it up."""
    if isinstance(value, str):
        try:
            return normalize_client_conversation_id(value)
        except ValueError as exc:
            raise InputError("The player ID must be a UUID.") from exc
    raise InputError("The player ID must be a UUID.")


class RoleplayPlayerPersona(BaseModel):
    """A snapshot of the human player, independent of any assistant profile."""

    model_config = {"extra": "forbid"}

    id: str = Field(description="Local player profile identifier", json_schema_extra={"format": "uuid"})
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(max_length=2000)

    _id = field_validator("id", mode="before")(validate_roleplay_player_id)
    _name = field_validator("name", mode="before")(validate_roleplay_player_name)
    _description = field_validator("description", mode="before")(validate_roleplay_player_description)

    def settings(self) -> dict[str, str]:
        """Map the startup model into the existing public chat settings."""
        return {
            "roleplayPlayerName": self.name,
            "roleplayPlayerDescription": self.description,
            "roleplayPlayerId": self.id,
        }


PLAYER_SETTINGS = frozenset({"roleplayPlayerName", "roleplayPlayerDescription", "roleplayPlayerId"})


def normalize_player_settings(settings: Mapping[str, Any]) -> dict[str, str]:
    """Treat a pin or reset as one unit while accepting older name-only settings."""
    player = {}
    if "roleplayPlayerName" in settings:
        player["roleplayPlayerName"] = validate_roleplay_player_name(settings["roleplayPlayerName"])
    if "roleplayPlayerId" in settings or "roleplayPlayerDescription" in settings:
        if not PLAYER_SETTINGS.issubset(settings):
            raise InputError("A player pin requires an ID, name and description together.")
        description = validate_roleplay_player_description(settings["roleplayPlayerDescription"])
        player_id = settings["roleplayPlayerId"]
        if player_id == "":
            if player["roleplayPlayerName"] != "User" or description:
                raise InputError("A player reset requires User and an empty description.")
        else:
            player_id = validate_roleplay_player_id(player_id)
        player.update(roleplayPlayerId=player_id, roleplayPlayerDescription=description)
    if ORIGINAL_PLAYER_NAME in settings:
        player[ORIGINAL_PLAYER_NAME] = validate_roleplay_player_name(settings[ORIGINAL_PLAYER_NAME])
    return player


def saved_roleplay_player_name(settings: Mapping[str, Any], overrides: Mapping[str, Any]) -> str | None:
    """Only project a profile when public and frozen values agree exactly."""
    player = normalize_player_settings(overrides)
    for key in PLAYER_SETTINGS | {ORIGINAL_PLAYER_NAME}:
        if key in settings or key in overrides:
            if key not in player or player[key] != settings.get(key) or player[key] != overrides.get(key):
                raise InputError("The player profile disagrees with saved role-play behavior.")
    return player.get("roleplayPlayerName")
