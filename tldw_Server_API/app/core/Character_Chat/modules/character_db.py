"""
Character database operations module.

This module contains functions for CRUD operations on character data and UI
helpers for loading characters and their associated assets.
"""

import base64
import binascii
import io
import json
from collections.abc import Callable
from typing import Any, Optional, Union

from fastapi import HTTPException
from loguru import logger
from PIL import Image

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)

from .character_utils import (
    extract_character_id_from_ui_choice,
    replace_placeholders,
)

CharacterCountValidator = Callable[[int], object]


def _prepare_character_data_for_db_storage(
    input_data: dict[str, Any],
    is_update: bool = False,
) -> dict[str, Any]:
    """
    Prepares character data (from a dictionary, often derived from a Pydantic model)
    for DB insertion/update. Handles 'image_base64' to bytes conversion and ensures
    list/dict fields are properly materialised.
    """

    db_data = input_data.copy()

    for key in (
        "name",
        "description",
        "personality",
        "scenario",
        "system_prompt",
        "post_history_instructions",
        "first_message",
        "message_example",
        "creator_notes",
        "creator",
        "character_version",
    ):
        if key in db_data:
            val = db_data[key]
            if isinstance(val, tuple):
                try:
                    # Handle tuple with None as first element - use empty string
                    db_data[key] = val[0] if (val and val[0] is not None) else ""
                except (IndexError, TypeError) as e:
                    # Log unexpected tuple format and fallback to string conversion
                    logger.debug(f"Unexpected tuple format for field '{key}': {e}, converting to string")
                    db_data[key] = str(val)
            elif not isinstance(val, (str, type(None))):
                db_data[key] = str(val)

    if "image_base64" in db_data:
        base64_str = db_data.pop("image_base64")
        if base64_str is None:
            db_data["image"] = None
        elif isinstance(base64_str, str):
            if "," in base64_str and base64_str.startswith("data:image"):
                base64_str = base64_str.split(",", 1)[1]
            base64_str_clean = "".join(str(base64_str).split())
            if not base64_str_clean:
                if not is_update:
                    db_data["image"] = None
            else:
                try:
                    image_bytes = base64.b64decode(base64_str_clean, validate=True)
                    try:
                        # Verify decoded bytes are a real image before accepting them.
                        with Image.open(io.BytesIO(image_bytes)) as verify_img:
                            verify_img.verify()
                    except Exception as img_err:
                        logger.error("Invalid image_base64 data for character: {}", img_err)
                        raise InputError("Invalid image_base64 data: decoded payload is not a valid image") from img_err

                    try:
                        with Image.open(io.BytesIO(image_bytes)) as img:
                            has_alpha = "A" in img.getbands()
                            if has_alpha and img.mode != "RGBA":
                                img = img.convert("RGBA")
                            elif not has_alpha and img.mode not in ["RGB", "L"]:
                                img = img.convert("RGB")

                            max_size = (512, 768)
                            if img.size[0] > max_size[0] or img.size[1] > max_size[1]:
                                img.thumbnail(max_size, Image.Resampling.LANCZOS)
                                logger.info(
                                    'Resized character image from {} to fit within {}',
                                    img.size,
                                    max_size,
                                )

                            output = io.BytesIO()
                            if has_alpha:
                                # Use lossless compression for images with alpha to preserve transparency
                                img.save(
                                    output,
                                    format="WEBP",
                                    lossless=True,
                                    method=6,
                                )
                            else:
                                img.save(
                                    output,
                                    format="WEBP",
                                    quality=85,
                                    method=6,
                                    optimize=True,
                                )
                            db_data["image"] = output.getvalue()
                            logger.info(
                                'Optimized character image: {} -> {} bytes',
                                len(image_bytes),
                                len(db_data["image"]),
                            )
                    except Exception as img_err:
                        logger.warning("Could not optimise image, using original bytes: {}", img_err)
                        db_data["image"] = image_bytes
                except (binascii.Error, ValueError) as exc:
                    if db_data.get("image"):
                        logger.warning(
                            "Invalid image_base64 data provided; using existing image bytes instead: {}",
                            exc,
                        )
                    else:
                        logger.error("Invalid image_base64 data for character: {}", exc)
                        raise InputError(f"Invalid image_base64 data: {exc}") from exc
        else:
            db_data["image"] = None
    elif not is_update and "image" not in db_data:
        db_data["image"] = None

    for field_name in ["alternate_greetings", "tags"]:
        if field_name in db_data and isinstance(db_data[field_name], str):
            try:
                db_data[field_name] = json.loads(db_data[field_name])
                if not isinstance(db_data[field_name], list):
                    logger.warning(
                        "Field '{}' was a JSON string but not a list. Resetting to empty list.",
                        field_name,
                    )
                    db_data[field_name] = []
            except json.JSONDecodeError:
                logger.warning(
                    "Field '{}' is not valid JSON string. Defaulting to empty list.",
                    field_name,
                )
                db_data[field_name] = []
        elif field_name in db_data and db_data[field_name] is None:
            db_data[field_name] = []

    if "extensions" in db_data and isinstance(db_data["extensions"], str):
        try:
            db_data["extensions"] = json.loads(db_data["extensions"])
            if not isinstance(db_data["extensions"], dict):
                logger.warning(
                    "Field 'extensions' was a JSON string but not a dict. Resetting to empty dict."
                )
                db_data["extensions"] = {}
        except json.JSONDecodeError:
            logger.warning("Field 'extensions' is not valid JSON string. Resetting to empty dict.")
            db_data["extensions"] = {}
    elif "extensions" in db_data and db_data["extensions"] is None:
        db_data["extensions"] = {}

    return db_data


def _invalidate_default_character_cache(db: CharactersRAGDB) -> None:
    """Best-effort invalidation of the per-instance default character card cache.

    Local import keeps module load cycle-free; failures never break the CRUD call.
    """
    try:
        from tldw_Server_API.app.core.Chat.chat_helpers import (
            invalidate_default_character_id_cache,
        )

        invalidate_default_character_id_cache(db)
    except Exception as exc:  # noqa: BLE001 - cache invalidation is advisory
        logger.debug("Default character cache invalidation skipped: {}", exc)


def create_new_character_from_data(
    db: CharactersRAGDB,
    character_payload: dict[str, Any],
    *,
    validate_character_count: CharacterCountValidator | None = None,
) -> Optional[int]:
    """Create a new character in the database from a dictionary payload."""

    try:
        if "name" not in character_payload or not character_payload["name"]:
            raise InputError("Character 'name' is required and cannot be empty.")

        existing_char = db.get_character_card_by_name(character_payload["name"])
        if existing_char:
            raise ConflictError(
                f"Character with name '{character_payload['name']}' already exists.",
                entity="character_cards",
                entity_id=existing_char["id"],
            )

        db_ready_data = _prepare_character_data_for_db_storage(character_payload, is_update=False)
        if validate_character_count is None:
            char_id = db.add_character_card(db_ready_data)
        else:
            char_id = db.add_character_card(
                db_ready_data, validate_character_count=validate_character_count
            )
        if char_id:
            logger.info("Character '{}' created with ID: {}", db_ready_data["name"], char_id)
            _invalidate_default_character_cache(db)
        return char_id
    except HTTPException:
        raise
    except (InputError, ConflictError) as exc:
        logger.error("Error creating new character: {}", exc)
        raise
    except CharactersRAGDBError as exc:
        logger.error("Database error creating character: {}", exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error creating character: {}", exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error creating character: {exc}") from exc


def get_character_details(db: CharactersRAGDB, character_id: int) -> Optional[dict[str, Any]]:
    """Retrieve full character details by ID."""

    try:
        return db.get_character_card_by_id(character_id)
    except CharactersRAGDBError as exc:
        logger.error("Database error getting character {}: {}", character_id, exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error getting character {}: {}", character_id, exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error getting character: {exc}") from exc


def update_existing_character_details(
    db: CharactersRAGDB,
    character_id: int,
    update_payload: dict[str, Any],
    expected_version: int,
) -> bool:
    """
    Update an existing character's details. Handles image data and ensures JSON fields
    are correctly formatted for the DB. Propagates DB errors.
    """

    try:
        if not update_payload:
            logger.info(
                'No specific fields to update for character ID {}, DB layer will touch if version matches.',
                character_id,
            )
            success = bool(db.update_character_card(character_id, {}, expected_version))
            if success:
                _invalidate_default_character_cache(db)
            return success

        new_name = update_payload.get("name")
        if new_name is not None:
            current_char = db.get_character_card_by_id(character_id)
            if not current_char:
                raise InputError(f"Character with ID {character_id} not found for update.")
            if new_name != current_char.get("name"):
                existing_char_with_new_name = db.get_character_card_by_name(new_name)
                if existing_char_with_new_name and existing_char_with_new_name.get("id") != character_id:
                    raise ConflictError(
                        f"Another character with name '{new_name}' already exists (ID: {existing_char_with_new_name['id']})."
                    )

        db_ready_data = _prepare_character_data_for_db_storage(update_payload, is_update=True)
        success = db.update_character_card(character_id, db_ready_data, expected_version)
        if success:
            logger.info("Character ID {} updated successfully.", character_id)
            _invalidate_default_character_cache(db)
        return bool(success)
    except (InputError, ConflictError, CharactersRAGDBError) as exc:
        logger.error("Error updating character {}: {}", character_id, exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error updating character {}: {}", character_id, exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error updating character: {exc}") from exc


def delete_character_from_db(db: CharactersRAGDB, character_id: int, expected_version: int) -> bool:
    """Soft-delete a character from the database."""

    try:
        success = db.soft_delete_character_card(character_id, expected_version)
        if success:
            logger.info("Character ID {} soft-deleted successfully.", character_id)
            _invalidate_default_character_cache(db)
        return bool(success)
    except (ConflictError, CharactersRAGDBError) as exc:
        logger.error("Error soft-deleting character {}: {}", character_id, exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error soft-deleting character {}: {}", character_id, exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error deleting character: {exc}") from exc


def restore_character_from_db(
    db: CharactersRAGDB,
    character_id: int,
    expected_version: int,
    *,
    retention_days: int | None = None,
    validate_character_count: CharacterCountValidator | None = None,
) -> bool:
    """Restore a soft-deleted character from the database."""

    try:
        if validate_character_count is None:
            success = db.restore_character_card(character_id, expected_version, retention_days=retention_days)
        else:
            success = db.restore_character_card(
                character_id,
                expected_version,
                retention_days=retention_days,
                validate_character_count=validate_character_count,
            )
        if success:
            logger.info("Character ID {} restored successfully.", character_id)
            _invalidate_default_character_cache(db)
        return bool(success)
    except HTTPException:
        raise
    except (ConflictError, CharactersRAGDBError) as exc:
        logger.error("Error restoring character {}: {}", character_id, exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error restoring character {}: {}", character_id, exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error restoring character: {exc}") from exc


def search_characters_by_query_text(
    db: CharactersRAGDB,
    search_term: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search character cards using FTS based on the search term."""

    try:
        return db.search_character_cards(search_term, limit=limit)
    except CharactersRAGDBError as exc:
        logger.error("Error searching characters for '{}': {}", search_term, exc)
        raise
    except Exception as exc:
        logger.error("Unexpected error searching characters: {}", exc, exc_info=True)
        raise CharactersRAGDBError(f"Unexpected error searching characters: {exc}") from exc


def load_character_and_image(
    db: CharactersRAGDB,
    character_id: int,
    user_name: Optional[str],
) -> tuple[Optional[dict[str, Any]], list[tuple[Optional[str], Optional[str]]], Optional[Image.Image]]:
    """
    Load character data, first message chat history, and optional image.
    Placeholders are processed using the supplied user name.
    """

    logger.debug("Loading character and image for ID: {}, User: {}", character_id, user_name)
    try:
        char_data = db.get_character_card_by_id(character_id)
        if not char_data:
            logger.warning("No character data found for ID: {}", character_id)
            return None, [], None
        # Work with a copy to avoid mutating cached DB rows in-place when replacing placeholders.
        char_data = dict(char_data)

        char_name_from_card = char_data.get("name", "Character")

        fields_to_process = [
            "description",
            "personality",
            "scenario",
            "system_prompt",
            "post_history_instructions",
            "first_message",
            "message_example",
            "creator_notes",
        ]
        for field in fields_to_process:
            if field in char_data and char_data[field] and isinstance(char_data[field], str):
                char_data[field] = replace_placeholders(char_data[field], char_name_from_card, user_name)

        if "alternate_greetings" in char_data and isinstance(char_data["alternate_greetings"], list):
            char_data["alternate_greetings"] = [
                replace_placeholders(ag, char_name_from_card, user_name)
                for ag in char_data["alternate_greetings"]
                if isinstance(ag, str)
            ]

        first_mes_content = char_data.get("first_message")
        if not first_mes_content:
            first_mes_content = replace_placeholders(
                "Hello, I am {{char}}. How can I help you, {{user}}?",
                char_name_from_card,
                user_name,
            )

        chat_history: list[tuple[Optional[str], Optional[str]]] = [(None, first_mes_content)]

        img: Optional[Image.Image] = None
        image_field = char_data.get("image")
        if isinstance(image_field, memoryview):
            try:
                image_field = image_field.tobytes()
            except TypeError:
                image_field = bytes(image_field)
            char_data["image"] = image_field
        elif isinstance(image_field, bytearray):
            image_field = bytes(image_field)
            char_data["image"] = image_field
        elif hasattr(image_field, "tobytes") and not isinstance(image_field, bytes):
            try:
                image_field = image_field.tobytes()  # type: ignore[attr-defined]
                char_data["image"] = image_field
            except Exception as image_bytes_error:
                logger.debug("Character DB failed to normalize image field bytes", exc_info=image_bytes_error)

        if isinstance(image_field, bytes) and image_field:
            try:
                img = Image.open(io.BytesIO(image_field)).convert("RGBA")
                logger.debug(f"Successfully loaded image for character '{char_name_from_card}'")
            except Exception as exc:
                logger.error(
                    f"Error processing image for character '{char_name_from_card}' (ID: {character_id}): {exc}"
                )

        return char_data, chat_history, img

    except CharactersRAGDBError as exc:
        logger.error("Database error in load_character_and_image for ID {}: {}", character_id, exc)
        return None, [], None
    except Exception as exc:
        logger.error(
            'Unexpected error in load_character_and_image for ID {}: {}',
            character_id,
            exc,
            exc_info=True,
        )
        return None, [], None


def load_character_wrapper(
    db: CharactersRAGDB,
    character_id_or_ui_choice: Union[int, str],
    user_name: Optional[str],
) -> tuple[Optional[dict[str, Any]], list[tuple[Optional[str], Optional[str]]], Optional[Image.Image]]:
    """Wrapper around load_character_and_image accepting either an ID or UI string."""

    try:
        if isinstance(character_id_or_ui_choice, str):
            char_id_int = extract_character_id_from_ui_choice(character_id_or_ui_choice)
        elif isinstance(character_id_or_ui_choice, int):
            char_id_int = character_id_or_ui_choice
        else:
            raise ValueError("character_id_or_ui_choice must be int or string.")

        return load_character_and_image(db, char_id_int, user_name)
    except ValueError as exc:
        logger.error("Error in load_character_wrapper with input '{}': {}", character_id_or_ui_choice, exc)
        raise
    except Exception as exc:
        logger.error(
            "Unexpected error in load_character_wrapper for '{}': {}",
            character_id_or_ui_choice,
            exc,
            exc_info=True,
        )
        raise
