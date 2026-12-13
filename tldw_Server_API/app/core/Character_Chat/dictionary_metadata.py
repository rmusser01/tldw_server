"""Dictionary catalog metadata shared by request models and persistence."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, field_validator

from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

MAX_DICTIONARY_TAGS = 20
MAX_DICTIONARY_TAG_LENGTH = 40
MAX_INCLUDED_DICTIONARIES = 50
MAX_DICTIONARY_NAME = 100
MAX_DICTIONARY_DESCRIPTION = 500
MAX_DICTIONARY_CATEGORY = 100
MAX_DICTIONARY_ID = 2**63 - 1


def normalize_dictionary_category(value: Any) -> str | None:
    """Trim category labels and treat empty labels as absent."""
    if value is None:
        return None
    return str(value).strip() or None


def _members(value: Any, field: str, *, stored: bool, parse_float: type = float) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text, parse_float=parse_float)
        except json.JSONDecodeError:
            return text.split(",")
        return parsed if isinstance(parsed, list) else [parsed]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if stored:
        return []
    raise ValueError(f"{field} must be a list")


def normalize_dictionary_tags(value: Any, *, stored: bool = False) -> list[str]:
    """Deduplicate tags in order and project legacy rows into the public read limits."""
    tags: dict[str, str] = {}
    for item in _members(value, "tags", stored=stored):
        if item is None:
            continue
        tag = str(item).strip()
        if len(tag) > MAX_DICTIONARY_TAG_LENGTH:
            if not stored:
                raise ValueError(f"Tag '{tag[:20]}...' exceeds max length of {MAX_DICTIONARY_TAG_LENGTH} characters")
            tag = tag[:MAX_DICTIONARY_TAG_LENGTH]
        if tag:
            tags.setdefault(normalize_keyword_identity(tag), tag)
        if stored and len(tags) == MAX_DICTIONARY_TAGS:
            break
    if len(tags) > MAX_DICTIONARY_TAGS:
        raise ValueError(f"At most {MAX_DICTIONARY_TAGS} tags are allowed")
    return list(tags.values())


def positive_dictionary_id(value: Any, *, field_name: str = "dictionary_id") -> int:
    """Accept integer strings and integral numbers without truncating numeric IDs."""
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise ValueError(f"Invalid dictionary ID in {field_name}") from None
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        if not isinstance(value, Decimal) or value.is_finite():
            if 0 < value <= MAX_DICTIONARY_ID and value == int(value):
                return int(value)
    raise ValueError(f"{field_name} must contain positive integers within the database ID range")


def normalize_dictionary_ids(
    value: Any, *, field_name: str = "included_dictionary_ids", stored: bool = False
) -> list[int]:
    """Normalize ordered selections, retaining the permissive policy only for stored rows."""
    ids: dict[int, None] = {}
    for item in _members(value, field_name, stored=stored, parse_float=float if stored else Decimal):
        if item is None:
            continue
        # Historical catalogs already interpreted stored numeric fractions as integer IDs.
        if stored and isinstance(item, float) and 0 < item <= MAX_DICTIONARY_ID:
            item = int(item)
        try:
            dictionary_id = positive_dictionary_id(item, field_name=field_name)
        except ValueError:
            if stored:
                continue
            raise
        ids[dictionary_id] = None
        if stored and len(ids) == MAX_INCLUDED_DICTIONARIES:
            break
    if len(ids) > MAX_INCLUDED_DICTIONARIES:
        raise ValueError(f"At most {MAX_INCLUDED_DICTIONARIES} {field_name} are allowed")
    return list(ids)


class DictionaryCreateMetadata(BaseModel):
    """Schema for creating a chat dictionary."""

    name: str = Field(..., min_length=1, max_length=MAX_DICTIONARY_NAME, description="Unique dictionary name")
    description: str | None = Field(None, max_length=MAX_DICTIONARY_DESCRIPTION, description="Dictionary description")
    category: str | None = Field(
        None,
        max_length=MAX_DICTIONARY_CATEGORY,
        description="Optional category for organizing dictionaries",
    )
    tags: list[str] = Field(default_factory=list, description="Optional tags for dictionary filtering")
    included_dictionary_ids: list[int] = Field(
        default_factory=list,
        description="Optional included dictionary IDs for composition.",
    )
    default_token_budget: int | None = Field(
        None,
        ge=1,
        description="Optional default token budget.",
    )

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> str | None:
        return normalize_dictionary_category(value)

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: Any) -> list[str]:
        return normalize_dictionary_tags(value)

    @field_validator("included_dictionary_ids", mode="before")
    @classmethod
    def normalize_included_dictionary_ids(cls, value: Any) -> list[int]:
        return normalize_dictionary_ids(value)
