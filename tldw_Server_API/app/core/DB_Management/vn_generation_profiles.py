"""Generation profile map normalization shared by VN authoring and script storage."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_PROFILE_KEY = re.compile(r"^[a-z0-9_.-]{1,64}$")
_MAX_NAMED_PROFILES = 16
_MAX_PROFILE_ID_LENGTH = 80


def normalize_generation_profile_ids(
    generation_profiles: Mapping[str, Any] | None, *, stored_default_id: str | None = None
) -> dict[str, str]:
    """Validate authored aliases or reconstruct a stored map with its script's default."""
    profile_ids: dict[str, str] = {}
    if stored_default_id is not None:
        if not stored_default_id or len(stored_default_id) > _MAX_PROFILE_ID_LENGTH:
            raise ValueError("generation_profile_id_invalid")
        profile_ids["default"] = stored_default_id

    if not isinstance(generation_profiles, Mapping):
        return profile_ids
    named_count = len(generation_profiles) - ("default" in generation_profiles)
    if named_count > _MAX_NAMED_PROFILES:
        raise ValueError("generation_profile_map_too_large")

    for key, value in generation_profiles.items():
        if stored_default_id is not None:
            # Older stored associations used string coercion for keys and IDs.
            key, value = str(key), str(value)
        if key == "default":
            if stored_default_id is None or value != stored_default_id:
                raise ValueError("generation_profile_default_reserved")
            continue
        if not isinstance(key, str) or not _PROFILE_KEY.fullmatch(key):
            raise ValueError("generation_profile_key_invalid")
        if not isinstance(value, str) or not value or len(value) > _MAX_PROFILE_ID_LENGTH:
            raise ValueError("generation_profile_id_invalid")
        profile_ids[key] = value
    return profile_ids
