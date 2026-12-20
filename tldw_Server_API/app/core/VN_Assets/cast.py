"""Resolve immutable pack members independently of mutable character names."""

import json
from collections.abc import Mapping
from typing import Any


def read_cast(pack: Mapping[str, Any]) -> dict[str, int] | None:
    """Read the immutable pair or preserve the original single-character path."""
    raw = pack.get("cast_json")
    if raw is None:
        return None
    cast = json.loads(raw)
    if (
        not isinstance(cast, dict)
        or set(cast) != {"lead", "guest"}
        or any(type(value) is not int or value < 1 for value in cast.values())
        or cast["lead"] != pack["primary_character_id"]
        or cast["lead"] == cast["guest"]
    ):
        raise ValueError("invalid_pack_cast")
    return cast


def slot_actor(pack: Mapping[str, Any], slot: Mapping[str, Any]) -> tuple[str | None, int]:
    """Only a sprite in an explicitly cast pack may select a secondary character."""
    cast = read_cast(pack)
    if not cast or slot["asset_type"] != "sprite":
        return None, int(pack["primary_character_id"])
    member = json.loads(slot["labels_json"]).get("member_key")
    if not isinstance(member, str) or member not in cast:
        raise ValueError("invalid_cast_member")
    return member, cast[member]
