"""Validate explicit cast bindings before writing or restoring a VN archive."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from tldw_Server_API.app.core.VN_Assets.cast import read_cast
from tldw_Server_API.app.core.VN_Assets.portability.constants import VNPACK_CAST_SCHEMA_VERSION, VNPACK_SCHEMA_VERSION


def validate_archive_cast(
    manifest: Mapping[str, Any],
    pack: Mapping[str, Any],
    slots: Sequence[Mapping[str, Any]],
) -> dict[str, int] | None:
    """Check membership and declared neutral slots without requiring a finished pack."""
    version = manifest.get("schema_version")
    if version not in (VNPACK_SCHEMA_VERSION, VNPACK_CAST_SCHEMA_VERSION):
        raise ValueError("unsupported_vnpack_schema")
    if "cast_json" in pack or ("cast" in pack) != (version == VNPACK_CAST_SCHEMA_VERSION):
        raise ValueError("invalid_pack_cast")
    if version == VNPACK_SCHEMA_VERSION:
        return None
    if manifest.get("include_character"):
        raise ValueError("vn_cast_character_payload_unsupported")
    if type(pack.get("primary_character_id")) is not int:
        raise ValueError("invalid_pack_cast")
    cast = read_cast({"cast_json": json.dumps(pack["cast"]), "primary_character_id": pack["primary_character_id"]})
    if not cast:
        raise ValueError("invalid_pack_cast")

    seen: set[str] = set()
    sprites: set[str] = set()
    for slot in slots:
        key = slot.get("slot_key")
        labels = slot.get("labels", {})
        required = slot.get("required_for_runtime")
        if not isinstance(key, str) or not key or key in seen or not isinstance(required, bool):
            raise ValueError("invalid_cast_slot")
        seen.add(key)
        if not isinstance(labels, dict):
            raise ValueError("invalid_cast_member")
        sprite = slot.get("asset_type") == "sprite"
        member = labels.get("member_key")
        if sprite:
            if not isinstance(member, str) or member not in cast:
                raise ValueError("invalid_cast_member")
            # Match the slot mutation guard before accepting an import preview.
            identity = json.dumps(
                [member, labels.get("emotion"), labels.get("pose"), labels.get("action")], sort_keys=True
            )
            if identity in sprites:
                raise ValueError("duplicate_cast_sprite")
            sprites.add(identity)
        elif "member_key" in labels:
            raise ValueError("invalid_cast_member")
        neutral = (
            sprite
            and labels.get("emotion") == "neutral"
            and labels.get("pose") == "standing"
            and labels.get("action") is None
        )
        if neutral or key in ("sprite.lead.neutral", "sprite.guest.neutral"):
            if not neutral or key != f"sprite.{member}.neutral" or not required:
                raise ValueError("invalid_cast_neutral_slot")
    return cast
