"""Frozen behavior snapshot & lineage helpers for ADR-050 H2 native forks (B01-B03 / ADR-138).

Forked child conversations with character/persona bindings execute strictly against
their immutable ``native_bundle_json`` snapshot rather than reading live mutable
source character rows. Editing or deleting the original character never mutates
or breaks an already-forked child branch.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

_DATA_URL_IMAGE_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$"
)


def decode_data_url_image(data_url: str) -> tuple[bytes, str]:
    """Decode a validated ``data:image/*;base64,...`` string into ``(raw_bytes, mime_type)``."""
    if not isinstance(data_url, str):
        raise ValueError("invalid_image_data_url")
    match = _DATA_URL_IMAGE_RE.match(data_url.strip())
    if not match:
        raise ValueError("invalid_image_data_url")
    mime_type = match.group(1).lower()
    raw_b64 = match.group(2).strip()
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid_image_data_url") from exc
    if not raw:
        raise ValueError("invalid_image_data_url")
    return raw, mime_type


def build_frozen_behavior_bundle(
    *,
    child_id: str,
    root_id: str,
    parent_conversation_id: str,
    forked_from_message_id: str | None,
    projected: Any,
    asset_manifest: Sequence[Any] = (),
    settings_revision: int = 1,
    temporary: bool = False,
) -> dict[str, Any]:
    """Build the immutable ``native_bundle_json`` stored on a committed native fork child."""
    bundle: dict[str, Any] = {
        "version": 1,
        "state": "ready",
        "required_projection_version": "native-fork-v1",
        "settings_revision": settings_revision,
        "asset_manifest_revision": "1",
        "temporary": bool(temporary),
        "lineage": {
            "root_id": root_id,
            "parent_conversation_id": parent_conversation_id,
            "forked_from_message_id": forked_from_message_id,
        },
        "retained_assets": [
            asset.model_dump(mode="json") if hasattr(asset, "model_dump") else dict(asset)
            for asset in asset_manifest
        ],
    }

    binding = getattr(projected, "binding", None)
    snapshot_json = getattr(projected, "snapshot_json", None)
    if binding is not None:
        binding_dump = (
            binding.model_dump(mode="json")
            if hasattr(binding, "model_dump")
            else dict(binding)
        )
        bundle["assistant_binding"] = {
            **binding_dump,
            "child_id": child_id,
            "assistant_id": f"snapshot:{child_id}",
            "settings_revision": settings_revision,
        }
        if isinstance(snapshot_json, str) and snapshot_json:
            bundle["behavior_snapshot"] = json.loads(snapshot_json)
    return bundle


def resolve_frozen_child_behavior(
    bundle_json: str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Resolve immutable assistant/character behavior from a forked child's ``native_bundle_json``.

    Returns a detached character-card-like dict when the child has a frozen
    ``snapshot_v1`` binding, or ``None`` for neutral conversations.
    """
    if bundle_json is None:
        return None
    if isinstance(bundle_json, str):
        try:
            bundle = json.loads(bundle_json)
        except (TypeError, ValueError):
            return None
    elif isinstance(bundle_json, Mapping):
        bundle = dict(bundle_json)
    else:
        return None

    binding = bundle.get("assistant_binding")
    if not isinstance(binding, Mapping) or binding.get("mode") != "snapshot_v1":
        return None

    snapshot = bundle.get("behavior_snapshot")
    participants = (
        snapshot.get("participants")
        if isinstance(snapshot, Mapping) and isinstance(snapshot.get("participants"), list)
        else []
    )
    target_pid = str(binding.get("primary_participant_id") or "")

    def _participant_id(entry: Mapping[str, Any]) -> str:
        source = entry.get("source")
        if isinstance(source, Mapping) and source.get("id") is not None:
            return str(source.get("id"))
        return str(entry.get("participant_id") or entry.get("id") or "")

    primary: Mapping[str, Any] = next(
        (
            p
            for p in participants
            if isinstance(p, Mapping) and target_pid and _participant_id(p) == target_pid
        ),
        participants[0] if participants and isinstance(participants[0], Mapping) else {},
    )
    identity = primary.get("identity") if isinstance(primary.get("identity"), Mapping) else {}
    prompt = primary.get("prompt") if isinstance(primary.get("prompt"), Mapping) else {}
    source = primary.get("source") if isinstance(primary.get("source"), Mapping) else {}
    return {
        "mode": "snapshot_v1",
        "assistant_id": binding.get("assistant_id"),
        "child_id": binding.get("child_id"),
        "primary_participant_id": target_pid or _participant_id(primary) or None,
        "source_kind": source.get("kind") or "character",
        "name": binding.get("display_name") or identity.get("name") or primary.get("name") or "Assistant",
        "snapshot_digest": binding.get("snapshot_digest"),
        "system_prompt": prompt.get("system_prompt") or primary.get("system_prompt") or "",
        "personality": prompt.get("personality") or primary.get("personality") or "",
        "scenario": prompt.get("scenario") or primary.get("scenario") or "",
        "description": prompt.get("description") or primary.get("description") or "",
        "world_books": list(primary.get("world_books") or []),
        "dictionaries": list(primary.get("dictionaries") or []),
        "default_memory": primary.get("default_memory"),
        "lineage": dict(bundle.get("lineage") or {}),
    }


__all__ = [
    "build_frozen_behavior_bundle",
    "decode_data_url_image",
    "resolve_frozen_child_behavior",
]
