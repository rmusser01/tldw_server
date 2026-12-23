"""Project a native video pack onto Chatbook's sprite v1 archive contract."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.Persona.companion_behavior import (
    CompanionBehaviorValidationError,
    normalize_companion_behavior,
)
from tldw_Server_API.app.core.Persona.visual_asset_constraints import (
    ALLOWED_VISUAL_MIME_TYPES,
    MAX_VISUAL_IMAGE_DIMENSION,
)
from tldw_Server_API.app.core.Persona.visual_manifest_assets import collect_visual_manifest_asset_ids
from tldw_Server_API.app.core.Persona.visuals import (
    _resolve_state,
    resolved_visual_state_ids,
    validate_visual_manifest,
)

from .fingerprints import build_persona_visual_pack_fingerprint

_CHATBOOK_ASSET_ROLES = {"frame", "still_pose", "sprite_sheet", "preview", "generated_candidate"}
_CHATBOOK_ASSET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CHATBOOK_MAX_ASSETS = 256
_CHATBOOK_MAX_ASSET_BYTES = 100 * 1024 * 1024
_CHATBOOK_MAX_MANIFEST_NODES = 20_000
_CHATBOOK_MAX_JSON_BYTES = 2 * 1024 * 1024
_CHATBOOK_MAX_TEXT_LENGTH = 4096
_CHATBOOK_MAX_TITLE_LENGTH = 256
_CHATBOOK_TITLE_SUFFIX = " (Fallback Edition)"


@dataclass(frozen=True)
class ChatbookFallbackProjection:
    """Compatibility payload and details for the server export review."""

    title: str
    persona_id: str
    manifest: dict[str, Any]
    assets: list[dict[str, Any]]
    native_pack_fingerprint: str
    omitted_states: tuple[str, ...]
    omitted_actions: tuple[dict[str, str], ...]


def project_chatbook_fallback_pack(
    pack: Mapping[str, Any],
    assets: Sequence[Mapping[str, Any]],
) -> ChatbookFallbackProjection:
    """Build a standalone sprite pack with only the raster inventory it uses."""
    native = pack.get("manifest")
    if (
        pack.get("renderer_type") != "video_clips"
        or type(pack.get("manifest_version")) is not int
        or pack.get("manifest_version") != 1
        or not isinstance(native, dict)
        or native.get("renderer_type") != "video_clips"
    ):
        raise ValueError("chatbook_export_requires_video_pack")

    assets_by_id = {str(asset["id"]): asset for asset in assets}
    dimensions = {
        asset_id: (asset["width"], asset["height"])
        for asset_id, asset in assets_by_id.items()
        if type(asset.get("width")) is int and type(asset.get("height")) is int
    }
    native = validate_visual_manifest(
        native,
        available_asset_ids=set(assets_by_id),
        available_asset_dimensions=dimensions,
        require_activatable=False,
    ).manifest
    native_ids = collect_visual_manifest_asset_ids(native)
    if native_ids - assets_by_id.keys():
        raise ValueError("missing_chatbook_source_asset")
    try:
        behavior = normalize_companion_behavior(
            pack.get("companion_behavior"),
            resolvable_state_ids=resolved_visual_state_ids(native),
        )
    except CompanionBehaviorValidationError as exc:
        raise ValueError("malformed_companion_behavior") from exc
    fingerprint = build_persona_visual_pack_fingerprint(
        {**pack, "manifest": native, "companion_behavior": behavior},
        [assets_by_id[asset_id] for asset_id in sorted(native_ids)],
    )

    fallback = native["fallback_manifest"]
    states = {state: _resolve_state(state, fallback) for state in sorted(resolved_visual_state_ids(fallback))}
    manifest = _project_sprite_manifest(fallback=fallback, states=states)
    reachable_ids = collect_visual_manifest_asset_ids(manifest)
    reachable = [dict(assets_by_id[asset_id]) for asset_id in sorted(reachable_ids)]
    _validate_raster_inventory(reachable)
    validate_visual_manifest(
        manifest,
        available_asset_ids=reachable_ids,
        available_asset_dimensions=dimensions,
        require_activatable=True,
    )
    if _json_node_count(manifest) > _CHATBOOK_MAX_MANIFEST_NODES:
        raise ValueError("chatbook_fallback_manifest_too_large")
    title_limit = _CHATBOOK_MAX_TITLE_LENGTH - len(_CHATBOOK_TITLE_SUFFIX)
    title = str(pack["title"]).strip()[:title_limit].rstrip() + _CHATBOOK_TITLE_SUFFIX
    return ChatbookFallbackProjection(
        title=title,
        persona_id=str(pack["persona_id"]),
        manifest=manifest,
        assets=reachable,
        native_pack_fingerprint=fingerprint,
        omitted_states=tuple(sorted(native["states"].keys() - states.keys())),
        omitted_actions=tuple(
            {key: entry[key] for key in ("state", "trigger", "category")}
            for entry in (behavior or {}).get("entries", [])
        ),
    )


def _project_sprite_manifest(
    *,
    fallback: dict[str, Any],
    states: dict[str, str],
) -> dict[str, Any]:
    """Materialize resolved states and copy only fields understood by sprite v1."""
    manifest: dict[str, Any] = {
        "renderer_type": "sprite_frames",
        "manifest_version": 1,
        "states": {state: {"animation_id": animation_id} for state, animation_id in states.items()},
        "animations": {
            animation_id: _project_sprite_animation(fallback["animations"][animation_id])
            for animation_id in sorted(set(states.values()))
        },
    }
    catalog = {
        state: {key: entry[key] for key in ("label", "kind", "description", "tags") if key in entry}
        for state, entry in fallback["state_catalog"].items()
        if state in states
    }
    if catalog:
        manifest["state_catalog"] = catalog
    triggers = []
    for source in fallback["authored_triggers"]:
        if source["state"] in states:
            if not source["id"].strip() or not source["match"].strip():
                raise ValueError("invalid_chatbook_fallback_trigger")
            trigger = {key: source[key] for key in ("id", "source", "match", "state", "duration_ms", "priority")}
            trigger["priority"] = int(trigger["priority"])
            triggers.append(trigger)
    if triggers:
        manifest["authored_triggers"] = triggers
    return manifest


def _project_sprite_animation(animation: dict[str, Any]) -> dict[str, Any]:
    """Emit canonical frames, including one-frame selections from legacy asset IDs."""
    frames = []
    for source in animation["frames"]:
        frame: dict[str, Any] = {"asset_id": source["asset_id"]}
        if source.get("duration_ms") is not None:
            frame["duration_ms"] = source["duration_ms"]
        if source.get("region") is not None:
            frame["region"] = {key: int(source["region"][key]) for key in ("x", "y", "width", "height")}
        frames.append(frame)
    result: dict[str, Any] = {"frames": frames}
    if "loop" in animation:
        if type(animation["loop"]) is not bool:
            raise ValueError("invalid_chatbook_fallback_loop")
        result["loop"] = animation["loop"]
    if "frame_rate" in animation:
        result["frame_rate"] = float(animation["frame_rate"])
    if animation.get("alignment") is not None:
        result["alignment"] = {axis: float(animation["alignment"][axis]) for axis in ("x", "y")}
    if animation.get("preview_frame") is not None:
        result["preview_frame"] = int(animation["preview_frame"])
    if animation.get("preview_asset_id") is not None:
        result["preview_asset_id"] = animation["preview_asset_id"]
    return result


def _validate_raster_inventory(assets: list[dict[str, Any]]) -> None:
    if len(assets) > _CHATBOOK_MAX_ASSETS:
        raise ValueError("too_many_chatbook_fallback_assets")
    for asset in assets:
        if (
            asset.get("mime_type") not in ALLOWED_VISUAL_MIME_TYPES
            or asset.get("asset_role") not in _CHATBOOK_ASSET_ROLES
            or not _CHATBOOK_ASSET_ID.fullmatch(str(asset["id"]))
            or not _SHA256.fullmatch(str(asset.get("checksum_sha256") or ""))
            or type(asset.get("byte_size")) is not int
            or asset["byte_size"] <= 0
            or any(
                type(asset.get(axis)) is not int or not 1 <= asset[axis] <= MAX_VISUAL_IMAGE_DIMENSION
                for axis in ("width", "height")
            )
        ):
            raise ValueError("invalid_chatbook_raster_asset")
    if sum(asset["byte_size"] for asset in assets) > _CHATBOOK_MAX_ASSET_BYTES:
        raise ValueError("chatbook_fallback_assets_too_large")


def _json_node_count(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(_json_node_count(key) + _json_node_count(item) for key, item in value.items())
    if isinstance(value, list):
        return 1 + sum(_json_node_count(item) for item in value)
    if isinstance(value, str) and len(value) > _CHATBOOK_MAX_TEXT_LENGTH:
        raise ValueError("chatbook_fallback_manifest_too_large")
    return 1


def validate_chatbook_metadata_size(payloads: Mapping[str, bytes]) -> None:
    """Enforce Chatbook's JSON section limit before persisting archive metadata."""
    if any(len(payload) > _CHATBOOK_MAX_JSON_BYTES for payload in payloads.values()):
        raise ValueError("chatbook_fallback_manifest_too_large")
