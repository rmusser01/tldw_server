"""Approved-only VN asset manifest builder."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    ASSET_TYPE_BACKGROUND,
    ASSET_TYPE_CG,
    ASSET_TYPE_DEPTH_COMPANION,
    ASSET_TYPE_SPRITE,
    ITEM_REVIEW_STATUS_APPROVED,
    MANIFEST_SCHEMA_VERSION,
)
from tldw_Server_API.app.core.VN_Assets.models import VNAssetItem, VNAssetPack, VNAssetSlot

ASSET_COLLECTIONS = {
    ASSET_TYPE_BACKGROUND: "backgrounds",
    ASSET_TYPE_DEPTH_COMPANION: "depth_companions",
    ASSET_TYPE_SPRITE: "sprites",
    ASSET_TYPE_CG: "cgs",
}


def _matches_background(
    depth: VNAssetItem,
    slot: VNAssetSlot,
    background: VNAssetItem,
    background_slot: VNAssetSlot,
) -> bool:
    """Respect declared dependencies and compare dimensions known on both images."""
    if slot.depends_on_slot_id not in (None, background.slot_id):
        return False
    if slot.depends_on_slot_key not in (None, background_slot.slot_key):
        return False
    return all(
        actual is None or expected is None or actual == expected
        for actual, expected in ((depth.width, background.width), (depth.height, background.height))
    )


def build_manifest(
    *,
    pack: VNAssetPack,
    slots: Iterable[VNAssetSlot],
    items: Iterable[VNAssetItem],
    content_url_builder: Callable[[VNAssetPack, VNAssetItem], str] | None = None,
) -> dict[str, Any]:
    """Build a manifest containing approved items only."""
    slot_list = list(slots)
    slot_by_id = {slot.id: slot for slot in slot_list if slot.id is not None and slot.pack_id in (None, pack.id)}
    assets: dict[str, list[dict[str, Any]]] = {collection_name: [] for collection_name in ASSET_COLLECTIONS.values()}

    approved_items = sorted(
        (
            item
            for item in items
            if item.review_status == ITEM_REVIEW_STATUS_APPROVED
            and item.pack_id == pack.id
            and item.slot_id in slot_by_id
        ),
        key=lambda item: (slot_by_id[item.slot_id].slot_key, item.variant_index, item.id),
    )
    backgrounds = {
        item.id: item for item in approved_items if slot_by_id[item.slot_id].asset_type == ASSET_TYPE_BACKGROUND
    }
    valid_depth_ids: set[int] = set()
    approved_depth_by_parent_item_id: dict[int, VNAssetItem] = {}
    for item in approved_items:
        slot = slot_by_id[item.slot_id]
        if slot.asset_type != ASSET_TYPE_DEPTH_COMPANION or item.parent_item_id is None:
            continue
        parent = backgrounds.get(item.parent_item_id)
        if parent is not None and _matches_background(item, slot, parent, slot_by_id[parent.slot_id]):
            valid_depth_ids.add(item.id)
            current = approved_depth_by_parent_item_id.get(parent.id)
            if current is None or item.preferred or not current.preferred:
                approved_depth_by_parent_item_id[parent.id] = item
    depth_slots_by_parent_slot_id = {
        slot.depends_on_slot_id
        for slot in slot_list
        if slot.asset_type == ASSET_TYPE_DEPTH_COMPANION and slot.depends_on_slot_id is not None
    }
    depth_slots_by_parent_slot_key = {
        slot.depends_on_slot_key
        for slot in slot_list
        if slot.asset_type == ASSET_TYPE_DEPTH_COMPANION and slot.depends_on_slot_key is not None
    }

    for item in approved_items:
        slot = slot_by_id[item.slot_id]
        collection_name = ASSET_COLLECTIONS.get(slot.asset_type)
        if collection_name is None:
            continue

        if slot.asset_type == ASSET_TYPE_DEPTH_COMPANION and item.id not in valid_depth_ids:
            continue

        asset = _base_asset_entry(
            item,
            slot,
            content_url=_content_url(pack, item, content_url_builder),
        )
        if slot.asset_type == ASSET_TYPE_SPRITE:
            if pack.cast:
                member = slot.labels.get("member_key")
                if not isinstance(member, str) or member not in pack.cast:
                    raise ValueError("invalid_cast_member")
                asset.update(member_key=member, stage_position="left" if member == "lead" else "right")
            asset.update(
                {
                    "anchor": item.anchor or {"x": 0.5, "y": 1.0},
                    "scale_hint": item.scale_hint if item.scale_hint is not None else 1.0,
                    "has_alpha": bool(item.has_alpha) if item.has_alpha is not None else False,
                    "crop_box": item.crop_box,
                    "trim_status": item.trim_status,
                }
            )
        elif slot.asset_type == ASSET_TYPE_BACKGROUND:
            depth_item = approved_depth_by_parent_item_id.get(item.id)
            if depth_item is not None:
                asset["depth_companion_item_id"] = depth_item.id
                asset["depth_companion_status"] = "available"
            elif slot.id in depth_slots_by_parent_slot_id or slot.slot_key in depth_slots_by_parent_slot_key:
                asset["depth_companion_status"] = "unavailable"
        elif slot.asset_type == ASSET_TYPE_DEPTH_COMPANION:
            asset.update(
                {
                    "parent_item_id": item.parent_item_id,
                    "depth_kind": item.depth_kind,
                }
            )
        assets[collection_name].append(asset)

    cast_fields: dict[str, Any] = {}
    if pack.cast:
        required = {(member, f"sprite.{member}.neutral") for member in pack.cast}
        required.update(
            (slot.labels["member_key"], slot.slot_key) for slot in slot_by_id.values()
            if slot.asset_type == ASSET_TYPE_SPRITE and slot.required_for_runtime
        )
        present = {slot.slot_key for slot in slot_by_id.values()}
        covered = {(sprite["member_key"], sprite["slot_key"]) for sprite in assets["sprites"]}
        emitted = {item["slot_id"] for collection in assets.values() for item in collection}
        cast_fields = {
            "member_keys": ["lead", "guest"],
            "missing_required": [
                {"member_key": key, "slot_key": slot, "reason": "no_approved_item" if slot in present else "missing_slot"}
                for key, slot in sorted(required - covered)
            ] + [
                {"slot_key": slot.slot_key, "reason": "no_approved_item"}
                for slot in slot_by_id.values()
                if slot.asset_type != ASSET_TYPE_SPRITE and slot.required_for_runtime and slot.id not in emitted
            ],
        }
    return {
        **cast_fields,
        "schema_version": "vn_asset_manifest.v2" if pack.cast else MANIFEST_SCHEMA_VERSION,
        "pack_id": pack.id,
        "title": pack.title,
        "primary_character_id": pack.primary_character_id,
        "content_rating": pack.content_rating,
        "assets": assets,
    }


def _base_asset_entry(
    item: VNAssetItem,
    slot: VNAssetSlot,
    *,
    content_url: str,
) -> dict[str, Any]:
    return {
        "item_id": item.id,
        "slot_id": item.slot_id,
        "slot_key": slot.slot_key,
        "asset_type": slot.asset_type,
        "variant_index": item.variant_index,
        "content_url": content_url,
        "generated_file_id": item.generated_file_id,
        "file_artifact_id": item.file_artifact_id,
        "storage_ref": item.storage_ref,
        "mime_type": item.mime_type,
        "width": item.width,
        "height": item.height,
        "labels": slot.labels,
        "preferred": item.preferred,
    }


def _content_url(
    pack: VNAssetPack,
    item: VNAssetItem,
    content_url_builder: Callable[[VNAssetPack, VNAssetItem], str] | None,
) -> str:
    if content_url_builder is not None:
        return content_url_builder(pack, item)
    return f"/api/v1/vn/vn-assets/packs/{pack.id}/items/{item.id}/content"
