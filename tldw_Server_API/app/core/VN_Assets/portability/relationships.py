"""Resolve relationships inside one VN pack without treating source IDs as local IDs."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from typing import Any


def _source_id(value: Any, field: str) -> int:
    """Accept the integer IDs and decimal strings understood by v1 imports."""
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"invalid_{field}") from exc
    raise ValueError(f"invalid_{field}")


def ordered_slots(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return parents before children, preserving archive order among ready siblings."""
    by_id: dict[int, dict[str, Any]] = {}
    children: dict[int, list[int]] = defaultdict(list)
    ready: deque[int] = deque()
    for slot in slots:
        slot_id = _source_id(slot.get("source_slot_id"), "source_slot_id")
        if slot_id in by_id:
            raise ValueError("duplicate_source_slot_id")
        by_id[slot_id] = slot
        parent = slot.get("depends_on_slot_id")
        if parent in (None, ""):
            ready.append(slot_id)
        else:
            children[_source_id(parent, "depends_on_slot_id")].append(slot_id)
    if any(parent not in by_id for parent in children):
        raise ValueError("dependent_slot_not_found")

    ordered = []
    while ready:
        slot_id = ready.popleft()
        ordered.append(by_id[slot_id])
        ready.extend(children.get(slot_id, ()))
    if len(ordered) != len(slots):
        raise ValueError("slot_dependency_cycle")
    return ordered


def validate_item_parents(
    slots: list[dict[str, Any]],
    items: list[dict[str, Any]],
    *,
    source_pack_id: Any,
) -> None:
    """Require explicit depth links to name a background in the same archive."""
    by_id: dict[int, dict[str, Any]] = {}
    for item in items:
        item_id = _source_id(item.get("source_item_id"), "source_item_id")
        if item_id in by_id:
            raise ValueError("duplicate_source_item_id")
        by_id[item_id] = item

    slot_by_id = {int(slot["source_slot_id"]): slot for slot in slots}
    slot_by_identity = {(slot.get("asset_type"), slot.get("slot_key")): slot for slot in slots}

    def matches_kind(item: Mapping[str, Any], kind: str) -> bool:
        source_slot = item.get("source_slot_id")
        if source_slot in (None, ""):
            slot = slot_by_identity.get((item.get("asset_type"), item.get("slot_key")))
        else:
            slot = slot_by_id.get(_source_id(source_slot, "source_slot_id"))
        return slot is not None and slot.get("asset_type") == kind and item.get("asset_type") == kind

    for item in items:
        parent_id = item.get("parent_item_id")
        if parent_id in (None, ""):
            continue
        parent = by_id.get(_source_id(parent_id, "parent_item_id"))
        if parent is None:
            raise ValueError("parent_item_not_found")
        declared_packs = {
            _source_id(value, "source_pack_id")
            for value in (source_pack_id, item.get("source_pack_id"), parent.get("source_pack_id"))
            if value not in (None, "")
        }
        if len(declared_packs) > 1:
            raise ValueError("invalid_item_parent")
        if not matches_kind(item, "depth_companion") or not matches_kind(parent, "background"):
            raise ValueError("invalid_item_parent")


def local_item_parents(
    items: list[dict[str, Any]],
    item_ids: Mapping[str, int],
    *,
    created_ids: set[int],
    include_matched: bool,
) -> list[tuple[int, int]]:
    """Translate links once every new or matched item has a destination ID."""
    parents = []
    for item in items:
        parent = item.get("parent_item_id")
        if parent in (None, ""):
            continue
        child_id = item_ids[str(int(item["source_item_id"]))]
        if include_matched or child_id in created_ids:
            parents.append((child_id, item_ids[str(int(parent))]))
    return parents
