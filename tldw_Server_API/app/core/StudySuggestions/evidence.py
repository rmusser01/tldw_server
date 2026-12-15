"""Shared label and source reference normalization for study evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def copy_source_bundle(source_bundle: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Copy source records so the context can own its bundle."""
    return [dict(item) for item in (source_bundle or [])]


def safe_text(value: object) -> str | None:
    """Strip a present value while preserving its display casing."""
    text = str(value or "").strip()
    return text or None


def unique_labels(values: Sequence[object]) -> list[str]:
    """Keep first-seen spellings in their original order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        text = safe_text(value)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(text)
    return ordered


def unique_sources(values: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Deduplicate valid references by type, ID, and optional label."""
    seen: set[tuple[str, str, str | None]] = set()
    ordered: list[dict[str, str]] = []
    for value in values:
        source_type = safe_text(value.get("source_type"))
        source_id = safe_text(value.get("source_id"))
        label = safe_text(value.get("label"))
        if not source_type or not source_id:
            continue
        key = (source_type.casefold(), source_id.casefold(), label.casefold() if label else None)
        if key in seen:
            continue
        seen.add(key)
        item = {
            "source_type": source_type,
            "source_id": source_id,
        }
        if label:
            item["label"] = label
        ordered.append(item)
    return ordered
