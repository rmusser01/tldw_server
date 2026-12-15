"""Derived VN asset pack state and readiness helpers."""

from __future__ import annotations

from collections.abc import Iterable

from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    PACK_STATUS_GENERATING,
    PACK_STATUS_NOT_READY,
    PACK_STATUS_READY,
    SLOT_STATUS_APPROVED,
)
from tldw_Server_API.app.core.VN_Assets.models import PackReadiness, SlotReadiness


def derive_pack_readiness(
    *,
    required_slots: Iterable[SlotReadiness],
    optional_slots: Iterable[SlotReadiness],
    active_jobs: int,
    approved_item_errors: Iterable[str],
) -> PackReadiness:
    """Derive whether a pack can be used at runtime."""
    warnings: list[str] = []
    errors = list(approved_item_errors)

    required = list(required_slots)
    optional = list(optional_slots)

    for slot in required:
        warnings.extend(slot.warnings)
        if slot.status != SLOT_STATUS_APPROVED:
            errors.append(f"required_slot_not_ready:{slot.slot_id}")

    for slot in optional:
        warnings.extend(slot.warnings)

    if active_jobs > 0:
        return PackReadiness(
            ready=False,
            status=PACK_STATUS_GENERATING,
            warnings=_deduplicate(warnings),
            errors=errors,
        )

    ready = not errors
    return PackReadiness(
        ready=ready,
        status=PACK_STATUS_READY if ready else PACK_STATUS_NOT_READY,
        warnings=_deduplicate(warnings),
        errors=errors,
    )


def _deduplicate(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
