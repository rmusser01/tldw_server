"""Pure derivation of a VN asset slot's status from its jobs, failures and reviews."""

from __future__ import annotations

from collections.abc import Iterable

from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    ITEM_REVIEW_STATUS_APPROVED,
    ITEM_REVIEW_STATUS_DRAFT,
    SLOT_STATUS_APPROVED,
    SLOT_STATUS_CANCELLED,
    SLOT_STATUS_FAILED,
    SLOT_STATUS_GENERATING,
    SLOT_STATUS_PLANNED,
    SLOT_STATUS_QUEUED,
    SLOT_STATUS_REVIEWING,
    SLOT_STATUS_SKIPPED,
)


def derive_slot_status(
    *,
    has_active_job: bool,
    has_queued_job: bool,
    is_skipped: bool,
    is_cancelled: bool = False,
    requested_variants: int,
    failed_variants: int,
    review_statuses: Iterable[str],
    required_for_runtime: bool,
) -> str:
    """Derive a slot status from jobs, failures, and review statuses."""
    if has_active_job:
        return SLOT_STATUS_GENERATING
    if has_queued_job:
        return SLOT_STATUS_QUEUED
    if is_skipped:
        return SLOT_STATUS_SKIPPED

    statuses = list(review_statuses)
    approved_count = statuses.count(ITEM_REVIEW_STATUS_APPROVED)
    draft_count = statuses.count(ITEM_REVIEW_STATUS_DRAFT)

    if requested_variants > 0 and failed_variants >= requested_variants and approved_count == 0:
        return SLOT_STATUS_FAILED
    if draft_count > 0:
        return SLOT_STATUS_REVIEWING
    if required_for_runtime and approved_count == 0 and (statuses or failed_variants > 0):
        return SLOT_STATUS_REVIEWING
    if approved_count > 0:
        return SLOT_STATUS_APPROVED
    if is_cancelled:
        return SLOT_STATUS_CANCELLED
    if statuses:
        return SLOT_STATUS_REVIEWING
    return SLOT_STATUS_PLANNED
