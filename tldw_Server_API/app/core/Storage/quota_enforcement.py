"""
Storage quota enforcement utilities.

Provides a lightweight check that can be called before file uploads to verify
that a user (or their org/team) has sufficient storage quota remaining.
"""
from __future__ import annotations

import os
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.repos.storage_quotas_repo import (
    AuthnzStorageQuotasRepo,
    evaluate_storage_allocation,
)


def quota_fail_open_enabled() -> bool:
    """Return True when quota check errors should allow writes."""
    value = os.getenv("STORAGE_QUOTA_FAIL_OPEN", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


async def check_storage_quota(
    user_id: int,
    file_size_bytes: int,
    db_pool: Any,
    *,
    org_id: int | None = None,
    team_id: int | None = None,
) -> dict[str, Any]:
    """Check if a user has enough storage quota for a file.

    Queries the storage_quotas repo via the user's org or team membership.
    If no quota is configured, the upload is allowed by default.

    Args:
        user_id: The user attempting the upload.
        file_size_bytes: Size of the file to be uploaded, in bytes.
        db_pool: AuthNZ DatabasePool instance.
        org_id: Optional organization ID for org-level quota checks.
        team_id: Optional team ID for team-level quota checks.

    Returns:
        Dict with keys:
            allowed (bool): Whether the upload should proceed.
            used_mb (float): Current storage usage in MB.
            quota_mb (int | None): Configured quota in MB, or None if unlimited.
            remaining_mb (float | None): Remaining quota in MB, or None if unlimited.
            reason (str): Human-readable explanation.
    """
    repo = AuthnzStorageQuotasRepo(db_pool=db_pool)

    # Check org-level quota first, then team-level
    status: dict[str, Any] = {
        "quota_mb": None,
        "used_mb": 0.0,
        "remaining_mb": None,
        "has_quota": False,
    }

    try:
        if org_id is not None:
            status = await repo.check_quota_status(org_id=org_id)
        elif team_id is not None:
            status = await repo.check_quota_status(team_id=team_id)
    except Exception as exc:
        fail_open = quota_fail_open_enabled()
        logger.warning(
            "Storage quota check failed for user_id={}: {}",
            user_id,
            type(exc).__name__,
        )
        return {
            "allowed": fail_open,
            "unavailable": True,
            "used_mb": 0.0,
            "quota_mb": None,
            "remaining_mb": None,
            "reason": (
                "Quota check unavailable (fail-open)"
                if fail_open
                else "Quota check unavailable"
            ),
        }

    can_alloc, reason = evaluate_storage_allocation(status, file_size_bytes, hard_limit_first=True)
    return {
        "allowed": can_alloc,
        "used_mb": status.get("used_mb", 0.0),
        "quota_mb": status.get("quota_mb", 0) if status.get("has_quota") else None,
        "remaining_mb": status.get("remaining_mb", 0.0) if status.get("has_quota") else None,
        "reason": reason,
    }
