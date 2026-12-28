from __future__ import annotations

import os
from threading import Lock
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.testing import is_test_mode

try:
    from tldw_Server_API.app.core.config import settings
except Exception:  # pragma: no cover - config import fallback
    settings = None  # type: ignore[assignment]


_PROMPT_STUDIO_DOMAIN = "PROMPT_STUDIO"
_QUOTA_ENV_MAP = {
    "PROMPT_STUDIO_MAX_CONCURRENT_JOBS": f"JOBS_QUOTA_MAX_INFLIGHT_{_PROMPT_STUDIO_DOMAIN}",
    "PROMPT_STUDIO_JOBS_MAX_QUEUED": f"JOBS_QUOTA_MAX_QUEUED_{_PROMPT_STUDIO_DOMAIN}",
    "PROMPT_STUDIO_JOBS_SUBMITS_PER_MIN": f"JOBS_QUOTA_SUBMITS_PER_MIN_{_PROMPT_STUDIO_DOMAIN}",
}
_USER_PROFILE_QUOTA_KEYS = {
    "limits.prompt_studio_max_concurrent_jobs": "JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_{user_id}",
    "limits.prompt_studio_max_queued_jobs": "JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO_USER_{user_id}",
    "limits.prompt_studio_submits_per_min": "JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO_USER_{user_id}",
}
# Each domain/user key maps to its previous setting and the last value we wrote.
_APPLIED_USER_QUOTAS: dict[str, tuple[str | None, str]] = {}
_QUOTA_LOCK = Lock()
# Only overlapping reads need ordering. Remove a user's list when the last read finishes.
_PENDING_REFRESHES: dict[int, list[object]] = {}


def _parse_quota(value: str) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def _read_setting(key: str) -> str | None:
    env_value = os.getenv(key)
    if env_value is not None and str(env_value).strip() != "":
        return env_value
    if settings is not None:
        try:
            value = settings.get(key)
        except Exception:
            value = None
        if value is not None:
            return str(value)
    return env_value


def apply_prompt_studio_quota_defaults() -> dict[str, int]:
    """Apply Prompt Studio quota defaults to core Jobs env vars."""
    applied: dict[str, int] = {}
    for source_key, target_key in _QUOTA_ENV_MAP.items():
        if os.getenv(target_key):
            continue
        raw = _read_setting(source_key)
        if raw is None or str(raw).strip() == "":
            continue
        parsed = _parse_quota(raw)
        if parsed is None:
            logger.warning("Prompt Studio quota env {}={} is invalid; ignoring", source_key, raw)
            continue
        os.environ[target_key] = str(parsed)
        applied[target_key] = parsed
    return applied


async def _load_effective_config(user_id: int) -> dict[str, Any]:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.UserProfiles.service import UserProfileService

    db_pool = await get_db_pool()
    service = UserProfileService(db_pool)
    return await service._build_effective_config(
        int(user_id),
        include_sources=False,
        mask_secrets=True,
    )


async def apply_prompt_studio_quota_policy(user_id: str) -> dict[str, int]:
    """Overlay effective profile limits on per-user Jobs settings.

    Keep the last successful policy on lookup failure. A successful refresh
    restores removed settings, including the distinction between absent and empty.
    """
    if not user_id:
        return {}
    if is_test_mode():
        return {}
    try:
        user_id_int = int(str(user_id))
    except (TypeError, ValueError):
        return {}

    ticket = object()
    with _QUOTA_LOCK:
        pending = _PENDING_REFRESHES.setdefault(user_id_int, [])
        pending.append(ticket)
    try:
        return await _refresh_user_quotas(user_id_int, ticket)
    finally:
        with _QUOTA_LOCK:
            if ticket in pending:
                pending.remove(ticket)
            if not pending and _PENDING_REFRESHES.get(user_id_int) is pending:
                del _PENDING_REFRESHES[user_id_int]


async def _refresh_user_quotas(user_id_int: int, ticket: object) -> dict[str, int]:
    """Apply a read unless a later request already refreshed this user successfully."""
    try:
        effective = await _load_effective_config(user_id_int)
    except Exception as exc:
        logger.debug("Prompt Studio quota policy lookup failed for user {}: {}", user_id_int, exc)
        return {}

    applied: dict[str, int] = {}
    for profile_key, env_fmt in _USER_PROFILE_QUOTA_KEYS.items():
        raw = effective.get(profile_key)
        if raw is None:
            continue
        parsed = _parse_quota(raw)
        if parsed is None:
            logger.debug("Prompt Studio quota policy invalid for {}: {}", profile_key, raw)
            continue
        applied[env_fmt.format(user_id=user_id_int)] = parsed

    # Keep I/O outside the lock. A failed or cancelled lookup never invalidates
    # an earlier successful read, and a removal also supersedes pending reads.
    with _QUOTA_LOCK:
        pending = _PENDING_REFRESHES.get(user_id_int, [])
        if ticket not in pending:
            return {}
        for env_fmt in _USER_PROFILE_QUOTA_KEYS.values():
            key = env_fmt.format(user_id=user_id_int)
            current = os.getenv(key)
            previous = _APPLIED_USER_QUOTAS.get(key)
            if previous and current != previous[1]:
                # Another writer replaced or removed our last override.
                previous = None

            if key in applied:
                baseline = previous[0] if previous else current
                override = str(applied[key])
                os.environ[key] = override
                _APPLIED_USER_QUOTAS[key] = (baseline, override)
            else:
                _APPLIED_USER_QUOTAS.pop(key, None)
                if previous is None:
                    continue
                if previous[0] is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = previous[0]
        del pending[: pending.index(ticket) + 1]
    return applied
