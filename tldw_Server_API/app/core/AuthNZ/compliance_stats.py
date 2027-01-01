"""Aggregate counts behind the admin compliance-posture dashboard (TASK-13317).

Moved out of the admin endpoint. Each function returns ``(total, count)``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError

_POSTURE_READ_ERRORS = (sqlite3.Error, asyncpg.PostgresError, asyncpg.InterfaceError, DatabaseError, OSError, RuntimeError, ValueError)


def _pair(row: Any, first: str, second: str) -> tuple[int, int]:
    if not row:
        return 0, 0
    values = dict(row) if hasattr(row, "keys") or isinstance(row, dict) else {first: row[0], second: row[1]}
    return int(values.get(first) or 0), int(values.get(second) or 0)


async def mfa_adoption(pool: Any) -> tuple[int, int]:
    """(active users, active users with two-factor enabled)."""
    if getattr(pool, "pool", None):
        row = await pool.fetchone(
            "SELECT COUNT(*) AS total,"
            " COUNT(*) FILTER (WHERE COALESCE(two_factor_enabled, FALSE) = TRUE) AS mfa_on"
            " FROM users WHERE is_active = TRUE"
        )
    else:
        row = await pool.fetchone(
            "SELECT COUNT(*) AS total,"
            " SUM(CASE WHEN COALESCE(two_factor_enabled, 0) = 1 THEN 1 ELSE 0 END) AS mfa_on"
            " FROM users WHERE is_active = 1"
        )
    return _pair(row, "total", "mfa_on")


async def api_key_rotation(pool: Any, threshold_days: int) -> tuple[int, int]:
    """(active API keys, those created within ``threshold_days``)."""
    threshold = datetime.now(timezone.utc) - timedelta(days=threshold_days)
    if getattr(pool, "pool", None):
        row = await pool.fetchone(
            "SELECT COUNT(*) AS total, COUNT(*) FILTER (WHERE created_at >= $1) AS compliant"
            " FROM api_keys WHERE status = 'active'",
            threshold,
        )
    else:
        row = await pool.fetchone(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS compliant"
            " FROM api_keys WHERE status = 'active'",
            threshold.isoformat(),
        )
    return _pair(row, "total", "compliant")


async def read_posture() -> dict[str, Any]:
    """Read each source independently; null marks unavailable evidence."""
    threshold = 180
    posture: dict[str, Any] = {
        "overall_score": None,
        "mfa_adoption_pct": None,
        "mfa_enabled_count": None,
        "total_users": None,
        "key_rotation_compliance_pct": None,
        "keys_needing_rotation": None,
        "keys_total": None,
        "rotation_threshold_days": threshold,
        "audit_logging_enabled": None,
        "audit_basis": "assumed_baseline",
    }
    try:
        pool = await database.get_db_pool()
    except _POSTURE_READ_ERRORS:
        logger.warning("compliance/posture: database unavailable")
        return posture

    try:
        users, enabled = await mfa_adoption(pool)
        mfa_pct = round(100 * enabled / users, 1) if users else 0.0
        posture.update(total_users=users, mfa_enabled_count=enabled, mfa_adoption_pct=mfa_pct)
    except _POSTURE_READ_ERRORS:
        logger.warning("compliance/posture: MFA query failed")

    try:
        keys, compliant = await api_key_rotation(pool, threshold)
        key_pct = round(100 * compliant / keys, 1) if keys else 0.0
        posture.update(keys_total=keys, keys_needing_rotation=keys - compliant, key_rotation_compliance_pct=key_pct)
    except _POSTURE_READ_ERRORS:
        logger.warning("compliance/posture: API key rotation query failed")

    if posture["mfa_adoption_pct"] is not None and posture["key_rotation_compliance_pct"] is not None:
        score = posture["mfa_adoption_pct"] * 0.4 + posture["key_rotation_compliance_pct"] * 0.4 + 20
        posture["overall_score"] = min(100.0, round(score, 1))
    return posture
