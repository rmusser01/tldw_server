"""Accounting for rotated virtual keys without moving historical usage or counters."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


# Follow only reciprocal rotation links within the same owner. UNION terminates
# even for a cycle, in which case no root exists and admission must fail closed.
_LINEAGE = """
    WITH RECURSIVE lineage(id, user_id, rotated_from) AS (
        SELECT id, user_id, rotated_from FROM api_keys
        WHERE id = ? AND is_virtual AND rotated_from = ?
        UNION
        SELECT predecessor.id, predecessor.user_id, predecessor.rotated_from
        FROM lineage AS current_key
        JOIN api_keys AS predecessor
          ON predecessor.id = current_key.rotated_from
         AND predecessor.rotated_to = current_key.id
         AND predecessor.user_id = current_key.user_id
         AND predecessor.status = 'rotated' AND predecessor.is_virtual
    )
"""
_ROOT = "SELECT id FROM lineage WHERE rotated_from IS NULL"
_TOTALS = """
    SELECT (SELECT id FROM lineage WHERE rotated_from IS NULL) AS root_id,
           COALESCE(SUM(total_tokens), 0) AS tokens,
           COALESCE(SUM(total_cost_usd), 0) AS usd
    FROM llm_usage_log
    WHERE key_id IN (SELECT id FROM lineage)
"""
_INDEXED_WINDOW = _LINEAGE + _TOTALS + " AND ts >= ? AND ts < ?"
_SQLITE_WINDOW = _INDEXED_WINDOW + " AND tldw_utc_iso(ts) >= ? AND tldw_utc_iso(ts) < ?"


def _sqlite_window_bounds(start: datetime, end: datetime) -> tuple[str, str, str, str]:
    """Bound the index by local dates, then compare UTC instants at full precision."""
    # A UTC offset can shift each included date by at most one calendar day.
    last_day = (end - timedelta(microseconds=1)).date()
    return (
        (start.date() - timedelta(days=1)).isoformat(),
        (last_day + timedelta(days=2)).isoformat(),
        start.isoformat(timespec="microseconds"),
        end.isoformat(timespec="microseconds"),
    )


async def virtual_key_counter_id(db_pool: DatabasePool, info: Mapping[str, Any]) -> int:
    """Share one quota bucket across replacements and delayed calls on old credentials."""
    key_id = int(info["id"])
    if not info.get("is_virtual") or info.get("rotated_from") is None:
        return key_id
    root = await db_pool.fetchval(_LINEAGE + _ROOT, key_id, info["rotated_from"])
    if root is None:
        raise ValueError("Invalid virtual key rotation lineage")
    return int(root)


async def rotation_budget_usage(
    db_pool: DatabasePool, key_id: int, predecessor_id: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Count all prior generations in the UTC day and rolling 30-day windows."""
    now = datetime.now(timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    async def totals(start: datetime, end: datetime) -> dict[str, Any]:
        if db_pool.pool is not None:
            row = await db_pool.fetchone(
                _INDEXED_WINDOW, key_id, predecessor_id, start.replace(tzinfo=None), end.replace(tzinfo=None)
            )
        else:
            async with db_pool.acquire() as conn:
                await conn.enable_utc_timestamp_comparison()
                cursor = await conn.execute(
                    _SQLITE_WINDOW, (key_id, predecessor_id, *_sqlite_window_bounds(start, end))
                )
                row = await cursor.fetchone()
        if not row or row["root_id"] is None:
            raise ValueError("Invalid virtual key rotation lineage")
        return {"tokens": int(row["tokens"]), "usd": float(row["usd"])}

    return await totals(today, today + timedelta(days=1)), await totals(now - timedelta(days=30), now)
