"""Bounded key selection and virtual-key budget queries for router analytics."""

from datetime import datetime, timedelta, timezone
from typing import Any


def sqlite_utc_day_expr(column: str = "ts") -> str:
    """Return a SQLite UTC calendar-day expression safe for fractional seconds.

    SQLite's date functions can round fractional seconds into the next UTC day.
    Offsets are minute-granular, so dropping only fractional digits before
    applying the offset preserves day membership, including 23:59:59.999999.
    """
    return f"""
    DATE(CASE WHEN substr({column}, 20, 1) = '.'
              THEN substr({column}, 1, 19) || ltrim(substr({column}, 21), '0123456789')
              ELSE {column} END)
"""


SQLITE_UTC_DAY = sqlite_utc_day_expr("ts")
_SQLITE_UTC_DAY_L = sqlite_utc_day_expr("l.ts")


def scoped_key_filter(is_pg: bool, org_ids: list[int], params: list[Any]) -> str:
    """Restrict usage to its registered owner with at least one active membership."""
    if not org_ids:
        return " AND FALSE"
    if is_pg:
        comparison = f"= ANY(${len(params) + 1})"
        params.append(org_ids)
    else:
        comparison = "IN (" + ",".join("?" for _ in org_ids) + ")"
        params.extend(org_ids)
    return f""" AND EXISTS (
        SELECT 1 FROM api_keys k JOIN org_members om ON om.user_id = k.user_id
        WHERE k.id = llm_usage_log.key_id AND k.user_id = llm_usage_log.user_id
        AND om.status = 'active' AND om.org_id {comparison}
    )"""  # nosec B608 - only positional bind markers are interpolated


def rotation_lineage_query(is_pg: bool, key_id: int, rotated_from: int) -> tuple[str, list[Any]]:
    """Expand a rotated virtual key to its verified reciprocal predecessor lineage."""
    if is_pg:
        sql = """
            WITH RECURSIVE lineage(id, user_id, rotated_from) AS (
                SELECT id, user_id, rotated_from FROM api_keys
                WHERE id = $1 AND is_virtual AND rotated_from = $2
                UNION
                SELECT predecessor.id, predecessor.user_id, predecessor.rotated_from
                FROM lineage AS current_key
                JOIN api_keys AS predecessor
                  ON predecessor.id = current_key.rotated_from
                 AND predecessor.rotated_to = current_key.id
                 AND predecessor.user_id = current_key.user_id
                 AND predecessor.status = 'rotated' AND predecessor.is_virtual
            )
            SELECT id, (SELECT id FROM lineage WHERE rotated_from IS NULL) AS root_id
            FROM lineage
        """
    else:
        sql = """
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
            SELECT id, (SELECT id FROM lineage WHERE rotated_from IS NULL) AS root_id
            FROM lineage
        """
    return sql, [key_id, rotated_from]


def key_budget_query(is_pg: bool, key_ids: list[int], now: datetime) -> tuple[str, list[Any]]:
    """Match AuthnzUsageRepo's UTC calendar day and half-open rolling window.

    Only the selected keys enter this aggregate. Provider and model selections
    describe the display range and have no bearing on a key's spending limits.
    """
    if not key_ids:
        raise ValueError("key_ids must be non-empty")
    end = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    start = end - timedelta(days=30)
    day_start = end.replace(hour=0, minute=0, second=0, microsecond=0)
    next_day = day_start + timedelta(days=1)
    if is_pg:
        in_month = "l.ts >= $1 AND l.ts < $2"
        in_day = "l.ts >= $3 AND l.ts < $4"
        keys = "= ANY($5)"
        time_bound = "AND l.ts >= $1 AND l.ts < $4"
        params: list[Any] = [
            start.replace(tzinfo=None),
            end.replace(tzinfo=None),
            day_start.replace(tzinfo=None),
            next_day.replace(tzinfo=None),
            key_ids,
        ]
    else:
        lower = (start.date() - timedelta(days=1)).isoformat()
        upper = (end.date() + timedelta(days=2)).isoformat()
        in_month = "julianday(l.ts) >= julianday(?) AND julianday(l.ts) < julianday(?)"
        in_day = f"{_SQLITE_UTC_DAY_L} = ?"
        keys = "IN (" + ",".join("?" for _ in key_ids) + ")"
        time_bound = "AND l.ts >= ? AND l.ts < ?"
        params = [
            start.isoformat(),
            end.isoformat(),
            end.date().isoformat(),
            *key_ids,
            lower,
            upper,
        ]

    query = f"""
        WITH usage_windows AS (
            SELECT l.key_id, l.total_tokens, l.total_cost_usd,
                   {in_month} AS in_month, {in_day} AS in_day
            FROM llm_usage_log l
            WHERE l.key_id {keys} {time_bound}
        )
        SELECT key_id,
               SUM(total_tokens) FILTER (WHERE in_month) AS month_tokens,
               SUM(total_tokens) FILTER (WHERE in_day) AS day_tokens,
               SUM(total_cost_usd) FILTER (WHERE in_month) AS month_usd,
               SUM(total_cost_usd) FILTER (WHERE in_day) AS day_usd
        FROM usage_windows
        WHERE in_day OR in_month
        GROUP BY key_id
    """  # nosec B608 - fixed time predicates and positional bind markers
    return query, params
