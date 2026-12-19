"""Bounded key selection and virtual-key budget queries for router analytics."""

from datetime import datetime, timedelta, timezone
from typing import Any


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


def key_budget_query(is_pg: bool, key_ids: list[int], now: datetime) -> tuple[str, list[Any]]:
    """Match AuthnzUsageRepo's UTC calendar day and half-open rolling window.

    Only the selected keys enter this aggregate. Provider and model selections
    describe the display range and have no bearing on a key's spending limits.
    """
    end = now.astimezone(timezone.utc)
    start = end - timedelta(days=30)
    if is_pg:
        in_month = "l.ts >= $1 AND l.ts < $2"
        in_day = "DATE(l.ts) = $3"
        keys = "= ANY($4)"
        params = [start.replace(tzinfo=None), end.replace(tzinfo=None), end.date(), key_ids]
    else:
        in_month = "julianday(l.ts) >= julianday(?) AND julianday(l.ts) < julianday(?)"
        in_day = "DATE(datetime(l.ts)) = ?"
        keys = "IN (" + ",".join("?" for _ in key_ids) + ")"
        params = [start.isoformat(), end.isoformat(), end.date().isoformat(), *key_ids]

    query = f"""
        WITH usage_windows AS (
            SELECT l.key_id, l.total_tokens, l.total_cost_usd,
                   {in_month} AS in_month, {in_day} AS in_day
            FROM llm_usage_log l
            JOIN api_keys k ON k.id = l.key_id AND k.user_id = l.user_id
            WHERE l.key_id {keys}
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
