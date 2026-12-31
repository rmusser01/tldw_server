from __future__ import annotations

import csv
from collections.abc import Iterable
from datetime import date, datetime, timezone
from io import StringIO
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    LLMTopSpenderRow,
    LLMTopSpendersResponse,
    LLMUsageLogResponse,
    LLMUsageLogRow,
    LLMUsageSummaryResponse,
    LLMUsageSummaryRow,
    UsageDailyResponse,
    UsageDailyRow,
    UsageTopResponse,
    UsageTopRow,
)
from tldw_Server_API.app.api.v1.schemas.pagination import PagePaginationMeta
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta, build_page_pagination_meta
from tldw_Server_API.app.core.AuthNZ.admin_usage_reads import report_columns, report_rows, usage_filter
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Utils.spreadsheet import spreadsheet_safe
from tldw_Server_API.app.services import admin_scope_service
from tldw_Server_API.app.services.llm_usage_aggregator import aggregate_llm_usage_daily
from tldw_Server_API.app.services.usage_aggregator import aggregate_usage_daily

_ADMIN_USAGE_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _usage_page_pagination(*, total: int, page: int, limit: int) -> PagePaginationMeta:
    total_pages = (total + limit - 1) // limit if total > 0 else 0
    return build_page_pagination_meta(
        page=page,
        per_page=limit,
        total=total,
        total_pages=total_pages,
    )


def _is_db_pool_object(db: Any) -> bool:
    return isinstance(db, DatabasePool)


def _is_postgres_connection(db: Any) -> bool:
    """Resolve backend mode from connection/adapter shape without global probes."""
    if _is_db_pool_object(db):
        return getattr(db, "pool", None) is not None

    sqlite_hint = getattr(db, "_is_sqlite", None)
    if isinstance(sqlite_hint, bool):
        return not sqlite_hint

    if getattr(db, "_c", None) is not None:
        return False

    module_name = getattr(type(db), "__module__", "")
    if isinstance(module_name, str) and module_name.startswith("asyncpg"):
        return True

    return callable(getattr(db, "fetchrow", None))


def _usage_csv(header: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    """Quote embedded CR and LF without changing multiline diagnostic text."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    for row in rows:
        writer.writerow(spreadsheet_safe(cell) for cell in row)
    return output.getvalue()


def _parse_iso_date_bound(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Invalid date format; expected YYYY-MM-DD")
    try:
        return date.fromisoformat(cleaned).isoformat()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid date format; expected YYYY-MM-DD") from exc


def _daily_filter(
    pg: bool, org_ids: list[int] | None, start: str | None, end: str | None, user_id: int | None = None
) -> tuple[str, list[Any]]:
    # HTTP date bounds arrive as strings. Let PostgreSQL cast text on the parameter side.
    bound = "?::text::date" if pg else "?"
    return usage_filter(
        pg,
        org_ids,
        (
            ("u.user_id = ?", user_id),
            ("u.day >= " + bound, _parse_iso_date_bound(start)),
            ("u.day <= " + bound, _parse_iso_date_bound(end)),
        ),
    )


async def _daily_columns(db: Any, pg: bool, report: str) -> set[str]:
    """Pre-021 ledgers lack inbound byte accounting."""
    available = await report_columns(db, pg, "usage_daily")
    if "bytes_in_total" in available:
        return available
    try:
        get_metrics_registry().increment(
            "app_warning_events_total",
            labels={"component": "admin_usage", "event": f"{report}_bytes_in_missing_fallback"},
        )
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS:
        logger.debug("metrics increment failed for missing inbound bytes")
    return available


async def _report_count(db: Any, pg: bool, sql: str, params: list[Any]) -> int:
    if _is_db_pool_object(db):
        return int(await db.fetchval(sql, tuple(params)) or 0)
    if pg:
        return int(await db.fetchval(sql, *params) or 0)
    cursor = await db.execute(sql, tuple(params))
    row = await cursor.fetchone()
    return int(row[0] if row else 0)


async def fetch_usage_daily(
    db,
    *,
    user_id: int | None,
    org_ids: list[int] | None,
    start: str | None,
    end: str | None,
    page: int,
    limit: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Return scoped daily rows, matching count and inbound byte availability."""
    if org_ids is not None and not org_ids:
        return [], 0, True
    pg = _is_postgres_connection(db)
    where, params = _daily_filter(pg, org_ids, start, end, user_id)
    has_in = "bytes_in_total" in await _daily_columns(db, pg, "daily")
    inbound = "COALESCE(u.bytes_in_total,0)" if has_in else "NULL"
    total = await _report_count(db, pg, "SELECT COUNT(*) FROM usage_daily u" + where, params)  # nosec B608 - fixed projection and bound filters
    paging = f"LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}" if pg else "LIMIT ? OFFSET ?"
    sql = (
        "SELECT u.user_id, u.day, u.requests, u.errors, u.bytes_total, "  # nosec B608 - fixed projection and bound filters
        f"{inbound} AS bytes_in_total, u.latency_avg_ms FROM usage_daily u{where} "
        f"ORDER BY u.day DESC, u.user_id ASC {paging}"
    )
    columns = ("user_id", "day", "requests", "errors", "bytes_total", "bytes_in_total", "latency_avg_ms")
    rows = await report_rows(db, sql, [*params, limit, (page - 1) * limit], columns)
    return rows, total, has_in


async def export_usage_daily_csv_text(
    db,
    *,
    user_id: int | None,
    org_ids: list[int] | None,
    start: str | None,
    end: str | None,
    limit: int,
) -> str:
    rows, _, has_in = await fetch_usage_daily(
        db,
        user_id=user_id,
        org_ids=org_ids,
        start=start,
        end=end,
        page=1,
        limit=limit,
    )
    header = ["user_id", "day", "requests", "errors", "bytes_total", "bytes_in_total", "latency_avg_ms"]
    return _usage_csv(
        header,
        ([row.get(key) if has_in or key != "bytes_in_total" else None for key in header] for row in rows),
    )


async def fetch_usage_top(
    db,
    *,
    start: str | None,
    end: str | None,
    limit: int,
    metric: str,
    org_ids: list[int] | None,
) -> list[dict[str, Any]]:
    """Weight daily means by timed requests, using request totals for legacy means."""
    if org_ids is not None and not org_ids:
        return []
    if metric not in {"requests", "bytes_total", "errors", "bytes_in_total"}:
        raise ValueError("Unsupported usage metric")
    pg = _is_postgres_connection(db)
    where, params = _daily_filter(pg, org_ids, start, end)
    available = await _daily_columns(db, pg, "top")
    inbound = "COALESCE(SUM(u.bytes_in_total),0)" if "bytes_in_total" in available else "NULL"
    count = "COALESCE(u.latency_samples, u.requests)" if "latency_samples" in available else "u.requests"
    # A missing mean contributes neither time nor weight, even on pre-upgrade days.
    weight = f"CASE WHEN u.latency_avg_ms IS NOT NULL THEN {count} ELSE 0 END"
    bound = f"${len(params) + 1}" if pg else "?"
    sql = (
        "SELECT u.user_id, SUM(u.requests) AS requests, SUM(u.errors) AS errors, SUM(u.bytes_total) AS bytes_total, "  # nosec B608 - fixed projection and bound filters
        f"{inbound} AS bytes_in_total, "
        f"SUM(CAST(u.latency_avg_ms AS DOUBLE PRECISION) * {weight}) / NULLIF(SUM({weight}), 0) AS latency_avg_ms "
        f"FROM usage_daily u{where} GROUP BY u.user_id ORDER BY {metric} DESC, u.user_id ASC LIMIT {bound}"
    )
    columns = ("user_id", "requests", "errors", "bytes_total", "bytes_in_total", "latency_avg_ms")
    return await report_rows(db, sql, [*params, limit], columns)


async def export_usage_top_csv_text(
    db,
    *,
    start: str | None,
    end: str | None,
    limit: int,
    metric: str,
    org_ids: list[int] | None,
) -> str:
    rows = await fetch_usage_top(db, start=start, end=end, limit=limit, metric=metric, org_ids=org_ids)
    header = ["user_id", "requests", "errors", "bytes_total", "bytes_in_total", "latency_avg_ms"]
    return _usage_csv(header, ([row.get(key) for key in header] for row in rows))


_LLM_COLUMNS = (
    "id",
    "ts",
    "user_id",
    "key_id",
    "endpoint",
    "operation",
    "provider",
    "model",
    "status",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "total_cost_usd",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "cache_read_input_tokens",
    "billable_input_tokens",
    "estimate_source",
    "currency",
    "estimated",
    "request_id",
)
_CACHE_COLUMNS = {
    "cached_input_tokens",
    "cache_write_input_tokens",
    "cache_read_input_tokens",
    "billable_input_tokens",
    "estimate_source",
}


def _llm_filter(
    pg: bool,
    org_ids: list[int] | None,
    start: str | datetime | None,
    end: str | datetime | None,
    *,
    user_id: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    operation: str | None = None,
    status_code: int | None = None,
) -> tuple[str, list[Any]]:
    def timestamp(value: str | datetime | None) -> str | datetime | None:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise HTTPException(status_code=422, detail="Invalid datetime format")
            try:
                instant = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid datetime format") from exc
        else:
            instant = value
        if instant.tzinfo:
            instant = instant.astimezone(timezone.utc).replace(tzinfo=None)
        # SQLite's CURRENT_TIMESTAMP uses a space. Keep the indexed column bare.
        return instant if pg else instant.isoformat(sep=" ")

    return usage_filter(
        pg,
        org_ids,
        (
            ("u.user_id = ?", user_id),
            ("LOWER(u.provider) = LOWER(?)", provider),
            ("LOWER(u.model) = LOWER(?)", model),
            ("u.operation = ?", operation),
            ("u.status = ?", status_code),
            ("u.ts >= ?", timestamp(start)),
            ("u.ts <= ?", timestamp(end)),
        ),
    )


async def _llm_rows(
    db: Any, pg: bool, where: str, params: list[Any], limit: int, offset: int, *, csv: bool
) -> list[dict[str, Any]]:
    """Use the same ordered projection for exported and paginated requests."""
    available = await report_columns(db, pg, "llm_usage_log")
    numeric = {"cached_input_tokens", "cache_write_input_tokens", "cache_read_input_tokens"}
    if csv:
        numeric.update(("user_id", "key_id", "prompt_tokens", "completion_tokens", "total_tokens", "total_cost_usd"))
    fields = []
    for column in _LLM_COLUMNS:
        expr = "NULL" if column in _CACHE_COLUMNS and column not in available else f"u.{column}"
        if column in numeric:
            expr = f"COALESCE({expr},0)"
        fields.append(f"{expr} AS {column}")
    paging = f"LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}" if pg else "LIMIT ? OFFSET ?"
    sql = (
        f"SELECT {', '.join(fields)} FROM llm_usage_log u{where} "  # nosec B608
        f"ORDER BY u.ts DESC, u.id DESC {paging}"
    )
    return await report_rows(db, sql, [*params, limit, offset], _LLM_COLUMNS)


async def fetch_llm_usage(
    db,
    *,
    user_id: int | None,
    provider: str | None,
    model: str | None,
    operation: str | None,
    status_code: int | None,
    start: str | None,
    end: str | None,
    page: int,
    limit: int,
    org_ids: list[int] | None,
) -> tuple[list[dict[str, Any]], int]:
    if org_ids is not None and not org_ids:
        return [], 0
    pg = _is_postgres_connection(db)
    where, params = _llm_filter(
        pg,
        org_ids,
        start,
        end,
        user_id=user_id,
        provider=provider,
        model=model,
        operation=operation,
        status_code=status_code,
    )
    total = await _report_count(db, pg, "SELECT COUNT(*) FROM llm_usage_log u" + where, params)  # nosec B608 - fixed projection and bound filters
    rows = await _llm_rows(db, pg, where, params, limit, (page - 1) * limit, csv=False)
    return rows, total


async def fetch_llm_usage_summary(
    db,
    *,
    group_by: str | list[str],
    provider: str | None,
    start: str | datetime | None,
    end: str | datetime | None,
    org_ids: list[int] | None,
) -> list[dict[str, Any]]:
    """Summarize llm_usage_log grouped by a key.

    group_by: one or two of user|operation|day|endpoint|provider|model|status
    """
    if org_ids is not None and not org_ids:
        return []
    pg = _is_postgres_connection(db)
    where_clause, params = _llm_filter(pg, org_ids, start, end, provider=provider)

    group_fields = [group_by] if isinstance(group_by, str) else list(group_by)
    group_fields = [field.strip().lower() for field in group_fields if field and field.strip()]
    if not group_fields:
        group_fields = ["user"]
    if len(group_fields) > 2:
        group_fields = group_fields[:2]

    def _group_expr(field: str) -> str:
        # Determine grouping expression per backend
        if field == "user":
            return "COALESCE(u.user_id,0)"
        if field == "operation":
            return "u.operation"
        if field == "day":
            # Align to UTC day boundary
            return (
                "CAST(date_trunc('day', u.ts AT TIME ZONE 'UTC') AS date)"
                if pg
                else "strftime('%Y-%m-%d', u.ts, 'utc')"
            )
        if field in {"endpoint", "provider", "model", "status"}:
            return "u." + field
        # Fallback to endpoint for unknown values
        return "u.endpoint"

    key_exprs = [_group_expr(field) for field in group_fields]
    key_select_parts = [
        f"{expr} as group_value{'' if idx == 0 else f'_{idx + 1}'}" for idx, expr in enumerate(key_exprs)
    ]
    key_group_by = ", ".join(key_exprs)
    key_order_by = ", ".join(key_exprs)
    cache_summary = (
        "SUM(COALESCE(cached_input_tokens,0)) AS cached_input_tokens, "
        "SUM(COALESCE(cache_write_input_tokens,0)) AS cache_write_input_tokens, "
        "SUM(COALESCE(cache_read_input_tokens,0)) AS cache_read_input_tokens, "
        "SUM(COALESCE(billable_input_tokens, prompt_tokens, 0)) AS billable_input_tokens, "
        "SUM(CASE WHEN estimate_source = 'provider_usage' THEN 1 ELSE 0 END) AS provider_usage_count, "
        "SUM(CASE WHEN estimate_source = 'stream_estimate' THEN 1 ELSE 0 END) AS stream_estimate_count, "
        "SUM(CASE WHEN estimate_source = 'disconnect_estimate' THEN 1 ELSE 0 END) AS disconnect_estimate_count, "
        "SUM(CASE WHEN estimate_source = 'missing_usage' THEN 1 ELSE 0 END) AS missing_usage_count, "
        "SUM(CASE WHEN estimate_source = 'local_diagnostic' THEN 1 ELSE 0 END) AS local_diagnostic_count, "
        "SUM(CASE WHEN estimated THEN 1 ELSE 0 END) AS estimated_usage_count, "
    )
    cache_summary_fallback = (
        "0 AS cached_input_tokens, "
        "0 AS cache_write_input_tokens, "
        "0 AS cache_read_input_tokens, "
        "SUM(COALESCE(prompt_tokens,0)) AS billable_input_tokens, "
        "0 AS provider_usage_count, "
        "0 AS stream_estimate_count, "
        "0 AS disconnect_estimate_count, "
        "0 AS missing_usage_count, "
        "0 AS local_diagnostic_count, "
        "SUM(CASE WHEN estimated THEN 1 ELSE 0 END) AS estimated_usage_count, "
    )
    available = await report_columns(db, pg, "llm_usage_log")
    cache = cache_summary if available.issuperset(_CACHE_COLUMNS) else cache_summary_fallback
    sql = (
        f"SELECT {', '.join(key_select_parts)}, "  # nosec B608
        "COUNT(*) AS requests, SUM(CASE WHEN u.status >= 400 THEN 1 ELSE 0 END) AS errors, "
        "SUM(COALESCE(u.prompt_tokens,0)) AS input_tokens, SUM(COALESCE(u.completion_tokens,0)) AS output_tokens, "
        "SUM(COALESCE(u.total_tokens,0)) AS total_tokens, SUM(COALESCE(u.total_cost_usd,0)) AS total_cost_usd, "
        f"{cache}AVG(u.latency_ms) AS latency_avg_ms "
        f"FROM llm_usage_log u{where_clause} GROUP BY {key_group_by} ORDER BY requests DESC, {key_order_by}"
    )
    counts = (
        "cached_input_tokens",
        "cache_write_input_tokens",
        "cache_read_input_tokens",
        "billable_input_tokens",
        "provider_usage_count",
        "stream_estimate_count",
        "disconnect_estimate_count",
        "missing_usage_count",
        "local_diagnostic_count",
        "estimated_usage_count",
    )
    keys = ("group_value", "group_value_2") if len(group_fields) > 1 else ("group_value",)
    columns = (
        *keys,
        "requests",
        "errors",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "total_cost_usd",
        *counts,
        "latency_avg_ms",
    )
    rows = await report_rows(db, sql, params, columns)
    for row in rows:
        row["group_value"] = str(row["group_value"])
        row["group_value_secondary"] = str(row.pop("group_value_2")) if len(keys) > 1 else None
        for name in counts:
            row.setdefault(name, 0)
    return rows


async def fetch_llm_top_spenders(
    db,
    *,
    start: str | None,
    end: str | None,
    limit: int,
    org_ids: list[int] | None,
) -> list[dict[str, Any]]:
    if org_ids is not None and not org_ids:
        return []
    pg = _is_postgres_connection(db)
    where, params = _llm_filter(pg, org_ids, start, end)
    bound = f"${len(params) + 1}" if pg else "?"
    sql = (
        "SELECT COALESCE(u.user_id,0) AS user_id, COUNT(*) AS requests, SUM(COALESCE(u.total_cost_usd,0)) AS total_cost_usd "  # nosec B608 - fixed projection and bound filters
        f"FROM llm_usage_log u{where} GROUP BY COALESCE(u.user_id,0) ORDER BY total_cost_usd DESC, user_id LIMIT {bound}"
    )
    return await report_rows(db,sql,[*params,limit],("user_id","requests","total_cost_usd"))


async def get_usage_daily(
    *,
    principal: AuthPrincipal,
    db,
    user_id: int | None,
    start: str | None,
    end: str | None,
    page: int,
    limit: int,
    org_id: int | None,
) -> UsageDailyResponse:
    try:
        if user_id is not None:
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows, total, _ = await fetch_usage_daily(
            db,
            user_id=user_id,
            org_ids=org_ids,
            start=start,
            end=end,
            page=page,
            limit=limit,
        )
        items = [UsageDailyRow(**r) for r in rows]
        normalized_total = int(total or 0)
        return UsageDailyResponse(
            items=items,
            total=normalized_total,
            page=page,
            limit=limit,
            pagination=_usage_page_pagination(total=normalized_total, page=page, limit=limit),
        )
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to query usage_daily")
        raise HTTPException(status_code=500, detail="Failed to load usage daily data") from None


async def get_usage_top(
    *,
    principal: AuthPrincipal,
    db,
    start: str | None,
    end: str | None,
    limit: int,
    metric: str,
    org_id: int | None,
) -> UsageTopResponse:
    try:
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows = await fetch_usage_top(
            db,
            start=start,
            end=end,
            limit=limit,
            metric=metric,
            org_ids=org_ids,
        )
        for r in rows:
            r.setdefault("bytes_in_total", None)
        return UsageTopResponse(items=[UsageTopRow(**r) for r in rows])
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to query usage top: {exc}")
        raise HTTPException(status_code=500, detail="Failed to load usage top data") from exc


async def run_usage_aggregate(day: str | None) -> dict:
    try:
        await aggregate_usage_daily(day=day)
        return {"status": "ok", "day": day}
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS:
        logger.exception("Manual usage aggregation failed/skipped")
        return {"status": "skipped", "reason": "aggregation failed or was skipped", "day": day}


async def export_usage_daily_csv(
    *,
    principal: AuthPrincipal,
    db,
    user_id: int | None,
    start: str | None,
    end: str | None,
    limit: int,
    org_id: int | None,
) -> tuple[str, str]:
    try:
        if user_id is not None:
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        content = await export_usage_daily_csv_text(
            db,
            user_id=user_id,
            org_ids=org_ids,
            start=start,
            end=end,
            limit=limit,
        )
        _start = start or "all"
        _end = end or "all"
        filename = f"usage_daily_{_start}_{_end}.csv"
        return content, filename
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to export usage daily CSV: {exc}")
        raise HTTPException(status_code=500, detail="Failed to export usage daily CSV") from exc


async def export_usage_top_csv(
    *,
    principal: AuthPrincipal,
    db,
    start: str | None,
    end: str | None,
    limit: int,
    metric: str,
    org_id: int | None,
) -> tuple[str, str]:
    try:
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        content = await export_usage_top_csv_text(
            db,
            start=start,
            end=end,
            limit=limit,
            metric=metric,
            org_ids=org_ids,
        )
        _start = start or "all"
        _end = end or "all"
        filename = f"usage_top_{metric}_{_start}_{_end}.csv"
        return content, filename
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to export usage top CSV: {exc}")
        raise HTTPException(status_code=500, detail="Failed to export usage top CSV") from exc


async def run_llm_usage_aggregate(day: str | None) -> dict:
    try:
        await aggregate_llm_usage_daily(day=day)
        return {"status": "ok", "day": day}
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Manual LLM usage aggregation failed/skipped: {exc}")
        return {
            "status": "skipped",
            "reason": "Manual LLM usage aggregation failed or was skipped",
            "day": day,
        }


async def get_llm_usage(
    *,
    principal: AuthPrincipal,
    db,
    user_id: int | None,
    provider: str | None,
    model: str | None,
    operation: str | None,
    status_code: int | None,
    start: str | None,
    end: str | None,
    page: int,
    limit: int,
    org_id: int | None,
) -> LLMUsageLogResponse:
    try:
        if user_id is not None:
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows, total = await fetch_llm_usage(
            db,
            user_id=user_id,
            provider=provider,
            model=model,
            operation=operation,
            status_code=status_code,
            start=start,
            end=end,
            page=page,
            limit=limit,
            org_ids=org_ids,
        )
        items = [LLMUsageLogRow(**r) for r in rows]
        total_count = int(total or 0)
        return LLMUsageLogResponse(
            items=items,
            total=total_count,
            page=page,
            limit=limit,
            pagination=build_offset_pagination_meta(
                total=total_count,
                limit=limit,
                offset=(page - 1) * limit,
                count=len(items),
            ),
        )
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to query llm_usage_log")
        raise HTTPException(status_code=500, detail="Failed to load LLM usage data") from None


async def get_llm_usage_summary(
    *,
    principal: AuthPrincipal,
    db,
    start: str | None,
    end: str | None,
    group_by: str | list[str],
    provider: str | None,
    org_id: int | None,
) -> LLMUsageSummaryResponse:
    try:
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows = await fetch_llm_usage_summary(
            db,
            group_by=group_by,
            provider=provider,
            start=start,
            end=end,
            org_ids=org_ids,
        )
        return LLMUsageSummaryResponse(items=[LLMUsageSummaryRow(**r) for r in rows])
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to summarize llm_usage_log: {exc}")
        raise HTTPException(status_code=500, detail="Failed to load LLM usage summary") from exc


async def get_llm_top_spenders(
    *,
    principal: AuthPrincipal,
    db,
    start: str | None,
    end: str | None,
    limit: int,
    org_id: int | None,
) -> LLMTopSpendersResponse:
    try:
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows = await fetch_llm_top_spenders(db, start=start, end=end, limit=limit, org_ids=org_ids)
        return LLMTopSpendersResponse(items=[LLMTopSpenderRow(**r) for r in rows])
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to load llm top spenders: {exc}")
        raise HTTPException(status_code=500, detail="Failed to load LLM top spenders") from exc


async def export_llm_usage_csv(
    *,
    principal: AuthPrincipal,
    db,
    user_id: int | None,
    provider: str | None,
    model: str | None,
    operation: str | None,
    status_code: int | None,
    start: str | None,
    end: str | None,
    limit: int,
    org_id: int | None,
) -> str:
    try:
        if user_id is not None:
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        rows: list[dict[str, Any]] = []
        if org_ids is None or org_ids:
            pg = _is_postgres_connection(db)
            where, params = _llm_filter(
                pg,
                org_ids,
                start,
                end,
                user_id=user_id,
                provider=provider,
                model=model,
                operation=operation,
                status_code=status_code,
            )
            rows = await _llm_rows(db, pg, where, params, limit, 0, csv=True)
        return _usage_csv(_LLM_COLUMNS, ([row[name] for name in _LLM_COLUMNS] for row in rows))
    except _ADMIN_USAGE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error("Failed to export llm usage CSV")
        raise HTTPException(status_code=500, detail="Failed to export CSV") from exc


async def get_cost_attribution(
    *,
    principal: AuthPrincipal,
    db,
    group_by: str = "user",
    range_days: int = 7,
) -> dict:
    """Aggregate LLM cost by user or org over the given time range."""
    try:
        if group_by not in {"user", "org"}:
            raise HTTPException(status_code=422, detail="group_by must be 'user' or 'org'")

        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_ids is not None and len(org_ids) == 0:
            return {"group_by": group_by, "range_days": range_days, "items": []}

        is_pg = _is_postgres_connection(db)
        # llm_usage_log has no org_id column: org attribution/scoping joins org_members
        # (same pattern as fetch_usage_top / fetch_llm_usage).
        # group_by="org" keeps the plain JOIN on purpose: one row per
        # (usage, membership) is exactly the per-org attribution. group_by="user"
        # under an org scope must scope with a semi-join instead — the plain
        # JOIN emits one row per membership and double-counts users who belong
        # to multiple scoped orgs (TASK-13647; EXISTS on PG, IN-subquery on
        # SQLite where the planner keeps an indexed (user_id, ts) search).
        group_field = "llm_usage_log.user_id" if group_by == "user" else "om.org_id"
        org_join = (
            " JOIN org_members om ON om.user_id = llm_usage_log.user_id"
            if group_by == "org"
            else ""
        )

        if is_pg:
            pg_org_filter = ""
            pg_params: list[Any] = [int(range_days)]
            if org_ids is not None:
                pg_params.append(org_ids)
                if group_by == "org":
                    pg_org_filter = " AND om.org_id = ANY($2)"
                else:
                    pg_org_filter = (
                        " AND EXISTS (SELECT 1 FROM org_members om2"
                        " WHERE om2.user_id = llm_usage_log.user_id"
                        " AND om2.org_id = ANY($2))"
                    )
            pg_query = f"""
                SELECT
                    {group_field} as entity_id,
                    COUNT(*) as request_count,
                    COALESCE(SUM(total_tokens), 0) as total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) as completion_tokens
                FROM llm_usage_log{org_join}
                WHERE ts >= CURRENT_TIMESTAMP - ($1 * INTERVAL '1 day')
                {pg_org_filter}
                GROUP BY {group_field}
                ORDER BY total_tokens DESC
                LIMIT 50
                """  # nosec B608
            rows = await db.fetch(pg_query, *pg_params)
        else:
            sqlite_org_filter = ""
            sqlite_params: list[Any] = [f"-{int(range_days)} days"]
            if org_ids is not None:
                placeholders = ",".join("?" for _ in org_ids)
                sqlite_params.extend(org_ids)
                if group_by == "org":
                    sqlite_org_filter = f" AND om.org_id IN ({placeholders})"
                else:
                    # Semi-join expressed as IN (EXISTS would also be
                    # correct, but SQLite plans it as a full llm_usage_log
                    # index scan; IN keeps the indexed
                    # (user_id=?, ts>=?) search).
                    sqlite_org_filter = (
                        " AND llm_usage_log.user_id IN"
                        " (SELECT om2.user_id FROM org_members om2"
                        # only "?" placeholder text is interpolated; org ids
                        # bind as parameters in sqlite_params
                        f" WHERE om2.org_id IN ({placeholders}))"  # nosec B608
                    )
            sqlite_query = f"""
                SELECT
                    {group_field} as entity_id,
                    COUNT(*) as request_count,
                    COALESCE(SUM(total_tokens), 0) as total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) as completion_tokens
                FROM llm_usage_log{org_join}
                WHERE ts >= datetime('now', ?)
                {sqlite_org_filter}
                GROUP BY {group_field}
                ORDER BY total_tokens DESC
                LIMIT 50
                """  # nosec B608
            cursor = await db.execute(sqlite_query, tuple(sqlite_params))
            rows = await cursor.fetchall()

        items = []
        for row in rows:
            r = dict(row) if hasattr(row, 'keys') else {
                "entity_id": row[0], "request_count": row[1],
                "total_tokens": row[2], "prompt_tokens": row[3], "completion_tokens": row[4],
            }
            # Estimated cost at blended $3/M tokens
            tokens = int(r.get("total_tokens") or 0)
            r["estimated_cost_usd"] = round(tokens * 0.000003, 4)
            items.append(r)

        return {
            "group_by": group_by,
            "range_days": range_days,
            "items": items,
        }
    except Exception as exc:
        logger.exception("Failed to get cost attribution")
        raise HTTPException(status_code=503, detail="Cost attribution is currently unavailable") from exc
