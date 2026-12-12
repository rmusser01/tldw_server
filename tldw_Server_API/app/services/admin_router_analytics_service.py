"""Router analytics from the AuthNZ usage ledger.

Success rates count HTTP 2xx and 3xx responses over all requests. HTTP 4xx
responses count as errors but still establish reachability for online metrics.
An unknown status contributes only to the denominator. SQLite windows preserve
the inclusive second precision of datetime(ts), including offset conversion.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    RouterAnalyticsAccessResponse,
    RouterAnalyticsAccessSummary,
    RouterAnalyticsBreakdownRow,
    RouterAnalyticsBreakdownsResponse,
    RouterAnalyticsConversationRow,
    RouterAnalyticsConversationsResponse,
    RouterAnalyticsConversationsSummary,
    RouterAnalyticsDataWindow,
    RouterAnalyticsGranularity,
    RouterAnalyticsLogResponse,
    RouterAnalyticsLogRow,
    RouterAnalyticsLogSummary,
    RouterAnalyticsModelRow,
    RouterAnalyticsModelsResponse,
    RouterAnalyticsModelsSummary,
    RouterAnalyticsMetaOption,
    RouterAnalyticsMetaResponse,
    RouterAnalyticsQuotaMetric,
    RouterAnalyticsNetworkResponse,
    RouterAnalyticsNetworkSummary,
    RouterAnalyticsQuotaResponse,
    RouterAnalyticsQuotaRow,
    RouterAnalyticsQuotaSummary,
    RouterAnalyticsProviderRow,
    RouterAnalyticsProvidersResponse,
    RouterAnalyticsProvidersSummary,
    RouterAnalyticsRange,
    RouterAnalyticsSeriesPoint,
    RouterAnalyticsStatusKpis,
    RouterAnalyticsStatusResponse,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.authnz_router_analytics import SQLITE_EVENT_TIME_FILTER
from tldw_Server_API.app.services import admin_scope_service

# A redirect is a non-error response. A 4xx proves reachability only.
# Missing or zero statuses stay in request totals without implying a response.
_SUCCESS_COUNT = "SUM(CASE WHEN status BETWEEN 200 AND 399 THEN 1 ELSE 0 END) AS successes"
_REACHABLE = "status BETWEEN 100 AND 499"
_ONLINE = f"MAX(CASE WHEN {_REACHABLE} THEN 1 ELSE 0 END) AS online"


_ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS = (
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

_RANGE_TO_DELTA: dict[RouterAnalyticsRange, timedelta] = {
    "realtime": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "8h": timedelta(hours=8),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}

_DEFAULT_GRANULARITY_BY_RANGE: dict[RouterAnalyticsRange, RouterAnalyticsGranularity] = {
    "realtime": "1m",
    "1h": "1m",
    "8h": "5m",
    "24h": "15m",
    "7d": "1h",
    "30d": "1h",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _is_db_pool_object(db: Any) -> bool:
    return isinstance(db, DatabasePool)


def _is_postgres_connection(db: Any) -> bool:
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


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value or default)
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        return default


def _as_float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(int(value))
    try:
        text = str(value).strip().lower()
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        return default
    return text in {"1", "true", "t", "yes", "y"}


def _as_text(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    try:
        text = str(value).strip()
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        return default
    return text or default


def _row_value(row: Any, key: str, index: int, default: Any = None) -> Any:
    if row is None:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    if hasattr(row, "keys"):
        try:
            return row[key]
        except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
            pass
    try:
        return row[index]
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        return default


def _coerce_utc_datetime(raw: Any, *, fallback: datetime) -> datetime:
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=timezone.utc)
        return raw.astimezone(timezone.utc)

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return fallback
        normalized = text.replace("Z", "+00:00")
        if " " in normalized and "T" not in normalized:
            normalized = normalized.replace(" ", "T")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return fallback
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    return fallback


def _resolve_window(range_value: RouterAnalyticsRange) -> tuple[datetime, datetime]:
    end = _utcnow().astimezone(timezone.utc)
    start = end - _RANGE_TO_DELTA[range_value]
    return start, end


def _resolve_granularity(
    range_value: RouterAnalyticsRange,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsGranularity:
    if granularity is not None:
        return granularity
    return _DEFAULT_GRANULARITY_BY_RANGE[range_value]


def _to_db_ts(dt: datetime, *, is_pg: bool) -> Any:
    utc_dt = dt.astimezone(timezone.utc)
    if is_pg:
        return utc_dt.replace(tzinfo=None)
    return utc_dt.strftime("%Y-%m-%d %H:%M:%S")


def _bucket_expression(*, is_pg: bool, granularity: RouterAnalyticsGranularity) -> str:
    if is_pg:
        if granularity == "1m":
            return "date_trunc('minute', ts AT TIME ZONE 'UTC')"
        if granularity == "5m":
            return "(to_timestamp(floor(extract(epoch from (ts AT TIME ZONE 'UTC')) / 300) * 300) AT TIME ZONE 'UTC')"
        if granularity == "15m":
            return "(to_timestamp(floor(extract(epoch from (ts AT TIME ZONE 'UTC')) / 900) * 900) AT TIME ZONE 'UTC')"
        return "date_trunc('hour', ts AT TIME ZONE 'UTC')"

    if granularity == "1m":
        return "strftime('%Y-%m-%d %H:%M:00', ts, 'utc')"
    if granularity == "5m":
        return "datetime((CAST(strftime('%s', ts, 'utc') AS INTEGER) / 300) * 300, 'unixepoch')"
    if granularity == "15m":
        return "datetime((CAST(strftime('%s', ts, 'utc') AS INTEGER) / 900) * 900, 'unixepoch')"
    return "strftime('%Y-%m-%d %H:00:00', ts, 'utc')"


async def _fetch_rows(db: Any, sql: str, params: list[Any]) -> list[Any]:
    if callable(getattr(db, "fetch", None)):
        return await db.fetch(sql, *params)
    cur = await db.execute(sql, params)
    return await cur.fetchall()


async def _fetch_value(db: Any, sql: str, params: list[Any]) -> Any:
    if callable(getattr(db, "fetchval", None)):
        return await db.fetchval(sql, *params)
    cur = await db.execute(sql, params)
    row = await cur.fetchone()
    return row[0] if row else None


async def _resolve_admin_org_scope(principal: AuthPrincipal, org_id: int | None) -> list[int] | None:
    org_ids = await admin_scope_service.get_admin_org_ids(principal)
    if org_id is not None:
        org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
    return org_ids


def _append_org_scope_condition(
    *,
    is_pg: bool,
    org_ids: list[int] | None,
    conditions: list[str],
    params: list[Any],
) -> None:
    if org_ids is None:
        return
    if is_pg:
        conditions.append(
            f"EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = llm_usage_log.user_id AND om.org_id = ANY(${len(params) + 1}))"  # nosec B608
        )
        params.append(org_ids)
    else:
        placeholders = ",".join("?" for _ in org_ids)
        conditions.append(
            f"EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = llm_usage_log.user_id AND om.org_id IN ({placeholders}))"  # nosec B608
        )
        params.extend(org_ids)


def _build_usage_where_clause(
    *,
    is_pg: bool,
    start: datetime,
    end: datetime,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    org_ids: list[int] | None,
) -> tuple[str, str, list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []

    if is_pg:
        conditions.append(f"ts >= ${len(params) + 1}")
        params.append(_to_db_ts(start, is_pg=True))
        conditions.append(f"ts <= ${len(params) + 1}")
        params.append(_to_db_ts(end, is_pg=True))
    else:
        # The guard also selects the partial datetime(ts) expression indexes.
        conditions.append(SQLITE_EVENT_TIME_FILTER)
        conditions.append("datetime(ts) >= datetime(?)")
        params.append(_to_db_ts(start, is_pg=False))
        conditions.append("datetime(ts) <= datetime(?)")
        params.append(_to_db_ts(end, is_pg=False))

    if provider is not None and provider.strip():
        if is_pg:
            conditions.append(f"LOWER(provider) = LOWER(${len(params) + 1})")
        else:
            conditions.append("LOWER(provider) = LOWER(?)")
        params.append(provider.strip())

    if model is not None and model.strip():
        if is_pg:
            conditions.append(f"LOWER(model) = LOWER(${len(params) + 1})")
        else:
            conditions.append("LOWER(model) = LOWER(?)")
        params.append(model.strip())

    if token_id is not None:
        if is_pg:
            conditions.append(f"key_id = ${len(params) + 1}")
        else:
            conditions.append("key_id = ?")
        params.append(int(token_id))

    _append_org_scope_condition(
        is_pg=is_pg,
        org_ids=org_ids,
        conditions=conditions,
        params=params,
    )

    where_clause = " WHERE " + " AND ".join(conditions)
    return "", where_clause, params


def _build_status_data_window(
    *,
    range_value: RouterAnalyticsRange,
    start: datetime,
    end: datetime,
) -> RouterAnalyticsDataWindow:
    return RouterAnalyticsDataWindow(start=start, end=end, range=range_value)


def _build_quota_metric(used: float, limit_value: Any) -> RouterAnalyticsQuotaMetric | None:
    limit = _as_float(limit_value, None)
    if limit is None or limit <= 0:
        return None
    used_val = float(used or 0.0)
    utilization_pct = (used_val / float(limit)) * 100.0 if limit > 0 else None
    return RouterAnalyticsQuotaMetric(
        used=used_val,
        limit=float(limit),
        utilization_pct=utilization_pct,
        exceeded=used_val >= float(limit),
    )


def _has_budget_values(*values: Any) -> bool:
    for value in values:
        as_float = _as_float(value, None)
        if as_float is not None and as_float > 0:
            return True
    return False


async def get_router_analytics_status(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsStatusResponse:
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsStatusResponse(
                kpis=RouterAnalyticsStatusKpis(),
                series=[],
                providers_available=0,
                providers_online=0,
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        if is_pg:
            kpi_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS generated_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "AVG(latency_ms)::float AS avg_latency_ms, "
                "COALESCE(SUM(CASE WHEN latency_ms > 0 THEN completion_tokens ELSE 0 END),0) AS gen_tokens_for_rate, "
                "COALESCE(SUM(CASE WHEN latency_ms > 0 THEN latency_ms ELSE 0 END),0) AS latency_ms_for_rate "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            provider_summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_available, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(provider), ''), 'unknown') END) AS providers_online "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
        else:
            kpi_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS generated_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "AVG(latency_ms) AS avg_latency_ms, "
                "IFNULL(SUM(CASE WHEN latency_ms > 0 THEN completion_tokens ELSE 0 END),0) AS gen_tokens_for_rate, "
                "IFNULL(SUM(CASE WHEN latency_ms > 0 THEN latency_ms ELSE 0 END),0) AS latency_ms_for_rate "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            provider_summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_available, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(provider), ''), 'unknown') END) AS providers_online "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )

        kpi_rows = await _fetch_rows(db, kpi_sql, params)
        kpi_row = kpi_rows[0] if kpi_rows else None

        requests = _as_int(_row_value(kpi_row, "requests", 0, 0))
        prompt_tokens = _as_int(_row_value(kpi_row, "prompt_tokens", 1, 0))
        generated_tokens = _as_int(_row_value(kpi_row, "generated_tokens", 2, 0))
        total_tokens = _as_int(_row_value(kpi_row, "total_tokens", 3, 0))
        avg_latency_ms = _as_float(_row_value(kpi_row, "avg_latency_ms", 4, None), None)
        gen_tokens_for_rate = _as_float(_row_value(kpi_row, "gen_tokens_for_rate", 5, 0.0), 0.0) or 0.0
        latency_ms_for_rate = _as_float(_row_value(kpi_row, "latency_ms_for_rate", 6, 0.0), 0.0) or 0.0

        avg_gen_toks_per_s: float | None
        if latency_ms_for_rate > 0:
            avg_gen_toks_per_s = float(gen_tokens_for_rate) / (float(latency_ms_for_rate) / 1000.0)
        else:
            avg_gen_toks_per_s = None

        summary_rows = await _fetch_rows(db, provider_summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None
        providers_available = _as_int(_row_value(summary_row, "providers_available", 0, 0))
        providers_online = _as_int(_row_value(summary_row, "providers_online", 1, 0))

        resolved_granularity = _resolve_granularity(range_value, granularity)
        bucket_expr = _bucket_expression(is_pg=is_pg, granularity=resolved_granularity)

        if is_pg:
            series_sql = (
                f"SELECT {bucket_expr} AS bucket_ts, "  # nosec B608
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "AVG(latency_ms)::float AS avg_latency_ms "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1,2,3 ORDER BY 1 ASC, 4 DESC"
            )
        else:
            series_sql = (
                f"SELECT {bucket_expr} AS bucket_ts, "  # nosec B608
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "AVG(latency_ms) AS avg_latency_ms "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1,2,3 ORDER BY 1 ASC, 4 DESC"
            )

        series_rows = await _fetch_rows(db, series_sql, params)
        series: list[RouterAnalyticsSeriesPoint] = []
        for row in series_rows:
            bucket_raw = _row_value(row, "bucket_ts", 0)
            bucket_ts = _coerce_utc_datetime(bucket_raw, fallback=window_start)
            series.append(
                RouterAnalyticsSeriesPoint(
                    ts=bucket_ts,
                    provider=_as_text(_row_value(row, "provider", 1, "unknown")),
                    model=_as_text(_row_value(row, "model", 2, "unknown")),
                    requests=_as_int(_row_value(row, "requests", 3, 0)),
                    prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 4, 0)),
                    completion_tokens=_as_int(_row_value(row, "completion_tokens", 5, 0)),
                    total_tokens=_as_int(_row_value(row, "total_tokens", 6, 0)),
                    avg_latency_ms=_as_float(_row_value(row, "avg_latency_ms", 7, None), None),
                )
            )

        return RouterAnalyticsStatusResponse(
            kpis=RouterAnalyticsStatusKpis(
                requests=requests,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                total_tokens=total_tokens,
                avg_latency_ms=avg_latency_ms,
                avg_gen_toks_per_s=avg_gen_toks_per_s,
            ),
            series=series,
            providers_available=providers_available,
            providers_online=providers_online,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics status payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics status") from None


async def _fetch_breakdown_rows(
    *,
    db: Any,
    is_pg: bool,
    join_clause: str,
    where_clause: str,
    params: list[Any],
    dimension_expr: str,
    dimension_name: str,
    limit: int,
) -> list[RouterAnalyticsBreakdownRow]:
    if is_pg:
        limit_placeholder = f"${len(params) + 1}"
        sql = (
            f"SELECT {dimension_expr} AS key, "  # nosec B608
            "COUNT(*) AS requests, "
            "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
            "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
            "COALESCE(SUM(total_tokens),0) AS total_tokens, "
            "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS errors, "
            "AVG(latency_ms)::float AS avg_latency_ms "
            f"FROM llm_usage_log{join_clause}{where_clause} "
            "GROUP BY 1 ORDER BY requests DESC, key ASC "
            f"LIMIT {limit_placeholder}"
        )
    else:
        sql = (
            f"SELECT {dimension_expr} AS key, "  # nosec B608
            "COUNT(*) AS requests, "
            "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
            "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
            "IFNULL(SUM(total_tokens),0) AS total_tokens, "
            "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS errors, "
            "AVG(latency_ms) AS avg_latency_ms "
            f"FROM llm_usage_log{join_clause}{where_clause} "
            "GROUP BY 1 ORDER BY requests DESC, key ASC LIMIT ?"
        )

    try:
        rows = await _fetch_rows(db, sql, [*params, limit])
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Router analytics breakdown fallback for {} due to query error: {}", dimension_name, exc)
        if is_pg:
            fallback_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS errors, "
                "AVG(latency_ms)::float AS avg_latency_ms "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
        else:
            fallback_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS errors, "
                "AVG(latency_ms) AS avg_latency_ms "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
        fallback_rows = await _fetch_rows(db, fallback_sql, params)
        fallback_row = fallback_rows[0] if fallback_rows else None
        fallback_requests = _as_int(_row_value(fallback_row, "requests", 0, 0))
        if fallback_requests <= 0:
            return []
        return [
            RouterAnalyticsBreakdownRow(
                key="unknown",
                label="unknown",
                requests=fallback_requests,
                prompt_tokens=_as_int(_row_value(fallback_row, "prompt_tokens", 1, 0)),
                completion_tokens=_as_int(_row_value(fallback_row, "completion_tokens", 2, 0)),
                total_tokens=_as_int(_row_value(fallback_row, "total_tokens", 3, 0)),
                errors=_as_int(_row_value(fallback_row, "errors", 4, 0)),
                avg_latency_ms=_as_float(_row_value(fallback_row, "avg_latency_ms", 5, None), None),
            )
        ]

    out: list[RouterAnalyticsBreakdownRow] = []
    for row in rows:
        out.append(
            RouterAnalyticsBreakdownRow(
                key=_as_text(_row_value(row, "key", 0, "unknown")),
                label=_as_text(_row_value(row, "key", 0, "unknown")),
                requests=_as_int(_row_value(row, "requests", 1, 0)),
                prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 2, 0)),
                completion_tokens=_as_int(_row_value(row, "completion_tokens", 3, 0)),
                total_tokens=_as_int(_row_value(row, "total_tokens", 4, 0)),
                errors=_as_int(_row_value(row, "errors", 5, 0)),
                avg_latency_ms=_as_float(_row_value(row, "avg_latency_ms", 6, None), None),
            )
        )
    return out


async def get_router_analytics_status_breakdowns(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsBreakdownsResponse:
    _ = granularity  # reserved for future per-breakdown bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsBreakdownsResponse(
                providers=[],
                models=[],
                token_names=[],
                remote_ips=[],
                user_agents=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        dimensions: dict[str, str] = {
            "providers": "COALESCE(NULLIF(TRIM(provider), ''), 'unknown')",
            "models": "COALESCE(NULLIF(TRIM(model), ''), 'unknown')",
            "token_names": "COALESCE(NULLIF(TRIM(token_name), ''), 'unknown')",  # nosec B105
            "remote_ips": "COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown')",
            "user_agents": "COALESCE(NULLIF(TRIM(user_agent), ''), 'unknown')",
        }

        providers = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr=dimensions["providers"],
            dimension_name="providers",
            limit=50,
        )
        models = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr=dimensions["models"],
            dimension_name="models",
            limit=50,
        )
        token_names = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr=dimensions["token_names"],
            dimension_name="token_names",
            limit=50,
        )
        remote_ips = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr=dimensions["remote_ips"],
            dimension_name="remote_ips",
            limit=50,
        )
        user_agents = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr=dimensions["user_agents"],
            dimension_name="user_agents",
            limit=50,
        )

        return RouterAnalyticsBreakdownsResponse(
            providers=providers,
            models=models,
            token_names=token_names,
            remote_ips=remote_ips,
            user_agents=user_agents,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics breakdowns payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics breakdowns") from None


async def _fetch_quota_key_metadata(
    *,
    db: Any,
    is_pg: bool,
    key_ids: list[int],
) -> dict[int, dict[str, Any]]:
    if not key_ids:
        return {}

    try:
        if is_pg:
            sql = (
                "SELECT id, "
                "COALESCE(NULLIF(TRIM(name), ''), CONCAT('key-', id::text)) AS token_name, "
                "llm_budget_day_tokens, llm_budget_month_tokens, llm_budget_day_usd, llm_budget_month_usd "
                "FROM api_keys WHERE id = ANY($1)"
            )
            rows = await _fetch_rows(db, sql, [key_ids])
        else:
            placeholders = ",".join("?" for _ in key_ids)
            sql = (  # nosec B608
                "SELECT id, "  # nosec B608
                "COALESCE(NULLIF(TRIM(name), ''), 'unknown') AS token_name, "
                "llm_budget_day_tokens, llm_budget_month_tokens, llm_budget_day_usd, llm_budget_month_usd "
                f"FROM api_keys WHERE id IN ({placeholders})"
            )
            rows = await _fetch_rows(db, sql, key_ids)
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Router analytics quota key metadata fallback due to query error: {}", exc)
        if is_pg:
            fallback_sql = (
                "SELECT id, "
                "COALESCE(NULLIF(TRIM(name), ''), CONCAT('key-', id::text)) AS token_name "
                "FROM api_keys WHERE id = ANY($1)"
            )
            rows = await _fetch_rows(db, fallback_sql, [key_ids])
        else:
            placeholders = ",".join("?" for _ in key_ids)
            fallback_sql = (  # nosec B608
                "SELECT id, COALESCE(NULLIF(TRIM(name), ''), 'unknown') AS token_name "  # nosec B608
                f"FROM api_keys WHERE id IN ({placeholders})"
            )
            rows = await _fetch_rows(db, fallback_sql, key_ids)

    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        key_id = _as_int(_row_value(row, "id", 0, 0))
        if key_id <= 0:
            continue
        out[key_id] = {
            "token_name": _as_text(_row_value(row, "token_name", 1, f"key-{key_id}"), f"key-{key_id}"),
            "llm_budget_day_tokens": _row_value(row, "llm_budget_day_tokens", 2, None),
            "llm_budget_month_tokens": _row_value(row, "llm_budget_month_tokens", 3, None),
            "llm_budget_day_usd": _row_value(row, "llm_budget_day_usd", 4, None),
            "llm_budget_month_usd": _row_value(row, "llm_budget_month_usd", 5, None),
        }
    return out


async def get_router_analytics_quota(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsQuotaResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsQuotaResponse(
                summary=RouterAnalyticsQuotaSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)

        range_join_clause, range_where_clause, range_params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )
        range_where_clause = f"{range_where_clause} AND llm_usage_log.key_id IS NOT NULL"

        if is_pg:
            range_sql = (  # nosec B608
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "COALESCE(NULLIF(TRIM(MAX(llm_usage_log.token_name)), ''), 'unknown') AS token_name, "
                "COUNT(*) AS requests, "
                "COALESCE(SUM(llm_usage_log.total_tokens),0) AS total_tokens, "
                "COALESCE(SUM(llm_usage_log.total_cost_usd),0)::float AS total_cost_usd, "
                "MAX(llm_usage_log.ts) AS last_seen_at "
                f"FROM llm_usage_log{range_join_clause}{range_where_clause} "
                "GROUP BY llm_usage_log.key_id "
                "ORDER BY requests DESC, llm_usage_log.key_id ASC "
                "LIMIT 200"
            )
        else:
            range_sql = (  # nosec B608
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "COALESCE(NULLIF(TRIM(MAX(llm_usage_log.token_name)), ''), 'unknown') AS token_name, "
                "COUNT(*) AS requests, "
                "IFNULL(SUM(llm_usage_log.total_tokens),0) AS total_tokens, "
                "IFNULL(SUM(llm_usage_log.total_cost_usd),0.0) AS total_cost_usd, "
                "MAX(llm_usage_log.ts) AS last_seen_at "
                f"FROM llm_usage_log{range_join_clause}{range_where_clause} "
                "GROUP BY llm_usage_log.key_id "
                "ORDER BY requests DESC, llm_usage_log.key_id ASC "
                "LIMIT 200"
            )

        range_rows = await _fetch_rows(db, range_sql, range_params)
        range_usage: dict[int, dict[str, Any]] = {}
        for row in range_rows:
            key_id_val = _as_int(_row_value(row, "key_id", 0, 0))
            if key_id_val <= 0:
                continue
            range_usage[key_id_val] = {
                "token_name": _as_text(_row_value(row, "token_name", 1, f"key-{key_id_val}"), f"key-{key_id_val}"),
                "requests": _as_int(_row_value(row, "requests", 2, 0)),
                "total_tokens": _as_int(_row_value(row, "total_tokens", 3, 0)),
                "total_cost_usd": _as_float(_row_value(row, "total_cost_usd", 4, 0.0), 0.0) or 0.0,
                "last_seen_at": _coerce_utc_datetime(
                    _row_value(row, "last_seen_at", 5, None),
                    fallback=window_start,
                ),
            }

        if not range_usage:
            return RouterAnalyticsQuotaResponse(
                summary=RouterAnalyticsQuotaSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        day_start = window_end.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        month_start = window_end.astimezone(timezone.utc) - timedelta(days=30)

        month_join_clause, month_where_clause, month_params = _build_usage_where_clause(
            is_pg=is_pg,
            start=month_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )
        month_where_clause = f"{month_where_clause} AND llm_usage_log.key_id IS NOT NULL"

        if is_pg:
            day_start_placeholder = f"${len(month_params) + 1}"
            month_sql = (  # nosec B608
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "COALESCE(SUM(llm_usage_log.total_tokens),0) AS month_tokens, "
                f"COALESCE(SUM(CASE WHEN llm_usage_log.ts >= {day_start_placeholder} THEN llm_usage_log.total_tokens ELSE 0 END),0) AS day_tokens, "
                "COALESCE(SUM(llm_usage_log.total_cost_usd),0)::float AS month_usd, "
                f"COALESCE(SUM(CASE WHEN llm_usage_log.ts >= {day_start_placeholder} THEN llm_usage_log.total_cost_usd ELSE 0 END),0)::float AS day_usd "
                f"FROM llm_usage_log{month_join_clause}{month_where_clause} "
                "GROUP BY llm_usage_log.key_id"
            )
            month_rows = await _fetch_rows(db, month_sql, [*month_params, _to_db_ts(day_start, is_pg=True)])
        else:
            month_sql = (  # nosec B608
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "IFNULL(SUM(llm_usage_log.total_tokens),0) AS month_tokens, "
                "IFNULL(SUM(CASE WHEN datetime(llm_usage_log.ts) >= datetime(?) THEN llm_usage_log.total_tokens ELSE 0 END),0) AS day_tokens, "
                "IFNULL(SUM(llm_usage_log.total_cost_usd),0.0) AS month_usd, "
                "IFNULL(SUM(CASE WHEN datetime(llm_usage_log.ts) >= datetime(?) THEN llm_usage_log.total_cost_usd ELSE 0 END),0.0) AS day_usd "
                f"FROM llm_usage_log{month_join_clause}{month_where_clause} "
                "GROUP BY llm_usage_log.key_id"
            )
            day_ts = _to_db_ts(day_start, is_pg=False)
            month_rows = await _fetch_rows(db, month_sql, [day_ts, day_ts, *month_params])

        month_usage: dict[int, dict[str, float]] = {}
        for row in month_rows:
            key_id_val = _as_int(_row_value(row, "key_id", 0, 0))
            if key_id_val <= 0:
                continue
            month_usage[key_id_val] = {
                "month_tokens": float(_as_int(_row_value(row, "month_tokens", 1, 0))),
                "day_tokens": float(_as_int(_row_value(row, "day_tokens", 2, 0))),
                "month_usd": float(_as_float(_row_value(row, "month_usd", 3, 0.0), 0.0) or 0.0),
                "day_usd": float(_as_float(_row_value(row, "day_usd", 4, 0.0), 0.0) or 0.0),
            }

        key_ids = sorted(range_usage.keys())
        key_meta = await _fetch_quota_key_metadata(db=db, is_pg=is_pg, key_ids=key_ids)

        items: list[RouterAnalyticsQuotaRow] = []
        budgeted_keys = 0
        over_budget_keys = 0

        for key_id_val in key_ids:
            range_data = range_usage.get(key_id_val, {})
            month_data = month_usage.get(
                key_id_val,
                {"month_tokens": 0.0, "day_tokens": 0.0, "month_usd": 0.0, "day_usd": 0.0},
            )
            meta = key_meta.get(key_id_val, {})

            day_tokens_limit = meta.get("llm_budget_day_tokens")
            month_tokens_limit = meta.get("llm_budget_month_tokens")
            day_usd_limit = meta.get("llm_budget_day_usd")
            month_usd_limit = meta.get("llm_budget_month_usd")

            day_tokens_metric = _build_quota_metric(month_data["day_tokens"], day_tokens_limit)
            month_tokens_metric = _build_quota_metric(month_data["month_tokens"], month_tokens_limit)
            day_usd_metric = _build_quota_metric(month_data["day_usd"], day_usd_limit)
            month_usd_metric = _build_quota_metric(month_data["month_usd"], month_usd_limit)

            reasons: list[str] = []
            for key_name, metric in (
                ("day_tokens_exceeded", day_tokens_metric),
                ("month_tokens_exceeded", month_tokens_metric),
                ("day_usd_exceeded", day_usd_metric),
                ("month_usd_exceeded", month_usd_metric),
            ):
                if metric is not None and metric.exceeded:
                    reasons.append(f"{key_name}:{metric.used}/{metric.limit}")

            over_budget = len(reasons) > 0
            if over_budget:
                over_budget_keys += 1

            if _has_budget_values(day_tokens_limit, month_tokens_limit, day_usd_limit, month_usd_limit):
                budgeted_keys += 1

            token_name_value = _as_text(
                meta.get("token_name") or range_data.get("token_name"),
                f"key-{key_id_val}",
            )

            items.append(
                RouterAnalyticsQuotaRow(
                    key_id=key_id_val,
                    token_name=token_name_value,
                    requests=_as_int(range_data.get("requests"), 0),
                    total_tokens=_as_int(range_data.get("total_tokens"), 0),
                    total_cost_usd=float(_as_float(range_data.get("total_cost_usd"), 0.0) or 0.0),
                    day_tokens=day_tokens_metric,
                    month_tokens=month_tokens_metric,
                    day_usd=day_usd_metric,
                    month_usd=month_usd_metric,
                    over_budget=over_budget,
                    reasons=reasons,
                    last_seen_at=range_data.get("last_seen_at"),
                )
            )

        items.sort(key=lambda row: (not row.over_budget, -row.requests, row.key_id))

        return RouterAnalyticsQuotaResponse(
            summary=RouterAnalyticsQuotaSummary(
                keys_total=len(items),
                keys_over_budget=over_budget_keys,
                budgeted_keys=budgeted_keys,
            ),
            items=items,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics quota payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics quota") from None


async def get_router_analytics_providers(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsProvidersResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsProvidersResponse(
                summary=RouterAnalyticsProvidersSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        if is_pg:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(provider), ''), 'unknown') END) AS providers_online, "
                "COALESCE(SUM(CASE WHEN status >= 500 THEN 1 ELSE 0 END),0) AS failover_events "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "COALESCE(SUM(total_cost_usd),0)::float AS total_cost_usd, "
                "AVG(latency_ms)::float AS avg_latency_ms, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, {_ONLINE} "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1 "
                "ORDER BY requests DESC, provider ASC "
                "LIMIT 200"
            )
        else:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(provider), ''), 'unknown') END) AS providers_online, "
                "IFNULL(SUM(CASE WHEN status >= 500 THEN 1 ELSE 0 END),0) AS failover_events "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "IFNULL(SUM(total_cost_usd),0.0) AS total_cost_usd, "
                "AVG(latency_ms) AS avg_latency_ms, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, {_ONLINE} "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1 "
                "ORDER BY requests DESC, provider ASC "
                "LIMIT 200"
            )

        summary_rows = await _fetch_rows(db, summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None

        providers_total = _as_int(_row_value(summary_row, "providers_total", 0, 0))
        providers_online = _as_int(_row_value(summary_row, "providers_online", 1, 0))
        failover_events = _as_int(_row_value(summary_row, "failover_events", 2, 0))

        item_rows = await _fetch_rows(db, items_sql, params)
        items: list[RouterAnalyticsProviderRow] = []
        for row in item_rows:
            requests = _as_int(_row_value(row, "requests", 1, 0))
            successes = _as_int(_row_value(row, "successes", 8, 0))
            success_rate_pct = (float(successes) / float(requests) * 100.0) if requests > 0 else None
            items.append(
                RouterAnalyticsProviderRow(
                    provider=_as_text(_row_value(row, "provider", 0, "unknown")),
                    requests=requests,
                    prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 2, 0)),
                    completion_tokens=_as_int(_row_value(row, "completion_tokens", 3, 0)),
                    total_tokens=_as_int(_row_value(row, "total_tokens", 4, 0)),
                    total_cost_usd=float(_as_float(_row_value(row, "total_cost_usd", 5, 0.0), 0.0) or 0.0),
                    avg_latency_ms=_as_float(_row_value(row, "avg_latency_ms", 6, None), None),
                    errors=_as_int(_row_value(row, "errors", 7, 0)),
                    success_rate_pct=success_rate_pct,
                    online=bool(_row_value(row, "online", 9, 0)),
                )
            )

        return RouterAnalyticsProvidersResponse(
            summary=RouterAnalyticsProvidersSummary(
                providers_total=providers_total,
                providers_online=providers_online,
                failover_events=failover_events,
            ),
            items=items,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics providers payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics providers") from None


async def get_router_analytics_access(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsAccessResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsAccessResponse(
                summary=RouterAnalyticsAccessSummary(),
                token_names=[],
                remote_ips=[],
                user_agents=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        token_names = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(token_name), ''), 'unknown')",  # nosec B105
            dimension_name="token_names",
            limit=100,
        )
        remote_ips = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown')",
            dimension_name="remote_ips",
            limit=100,
        )
        user_agents = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(user_agent), ''), 'unknown')",
            dimension_name="user_agents",
            limit=100,
        )

        anonymous_requests = 0
        for row in remote_ips:
            if row.key == "unknown":
                anonymous_requests = row.requests
                break

        return RouterAnalyticsAccessResponse(
            summary=RouterAnalyticsAccessSummary(
                token_names_total=len(token_names),
                remote_ips_total=len(remote_ips),
                user_agents_total=len(user_agents),
                anonymous_requests=anonymous_requests,
            ),
            token_names=token_names,
            remote_ips=remote_ips,
            user_agents=user_agents,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics access payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics access") from None


async def get_router_analytics_network(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsNetworkResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsNetworkResponse(
                summary=RouterAnalyticsNetworkSummary(),
                remote_ips=[],
                endpoints=[],
                operations=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        if is_pg:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown')) AS remote_ips_total, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown')) AS endpoints_total, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(operation), ''), 'unknown')) AS operations_total, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
        else:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown')) AS remote_ips_total, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown')) AS endpoints_total, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(operation), ''), 'unknown')) AS operations_total, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )

        summary_rows = await _fetch_rows(db, summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None

        remote_ips = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown')",
            dimension_name="remote_ips",
            limit=100,
        )
        endpoints = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown')",
            dimension_name="endpoints",
            limit=100,
        )
        operations = await _fetch_breakdown_rows(
            db=db,
            is_pg=is_pg,
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
            dimension_expr="COALESCE(NULLIF(TRIM(operation), ''), 'unknown')",
            dimension_name="operations",
            limit=100,
        )

        return RouterAnalyticsNetworkResponse(
            summary=RouterAnalyticsNetworkSummary(
                remote_ips_total=_as_int(_row_value(summary_row, "remote_ips_total", 0, len(remote_ips))),
                endpoints_total=_as_int(_row_value(summary_row, "endpoints_total", 1, len(endpoints))),
                operations_total=_as_int(_row_value(summary_row, "operations_total", 2, len(operations))),
                error_requests=_as_int(_row_value(summary_row, "error_requests", 3, 0)),
            ),
            remote_ips=remote_ips,
            endpoints=endpoints,
            operations=operations,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics network payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics network") from None


async def get_router_analytics_models(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsModelsResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsModelsResponse(
                summary=RouterAnalyticsModelsSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        if is_pg:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(model), ''), 'unknown')) AS models_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(model), ''), 'unknown') END) AS models_online, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_total, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "COALESCE(SUM(total_cost_usd),0)::float AS total_cost_usd, "
                "AVG(latency_ms)::float AS avg_latency_ms, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, {_ONLINE} "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1,2 "
                "ORDER BY requests DESC, model ASC, provider ASC "
                "LIMIT 200"
            )
        else:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(model), ''), 'unknown')) AS models_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN COALESCE(NULLIF(TRIM(model), ''), 'unknown') END) AS models_online, "
                "COUNT(DISTINCT COALESCE(NULLIF(TRIM(provider), ''), 'unknown')) AS providers_total, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "IFNULL(SUM(total_cost_usd),0.0) AS total_cost_usd, "
                "AVG(latency_ms) AS avg_latency_ms, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, {_ONLINE} "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1,2 "
                "ORDER BY requests DESC, model ASC, provider ASC "
                "LIMIT 200"
            )

        summary_rows = await _fetch_rows(db, summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None

        item_rows = await _fetch_rows(db, items_sql, params)
        items: list[RouterAnalyticsModelRow] = []
        for row in item_rows:
            requests = _as_int(_row_value(row, "requests", 2, 0))
            successes = _as_int(_row_value(row, "successes", 9, 0))
            success_rate_pct = (float(successes) / float(requests) * 100.0) if requests > 0 else None
            items.append(
                RouterAnalyticsModelRow(
                    model=_as_text(_row_value(row, "model", 0, "unknown")),
                    provider=_as_text(_row_value(row, "provider", 1, "unknown")),
                    requests=requests,
                    prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 3, 0)),
                    completion_tokens=_as_int(_row_value(row, "completion_tokens", 4, 0)),
                    total_tokens=_as_int(_row_value(row, "total_tokens", 5, 0)),
                    total_cost_usd=float(_as_float(_row_value(row, "total_cost_usd", 6, 0.0), 0.0) or 0.0),
                    avg_latency_ms=_as_float(_row_value(row, "avg_latency_ms", 7, None), None),
                    errors=_as_int(_row_value(row, "errors", 8, 0)),
                    success_rate_pct=success_rate_pct,
                    online=bool(_row_value(row, "online", 10, 0)),
                )
            )

        return RouterAnalyticsModelsResponse(
            summary=RouterAnalyticsModelsSummary(
                models_total=_as_int(_row_value(summary_row, "models_total", 0, 0)),
                models_online=_as_int(_row_value(summary_row, "models_online", 1, 0)),
                providers_total=_as_int(_row_value(summary_row, "providers_total", 2, 0)),
                error_requests=_as_int(_row_value(summary_row, "error_requests", 3, 0)),
            ),
            items=items,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics models payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics models") from None


async def get_router_analytics_conversations(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsConversationsResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsConversationsResponse(
                summary=RouterAnalyticsConversationsSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        conversation_expr = "COALESCE(NULLIF(TRIM(conversation_id), ''), 'unknown')"
        if is_pg:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                f"COUNT(DISTINCT {conversation_expr}) AS conversations_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN {conversation_expr} END) AS active_conversations, "
                f"COALESCE(COUNT(*)::float / NULLIF(COUNT(DISTINCT {conversation_expr}), 0), 0)::float AS avg_requests_per_conversation, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                f"{conversation_expr} AS conversation_id, "
                "COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens),0) AS completion_tokens, "
                "COALESCE(SUM(total_tokens),0) AS total_tokens, "
                "COALESCE(SUM(total_cost_usd),0)::float AS total_cost_usd, "
                "AVG(latency_ms)::float AS avg_latency_ms, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, "
                "MAX(ts) AS last_seen_at "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1 "
                "ORDER BY requests DESC, last_seen_at DESC, conversation_id ASC "
                "LIMIT 200"
            )
        else:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                f"COUNT(DISTINCT {conversation_expr}) AS conversations_total, "
                f"COUNT(DISTINCT CASE WHEN {_REACHABLE} THEN {conversation_expr} END) AS active_conversations, "
                f"CASE WHEN COUNT(DISTINCT {conversation_expr}) = 0 THEN 0.0 "
                f"ELSE (COUNT(*) * 1.0 / COUNT(DISTINCT {conversation_expr})) END AS avg_requests_per_conversation, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                f"{conversation_expr} AS conversation_id, "
                "COUNT(*) AS requests, "
                "IFNULL(SUM(prompt_tokens),0) AS prompt_tokens, "
                "IFNULL(SUM(completion_tokens),0) AS completion_tokens, "
                "IFNULL(SUM(total_tokens),0) AS total_tokens, "
                "IFNULL(SUM(total_cost_usd),0.0) AS total_cost_usd, "
                "AVG(latency_ms) AS avg_latency_ms, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS errors, "
                f"{_SUCCESS_COUNT}, "
                "MAX(ts) AS last_seen_at "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "GROUP BY 1 "
                "ORDER BY requests DESC, last_seen_at DESC, conversation_id ASC "
                "LIMIT 200"
            )

        summary_rows = await _fetch_rows(db, summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None

        item_rows = await _fetch_rows(db, items_sql, params)
        items: list[RouterAnalyticsConversationRow] = []
        for row in item_rows:
            requests = _as_int(_row_value(row, "requests", 1, 0))
            successes = _as_int(_row_value(row, "successes", 8, 0))
            success_rate_pct = (float(successes) / float(requests) * 100.0) if requests > 0 else None
            last_seen_raw = _row_value(row, "last_seen_at", 9, None)
            last_seen_at = (
                _coerce_utc_datetime(last_seen_raw, fallback=window_end)
                if last_seen_raw is not None
                else None
            )
            items.append(
                RouterAnalyticsConversationRow(
                    conversation_id=_as_text(_row_value(row, "conversation_id", 0, "unknown")),
                    requests=requests,
                    prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 2, 0)),
                    completion_tokens=_as_int(_row_value(row, "completion_tokens", 3, 0)),
                    total_tokens=_as_int(_row_value(row, "total_tokens", 4, 0)),
                    total_cost_usd=float(_as_float(_row_value(row, "total_cost_usd", 5, 0.0), 0.0) or 0.0),
                    avg_latency_ms=_as_float(_row_value(row, "avg_latency_ms", 6, None), None),
                    errors=_as_int(_row_value(row, "errors", 7, 0)),
                    success_rate_pct=success_rate_pct,
                    last_seen_at=last_seen_at,
                )
            )

        return RouterAnalyticsConversationsResponse(
            summary=RouterAnalyticsConversationsSummary(
                conversations_total=_as_int(_row_value(summary_row, "conversations_total", 0, 0)),
                active_conversations=_as_int(_row_value(summary_row, "active_conversations", 1, 0)),
                avg_requests_per_conversation=_as_float(
                    _row_value(summary_row, "avg_requests_per_conversation", 2, 0.0),
                    0.0,
                ),
                error_requests=_as_int(_row_value(summary_row, "error_requests", 3, 0)),
            ),
            items=items,
            generated_at=generated_at,
            data_window=data_window,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics conversations payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics conversations") from None


async def get_router_analytics_log(
    *,
    principal: AuthPrincipal,
    db: Any,
    range_value: RouterAnalyticsRange,
    org_id: int | None,
    provider: str | None,
    model: str | None,
    token_id: int | None,
    granularity: RouterAnalyticsGranularity | None,
) -> RouterAnalyticsLogResponse:
    _ = granularity  # reserved for future bucketing variants
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        window_start, window_end = _resolve_window(range_value)
        data_window = _build_status_data_window(range_value=range_value, start=window_start, end=window_end)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsLogResponse(
                summary=RouterAnalyticsLogSummary(),
                items=[],
                generated_at=generated_at,
                data_window=data_window,
            )

        is_pg = _is_postgres_connection(db)
        join_clause, where_clause, params = _build_usage_where_clause(
            is_pg=is_pg,
            start=window_start,
            end=window_end,
            provider=provider,
            model=model,
            token_id=token_id,
            org_ids=org_ids,
        )

        if is_pg:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests_total, "
                "COALESCE(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests, "
                "COALESCE(SUM(CASE WHEN COALESCE(estimated::int, 0) = 1 THEN 1 ELSE 0 END),0) AS estimated_requests, "
                "COUNT(DISTINCT NULLIF(TRIM(request_id), '')) AS request_ids_total "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "ts, request_id, "
                "COALESCE(NULLIF(TRIM(conversation_id), ''), 'unknown') AS conversation_id, "
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COALESCE(NULLIF(TRIM(token_name), ''), 'unknown') AS token_name, "
                "COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown') AS endpoint, "
                "COALESCE(NULLIF(TRIM(operation), ''), 'unknown') AS operation, "
                "status, latency_ms, "
                "COALESCE(prompt_tokens,0) AS prompt_tokens, "
                "COALESCE(completion_tokens,0) AS completion_tokens, "
                "COALESCE(total_tokens,0) AS total_tokens, "
                "COALESCE(total_cost_usd,0)::float AS total_cost_usd, "
                "COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown') AS remote_ip, "
                "COALESCE(NULLIF(TRIM(user_agent), ''), 'unknown') AS user_agent, "
                "COALESCE(estimated::int, 0) AS estimated "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "ORDER BY ts DESC, id DESC "
                "LIMIT 200"
            )
        else:
            summary_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "COUNT(*) AS requests_total, "
                "IFNULL(SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END),0) AS error_requests, "
                "IFNULL(SUM(CASE WHEN IFNULL(estimated,0) = 1 THEN 1 ELSE 0 END),0) AS estimated_requests, "
                "COUNT(DISTINCT NULLIF(TRIM(request_id), '')) AS request_ids_total "
                f"FROM llm_usage_log{join_clause}{where_clause}"
            )
            items_sql = (  # nosec B608
                "SELECT "  # nosec B608
                "ts, request_id, "
                "COALESCE(NULLIF(TRIM(conversation_id), ''), 'unknown') AS conversation_id, "
                "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                "COALESCE(NULLIF(TRIM(token_name), ''), 'unknown') AS token_name, "
                "COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown') AS endpoint, "
                "COALESCE(NULLIF(TRIM(operation), ''), 'unknown') AS operation, "
                "status, latency_ms, "
                "IFNULL(prompt_tokens,0) AS prompt_tokens, "
                "IFNULL(completion_tokens,0) AS completion_tokens, "
                "IFNULL(total_tokens,0) AS total_tokens, "
                "IFNULL(total_cost_usd,0.0) AS total_cost_usd, "
                "COALESCE(NULLIF(TRIM(remote_ip), ''), 'unknown') AS remote_ip, "
                "COALESCE(NULLIF(TRIM(user_agent), ''), 'unknown') AS user_agent, "
                "IFNULL(estimated,0) AS estimated "
                f"FROM llm_usage_log{join_clause}{where_clause} "
                "ORDER BY datetime(ts) DESC, id DESC "
                "LIMIT 200"
            )

        summary_rows = await _fetch_rows(db, summary_sql, params)
        summary_row = summary_rows[0] if summary_rows else None

        partial = False
        warnings: list[str] = []
        try:
            item_rows = await _fetch_rows(db, items_sql, params)
        except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS as exc:
            # Backward-compatible fallback for pre-054 schemas missing router dimension columns.
            logger.debug("Router analytics log items fallback due to legacy schema query error: {}", exc)
            partial = True
            warnings.append("legacy_llm_usage_log_schema_missing_router_dimensions")
            if is_pg:
                fallback_items_sql = (  # nosec B608
                    "SELECT "  # nosec B608
                    "ts, request_id, "
                    "'unknown' AS conversation_id, "
                    "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                    "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                    "'unknown' AS token_name, "
                    "COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown') AS endpoint, "
                    "COALESCE(NULLIF(TRIM(operation), ''), 'unknown') AS operation, "
                    "status, latency_ms, "
                    "COALESCE(prompt_tokens,0) AS prompt_tokens, "
                    "COALESCE(completion_tokens,0) AS completion_tokens, "
                    "COALESCE(total_tokens,0) AS total_tokens, "
                    "COALESCE(total_cost_usd,0)::float AS total_cost_usd, "
                    "'unknown' AS remote_ip, "
                    "'unknown' AS user_agent, "
                    "COALESCE(estimated::int, 0) AS estimated "
                    f"FROM llm_usage_log{join_clause}{where_clause} "
                    "ORDER BY ts DESC, id DESC "
                    "LIMIT 200"
                )
            else:
                fallback_items_sql = (  # nosec B608
                    "SELECT "  # nosec B608
                    "ts, request_id, "
                    "'unknown' AS conversation_id, "
                    "COALESCE(NULLIF(TRIM(provider), ''), 'unknown') AS provider, "
                    "COALESCE(NULLIF(TRIM(model), ''), 'unknown') AS model, "
                    "'unknown' AS token_name, "
                    "COALESCE(NULLIF(TRIM(endpoint), ''), 'unknown') AS endpoint, "
                    "COALESCE(NULLIF(TRIM(operation), ''), 'unknown') AS operation, "
                    "status, latency_ms, "
                    "IFNULL(prompt_tokens,0) AS prompt_tokens, "
                    "IFNULL(completion_tokens,0) AS completion_tokens, "
                    "IFNULL(total_tokens,0) AS total_tokens, "
                    "IFNULL(total_cost_usd,0.0) AS total_cost_usd, "
                    "'unknown' AS remote_ip, "
                    "'unknown' AS user_agent, "
                    "IFNULL(estimated,0) AS estimated "
                    f"FROM llm_usage_log{join_clause}{where_clause} "
                    "ORDER BY datetime(ts) DESC, id DESC "
                    "LIMIT 200"
                )
            item_rows = await _fetch_rows(db, fallback_items_sql, params)

        items: list[RouterAnalyticsLogRow] = []
        for row in item_rows:
            status_code = _row_value(row, "status", 8, None)
            status_value = _as_int(status_code, 0) if status_code is not None else None
            estimated = _as_bool(_row_value(row, "estimated", 16, False), False)
            ts_raw = _row_value(row, "ts", 0, window_end)
            ts_value = _coerce_utc_datetime(ts_raw, fallback=window_end)
            items.append(
                RouterAnalyticsLogRow(
                    ts=ts_value,
                    request_id=_row_value(row, "request_id", 1, None),
                    conversation_id=_as_text(_row_value(row, "conversation_id", 2, "unknown")),
                    provider=_as_text(_row_value(row, "provider", 3, "unknown")),
                    model=_as_text(_row_value(row, "model", 4, "unknown")),
                    token_name=_as_text(_row_value(row, "token_name", 5, "unknown")),
                    endpoint=_as_text(_row_value(row, "endpoint", 6, "unknown")),
                    operation=_as_text(_row_value(row, "operation", 7, "unknown")),
                    status=status_value,
                    latency_ms=_as_float(_row_value(row, "latency_ms", 9, None), None),
                    prompt_tokens=_as_int(_row_value(row, "prompt_tokens", 10, 0)),
                    completion_tokens=_as_int(_row_value(row, "completion_tokens", 11, 0)),
                    total_tokens=_as_int(_row_value(row, "total_tokens", 12, 0)),
                    total_cost_usd=float(_as_float(_row_value(row, "total_cost_usd", 13, 0.0), 0.0) or 0.0),
                    remote_ip=_as_text(_row_value(row, "remote_ip", 14, "unknown")),
                    user_agent=_as_text(_row_value(row, "user_agent", 15, "unknown")),
                    estimated=estimated,
                    error=bool(status_value is not None and status_value >= 400),
                )
            )

        return RouterAnalyticsLogResponse(
            summary=RouterAnalyticsLogSummary(
                requests_total=_as_int(_row_value(summary_row, "requests_total", 0, 0)),
                error_requests=_as_int(_row_value(summary_row, "error_requests", 1, 0)),
                estimated_requests=_as_int(_row_value(summary_row, "estimated_requests", 2, 0)),
                request_ids_total=_as_int(_row_value(summary_row, "request_ids_total", 3, 0)),
            ),
            items=items,
            generated_at=generated_at,
            data_window=data_window,
            partial=partial,
            warnings=warnings or None,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics log payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics log") from None


async def _fetch_distinct_dimension_values(
    *,
    db: Any,
    is_pg: bool,
    dimension_expr: str,
    join_clause: str,
    where_clause: str,
    params: list[Any],
) -> list[str]:
    if is_pg:
        limit_placeholder = f"${len(params) + 1}"
        sql = (
            f"SELECT DISTINCT {dimension_expr} AS value "  # nosec B608
            f"FROM llm_usage_log{join_clause}{where_clause} "
            "ORDER BY value ASC "
            f"LIMIT {limit_placeholder}"
        )
    else:
        sql = (
            f"SELECT DISTINCT {dimension_expr} AS value "  # nosec B608
            f"FROM llm_usage_log{join_clause}{where_clause} "
            "ORDER BY value ASC LIMIT ?"
        )

    rows = await _fetch_rows(db, sql, [*params, 500])
    values: list[str] = []
    for row in rows:
        values.append(_as_text(_row_value(row, "value", 0, "unknown")))
    return values


async def _fetch_meta_token_options(
    *,
    db: Any,
    is_pg: bool,
    where_clause: str,
    params: list[Any],
) -> list[RouterAnalyticsMetaOption]:
    token_where_clause = (
        f"{where_clause} AND llm_usage_log.key_id IS NOT NULL"
        if where_clause
        else " WHERE llm_usage_log.key_id IS NOT NULL"
    )

    try:
        if is_pg:
            limit_placeholder = f"${len(params) + 1}"
            sql = (
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "COALESCE(NULLIF(TRIM(MAX(llm_usage_log.token_name)), ''), NULLIF(TRIM(MAX(ak.name)), ''), 'key-' || llm_usage_log.key_id::text) AS label "
                "FROM llm_usage_log LEFT JOIN api_keys ak ON ak.id = llm_usage_log.key_id "
                f"{token_where_clause} "
                "GROUP BY llm_usage_log.key_id "
                "ORDER BY label ASC, llm_usage_log.key_id ASC "
                f"LIMIT {limit_placeholder}"
            )
        else:
            sql = (
                "SELECT llm_usage_log.key_id AS key_id, "  # nosec B608
                "COALESCE(NULLIF(TRIM(MAX(llm_usage_log.token_name)), ''), NULLIF(TRIM(MAX(ak.name)), ''), 'key-' || CAST(llm_usage_log.key_id AS TEXT)) AS label "
                "FROM llm_usage_log LEFT JOIN api_keys ak ON ak.id = llm_usage_log.key_id "
                f"{token_where_clause} "
                "GROUP BY llm_usage_log.key_id "
                "ORDER BY label ASC, llm_usage_log.key_id ASC LIMIT ?"
            )

        rows = await _fetch_rows(db, sql, [*params, 500])
        options: list[RouterAnalyticsMetaOption] = []
        for row in rows:
            key_id = _as_int(_row_value(row, "key_id", 0, 0))
            if key_id <= 0:
                continue
            label = _as_text(_row_value(row, "label", 1, f"key-{key_id}"), f"key-{key_id}")
            options.append(RouterAnalyticsMetaOption(value=str(key_id), label=label, key_id=key_id))
        return options
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Router analytics meta token names fallback due to query error: {}", exc)

    if is_pg:
        limit_placeholder = f"${len(params) + 1}"
        fallback_sql = (
            "SELECT DISTINCT llm_usage_log.key_id AS key_id "  # nosec B608
            f"FROM llm_usage_log{token_where_clause} "
            "ORDER BY llm_usage_log.key_id ASC "
            f"LIMIT {limit_placeholder}"
        )
    else:
        fallback_sql = (
            "SELECT DISTINCT llm_usage_log.key_id AS key_id "  # nosec B608
            f"FROM llm_usage_log{token_where_clause} "
            "ORDER BY llm_usage_log.key_id ASC LIMIT ?"
        )

    rows = await _fetch_rows(db, fallback_sql, [*params, 500])
    options: list[RouterAnalyticsMetaOption] = []
    for row in rows:
        key_id = _as_int(_row_value(row, "key_id", 0, 0))
        if key_id <= 0:
            continue
        label = f"key-{key_id}"
        options.append(RouterAnalyticsMetaOption(value=str(key_id), label=label, key_id=key_id))
    return options


async def get_router_analytics_meta(
    *,
    principal: AuthPrincipal,
    db: Any,
    org_id: int | None = None,
) -> RouterAnalyticsMetaResponse:
    try:
        org_ids = await _resolve_admin_org_scope(principal, org_id)
        generated_at = _utcnow()

        if org_ids is not None and len(org_ids) == 0:
            return RouterAnalyticsMetaResponse(generated_at=generated_at)

        is_pg = _is_postgres_connection(db)
        join_clause = ""
        params: list[Any] = []
        conditions: list[str] = []
        _append_org_scope_condition(
            is_pg=is_pg,
            org_ids=org_ids,
            conditions=conditions,
            params=params,
        )
        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""

        providers = await _fetch_distinct_dimension_values(
            db=db,
            is_pg=is_pg,
            dimension_expr="COALESCE(NULLIF(TRIM(provider), ''), 'unknown')",
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
        )
        models = await _fetch_distinct_dimension_values(
            db=db,
            is_pg=is_pg,
            dimension_expr="COALESCE(NULLIF(TRIM(model), ''), 'unknown')",
            join_clause=join_clause,
            where_clause=where_clause,
            params=params,
        )
        token_options = await _fetch_meta_token_options(
            db=db,
            is_pg=is_pg,
            where_clause=where_clause,
            params=params,
        )

        return RouterAnalyticsMetaResponse(
            providers=[RouterAnalyticsMetaOption(value=value, label=value) for value in providers],
            models=[RouterAnalyticsMetaOption(value=value, label=value) for value in models],
            tokens=token_options,
            generated_at=generated_at,
        )
    except _ADMIN_ROUTER_ANALYTICS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build router analytics meta payload")
        raise HTTPException(status_code=500, detail="Failed to load router analytics metadata") from None
