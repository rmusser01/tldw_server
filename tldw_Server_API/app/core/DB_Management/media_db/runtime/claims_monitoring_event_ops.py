"""Package-owned claims monitoring event helpers."""

from __future__ import annotations

import json
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS
_EVENT_ADVISORY_LOCK_PREFIX = "claims_monitoring_events:"
_PAYLOAD_SOURCE_EXPANSION_FACTOR = 6
_PAYLOAD_SOURCE_OVERHEAD_BYTES = 65_536


def _text_size_sql(column: str, *, postgresql: bool) -> str:
    if postgresql:
        return f"octet_length(COALESCE({column}, ''))"
    return f"length(CAST(COALESCE({column}, '') AS BLOB))"


def _bounded_source_budget(max_bytes: int) -> int:
    return (
        max_bytes * _PAYLOAD_SOURCE_EXPANSION_FACTOR
        + _PAYLOAD_SOURCE_OVERHEAD_BYTES
    )


_DEFAULT_FILTER_SOURCE_BYTES = _bounded_source_budget(10_485_760)


def _lock_postgres_event_owner(
    self,
    *,
    user_id: str,
    connection: Any,
    shared: bool,
) -> None:
    lock_sql = (
        "SELECT pg_advisory_xact_lock_shared(hashtextextended(?, 0))"
        if shared
        else "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))"
    )
    self.execute_query(
        lock_sql,
        (f"{_EVENT_ADVISORY_LOCK_PREFIX}{user_id}",),
        commit=False,
        connection=connection,
    )


def insert_claims_monitoring_event(
    self,
    *,
    user_id: str,
    event_type: str,
    severity: str | None = None,
    payload_json: str | None = None,
) -> dict[str, Any]:
    now = self._get_current_utc_timestamp_str()
    insert_sql = (
        "INSERT INTO claims_monitoring_events "
        "(user_id, event_type, severity, payload_json, created_at, delivered_at) "
        "VALUES (?, ?, ?, ?, ?, ?)"
    )
    if self.backend_type == BackendType.POSTGRESQL:
        insert_sql += " RETURNING id"
    if self.backend_type == BackendType.POSTGRESQL:
        with self.transaction() as conn:
            _lock_postgres_event_owner(
                self,
                user_id=str(user_id),
                connection=conn,
                shared=True,
            )
            cursor = self.execute_query(
                insert_sql,
                (
                    str(user_id),
                    str(event_type),
                    severity,
                    payload_json,
                    now,
                    None,
                ),
                commit=False,
                connection=conn,
            )
            row = cursor.fetchone()
            event_id = int(row["id"]) if row else 0
    else:
        cursor = self.execute_query(
            insert_sql,
            (
                str(user_id),
                str(event_type),
                severity,
                payload_json,
                now,
                None,
            ),
            commit=True,
        )
        event_id = int(getattr(cursor, "lastrowid", 0) or 0)
    return get_claims_monitoring_event(self, event_id) if event_id else {}


def get_claims_monitoring_event(self, event_id: int) -> dict[str, Any]:
    """Return one Claims monitoring event row by ID."""
    row = self.execute_query(
        "SELECT id, user_id, event_type, severity, payload_json, created_at, delivered_at "
        "FROM claims_monitoring_events WHERE id = ?",
        (int(event_id),),
    ).fetchone()
    return dict(row) if row else {}


def get_claims_monitoring_event_payload_bounded(
    self,
    *,
    user_id: str,
    event_id: int,
    max_bytes: int,
) -> dict[str, Any]:
    """Return one owner-scoped payload only when it fits the caller's byte budget."""
    if type(event_id) is not int or event_id <= 0:
        raise ValueError("event_id must be a positive integer")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    raw_size_sql = _text_size_sql(
        "payload_json",
        postgresql=self.backend_type == BackendType.POSTGRESQL,
    )
    # Six covers escaped Unicode contraction; the fixed allowance permits
    # ordinary formatting whitespace without allowing unbounded raw parsing.
    source_budget = _bounded_source_budget(max_bytes)
    row = self.execute_query(
        (
            "SELECT CASE WHEN "  # nosec B608
            + raw_size_sql
            + " <= ? THEN COALESCE(payload_json, '') ELSE NULL END AS payload_source, "
            + raw_size_sql
            + " AS payload_source_size_bytes FROM claims_monitoring_events "
            "WHERE id = ? AND user_id = ? LIMIT 1"
        ),
        (source_budget, event_id, str(user_id)),
    ).fetchone()
    if not row:
        return {}

    loaded = dict(row)
    raw_payload = loaded.get("payload_source")
    source_size = loaded.get("payload_source_size_bytes")
    if isinstance(source_size, bool) or not isinstance(source_size, int) or source_size < 0:
        raise ValueError("payload source size is invalid")
    if raw_payload is None:
        return {
            "payload_json": None,
            "payload_size_bytes": source_size,
        }
    if not isinstance(raw_payload, str):
        raise ValueError("payload source is invalid")

    try:
        payload = json.loads(raw_payload) if raw_payload else {}
    except (TypeError, ValueError, UnicodeError):
        payload = {}
    canonical_payload = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    canonical_size = len(canonical_payload.encode("utf-8"))
    return {
        "payload_json": canonical_payload if canonical_size <= max_bytes else None,
        "payload_size_bytes": canonical_size,
    }


def get_claims_monitoring_event_export_data_bounded(
    self,
    *,
    user_id: str,
    event_id: int,
    max_bytes: int,
) -> dict[str, Any]:
    """Load selected export text only within a constant-factor source bound."""
    if type(event_id) is not int or event_id <= 0:
        raise ValueError("event_id must be a positive integer")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")

    postgresql = self.backend_type == BackendType.POSTGRESQL
    event_type_size_sql = _text_size_sql("event_type", postgresql=postgresql)
    severity_size_sql = _text_size_sql("severity", postgresql=postgresql)
    payload_size_sql = _text_size_sql("payload_json", postgresql=postgresql)
    source_size_sql = (
        f"({event_type_size_sql} + {severity_size_sql} + {payload_size_sql})"
    )
    source_budget = _bounded_source_budget(max_bytes)
    row = self.execute_query(
        (
            "SELECT CASE WHEN "  # nosec B608
            + source_size_sql
            + " <= ? THEN event_type ELSE NULL END AS event_type, CASE WHEN "
            + source_size_sql
            + " <= ? THEN severity ELSE NULL END AS severity, CASE WHEN "
            + source_size_sql
            + " <= ? THEN COALESCE(payload_json, '') ELSE NULL END AS payload_source, "
            + source_size_sql
            + " AS export_source_size_bytes FROM claims_monitoring_events "
            "WHERE id = ? AND user_id = ? LIMIT 1"
        ),
        (source_budget, source_budget, source_budget, event_id, str(user_id)),
    ).fetchone()
    if not row:
        return {}

    loaded = dict(row)
    source_size = loaded.get("export_source_size_bytes")
    if isinstance(source_size, bool) or not isinstance(source_size, int) or source_size < 0:
        raise ValueError("export source size is invalid")
    event_type = loaded.get("event_type")
    severity = loaded.get("severity")
    raw_payload = loaded.get("payload_source")
    if source_size > source_budget:
        return {
            "event_type": None,
            "severity": None,
            "payload_json": None,
            "export_data_size_bytes": source_size,
        }
    if not isinstance(event_type, str):
        raise ValueError("event type is invalid")
    if severity is not None and not isinstance(severity, str):
        raise ValueError("severity is invalid")
    if not isinstance(raw_payload, str):
        raise ValueError("payload source is invalid")

    try:
        payload = json.loads(raw_payload) if raw_payload else {}
    except (TypeError, ValueError, UnicodeError):
        payload = {}
    canonical_payload = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    canonical_size = len(event_type.encode("utf-8"))
    if severity is not None:
        canonical_size += len(severity.encode("utf-8"))
    canonical_size += len(canonical_payload.encode("utf-8"))
    fits = canonical_size <= max_bytes
    return {
        "event_type": event_type if fits else None,
        "severity": severity if fits else None,
        "payload_json": canonical_payload if fits else None,
        "export_data_size_bytes": canonical_size,
    }


def get_claims_monitoring_event_high_water(self, *, user_id: str) -> int:
    """Return the owner's greatest persisted monitoring-event ID, or zero."""
    if self.backend_type == BackendType.POSTGRESQL:
        with self.transaction() as conn:
            _lock_postgres_event_owner(
                self,
                user_id=str(user_id),
                connection=conn,
                shared=False,
            )
            row = self.execute_query(
                "SELECT COALESCE(MAX(id), 0) AS event_id "
                "FROM claims_monitoring_events WHERE user_id = ?",
                (str(user_id),),
                commit=False,
                connection=conn,
            ).fetchone()
    else:
        row = self.execute_query(
            "SELECT COALESCE(MAX(id), 0) AS event_id "
            "FROM claims_monitoring_events WHERE user_id = ?",
            (str(user_id),),
        ).fetchone()
    if not row:
        return 0
    try:
        return max(int(row["event_id"] or 0), 0)
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        try:
            return max(int(row[0] or 0), 0)
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            return 0


def list_claims_monitoring_events(
    self,
    *,
    user_id: str,
    event_type: str | None = None,
    severity: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> list[dict[str, Any]]:
    conditions: list[str] = ["user_id = ?"]
    params: list[Any] = [str(user_id)]
    if event_type:
        conditions.append("event_type = ?")
        params.append(str(event_type))
    if severity:
        conditions.append("severity = ?")
        params.append(str(severity))
    if start_time:
        conditions.append("created_at >= ?")
        params.append(str(start_time))
    if end_time:
        conditions.append("created_at <= ?")
        params.append(str(end_time))
    where_clause = " AND ".join(conditions)
    rows = self.execute_query(
        (
            "SELECT id, user_id, event_type, severity, payload_json, created_at, delivered_at "  # nosec B608
            "FROM claims_monitoring_events WHERE "
            + where_clause
            + " ORDER BY created_at ASC"
        ),
        tuple(params),
    ).fetchall()
    return [dict(row) for row in rows]


def _claims_monitoring_metadata_query(
    self,
    *,
    user_id: str,
    event_type: str | None = None,
    severity: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    max_event_id: int | None = None,
    max_filter_source_bytes: int = _DEFAULT_FILTER_SOURCE_BYTES,
) -> tuple[str, list[Any]]:
    """Build the shared narrow, owner-scoped projections and typed filters."""
    conditions: list[str] = ["user_id = ?"]
    params: list[Any] = [str(user_id)]
    select_params: list[Any] = []
    payload_filter_conditions: list[str] = []
    payload_filter_params: list[Any] = []
    if event_type is not None:
        conditions.append("event_type = ?")
        params.append(str(event_type))
    if severity is not None:
        conditions.append("severity = ?")
        params.append(str(severity))
    if provider is not None:
        if self.backend_type == BackendType.POSTGRESQL:
            payload_filter_conditions.append(
                "CASE WHEN json_typeof(tldw_claims_safe_json(payload_json) -> 'provider') = 'string' "
                "THEN tldw_claims_safe_json(payload_json) ->> 'provider' END = ?"
            )
        else:
            payload_filter_conditions.append(
                "CASE WHEN json_valid(payload_json) THEN "
                "CASE WHEN json_type(payload_json, '$.provider') = 'text' "
                "THEN json_extract(payload_json, '$.provider') END END = ?"
            )
        payload_filter_params.append(str(provider))
    if model is not None:
        if self.backend_type == BackendType.POSTGRESQL:
            payload_filter_conditions.append(
                "CASE WHEN json_typeof(tldw_claims_safe_json(payload_json) -> 'model') = 'string' "
                "THEN tldw_claims_safe_json(payload_json) ->> 'model' END = ?"
            )
        else:
            payload_filter_conditions.append(
                "CASE WHEN json_valid(payload_json) THEN "
                "CASE WHEN json_type(payload_json, '$.model') = 'text' "
                "THEN json_extract(payload_json, '$.model') END END = ?"
            )
        payload_filter_params.append(str(model))
    select_columns = "id, user_id, created_at"
    if payload_filter_conditions:
        if (
            isinstance(max_filter_source_bytes, bool)
            or not isinstance(max_filter_source_bytes, int)
            or max_filter_source_bytes <= 0
        ):
            raise ValueError("max_filter_source_bytes must be a positive integer")
        raw_size_sql = _text_size_sql(
            "payload_json",
            postgresql=self.backend_type == BackendType.POSTGRESQL,
        )
        select_columns += (
            ", CASE WHEN "
            + raw_size_sql
            + " > ? THEN 1 ELSE 0 END AS filter_payload_oversized"
        )
        select_params.append(max_filter_source_bytes)
        conditions.append(
            "CASE WHEN "
            + raw_size_sql
            + " > ? THEN 1 ELSE CASE WHEN "
            + " AND ".join(payload_filter_conditions)
            + " THEN 1 ELSE 0 END END = 1"
        )
        params.extend([max_filter_source_bytes, *payload_filter_params])
    if start_time:
        conditions.append("created_at >= ?")
        params.append(str(start_time))
    if end_time:
        conditions.append("created_at <= ?")
        params.append(str(end_time))
    if max_event_id is not None:
        if isinstance(max_event_id, bool) or not isinstance(max_event_id, int) or max_event_id < 0:
            raise ValueError("max_event_id must be a non-negative integer")
        conditions.append("id <= ?")
        params.append(max_event_id)

    query = (
        "SELECT "  # nosec B608
        + select_columns
        + " FROM claims_monitoring_events WHERE "
        + " AND ".join(conditions)
    )
    return query, select_params + params


def count_claims_monitoring_export_candidates(
    self, *, prefix_limit: int | None = None, **filters: Any,
) -> dict[str, int]:
    """Count a full JSON result or check only the skipped CSV prefix for oversize sources."""
    query, params = _claims_monitoring_metadata_query(self, **filters)
    if prefix_limit is not None:
        if type(prefix_limit) is not int or prefix_limit < 0:
            raise ValueError("prefix_limit must be a non-negative integer")
        query += " ORDER BY created_at ASC, id ASC LIMIT ?"
        params.append(min(prefix_limit, 2**63 - 1))
    filtered_payload = filters.get("provider") is not None or filters.get("model") is not None
    oversized = "COALESCE(MAX(filter_payload_oversized), 0)" if filtered_payload else "0"
    # Both SQL expressions consist of local fragments. Request values remain bound in params.
    aggregate = (
        "SELECT COUNT(*) AS total, "  # nosec B608
        + oversized
        + " AS filter_payload_oversized FROM (" + query + ") AS candidates"
    )
    return dict(self.execute_query(aggregate, tuple(params)).fetchone())


def list_claims_monitoring_events_page(
    self,
    *,
    user_id: str,
    event_type: str | None = None,
    severity: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    after_created_at: Any = None,
    after_id: int | None = None,
    max_event_id: int | None = None,
    max_filter_source_bytes: int = _DEFAULT_FILTER_SOURCE_BYTES,
    limit: int = 1000,
    offset: int = 0,
) -> list[dict[str, Any]]:
    if (after_created_at is None) != (after_id is None):
        raise ValueError("after_created_at and after_id must be provided together")
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 1000
    limit = max(1, min(1000, limit))

    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    query, params = _claims_monitoring_metadata_query(
        self, user_id=user_id, event_type=event_type, severity=severity, provider=provider,
        model=model, start_time=start_time, end_time=end_time, max_event_id=max_event_id,
        max_filter_source_bytes=max_filter_source_bytes,
    )
    if after_created_at is not None and after_id is not None:
        query += " AND (created_at > ? OR (created_at = ? AND id > ?))"
        params.extend([after_created_at, after_created_at, int(after_id)])
    query += " ORDER BY created_at ASC, id ASC LIMIT ?"
    params.append(limit)
    if offset:
        query += " OFFSET ?"
        params.append(min(offset, 2**63 - 1))
    rows = self.execute_query(query, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def list_undelivered_claims_monitoring_events(
    self,
    *,
    user_id: str,
    event_type: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 500
    limit = max(1, min(5000, limit))
    conditions: list[str] = ["user_id = ?", "delivered_at IS NULL"]
    params: list[Any] = [str(user_id)]
    if event_type:
        conditions.append("event_type = ?")
        params.append(str(event_type))
    sql = (
        "SELECT id, user_id, event_type, severity, payload_json, created_at, delivered_at "  # nosec B608
        "FROM claims_monitoring_events WHERE "
        + " AND ".join(conditions)
        + " ORDER BY created_at ASC LIMIT ?"
    )
    params.append(limit)
    rows = self.execute_query(sql, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def mark_claims_monitoring_events_delivered(self, ids: list[int]) -> int:
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    now = self._get_current_utc_timestamp_str()
    sql = (
        f"UPDATE claims_monitoring_events SET delivered_at = ? "  # nosec B608
        f"WHERE delivered_at IS NULL AND id IN ({placeholders})"
    )
    params: list[Any] = [str(now)]
    params.extend([int(i) for i in ids])
    cursor = self.execute_query(sql, tuple(params), commit=True)
    try:
        return int(getattr(cursor, "rowcount", 0) or 0)
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        return 0


def has_successful_claims_monitoring_event_delivery(
    self,
    *,
    user_id: str,
    event_id: int,
    alert_id: int,
    channel: str,
    limit: int = 1000,
) -> bool:
    """Check whether a monitoring event already has a successful delivery."""
    try:
        event_id = int(event_id)
        alert_id = int(alert_id)
        limit = int(limit)
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        return False
    if event_id <= 0 or alert_id <= 0:
        return False
    limit = max(1, min(5000, limit))
    rows = self.execute_query(
        (
            "SELECT payload_json FROM claims_monitoring_events "
            "WHERE user_id = ? AND event_type = ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?"
        ),
        (str(user_id), "webhook_delivery", limit),
    ).fetchall()
    wanted_channel = str(channel)
    for row in rows:
        try:
            raw_payload = row["payload_json"]
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            try:
                raw_payload = row[0]
            except _MEDIA_NONCRITICAL_EXCEPTIONS:
                continue
        try:
            payload = json.loads(str(raw_payload or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        try:
            if (
                str(payload.get("status")) == "success"
                and int(payload.get("event_id") or 0) == event_id
                and int(payload.get("alert_id") or 0) == alert_id
                and str(payload.get("channel") or "") == wanted_channel
            ):
                return True
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            continue
    return False


def get_latest_claims_monitoring_event_delivery(
    self,
    *,
    user_id: str,
    event_type: str | None = None,
) -> str | None:
    conditions: list[str] = ["user_id = ?", "delivered_at IS NOT NULL"]
    params: list[Any] = [str(user_id)]
    if event_type:
        conditions.append("event_type = ?")
        params.append(str(event_type))
    sql = (
        "SELECT MAX(delivered_at) AS delivered_at "  # nosec B608
        "FROM claims_monitoring_events WHERE "
        + " AND ".join(conditions)
    )
    row = self.execute_query(sql, tuple(params)).fetchone()
    if not row:
        return None
    try:
        return row.get("delivered_at")
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        try:
            return row[0]
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            return None
