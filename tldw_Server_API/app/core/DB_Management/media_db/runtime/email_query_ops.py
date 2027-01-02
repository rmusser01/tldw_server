"""Package-owned email read/query helpers."""

from __future__ import annotations

import json
import re
import shlex
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import InputError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.keywords_repository import KeywordsRepository
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_search_cursor import (
    decode_email_cursor,
    email_cursor_scope,
    encode_email_cursor,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.Metrics.metrics_logger import log_counter, log_histogram

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS
_EMAIL_WINDOW_RE = re.compile(r"(\d+)([smhdwy])")


def _coerce_email_metric_label(value: Any, *, default: str = "unknown") -> str:
    raw = str(value or "").strip().lower()
    return raw or default


def _emit_email_metric_counter(
    metric_name: str,
    *,
    labels: dict[str, Any] | None = None,
) -> None:
    with suppress(_MEDIA_NONCRITICAL_EXCEPTIONS):
        safe_labels = (
            {str(k): _coerce_email_metric_label(v, default="none") for k, v in labels.items()}
            if labels
            else None
        )
        log_counter(metric_name, labels=safe_labels)


def _emit_email_metric_histogram(
    metric_name: str,
    value: float,
    *,
    labels: dict[str, Any] | None = None,
) -> None:
    with suppress(_MEDIA_NONCRITICAL_EXCEPTIONS):
        safe_labels = (
            {str(k): _coerce_email_metric_label(v, default="none") for k, v in labels.items()}
            if labels
            else None
        )
        safe_value = max(0.0, float(value))
        log_histogram(metric_name, safe_value, labels=safe_labels)


def _parse_email_relative_window(value: str) -> timedelta | None:
    text = str(value or "").strip().lower()
    match = _EMAIL_WINDOW_RE.fullmatch(text)
    if not match:
        return None
    magnitude = int(match.group(1))
    unit = match.group(2)
    if magnitude <= 0:
        return None
    if unit == "s":
        return timedelta(seconds=magnitude)
    if unit == "m":
        return timedelta(minutes=magnitude)
    if unit == "h":
        return timedelta(hours=magnitude)
    if unit == "d":
        return timedelta(days=magnitude)
    if unit == "w":
        return timedelta(days=magnitude * 7)
    if unit == "y":
        return timedelta(days=magnitude * 365)
    return None


def _sqlite_fts_literal_term(value: str) -> str | None:
    """Return a safely quoted SQLite FTS5 literal term."""

    text = str(value or "").strip()
    if not text:
        return None
    escaped = text.replace('"', '""')
    return f'"{escaped}"'


def _parse_email_operator_query(
    self,
    query: str | None,
    *,
    as_of: datetime | None = None,
) -> list[list[dict[str, Any]]]:
    cleaned = str(query or "").strip()
    if not cleaned:
        return [[]]
    if "(" in cleaned or ")" in cleaned:
        raise InputError("Parentheses are not supported in email query v1.")  # noqa: TRY003
    try:
        tokens = shlex.split(cleaned)
    except ValueError as exc:
        raise InputError(f"Invalid email query syntax: {exc}") from exc  # noqa: TRY003
    if not tokens:
        return [[]]

    groups: list[list[dict[str, Any]]] = [[]]
    for token in tokens:
        raw_token = str(token or "").strip()
        if not raw_token:
            continue
        if raw_token.upper() == "OR":
            if not groups[-1]:
                raise InputError("Invalid email query: OR requires terms on both sides.")  # noqa: TRY003
            groups.append([])
            continue

        negated = raw_token.startswith("-")
        core = raw_token[1:] if negated else raw_token
        if not core:
            raise InputError("Invalid email query: empty negated token.")  # noqa: TRY003

        term: dict[str, Any] = {"kind": "text", "value": core, "negated": negated}
        field_name = ""
        field_value = ""
        if ":" in core:
            field_name, field_value = core.split(":", 1)
            field_name = field_name.strip().lower()
            field_value = field_value.strip()

        if field_name in {"from", "to", "cc", "bcc"} and field_value:
            term = {
                "kind": "participant",
                "role": field_name,
                "value": field_value,
                "negated": negated,
            }
        elif field_name == "subject" and field_value:
            term = {"kind": "subject", "value": field_value, "negated": negated}
        elif field_name == "label" and field_value:
            term = {"kind": "label", "value": field_value, "negated": negated}
        elif field_name == "has" and field_value.lower() == "attachment":
            term = {"kind": "has_attachment", "value": True, "negated": negated}
        elif field_name in {"before", "after"} and field_value:
            try:
                parsed_date = datetime.strptime(field_value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError as exc:
                raise InputError(
                    f"Invalid {field_name}: expected YYYY-MM-DD."
                ) from exc  # noqa: TRY003
            term = {
                "kind": field_name,
                "value": parsed_date.isoformat(),
                "negated": negated,
            }
        elif field_name in {"older_than", "newer_than"} and field_value:
            try:
                delta = _parse_email_relative_window(field_value)
                threshold = (
                    ((as_of or datetime.now(timezone.utc)) - delta).isoformat()
                    if delta is not None else None
                )
            except (ValueError, OverflowError) as exc:
                raise InputError("Email relative date is outside the supported range.") from exc
            if delta is None:
                raise InputError(
                    f"Invalid {field_name}: expected patterns like 7d, 12h, 30m."
                )  # noqa: TRY003
            term = {
                "kind": field_name,
                "value": threshold,
                "negated": negated,
            }
        elif field_name and not field_value:
            raise InputError(f"Invalid email query token '{raw_token}'.")  # noqa: TRY003

        groups[-1].append(term)

    if not groups or not groups[-1]:
        raise InputError("Invalid email query: dangling OR without trailing term.")  # noqa: TRY003
    return groups


def _email_like_clause(self, column_sql: str) -> str:
    return (
        f"{column_sql} ILIKE ?"
        if self.backend_type == BackendType.POSTGRESQL
        else f"{column_sql} LIKE ? COLLATE NOCASE"
    )


def _email_visibility_clause(backend_type: BackendType, *, include_deleted: bool) -> str:
    """Scope email reads to one tenant and, by default, active Media rows."""
    tenant = "em.tenant_id = ?"
    if include_deleted:
        return tenant
    false_sql = "FALSE" if backend_type == BackendType.POSTGRESQL else "0"
    return (
        f"{tenant} AND COALESCE(m.deleted, {false_sql}) = {false_sql} "
        f"AND COALESCE(m.is_trash, {false_sql}) = {false_sql}"
    )


def _media_search_predicates(
    db: Any,
    tenant: str,
    include_deleted: bool,
    date_range: Mapping[str, datetime | str | None] | None,
    required: list[str] | None,
    excluded: list[str] | None,
) -> tuple[list[str], list[Any]]:
    """Apply media filters independently of the email query's OR groups."""
    clauses = [_email_visibility_clause(db.backend_type, include_deleted=include_deleted)]
    params: list[Any] = [tenant]
    if date_range:
        if not isinstance(date_range, Mapping):
            raise ValueError("date_range must be a mapping")
        unknown_keys = set(date_range.keys()) - {"start_date", "end_date"}
        if unknown_keys:
            raise ValueError(f"Unsupported date_range keys: {sorted(unknown_keys)}")
        for key, predicate in (("start_date", "m.ingestion_date >= ?"), ("end_date", "m.ingestion_date <= ?")):
            if key not in date_range:
                continue
            raw_bound = date_range[key]
            if raw_bound is None:
                continue
            if isinstance(raw_bound, datetime):
                bound_str = raw_bound.isoformat()
            elif isinstance(raw_bound, str) and raw_bound.strip():
                candidate = raw_bound.strip()
                iso_candidate = f"{candidate[:-1]}+00:00" if candidate.endswith(("Z", "z")) else candidate
                try:
                    datetime.fromisoformat(iso_candidate)
                except ValueError as exc:
                    raise ValueError(f"date_range.{key} must be a datetime or ISO-8601 string") from exc
                bound_str = candidate
            else:
                raise ValueError(f"date_range.{key} must be a datetime or ISO-8601 string")
            clauses.append(predicate)
            params.append(bound_str)
    if required or excluded:
        filters, values = KeywordsRepository(db).filter_clauses(required, excluded)
        clauses.extend(filters)
        params.extend(values)
    return clauses, params


def _media_search_order(sort_by: str | None, cursor: str | None, backend: BackendType) -> str:
    """Keep native email ordering unless the media caller selects a supported sort."""
    if cursor is not None:
        return " ORDER BY em.internal_date DESC NULLS LAST, em.id DESC "
    if sort_by in (None, "", "relevance"):
        return " ORDER BY em.internal_date DESC, em.id DESC "
    if sort_by in ("title_asc", "title_desc"):
        title = "LOWER(m.title)" if backend == BackendType.POSTGRESQL else "m.title COLLATE NOCASE"
        direction = "ASC" if sort_by == "title_asc" else "DESC"
        return f" ORDER BY {title} {direction}, m.id {direction}, em.id {direction} "
    supported = {
        "date_desc": " ORDER BY m.ingestion_date DESC, m.last_modified DESC, m.id DESC, em.id DESC ",
        "date_asc": " ORDER BY m.ingestion_date ASC, m.last_modified ASC, m.id ASC, em.id ASC ",
        "last_modified_asc": " ORDER BY m.last_modified ASC, m.id ASC, em.id ASC ",
        "last_modified_desc": " ORDER BY m.last_modified DESC, m.id DESC, em.id DESC ",
    }
    if sort_by not in supported:
        raise ValueError(f"Unsupported sort_by value: {sort_by}")
    return supported[sort_by]


def _email_term_predicates(
    self: Any,
    term: dict[str, Any],
    resolved_tenant: str,
    parameter_index: int,
    postgres_label_patterns: dict[int, str],
    label_text_clause: str,
    direct_label_count: bool,
) -> tuple[str, str, list[Any]]:
    """Build matching page and count conditions, reserving PostgreSQL label array slots."""
    kind = str(term.get("kind") or "").strip().lower()
    value = term.get("value")
    negated = bool(term.get("negated"))
    part_sql = ""
    part_params: list[Any] = []

    if kind == "participant":
        role = str(term.get("role") or "").strip().lower()
        like_value = f"%{str(value or '').strip()}%"
        participant_display_expr = "COALESCE(ep.display_name, '')"
        participant_text_clause = (
            f"{_email_like_clause(self, 'ep.email_normalized')} "
            f"OR {_email_like_clause(self, participant_display_expr)}"
        )
        part_sql = (
            "em.id IN ("  # nosec B608
            "SELECT emp.email_message_id FROM email_participants ep "
            "JOIN email_message_participants emp ON emp.participant_id = ep.id "
            "WHERE ep.tenant_id = ? "
            "AND emp.role = ? "
            f"AND ({participant_text_clause})"
            ")"
        )
        part_params.extend([resolved_tenant, role, like_value, like_value])
    elif kind == "subject":
        like_value = f"%{str(value or '').strip()}%"
        part_sql = _email_like_clause(self, "COALESCE(em.subject, '')")
        part_params.append(like_value)
    elif kind == "label":
        like_value = f"%{str(value or '').strip()}%"
        if self.backend_type == BackendType.POSTGRESQL:
            # Resolve the small matching label set in the same
            # transaction below. A bound array lets PostgreSQL use
            # label-ID frequency statistics for broad labels.
            postgres_label_patterns[parameter_index] = like_value
            part_sql = (
                "EXISTS (SELECT 1 FROM email_message_labels eml "
                "WHERE eml.email_message_id = em.id "
                "AND eml.label_id = ANY(?))"
            )
            part_params.append([])
        else:
            part_sql = (
                "EXISTS ("  # nosec B608
                "SELECT 1 FROM email_message_labels eml "
                "WHERE eml.email_message_id = em.id "
                "AND eml.label_id IN (SELECT el.id FROM email_labels el "
                "WHERE el.tenant_id = ? "
                f"AND ({label_text_clause}))"
                ")"
            )
            part_params.extend([resolved_tenant, like_value, like_value])
    elif kind == "has_attachment":
        bool_true = True if self.backend_type == BackendType.POSTGRESQL else 1
        part_sql = (
            "(em.has_attachments = ? OR em.id IN ("
            "SELECT ea.email_message_id FROM email_attachments ea"
            "))"
        )
        part_params.append(bool_true)
    elif kind == "before":
        part_sql = "em.internal_date < ?"
        part_params.append(str(value))
    elif kind == "after":
        part_sql = "em.internal_date >= ?"
        part_params.append(str(value))
    elif kind == "older_than":
        part_sql = "em.internal_date < ?"
        part_params.append(str(value))
    elif kind == "newer_than":
        part_sql = "em.internal_date >= ?"
        part_params.append(str(value))
    else:
        text_value = str(value or "").strip()
        like_value = f"%{text_value}%"
        like_clauses = [
            _email_like_clause(self, "COALESCE(em.subject, '')"),
            _email_like_clause(self, "COALESCE(em.body_text, '')"),
            _email_like_clause(self, "COALESCE(em.from_text, '')"),
            _email_like_clause(self, "COALESCE(em.to_text, '')"),
            _email_like_clause(self, "COALESCE(em.cc_text, '')"),
            _email_like_clause(self, "COALESCE(em.bcc_text, '')"),
            _email_like_clause(self, "COALESCE(em.label_text, '')"),
        ]
        part_sql = "(" + " OR ".join(like_clauses) + ")"
        part_params.extend([like_value] * len(like_clauses))
        if self.backend_type == BackendType.SQLITE and text_value:
            fts_term = _sqlite_fts_literal_term(text_value)
            if fts_term:
                part_sql = (
                    "("  # nosec B608
                    "em.id IN (SELECT rowid FROM email_fts WHERE email_fts MATCH ?) "
                    f"OR {part_sql}"
                    ")"
                )
                part_params = [fts_term, *part_params]

    count_part_sql = part_sql
    if kind == "label" and direct_label_count:
        count_part_sql = f"el.tenant_id = ? AND ({label_text_clause})"
    elif kind == "label" and self.backend_type == BackendType.POSTGRESQL:
        # Count all matching IDs through the reverse label index;
        # the page keeps its lazy per-message membership check.
        count_part_sql = (
            "em.id IN (SELECT eml.email_message_id FROM email_message_labels eml "
            "WHERE eml.label_id = ANY(?))"
        )
    if negated:
        part_sql = f"NOT ({part_sql})"
        count_part_sql = f"NOT ({count_part_sql})"
    return part_sql, count_part_sql, part_params


def search_email_messages(
    self,
    *,
    query: str | None = None,
    tenant_id: str | None = None,
    include_deleted: bool = False,
    limit: int = 50,
    offset: int = 0,
    cursor: str | None = None,
    date_range: Mapping[str, datetime | str | None] | None = None,
    must_have_keywords: list[str] | None = None,
    must_not_have_keywords: list[str] | None = None,
    sort_by: str | None = None,
) -> tuple[list[dict[str, Any]], int] | tuple[list[dict[str, Any]], int, str | None]:
    """Search emails; omitted cursor returns (rows, total), otherwise adds next_cursor.

    An empty cursor starts keyset traversal. Cursors use descending date/ID order
    with missing dates last, and cannot be combined with a nonzero offset.
    """

    query_present = "true" if isinstance(query, str) and query.strip() else "false"
    include_deleted_label = "true" if include_deleted else "false"
    started_at = time.perf_counter()
    _emit_email_metric_counter(
        "email_native_search_requests_total",
        labels={
            "phase": "attempt",
            "query_present": query_present,
            "include_deleted": include_deleted_label,
        },
    )

    try:
        if cursor is not None and offset != 0:
            raise InputError("Email cursor pagination requires offset=0.")
        try:
            limit_int = max(1, min(500, int(limit)))
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            limit_int = 50
        try:
            offset_int = max(0, int(offset))
        except _MEDIA_NONCRITICAL_EXCEPTIONS:
            offset_int = 0

        resolved_tenant = self._resolve_email_tenant_id(tenant_id)
        scope = email_cursor_scope(resolved_tenant, query, include_deleted)
        as_of = datetime.now(timezone.utc)
        position = None
        if cursor is not None and cursor != "":
            as_of, date, message_id = decode_email_cursor(cursor, scope)
            position = (date, message_id)
        parsed_groups = _parse_email_operator_query(self, query, as_of=as_of)

        if cursor is not None and (date_range or must_have_keywords or must_not_have_keywords or sort_by):
            raise InputError("Email cursor pagination does not support media search filters.")
        where_clauses, where_params = _media_search_predicates(
            self, resolved_tenant, include_deleted, date_range, must_have_keywords, must_not_have_keywords,
        )
        predicate_params = len(where_params)

        label_text_clause = (
            f"{_email_like_clause(self, 'el.label_name')} "
            f"OR {_email_like_clause(self, 'el.label_key')}"
        )
        group_sql_clauses: list[str] = []
        count_group_sql_clauses: list[str] = []
        postgres_label_patterns: dict[int, str] = {}
        direct_label_count = (
            self.backend_type == BackendType.SQLITE and len(parsed_groups) == 1
            and len(parsed_groups[0]) == 1 and parsed_groups[0][0].get("kind") == "label"
            and not parsed_groups[0][0].get("negated")
        )
        for group in parsed_groups:
            group_parts: list[str] = []
            count_group_parts: list[str] = []
            for term in group:
                part_sql, count_part_sql, part_params = _email_term_predicates(
                    self, term, resolved_tenant, len(where_params), postgres_label_patterns,
                    label_text_clause, direct_label_count,
                )
                group_parts.append(part_sql)
                count_group_parts.append(count_part_sql)
                where_params.extend(part_params)

            if group_parts:
                group_sql_clauses.append("(" + " AND ".join(group_parts) + ")")
                count_group_sql_clauses.append("(" + " AND ".join(count_group_parts) + ")")

        count_where_clauses = list(where_clauses)
        if count_group_sql_clauses:
            count_where_clauses.append("(" + " OR ".join(count_group_sql_clauses) + ")")
        if group_sql_clauses:
            where_clauses.append("(" + " OR ".join(group_sql_clauses) + ")")

        where_sql = " AND ".join(where_clauses)
        base_from = (
            " FROM email_messages em "
            + ("JOIN Media m INDEXED BY idx_email_media_visibility ON m.id = em.media_id "
             if self.backend_type == BackendType.SQLITE else "JOIN Media m ON m.id = em.media_id ")
            + "WHERE " + where_sql
        )
        count_from = base_from[:base_from.index("WHERE ")] + "WHERE " + " AND ".join(count_where_clauses)
        graph_only = parsed_groups and all(
            term.get("kind") in {"participant", "label"} for group in parsed_groups for term in group
        ) and any(parsed_groups)
        if self.backend_type == BackendType.SQLITE and graph_only:
            count_from = count_from.replace(
                "FROM email_messages em ", "FROM email_messages em INDEXED BY idx_email_messages_identity_cover ",
            )
        if direct_label_count:
            # Count directly through covering links rather than materializing
            # every matched ID. DISTINCT preserves substring/multiple-label matches.
            # SQLite otherwise chooses an identity scan to optimize DISTINCT,
            # then inspects all labels for every email even after ANALYZE.
            count_from = (
                " FROM email_labels el CROSS JOIN email_message_labels eml "
                "INDEXED BY idx_email_label_reverse ON eml.label_id = el.id "
                "CROSS JOIN email_messages em INDEXED BY idx_email_messages_identity_cover "
                "ON em.id = eml.email_message_id CROSS JOIN Media m "
                "INDEXED BY idx_email_media_visibility ON m.id = em.media_id WHERE "
                + " AND ".join(count_where_clauses)
            )
        page_from = base_from
        page_params = list(where_params)
        if position is not None:
            date, message_id = position
            if date is None:
                page_from += " AND em.internal_date IS NULL AND em.id < ?"
                page_params.append(message_id)
            else:
                page_from += (
                    " AND (em.internal_date < ? OR (em.internal_date = ? AND em.id < ?) OR em.internal_date IS NULL)"
                )
                page_params.extend([date, date, message_id])
        ordering = _media_search_order(sort_by, cursor, self.backend_type)

        with self.read_transaction() as conn:
            if self.backend_type == BackendType.POSTGRESQL:
                # Repeated parameterized searches must retain label/text
                # selectivity; a generic prepared plan can become a large
                # parallel hash join. Restore the session mode at transaction end.
                self.backend.execute("SET LOCAL plan_cache_mode = 'force_custom_plan'", connection=conn)
            for parameter_index, pattern in postgres_label_patterns.items():
                matching_labels = self._fetchall_with_connection(
                    conn,
                    "SELECT id FROM email_labels WHERE tenant_id = ? "
                    "AND (label_name ILIKE ? OR label_key ILIKE ?)",
                    (resolved_tenant, pattern, pattern),
                )
                label_ids = [int(row["id"]) for row in matching_labels]
                where_params[parameter_index] = label_ids
                page_params[parameter_index] = label_ids
            count_select = "SELECT COUNT(*) AS total"
            if direct_label_count:
                # One matched label cannot duplicate an email: the link's
                # composite primary key proves this within the same snapshot.
                matched_labels = self._fetchone_with_connection(
                    conn, "SELECT COUNT(*) AS n FROM email_labels el WHERE el.tenant_id = ? "  # nosec B608 - fixed columns; values bound
                    f"AND ({label_text_clause})", tuple(where_params[predicate_params:]),
                )
                if int((matched_labels or {}).get("n", 0)) > 1:
                    count_select = "SELECT COUNT(DISTINCT em.id) AS total"
            count_row = self._fetchone_with_connection(
                conn,
                count_select + count_from,
                tuple(where_params),
            )
            total = int((count_row or {}).get("total", 0) or 0)

            rows = self._fetchall_with_connection(
                conn,
                (
                    "SELECT "  # nosec B608
                    "em.id AS email_message_id, "
                    "em.media_id AS media_id, "
                    "m.uuid AS media_uuid, "
                    "m.url AS media_url, "
                    "m.title AS media_title, "
                    "em.source_id AS source_id, "
                    "em.source_message_id AS source_message_id, "
                    "em.message_id AS message_id, "
                    "em.subject AS subject, "
                    "em.internal_date AS internal_date, "
                    "em.from_text AS from_text, "
                    "em.to_text AS to_text, "
                    "em.cc_text AS cc_text, "
                    "em.bcc_text AS bcc_text, "
                    "em.label_text AS label_text, "
                    "em.has_attachments AS has_attachments, "
                    "(SELECT COUNT(*) FROM email_attachments ea WHERE ea.email_message_id = em.id) "
                    "AS attachment_count" + page_from + ordering + "LIMIT ? OFFSET ?"
                ),
                (*page_params, limit_int + (cursor is not None), offset_int),
            )

        _emit_email_metric_counter(
            "email_native_search_requests_total",
            labels={
                "phase": "success",
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )
        _emit_email_metric_histogram(
            "email_native_search_results_total",
            float(total),
            labels={
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )
        if cursor is not None:
            has_more = len(rows) > limit_int
            rows = rows[:limit_int]
            next_cursor = encode_email_cursor(scope, as_of, rows[-1]) if has_more else None
            return rows, total, next_cursor
        return rows, total
    except InputError:
        _emit_email_metric_counter(
            "email_native_search_requests_total",
            labels={
                "phase": "parse_error",
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )
        _emit_email_metric_counter(
            "email_native_search_parse_failures_total",
            labels={
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )
        raise
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        _emit_email_metric_counter(
            "email_native_search_requests_total",
            labels={
                "phase": "error",
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )
        raise
    finally:
        _emit_email_metric_histogram(
            "email_native_search_duration_seconds",
            time.perf_counter() - started_at,
            labels={
                "query_present": query_present,
                "include_deleted": include_deleted_label,
            },
        )


def get_email_message_detail(
    self,
    *,
    email_message_id: int,
    tenant_id: str | None = None,
    include_deleted: bool = False,
) -> dict[str, Any] | None:
    """Fetch a normalized email message graph for detail API responses."""

    try:
        message_id_int = int(email_message_id)
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        raise InputError("email_message_id must be an integer.") from exc  # noqa: TRY003

    if message_id_int <= 0:
        raise InputError("email_message_id must be greater than zero.")  # noqa: TRY003

    resolved_tenant = self._resolve_email_tenant_id(tenant_id)

    visibility = _email_visibility_clause(self.backend_type, include_deleted=include_deleted)
    with self.read_transaction() as conn:
        message_row = self._fetchone_with_connection(
            conn,
            (
                "SELECT "  # nosec B608
                "em.id AS email_message_id, "
                "em.media_id AS media_id, "
                "m.uuid AS media_uuid, "
                "m.url AS media_url, "
                "m.title AS media_title, "
                "em.source_id AS source_id, "
                "es.provider AS source_provider, "
                "es.source_key AS source_key, "
                "es.display_name AS source_display_name, "
                "em.source_message_id AS source_message_id, "
                "em.message_id AS message_id, "
                "em.subject AS subject, "
                "em.body_text AS body_text, "
                "em.internal_date AS internal_date, "
                "em.from_text AS from_text, "
                "em.to_text AS to_text, "
                "em.cc_text AS cc_text, "
                "em.bcc_text AS bcc_text, "
                "em.label_text AS label_text, "
                "em.has_attachments AS has_attachments, "
                "em.raw_metadata_json AS raw_metadata_json "
                "FROM email_messages em "
                "JOIN Media m ON m.id = em.media_id "
                "JOIN email_sources es ON es.id = em.source_id "
                f"WHERE em.id = ? AND {visibility} LIMIT 1"
            ),
            (message_id_int, resolved_tenant),
        )
        if message_row is None:
            return None

        participant_rows = self._fetchall_with_connection(
            conn,
            (
                "SELECT emp.role AS role, ep.email_normalized AS email, ep.display_name AS display_name "
                "FROM email_message_participants emp "
                "JOIN email_participants ep ON ep.id = emp.participant_id "
                "WHERE emp.email_message_id = ? AND ep.tenant_id = ? "
                "ORDER BY "
                "CASE emp.role "
                "WHEN 'from' THEN 0 "
                "WHEN 'to' THEN 1 "
                "WHEN 'cc' THEN 2 "
                "WHEN 'bcc' THEN 3 "
                "ELSE 9 END, "
                "ep.email_normalized ASC"
            ),
            (message_id_int, resolved_tenant),
        )

        label_rows = self._fetchall_with_connection(
            conn,
            (
                "SELECT el.label_key AS label_key, el.label_name AS label_name "
                "FROM email_message_labels eml "
                "JOIN email_labels el ON el.id = eml.label_id "
                "WHERE eml.email_message_id = ? AND el.tenant_id = ? "
                "ORDER BY el.label_name ASC"
            ),
            (message_id_int, resolved_tenant),
        )

        attachment_rows = self._fetchall_with_connection(
            conn,
            (
                "SELECT id, filename, content_type, size_bytes, content_id, disposition, "
                "extracted_text_available "
                "FROM email_attachments "
                "WHERE email_message_id = ? "
                "ORDER BY id ASC"
            ),
            (message_id_int,),
        )

    participants: dict[str, list[dict[str, str | None]]] = {
        "from": [],
        "to": [],
        "cc": [],
        "bcc": [],
    }
    for row in participant_rows:
        role = str(row.get("role") or "").strip().lower()
        if role not in participants:
            continue
        participants[role].append(
            {
                "email": row.get("email"),
                "display_name": row.get("display_name"),
            }
        )

    labels = [
        {
            "label_key": row.get("label_key"),
            "label_name": row.get("label_name"),
        }
        for row in label_rows
    ]

    attachments = [
        {
            "id": row.get("id"),
            "filename": row.get("filename"),
            "content_type": row.get("content_type"),
            "size_bytes": row.get("size_bytes"),
            "content_id": row.get("content_id"),
            "disposition": row.get("disposition"),
            "extracted_text_available": bool(row.get("extracted_text_available")),
        }
        for row in attachment_rows
    ]

    raw_metadata = None
    raw_metadata_json = message_row.get("raw_metadata_json")
    if isinstance(raw_metadata_json, str) and raw_metadata_json.strip():
        try:
            raw_metadata = json.loads(raw_metadata_json)
        except json.JSONDecodeError:
            raw_metadata = None

    return {
        "email_message_id": message_row.get("email_message_id"),
        "message_id": message_row.get("message_id"),
        "source_message_id": message_row.get("source_message_id"),
        "subject": message_row.get("subject"),
        "internal_date": message_row.get("internal_date"),
        "body_text": message_row.get("body_text"),
        "has_attachments": bool(message_row.get("has_attachments")),
        "search_text": {
            "from": message_row.get("from_text"),
            "to": message_row.get("to_text"),
            "cc": message_row.get("cc_text"),
            "bcc": message_row.get("bcc_text"),
            "labels": message_row.get("label_text"),
        },
        "media": {
            "id": message_row.get("media_id"),
            "uuid": message_row.get("media_uuid"),
            "url": message_row.get("media_url"),
            "title": message_row.get("media_title"),
        },
        "source": {
            "id": message_row.get("source_id"),
            "provider": message_row.get("source_provider"),
            "source_key": message_row.get("source_key"),
            "display_name": message_row.get("source_display_name"),
        },
        "participants": participants,
        "labels": labels,
        "attachments": attachments,
        "raw_metadata": raw_metadata,
    }
