from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import hashlib
import html
import json
import os
import re
import sqlite3
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

import httpx
from loguru import logger

if TYPE_CHECKING:
    from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncChange

try:
    from tldw_Server_API.app.core.Jobs.manager import JobManager
except ImportError:  # pragma: no cover - optional
    JobManager = None  # type: ignore
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.Connectors_DB import file_item_connection
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    create_media_database,
    get_active_document_version_uuid,
    get_media_repository,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_persisted_content import (
    has_persisted_email_graph,
    read_persisted_email_content,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_state_ops import (
    restore_unacknowledged_email_checkpoint,
)
from tldw_Server_API.app.core.exceptions import (
    DatabaseError,
    EgressPolicyError,
    MembershipReadError,
    NetworkError,
    RetryExhaustedError,
    TransactionPassthroughError,
)
from tldw_Server_API.app.core.testing import env_flag_enabled

_CONNECTOR_PROVIDER_ERRORS = (httpx.HTTPError, NetworkError, RetryExhaustedError, EgressPolicyError)

_CONNECTOR_NONCRITICAL_EXCEPTIONS = (
    *_CONNECTOR_PROVIDER_ERRORS,
    MembershipReadError,
    ArithmeticError,
    AssertionError,
    AttributeError,
    ConnectionError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


_CONNECTOR_STATE_ERRORS: tuple[type[BaseException], ...] = _CONNECTOR_NONCRITICAL_EXCEPTIONS + (
    DatabaseError, MediaDatabaseError, BackendDatabaseError, sqlite3.Error, *_PG_ERRORS,
)
_GMAIL_OPERATION_ERRORS = _CONNECTOR_STATE_ERRORS


@dataclass(frozen=True)
class _GmailManagedRunContext:
    previous_source: dict[str, Any] | None = None


_GMAIL_MANAGED_RUN_CONTEXT: contextvars.ContextVar[_GmailManagedRunContext | None] = contextvars.ContextVar(
    "connectors_worker_gmail_managed_run_context",
    default=None,
)
_CONNECTOR_POLICY_ORG_ID: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "connectors_worker_policy_org_id",
    default=None,
)


@dataclass(frozen=True)
class _GmailSettlementContext:
    jm: Any
    pool: Any
    mdb: Any
    jid: int
    lease_id: str | None
    worker_id: str
    source_id: int
    user_id: int
    manage_gmail_source: bool
    gmail_sync_state_supported: bool
    previous_source: dict[str, Any] | None = None
    previous_state: dict[str, Any] | None = None
    previous_cursor: str | None = None
    cursor_candidate: str | None = None


class _GmailSyncFailure(RuntimeError):
    """Carry bounded domain outcomes to the leased Jobs failure transition."""

    def __init__(self, reason: str, result: dict[str, Any], *, mailbox_error: str | None = None) -> None:
        super().__init__(reason)
        self.result = {"reason": reason, "failed": 0, **result}
        self.mailbox_error = mailbox_error


class _GmailLeaseLost(RuntimeError, TransactionPassthroughError):
    """The Jobs store refused this attempt's acknowledgement."""


def _record_gmail_run_failure(reason: str) -> None:
    _email_sync_metrics_increment(
        "email_sync_failures_total", labels=_email_sync_metric_labels(provider="gmail", reason=reason),
    )
    _email_sync_metrics_increment(
        "email_sync_runs_total", labels=_email_sync_metric_labels(provider="gmail", status="failed"),
    )


def _mark_gmail_sync_failed(ctx: _GmailSettlementContext, reason: str) -> None:
    if ctx.gmail_sync_state_supported and not ctx.manage_gmail_source:
        try:
            ctx.mdb.mark_email_sync_run_failed(
                provider="gmail",
                source_key=str(ctx.source_id),
                tenant_id=str(ctx.user_id),
                error_state=reason,
            )
        except _GMAIL_OPERATION_ERRORS as exc:
            logger.warning("Gmail failure state unavailable for source {} ({})", ctx.source_id, type(exc).__name__)


def _record_gmail_item_error(
    gmail_sync_errors: set[str],
    source_id: int,
    stage: str,
    exc: BaseException | None = None,
) -> int:
    gmail_sync_errors.add(stage)
    logger.warning(
        "Gmail {} failed for source {} ({})",
        stage,
        source_id,
        type(exc).__name__ if exc else "missing_result",
    )
    return 1


async def _release_inactive_gmail_reservation(
    jm: Any, pool: Any, source_id: int, jid: int, lease_id: str | None, previous_source: dict[str, Any] | None,
) -> None:
    """A terminated attempt can release only its own source reservation."""
    from tldw_Server_API.app.core.External_Sources.connectors_service import release_source_sync_reservation

    with contextlib.suppress(*_CONNECTOR_STATE_ERRORS):
        async with pool.transaction() as db:
            await release_source_sync_reservation(db, source_id=source_id, job_id=str(jid), previous=previous_source)
            current = jm.get_job(jid) or {}
            if (
                current.get("status") not in {"cancelled", "completed", "failed", "quarantined"}
                or current.get("completion_token") not in {None, lease_id}
            ):
                raise _GmailLeaseLost()


async def _settle_gmail_source(
    ctx: _GmailSettlementContext,
    outcome: str,
    result: dict[str, Any],
    last_error: str | None = None,
) -> None:
    """Fence source settlement and publish the Jobs outcome only after both stores acknowledge."""
    from tldw_Server_API.app.core.External_Sources.connectors_service import (
        SourceSyncReservationLost,
        finish_source_sync_job,
        release_source_sync_reservation,
    )

    def write_checkpoint() -> dict[str, Any] | None:
        if outcome == "success" and ctx.gmail_sync_state_supported:
            checkpoint: dict[str, Any] | None = ctx.mdb.mark_email_sync_run_succeeded(
                provider="gmail",
                source_key=str(ctx.source_id),
                tenant_id=str(ctx.user_id),
                cursor=_merge_gmail_history_cursor(ctx.previous_cursor, ctx.cursor_candidate),
            )
            return checkpoint
        return None

    stage = "checkpoint_finalize_failed"
    written = None
    try:
        if not ctx.manage_gmail_source:
            write_checkpoint()
            return
        stage = "source_finalize_failed"
        async with ctx.pool.transaction() as db:
            await finish_source_sync_job(
                db,
                source_id=ctx.source_id,
                job_id=str(ctx.jid),
                outcome=outcome,
                error=last_error,
                reserved_transaction=True,
                keep_reservation=True,
            )
            if not ctx.jm.owns_live_lease(ctx.jid, ctx.lease_id):
                raise _GmailLeaseLost()
            stage = "checkpoint_finalize_failed"
            written = write_checkpoint()
            stage = "source_finalize_failed"
    except _GmailLeaseLost:
        await _release_inactive_gmail_reservation(
            ctx.jm, ctx.pool, ctx.source_id, ctx.jid, ctx.lease_id, ctx.previous_source,
        )
        raise
    except SourceSyncReservationLost:
        raise _GmailSyncFailure("source_reservation_lost", result) from None
    except _GMAIL_OPERATION_ERRORS:
        raise _GmailSyncFailure(stage, result) from None

    try:
        check_receipt = ctx.jm.owns_live_lease(ctx.jid, ctx.lease_id) and ctx.jm.complete_job(
            ctx.jid,
            result=result,
            worker_id=ctx.worker_id,
            lease_id=ctx.lease_id,
            completion_token=ctx.lease_id,
            enforce=True,
        )
    except _CONNECTOR_STATE_ERRORS:
        # A lost response may still have committed.
        check_receipt = True
    accepted = False
    if check_receipt:
        try:
            durable = ctx.jm.get_job(ctx.jid) or {}
        except _CONNECTOR_STATE_ERRORS as exc:
            raise _GmailLeaseLost() from exc
        # A same-token replay acknowledges the prior operation and preserves its original result.
        accepted = (
            durable.get("status") == "completed"
            and durable.get("completion_token") == ctx.lease_id
            and durable.get("result") == result
        )
    if not accepted:
        try:
            async with ctx.pool.transaction() as db:
                await release_source_sync_reservation(
                    db, source_id=ctx.source_id, job_id=str(ctx.jid), previous=ctx.previous_source or {},
                )
                current = ctx.jm.get_job(ctx.jid) or {}
                if (
                    not current
                    or current.get("completion_token") not in {None, ctx.lease_id}
                    or (current.get("status") == "processing" and current.get("lease_id") != ctx.lease_id)
                ):
                    raise _GmailLeaseLost()
                if written:
                    restore_unacknowledged_email_checkpoint(
                        ctx.mdb, previous=ctx.previous_state or {}, written=written,
                    )
        except _CONNECTOR_STATE_ERRORS as exc:
            # A missing reservation or uncertain Job state cannot authorize rolling back a successor.
            raise _GmailLeaseLost() from exc
        raise _GmailLeaseLost()
    try:
        async with ctx.pool.transaction() as db:
            await release_source_sync_reservation(db, source_id=ctx.source_id, job_id=str(ctx.jid))
    except _CONNECTOR_STATE_ERRORS as exc:
        # The terminal Jobs row also clears this reservation during the next admission.
        logger.warning(
            "Gmail terminal reservation release deferred for source {} ({})",
            ctx.source_id,
            type(exc).__name__,
        )


DOMAIN = "connectors"
_EMAIL_SYNC_METRICS_REGISTERED = False
_FILE_SYNC_RESTORABLE_STATUSES = frozenset({"archived_upstream_removed", "orphaned"})


class _FileSyncLeaseLost(Exception):
    """An earlier worker no longer owns this file publication."""


class _FileSyncIncomplete(Exception):
    """A file run retained its checkpoint and can be retried by Jobs."""

    def __init__(self, counts: dict[str, int], message: str | None = None) -> None:
        self.counts = counts
        super().__init__(
            message or f"File sync incomplete: {counts['failed']} failed, {counts['processed']} processed"
        )


class _FileBootstrapIncomplete(_FileSyncIncomplete):
    """A file catalog could not be published completely and may be retried."""

    def __init__(self, message: str, counts: dict[str, int] | None = None) -> None:
        super().__init__(
            counts or {"processed": 0, "total": 1, "failed": 1, "degraded": 0, "deferred": 0},
            message=message,
        )


def _file_effect_key(*identity: object) -> str:
    """Give one provider effect an immutable document-version and acknowledgment identity."""
    encoded = json.dumps(identity, separators=(",", ":"), sort_keys=True, default=str)
    return str(uuid5(NAMESPACE_URL, "tldw:connector-file:v1:" + encoded))


def _email_sync_metric_labels(
    *,
    provider: str,
    status: str | None = None,
    reason: str | None = None,
    outcome: str | None = None,
) -> dict[str, str]:
    labels: dict[str, str] = {"provider": str(provider or "unknown")}
    if status:
        labels["status"] = str(status)
    if reason:
        labels["reason"] = str(reason)
    if outcome:
        labels["outcome"] = str(outcome)
    return labels


def _get_email_sync_metrics_registry():
    global _EMAIL_SYNC_METRICS_REGISTERED
    try:
        from tldw_Server_API.app.core.Metrics import (
            MetricDefinition,
            MetricType,
            get_metrics_registry,
        )
    except Exception:
        return None

    try:
        registry = get_metrics_registry()
    except Exception:
        return None

    if _EMAIL_SYNC_METRICS_REGISTERED:
        return registry

    with contextlib.suppress(Exception):
        registry.register_metric(
            MetricDefinition(
                name="email_sync_runs_total",
                type=MetricType.COUNTER,
                description="Total email sync runs by provider and status",
                labels=["provider", "status"],
            )
        )
        registry.register_metric(
            MetricDefinition(
                name="email_sync_failures_total",
                type=MetricType.COUNTER,
                description="Total email sync failure events by provider and reason",
                labels=["provider", "reason"],
            )
        )
        registry.register_metric(
            MetricDefinition(
                name="email_sync_recovery_events_total",
                type=MetricType.COUNTER,
                description="Email sync recovery events for cursor invalidation and replay",
                labels=["provider", "outcome"],
            )
        )
        registry.register_metric(
            MetricDefinition(
                name="email_sync_lag_seconds",
                type=MetricType.HISTOGRAM,
                description="Observed lag in seconds for successful email sync cycles",
                unit="s",
                labels=["provider"],
                buckets=[30, 60, 120, 300, 600, 1800, 3600, 7200, 21600, 43200, 86400],
            )
        )
    _EMAIL_SYNC_METRICS_REGISTERED = True
    return registry


def _email_sync_metrics_increment(
    metric_name: str,
    *,
    labels: dict[str, str],
    value: float = 1,
) -> None:
    registry = _get_email_sync_metrics_registry()
    if registry is None:
        return
    with contextlib.suppress(Exception):
        registry.increment(metric_name, value, labels=labels)


def _email_sync_metrics_observe(
    metric_name: str,
    value: float,
    *,
    labels: dict[str, str],
) -> None:
    registry = _get_email_sync_metrics_registry()
    if registry is None:
        return
    with contextlib.suppress(Exception):
        registry.observe(metric_name, float(value), labels=labels)


def _decode_gmail_base64url(value: str | None) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    pad = "=" * ((4 - (len(raw) % 4)) % 4)
    try:
        decoded = base64.urlsafe_b64decode((raw + pad).encode("utf-8"))
        return decoded.decode("utf-8", errors="replace")
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return ""


def _gmail_headers_map(payload: dict[str, Any] | None) -> dict[str, str]:
    """Keep the first nonblank value per case-insensitive Gmail message or part header."""
    if not isinstance(payload, dict):
        return {}
    headers = payload.get("headers")
    if not isinstance(headers, list):
        return {}
    out: dict[str, str] = {}
    for header in headers:
        if not isinstance(header, dict):
            continue
        key = str(header.get("name") or "").strip().lower()
        value = str(header.get("value") or "").strip()
        if key and value and key not in out:
            out[key] = value
    return out


def _html_to_text(value: str) -> str:
    raw = str(value or "")
    if not raw:
        return ""
    no_script = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", raw)
    no_style = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", no_script)
    no_tags = re.sub(r"(?is)<[^>]+>", " ", no_style)
    collapsed = re.sub(r"\s+", " ", html.unescape(no_tags)).strip()
    return collapsed


def _safe_int_or_zero(value: Any) -> int:
    try:
        return max(0, int(value))
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return 0


def _safe_positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return int(default)
    return parsed if parsed > 0 else int(default)


def _ingest_connector_media(
    *,
    media_db: Any,
    url: str,
    title: str,
    media_type: str,
    content: str,
    keywords: list[str],
    overwrite: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any, Any]:
    """Route connector ingest through the repository API for real DB sessions.

    Lightweight test doubles that only expose ``add_media_with_keywords`` keep
    using that method directly so worker tests can stay narrow.
    """
    media_writer = get_media_repository(media_db)
    return media_writer.add_media_with_keywords(
        url=url,
        title=title,
        media_type=media_type,
        content=content,
        keywords=keywords,
        overwrite=overwrite,
        **kwargs,
    )


def _create_connector_media_db(user_id: int):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    return create_media_database(
        client_id=str(user_id),
        db_path=str(DatabasePaths.get_media_db_path(user_id)),
    )


def _close_connector_media_db(media_db: Any) -> None:
    try:
        media_db.close_connection()
    except _CONNECTOR_STATE_ERRORS as exc:
        logger.warning("Connector media handle cleanup failed ({})", type(exc).__name__)


def _parse_iso_utc(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _gmail_retry_policy() -> tuple[int, int, int]:
    max_attempts = _safe_positive_int(os.getenv("EMAIL_SYNC_RETRY_MAX_ATTEMPTS"), 5)
    base_seconds = _safe_positive_int(os.getenv("EMAIL_SYNC_RETRY_BASE_SECONDS"), 60)
    max_backoff_seconds = _safe_positive_int(
        os.getenv("EMAIL_SYNC_RETRY_MAX_BACKOFF_SECONDS"), 3600
    )
    if max_backoff_seconds < base_seconds:
        max_backoff_seconds = base_seconds
    return max_attempts, base_seconds, max_backoff_seconds


def _compute_exponential_backoff_seconds(
    retry_count: int,
    *,
    base_seconds: int,
    max_backoff_seconds: int,
) -> int:
    retry_n = max(1, int(retry_count))
    try:
        delay = int(base_seconds) * (2 ** (retry_n - 1))
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        delay = int(max_backoff_seconds)
    return min(int(max_backoff_seconds), max(int(base_seconds), int(delay)))


def _extract_error_status_code(err: BaseException) -> int | None:
    try:
        response = getattr(err, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                value = getattr(response, attr, None)
                if value is not None:
                    return int(value)
        for attr in ("status_code", "status"):
            value = getattr(err, attr, None)
            if value is not None:
                return int(value)
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return None
    return None


def _is_gmail_history_cursor_invalid(err: BaseException) -> bool:
    status_code = _extract_error_status_code(err)
    text = str(err or "").strip().lower()
    if "starthistoryid" in text and ("too old" in text or "invalid" in text):
        return True
    if "history id" in text and ("too old" in text or "invalid" in text):
        return True
    if "historyid" in text and ("too old" in text or "invalid" in text):
        return True
    return status_code in {400, 404} and ("history" in text or "gmail/v1/users/me/history" in text)


def _append_query_term(query: str | None, term: str | None) -> str | None:
    base = str(query or "").strip()
    addon = str(term or "").strip()
    if not addon:
        return base or None
    if not base:
        return addon
    return f"{base} {addon}"


def _collect_gmail_body_text(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""

    plain_parts: list[str] = []
    html_parts: list[str] = []

    def _walk(part: dict[str, Any]) -> None:
        mime = str(part.get("mimeType") or "").strip().lower()
        body = part.get("body") if isinstance(part.get("body"), dict) else {}
        disposition = _gmail_headers_map(part).get("content-disposition", "").lower()
        filename = str(part.get("filename") or "").strip()
        is_attachment = bool(filename) or ("attachment" in disposition)
        if not is_attachment and mime.startswith("text/"):
            decoded = _decode_gmail_base64url(body.get("data"))
            if decoded.strip():
                if mime == "text/plain":
                    plain_parts.append(decoded.strip())
                elif mime == "text/html":
                    html_text = _html_to_text(decoded)
                    if html_text:
                        html_parts.append(html_text)
                else:
                    plain_parts.append(decoded.strip())
        for child in part.get("parts") or []:
            if isinstance(child, dict):
                _walk(child)

    _walk(payload)
    if plain_parts:
        return "\n\n".join(part for part in plain_parts if part).strip()
    if html_parts:
        return "\n\n".join(part for part in html_parts if part).strip()
    # Some messages place plain data at the root body with no parts.
    root_body = payload.get("body") if isinstance(payload.get("body"), dict) else {}
    return _decode_gmail_base64url(root_body.get("data")).strip()


def _collect_gmail_attachments(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []

    attachments: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _walk(part: dict[str, Any]) -> None:
        body = part.get("body") if isinstance(part.get("body"), dict) else {}
        filename = str(part.get("filename") or "").strip()
        attachment_id = str(body.get("attachmentId") or "").strip()
        headers_map = _gmail_headers_map(part)
        disposition = headers_map.get("content-disposition", "").lower()
        has_attachment_like_disposition = ("attachment" in disposition) or (
            "inline" in disposition and bool(filename or attachment_id)
        )
        if filename or attachment_id or has_attachment_like_disposition:
            content_type = str(part.get("mimeType") or "").strip().lower() or None
            size_bytes = _safe_int_or_zero(body.get("size"))
            dedupe_key = (
                filename.lower(),
                content_type,
                size_bytes,
                attachment_id,
                headers_map.get("content-id"),
            )
            if dedupe_key in seen_keys:
                for child in part.get("parts") or []:
                    if isinstance(child, dict):
                        _walk(child)
                return
            seen_keys.add(dedupe_key)
            attachments.append(
                {
                    "filename": filename or None,
                    "content_type": content_type,
                    "size_bytes": size_bytes,
                    "content_id": headers_map.get("content-id"),
                    "disposition": headers_map.get("content-disposition"),
                }
            )
        for child in part.get("parts") or []:
            if isinstance(child, dict):
                _walk(child)

    _walk(payload)
    return attachments


def _gmail_internal_date_iso(message: dict[str, Any]) -> str | None:
    raw = str(message.get("internalDate") or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromtimestamp(int(raw) / 1000, tz=timezone.utc)
        return dt.isoformat()
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return None


def _normalize_gmail_history_cursor(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _merge_gmail_history_cursor(current: str | None, candidate: Any) -> str | None:
    current_text = _normalize_gmail_history_cursor(current)
    candidate_text = _normalize_gmail_history_cursor(candidate)
    if not candidate_text:
        return current_text
    if not current_text:
        return candidate_text
    try:
        return candidate_text if int(candidate_text) >= int(current_text) else current_text
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        return candidate_text if candidate_text >= current_text else current_text


def _utc_now_db_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _file_sync_cursor_kind(provider: str) -> str | None:
    normalized = str(provider or "").strip().lower()
    if normalized == "drive":
        return "drive_start_page_token"
    if normalized == "onedrive":
        return "graph_delta_link"
    return None


def _normalize_file_sync_delta_event(
    change: FileSyncChange,
    binding: dict[str, Any] | None,
) -> FileSyncChange:
    if change.event_type != "content_updated":
        return change
    if not binding:
        return replace(change, event_type="created")
    sync_status = str(binding.get("sync_status") or "active").strip().lower()
    if sync_status in _FILE_SYNC_RESTORABLE_STATUSES:
        return replace(change, event_type="restored")
    return change


def _determine_drive_export_mime(
    *,
    mime: str | None,
    allowed_export_formats: list[str],
    allowed_export_set: set[str],
    export_overrides: dict[str, str],
) -> str | None:
    export_mime = None
    if (mime or "").startswith("application/vnd.google-apps."):
        override_key = mime or ""
        ov = export_overrides.get(override_key) or export_overrides.get(override_key.split(".")[-1])
        if ov in {"pdf", "txt", "md"} and ov in allowed_export_set:
            export_mime = "application/pdf" if ov == "pdf" else "text/plain"
        else:
            if mime == "application/vnd.google-apps.presentation":
                export_mime = "application/pdf" if "pdf" in allowed_export_formats else "text/plain"
            elif mime == "application/vnd.google-apps.document":
                export_mime = (
                    "text/plain"
                    if ("txt" in allowed_export_formats or "md" in allowed_export_formats)
                    else ("application/pdf" if "pdf" in allowed_export_formats else "text/plain")
                )
            elif mime == "application/vnd.google-apps.spreadsheet":
                export_mime = "text/csv" if "txt" in allowed_export_formats else ("application/pdf" if "pdf" in allowed_export_formats else "text/csv")
    return export_mime


def _file_sync_skip_reason(
    *,
    name: str,
    mime: str | None,
    size: Any,
    is_folder: bool,
    include_types: list[str],
    exclude_patterns: list[str],
    allowed_file_types: list[str],
    max_bytes: int | None,
) -> str | None:
    from tldw_Server_API.app.core.External_Sources.policy import file_policy_skip_reason

    if is_folder:
        return "folder"
    if exclude_patterns and any(fnmatch(name, pattern) for pattern in exclude_patterns):
        return "excluded_by_pattern"
    if include_types:
        ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
        if ext not in include_types:
            return "extension_not_included"
    return file_policy_skip_reason(
        name=name, mime=mime, size=size, allowed_file_types=allowed_file_types, max_bytes=max_bytes
    )


class _ConnectorPDFConversionError(ValueError):
    """A PDF could not supply text for this import attempt."""


async def _convert_document_bytes_to_text(raw: bytes, name: str, effective_mime: str) -> str:
    """Return extracted text, preserving a completed empty document and raising on failure."""
    is_pdf = effective_mime == "application/pdf" or (not effective_mime and name.lower().endswith(".pdf"))
    if not is_pdf:
        return raw.decode("utf-8", errors="replace") if raw else ""

    try:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import process_pdf

        result = await asyncio.to_thread(
            process_pdf, file_input=raw, filename=name, parser="docling", perform_chunking=False,
        )
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS as exc:
        raise _ConnectorPDFConversionError("PDF text extraction failed") from exc

    if (
        not isinstance(result, dict)
        or result.get("status") not in ("Success", "Warning")
        or result.get("error")
        or not isinstance(content := result.get("content"), str)
    ):
        raise _ConnectorPDFConversionError("PDF text extraction failed")
    return content.strip()


@dataclass(slots=True)
class _FileSyncPolicy:
    include_types: list[str]
    exclude_patterns: list[str]
    allowed_file_types: list[str]
    allowed_export_formats: list[str]
    allowed_export_set: set[str]
    export_overrides: dict[str, str]
    max_bytes: int | None


def _file_revision_effect_key(
    provider: str,
    source_id: int,
    remote_id: str,
    revision: str,
    export_mime: str | None = None,
) -> str:
    if export_mime:
        return _file_effect_key(provider, source_id, remote_id, "revision", revision, "export_mime", export_mime)
    return _file_effect_key(provider, source_id, remote_id, "revision", revision)


def _file_sync_change_keys(
    *,
    provider: str,
    source_id: int,
    page_key: str,
    change: FileSyncChange,
    occurrences: dict[str, int],
) -> tuple[str, str]:
    metadata = change.metadata or {}
    export_mime = metadata.get("export_mime")
    effect = _file_effect_key(
        provider, source_id, page_key, change.event_type, change.remote_id,
        change.remote_revision, change.remote_hash, change.remote_name,
        change.remote_parent_id, change.remote_path, metadata.get("change_time"),
        metadata.get("modified_time") or metadata.get("last_modified"), export_mime,
    )
    occurrence = occurrences.get(effect, 0)
    occurrences[effect] = occurrence + 1
    event_key = _file_effect_key(effect, occurrence)
    # Both file providers supply an opaque revision when available. A
    # revision can be repeated on another page after newer revisions.
    version_key = event_key
    if change.remote_revision:
        version_key = _file_revision_effect_key(
            provider, source_id, change.remote_id, change.remote_revision, export_mime,
        )
    elif metadata.get("change_time"):
        version_key = _file_effect_key(provider, source_id, change.remote_id, "change_time", metadata["change_time"])
    return event_key, version_key


async def _mark_file_binding_degraded(
    db,
    *,
    source_id: int,
    provider: str,
    jid: int,
    binding: dict[str, Any] | None,
    change: Any,
    error: Exception,
) -> bool:
    from tldw_Server_API.app.core.External_Sources import connectors_service as svc

    if not binding or binding.get("id") is None:
        return False

    change_metadata = dict(change.metadata or {})
    provider_metadata = dict(binding.get("provider_metadata") or {})
    provider_metadata.update(
        {key: value for key, value in change_metadata.items() if value is not None}
    )
    provider_metadata.update(
        {
            "failed_remote_revision": change.remote_revision,
            "failed_remote_hash": change.remote_hash,
            "failed_event_type": change.event_type,
        }
    )

    # A failed restoration must still normalize to "restored" on retry.
    status = binding.get("sync_status") if change.event_type == "restored" else "degraded"
    updated = await svc.upsert_external_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        external_id=change.remote_id,
        name=change.remote_name or binding.get("name"),
        mime=change_metadata.get("mime_type") or binding.get("mime"),
        size=change_metadata.get("size") or binding.get("size"),
        version=binding.get("version"),
        modified_at=binding.get("modified_at"),
        content_hash=binding.get("hash"),
        media_id=binding.get("media_id"),
        sync_status=status,
        current_version_number=binding.get("current_version_number"),
        remote_parent_id=change.remote_parent_id or binding.get("remote_parent_id"),
        remote_path=change.remote_path or binding.get("remote_path"),
        last_seen_at=_utc_now_db_text(),
        last_metadata_sync_at=_utc_now_db_text(),
        provider_metadata=provider_metadata,
    )
    await svc.record_item_event(
        db,
        external_item_id=int(updated["id"]),
        event_type="ingest_failed",
        job_id=str(jid),
        payload={
            "error": _describe_provider_error(error) if isinstance(error, _CONNECTOR_PROVIDER_ERRORS) else str(error),
            "change_event_type": change.event_type,
            "remote_revision": change.remote_revision,
            "remote_hash": change.remote_hash,
        },
    )
    return status == "degraded"


def _supports_connector_sync_storage(db: Any) -> bool:
    return callable(getattr(db, "execute", None))


async def _process_file_sync_changes(
    *,
    pool: Any,
    mdb: Any,
    conn: Any,
    acct: dict[str, Any],
    jm: Any,
    jid: int,
    lease_id: str | None,
    worker_id: str,
    source_id: int,
    provider: str,
    source: dict[str, Any],
    attempt_with_refresh: Any,
    require_file_lease: Any,
    file_policy: _FileSyncPolicy,
) -> tuple[dict[str, int] | None, dict[str, Any]]:
    from tldw_Server_API.app.core.DB_Management import Connectors_DB
    from tldw_Server_API.app.core.External_Sources import connectors_service as svc
    from tldw_Server_API.app.core.External_Sources import sync_coordinator

    if provider not in svc.FILE_SYNC_PROVIDERS:
        return None, {}

    async with pool.transaction() as db:
        try:
            sync_state = await svc.get_source_sync_state(db, source_id=source_id) or {}
        except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
            if _supports_connector_sync_storage(db):
                raise
            return None, {}
    if not callable(getattr(conn, "list_changes", None)):
        return None, sync_state
    file_cursor = str(sync_state.get("cursor") or "").strip() or None
    watch_token = (sync_state.get("webhook_metadata") or {}).get("pageToken")
    # Older source creation stored the initial watch position as a completed cursor.
    legacy_watch = provider == "drive" and file_cursor == watch_token and not sync_state.get("last_bootstrap_at")
    if not file_cursor or sync_state.get("bootstrap_cursor") or legacy_watch:
        return None, sync_state
    if bool(sync_state.get("needs_full_rescan")):
        return None, sync_state

    counts = {"processed": 0, "total": 1, "failed": 0, "degraded": 0, "deferred": 0, "retryable_files": 0}
    page_key = hashlib.sha256(file_cursor.encode()).hexdigest()
    blocked: set[str] = set()
    occurrences: dict[str, int] = {}
    cursor_kind = str(sync_state.get("cursor_kind") or "").strip() or _file_sync_cursor_kind(provider)
    source_type = source.get("type")
    remote_id = str(source.get("remote_id") or "")
    recursive = bool((source.get("options") or {}).get("recursive", True))
    try:
        async with pool.transaction() as db:
            require_file_lease()
            await svc.upsert_source_sync_state(
                db,
                source_id=source_id,
                cursor=file_cursor,
                cursor_kind=cursor_kind,
                last_sync_started_at=_utc_now_db_text(),
                last_error=None,
            )
        changes, next_cursor, cursor_hint = await attempt_with_refresh(
            conn.list_changes,
            acct,
            cursor=file_cursor,
            page_size=100,
        )
        counts["total"] = max(1, len(changes))
        async with pool.transaction() as db:
            postgres = svc._is_postgres_connection(db)
            acknowledged = await Connectors_DB.read_file_page_items(db, source_id, page_key, postgres=postgres)
        for idx, change in enumerate(changes):
            event_key, version_key = _file_sync_change_keys(
                provider=provider,
                source_id=source_id,
                page_key=page_key,
                change=change,
                occurrences=occurrences,
            )
            if event_key in acknowledged:
                continue
            if change.remote_id in blocked:
                counts["deferred"] += 1
                continue
            change = replace(change, replay_key=version_key)
            try:
                pct = int((idx / counts["total"]) * 100)
                jm.renew_job_lease(
                    jid,
                    seconds=120,
                    worker_id=worker_id,
                    lease_id=lease_id,
                    progress_percent=pct,
                )
            except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
                pass

            async with pool.transaction() as db:
                binding = await svc.get_external_item_binding(
                    db,
                    source_id=source_id,
                    provider=provider,
                    external_id=change.remote_id,
                )

            change = _normalize_file_sync_delta_event(change, binding)
            desired_export_mime = None
            if provider == "drive":
                change_meta = change.metadata or {}
                change_mime = str(change_meta.get("mime_type") or change_meta.get("mimeType") or "").strip() or None
                desired_export_mime = _determine_drive_export_mime(
                    mime=change_mime,
                    allowed_export_formats=file_policy.allowed_export_formats,
                    allowed_export_set=file_policy.allowed_export_set,
                    export_overrides=file_policy.export_overrides,
                )
            if (
                binding and change.event_type == "content_updated" and change.remote_revision
                and binding.get("version") == change.remote_revision
                and binding.get("sync_status") == "active"
                and binding.get("name") == change.remote_name
                and binding.get("remote_parent_id") == change.remote_parent_id
                and binding.get("remote_path") == change.remote_path
                and (binding.get("provider_metadata") or {}).get("export_mime") == desired_export_mime
            ):
                continue
            if not binding and change.event_type != "created":
                logger.warning(
                    "Skipping file sync change without binding for provider={} source_id={} remote_id={}",
                    provider,
                    source_id,
                    change.remote_id,
                )
                continue

            terminal_policy = False
            try:
                if not binding and change.event_type == "created" and not await _unbound_change_in_source(
                    change,
                    source_type=source_type,
                    remote_id=remote_id,
                    recursive=recursive,
                    fetch_metadata=lambda item_id: attempt_with_refresh(conn.get_item_metadata, acct, item_id),
                ):
                    continue
                content_payload = None
                if change.event_type in {"created", "content_updated"}:
                    metadata = dict(change.metadata or {})
                    export_mime = None
                    mime = str(metadata.get("mime_type") or metadata.get("mimeType") or "").strip() or None
                    name = str(change.remote_name or change.remote_id)
                    skip_reason = _file_sync_skip_reason(
                        name=name,
                        mime=mime,
                        size=metadata.get("size"),
                        is_folder=bool(metadata.get("is_folder")),
                        include_types=file_policy.include_types,
                        exclude_patterns=file_policy.exclude_patterns,
                        allowed_file_types=file_policy.allowed_file_types,
                        max_bytes=file_policy.max_bytes,
                    )
                    if skip_reason:
                        if binding:
                            terminal_policy = True
                            raise ValueError(f"File sync change blocked by policy: {skip_reason}")
                        logger.info(
                            "Skipping file sync change for provider={} source_id={} remote_id={} reason={}",
                            provider,
                            source_id,
                            change.remote_id,
                            skip_reason,
                        )
                        continue
                    if provider == "drive":
                        export_mime = _determine_drive_export_mime(
                            mime=mime,
                            allowed_export_formats=file_policy.allowed_export_formats,
                            allowed_export_set=file_policy.allowed_export_set,
                            export_overrides=file_policy.export_overrides,
                        )
                        if export_mime:
                            metadata["export_mime"] = export_mime
                            updated_replay = (
                                _file_revision_effect_key(
                                    provider, source_id, change.remote_id, change.remote_revision, export_mime,
                                )
                                if change.remote_revision
                                else change.replay_key
                            )
                            change = replace(change, metadata=metadata, replay_key=updated_replay)
                    raw = await attempt_with_refresh(
                        conn.download_or_export,
                        acct,
                        change.remote_id,
                        metadata=metadata,
                    )
                    content_text = await _convert_document_bytes_to_text(
                        raw=raw,
                        name=name,
                        effective_mime=(export_mime or mime or "").lower(),
                    )
                    content_payload = sync_coordinator.FileSyncContentPayload(
                        text=content_text,
                        safe_metadata={"export_mime": export_mime} if export_mime else None,
                    )

                async with pool.transaction() as db:
                    require_file_lease()
                    reconcile_result = await sync_coordinator.reconcile_file_change(
                        file_item_connection(db, postgres=postgres),
                        mdb,
                        source_id=source_id,
                        provider=provider,
                        change=change,
                        content=content_payload,
                        job_id=str(jid),
                    )
                    await Connectors_DB.acknowledge_file_page_item(db, source_id, page_key, event_key, postgres=postgres)
                if reconcile_result.action:
                    counts["processed"] += 1
            except (asyncio.CancelledError, _FileSyncLeaseLost):
                raise
            except Exception as exc:
                if isinstance(exc, _CONNECTOR_PROVIDER_ERRORS) and not _retryable_provider_error(exc):
                    raise
                counts["failed"] += 1
                logger.warning(
                    "File sync item reconcile failed for provider={} source_id={} remote_id={} ({})",
                    provider,
                    source_id,
                    change.remote_id,
                    type(exc).__name__,
                )
                require_file_lease()
                async with pool.transaction() as db:
                    if await _mark_file_binding_degraded(
                        file_item_connection(db, postgres=postgres),
                        source_id=source_id,
                        provider=provider,
                        jid=jid,
                        binding=binding,
                        change=change,
                        error=exc,
                    ):
                        counts["degraded"] += 1
                    if terminal_policy:
                        await Connectors_DB.acknowledge_file_page_item(
                            db, source_id, page_key, event_key, postgres=postgres,
                        )
                if not terminal_policy:
                    blocked.add(change.remote_id)
                    counts["retryable_files"] += 1
                continue

        if counts["retryable_files"]:
            return counts, sync_state
        final_cursor = str(cursor_hint or next_cursor or file_cursor).strip() or file_cursor
        async with pool.transaction() as db:
            require_file_lease()
            # Clearing receipts and replacing their cursor share one commit.
            if final_cursor != file_cursor:
                await Connectors_DB.clear_file_page_items(db, source_id, page_key, postgres=postgres)
            await svc.upsert_source_sync_state(
                db,
                source_id=source_id,
                cursor=final_cursor,
                cursor_kind=cursor_kind,
                last_sync_succeeded_at=_utc_now_db_text(),
                last_error=None,
            )
    except (asyncio.CancelledError, _FileSyncLeaseLost, *_CONNECTOR_PROVIDER_ERRORS):
        raise
    except Exception as exc:
        logger.warning("File delta page failed for provider={} source_id={}: {}", provider, source_id, type(exc).__name__)
        counts["failed"] += 1
        counts["retryable_files"] += 1
    return counts, sync_state


async def _degrade_bootstrap_file_download_failure(
    *,
    pool: Any,
    jid: int,
    source_id: int,
    provider: str,
    fid: str,
    name: str,
    mime: str | None,
    size: Any,
    version: str | None,
    modified_at: Any,
    error: Exception,
    require_file_lease: Any,
) -> int:
    from tldw_Server_API.app.core.External_Sources import connectors_service as svc
    from tldw_Server_API.app.core.External_Sources import sync_coordinator

    async with pool.transaction() as db:
        existing_binding = await svc.get_external_item_binding(
            db,
            source_id=source_id,
            provider=provider,
            external_id=fid,
        )
    if not existing_binding:
        return 0
    change = sync_coordinator.FileSyncChange(
        event_type="content_updated",
        remote_id=fid,
        remote_name=name,
        remote_revision=version,
        metadata={"mime_type": mime, "size": size, "modified_at": modified_at},
    )
    require_file_lease()
    async with pool.transaction() as db:
        degraded = await _mark_file_binding_degraded(
            file_item_connection(db, postgres=svc._is_postgres_connection(db)),
            source_id=source_id,
            provider=provider,
            jid=jid,
            binding=existing_binding,
            change=change,
            error=error,
        )
    return 1 if degraded else 0


def _live_file_version_uuid(mdb: Any, binding: dict[str, Any]) -> str | None:
    """Verify the active binding still points to an available document version."""
    media_id = _safe_int_or_zero(binding.get("media_id"))
    number = _safe_int_or_zero(binding.get("current_version_number"))
    if (
        not media_id
        or not number
        or binding.get("sync_status") != "active"
        or binding.get("remote_deleted_at")
        or binding.get("access_revoked_at")
    ):
        return None
    version = get_active_document_version_uuid(mdb, media_id, number)
    return str(version) if version else None


async def _reconcile_bootstrap_file_item(
    *,
    pool: Any,
    mdb: Any,
    jid: int,
    source_id: int,
    provider: str,
    item: dict[str, Any],
    existing_binding: dict[str, Any] | None,
    revision_key: str | None,
    fid: str,
    name: str,
    mime: str | None,
    size: Any,
    version: str | None,
    modified_at: Any,
    content_text: str,
    content_hash: str | None,
    export_mime: str | None,
    require_file_lease: Any,
) -> tuple[int, int, int, int]:
    from tldw_Server_API.app.core.External_Sources import connectors_service as svc
    from tldw_Server_API.app.core.External_Sources import sync_coordinator

    change = sync_coordinator.FileSyncChange(
        event_type="created",
        remote_id=fid,
        remote_name=name,
        remote_parent_id=item.get("remote_parent_id"),
        remote_path=item.get("remote_path"),
        remote_revision=version,
        remote_hash=content_hash,
        metadata={
            "mime_type": mime,
            "size": size,
            "modified_at": modified_at,
            "export_mime": export_mime,
        },
    )
    try:
        if existing_binding and existing_binding.get("media_id") is not None:
            change = replace(change, event_type="content_updated")

        version_key = revision_key or _file_effect_key(
            provider,
            source_id,
            "bootstrap",
            fid,
            content_hash,
            version,
            modified_at,
            (existing_binding or {}).get("current_version_number"),
        )
        change = replace(change, replay_key=version_key)
        reconcile_content = sync_coordinator.FileSyncContentPayload(
            text=content_text,
            safe_metadata={"export_mime": export_mime} if export_mime else None,
        )
        async with pool.transaction() as db:
            require_file_lease()
            reconcile_result = await sync_coordinator.reconcile_file_change(
                file_item_connection(db, postgres=svc._is_postgres_connection(db)),
                mdb,
                source_id=source_id,
                provider=provider,
                change=change,
                content=reconcile_content,
                job_id=str(jid),
            )
        return (1 if reconcile_result.action else 0), 0, 0, 0
    except (asyncio.CancelledError, _FileSyncLeaseLost):
        raise
    except Exception as e:
        logger.warning(
            "Bootstrap file sync reconcile failed for provider={} source_id={} remote_id={}: {}",
            provider,
            source_id,
            fid,
            e,
        )
        require_file_lease()
        degraded_delta = 0
        async with pool.transaction() as db:
            if await _mark_file_binding_degraded(
                file_item_connection(db, postgres=svc._is_postgres_connection(db)),
                source_id=source_id,
                provider=provider,
                jid=jid,
                binding=existing_binding,
                change=change,
                error=e,
            ):
                degraded_delta = 1
        return 0, 1, degraded_delta, 1


def _describe_provider_error(error: Exception) -> str:
    status = _extract_error_status_code(error)
    if status is not None:
        return f"Connector provider returned HTTP {status}"
    return f"Connector provider request failed ({type(error).__name__})"


def _retryable_provider_error(error: Exception) -> bool:
    status = _extract_error_status_code(error)
    if status is not None:
        return status in {408, 429} or 500 <= status < 600
    return isinstance(error, (
        httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError, NetworkError, RetryExhaustedError,
    ))


async def _settle_provider_attempt(
    jm: Any,
    pool: Any,
    *,
    jid: int,
    lease_id: str | None,
    worker_id: str,
    source_id: int,
    previous_source: dict[str, Any] | None,
    failure: Exception | None,
) -> None:
    """Settle a provider failure or shutdown while this Jobs attempt owns the source."""
    from tldw_Server_API.app.core.External_Sources.connectors_service import (
        SourceSyncReservationLost,
        finish_source_sync_job,
        release_source_sync_reservation,
    )

    try:
        if not lease_id or not jm.owns_live_lease(jid, lease_id):
            return
        async with pool.transaction() as db:
            if failure is None:
                await release_source_sync_reservation(db, source_id=source_id, job_id=str(jid), previous=previous_source)
            else:
                error = _describe_provider_error(failure)
                await finish_source_sync_job(
                    db, source_id=source_id, job_id=str(jid), outcome="failure",
                    error=error, reserved_transaction=True,
                )
            # Roll back the source write if Jobs refuses this attempt's acknowledgement.
            if not jm.owns_live_lease(jid, lease_id):
                raise SourceSyncReservationLost()
            if failure is None:
                acknowledged = jm.release_job(jid, worker_id=worker_id, lease_id=lease_id, enforce=True)
            else:
                retryable = _retryable_provider_error(failure)
                acknowledged = jm.fail_job(
                    jid, error=error, retryable=retryable, backoff_seconds=30 if retryable else None,
                    worker_id=worker_id, lease_id=lease_id, completion_token=lease_id, enforce=True,
                )
            if not acknowledged:
                raise SourceSyncReservationLost()
    except SourceSyncReservationLost:
        logger.debug("Connector attempt no longer owns source {} job {}", source_id, jid)
    except _CONNECTOR_STATE_ERRORS as exc:
        logger.warning("Connector source {} job {} settlement failed ({})", source_id, jid, type(exc).__name__)


async def run_connectors_worker(stop_event: asyncio.Event | None = None) -> None:
    """Minimal worker that acknowledges and completes connector jobs.

    Scaffold behavior: picks up jobs with domain 'connectors' and completes them
    immediately. Real ingestion/sync logic will be implemented later.
    """
    if JobManager is None:
        logger.warning("Jobs manager unavailable; connectors worker disabled")
        return
    jm = JobManager()
    worker_id = "connectors-worker"
    poll_sleep = float(os.getenv("CONNECTORS_POLL_INTERVAL_SECONDS", "1.0") or "1.0")
    logger.info("Starting connectors worker (scaffold import processor)")
    while True:
        if stop_event and stop_event.is_set():
            logger.info("Stopping connectors worker on shutdown signal")
            return
        try:
            job = await asyncio.to_thread(jm.acquire_next_job, domain=DOMAIN, queue="default", lease_seconds=120, worker_id=worker_id)
            if not job:
                await asyncio.sleep(poll_sleep)
                continue
            jid = int(job["id"])
            lease_id = str(job.get("lease_id")) if job.get("lease_id") else None
            pool = None
            source_id = None
            user_id = None
            previous_source = None
            try:
                # Process import job
                payload: dict[str, Any] = job.get("payload") or {}
                source_id = int(payload["source_id"]) if payload.get("source_id") is not None else None
                user_id = int(payload["user_id"]) if payload.get("user_id") is not None else None
                if not source_id or not user_id:
                    raise ValueError("invalid job payload")
                from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
                from tldw_Server_API.app.core.External_Sources.connectors_service import (
                    finish_source_sync_job,
                    get_source_sync_state,
                    start_source_sync_job,
                )

                pool = await get_db_pool()
                async with pool.transaction() as db:
                    previous_source = await get_source_sync_state(db, source_id=source_id)
                    sync_state = await start_source_sync_job(
                        db,
                        source_id=source_id,
                        job_id=str(jid),
                    )
                if str((sync_state or {}).get("active_job_id") or "") != str(jid):
                    jm.fail_job(
                        jid,
                        error=f"Active sync job already exists for source {source_id}",
                        retryable=True,
                        backoff_seconds=30,
                        worker_id=worker_id,
                        lease_id=lease_id,
                        completion_token=lease_id,
                    )
                    continue
                job_type = str(job.get("job_type") or "import")
                managed_token = _GMAIL_MANAGED_RUN_CONTEXT.set(
                    _GmailManagedRunContext(previous_source=previous_source)
                )
                try:
                    source_settled = await _process_import_job(
                        jm,
                        jid,
                        lease_id,
                        worker_id,
                        source_id,
                        user_id,
                        job_type=job_type,
                        policy_org_id=payload.get("policy_org_id"),
                    )
                finally:
                    _GMAIL_MANAGED_RUN_CONTEXT.reset(managed_token)
                if source_settled:
                    continue
                async with pool.transaction() as db:
                    if job_type == "incremental_sync":
                        from tldw_Server_API.app.core.External_Sources.connectors_service import (
                            SourceSyncReservationLost,
                            acknowledge_drive_watch_sync,
                        )

                        with contextlib.suppress(SourceSyncReservationLost):
                            await acknowledge_drive_watch_sync(
                                db, source_id=source_id, job_id=str(jid), previous=previous_source
                            )
                    await finish_source_sync_job(
                        db,
                        source_id=source_id,
                        job_id=str(jid),
                        outcome="success",
                    )
            except _GmailLeaseLost:
                continue
            except _GmailSyncFailure as failure:
                if pool is None or source_id is None or user_id is None:
                    raise
                try:
                    failed_acked = bool(
                        lease_id is not None and jm.owns_live_lease(jid, lease_id)
                        and jm.fail_job(
                            jid,
                            error=str(failure),
                            retryable=False,
                            worker_id=worker_id,
                            lease_id=lease_id,
                            completion_token=lease_id,
                            enforce=True,
                            error_code="gmail_sync_failed",
                            error_stack=failure.result,
                        )
                    )
                except _CONNECTOR_STATE_ERRORS as exc:
                    logger.warning(
                        "Gmail failure job acknowledgement error for source {} job {} ({})",
                        source_id,
                        jid,
                        type(exc).__name__,
                    )
                    await _release_inactive_gmail_reservation(jm, pool, source_id, jid, lease_id, previous_source)
                    continue
                if not failed_acked:
                    await _release_inactive_gmail_reservation(jm, pool, source_id, jid, lease_id, previous_source)
                    continue
                _record_gmail_run_failure(failure.result["reason"])
                with contextlib.suppress(*_CONNECTOR_STATE_ERRORS):
                    async with pool.transaction() as db:
                        await finish_source_sync_job(db, source_id=source_id, job_id=str(jid), outcome="failure",
                                                     error=str(failure), reserved_transaction=True)
                        if failure.mailbox_error:
                            with contextlib.suppress(*_CONNECTOR_STATE_ERRORS):
                                media = _create_connector_media_db(user_id)
                                try:
                                    media.mark_email_sync_run_failed(
                                        provider="gmail", source_key=str(source_id), tenant_id=str(user_id),
                                        error_state=failure.mailbox_error,
                                    )
                                finally:
                                    _close_connector_media_db(media)
            except _FileSyncLeaseLost:
                continue
            except _FileSyncIncomplete as partial:
                if pool is None or source_id is None:
                    raise
                try:
                    if jm.update_job_progress(jid, lease_id=lease_id, progress_message=json.dumps(partial.counts)) is False:
                        continue
                    if jm.fail_job(
                        jid, error=str(partial), retryable=True, backoff_seconds=30,
                        worker_id=worker_id, lease_id=lease_id, completion_token=lease_id, enforce=True,
                    ) is False:
                        continue
                    async with pool.transaction() as db:
                        await finish_source_sync_job(
                            db, source_id=source_id, job_id=str(jid), outcome="failure", error=str(partial),
                        )
                except Exception as settle_error:
                    # A fresh attempt can reclaim the same job and its source reservation.
                    logger.warning("File sync {} retry settlement failed: {}", jid, type(settle_error).__name__)
            except asyncio.CancelledError:
                if pool is not None and source_id is not None:
                    await _settle_provider_attempt(
                        jm, pool, jid=jid, lease_id=lease_id, worker_id=worker_id,
                        source_id=source_id, previous_source=previous_source, failure=None,
                    )
                raise
            except _CONNECTOR_PROVIDER_ERRORS as failure:
                if pool is not None and source_id is not None:
                    await _settle_provider_attempt(
                        jm, pool, jid=jid, lease_id=lease_id, worker_id=worker_id,
                        source_id=source_id, previous_source=previous_source, failure=failure,
                    )
            except _CONNECTOR_NONCRITICAL_EXCEPTIONS as _e:
                from tldw_Server_API.app.core.External_Sources.connectors_service import SourceSyncReservationLost

                if isinstance(_e, SourceSyncReservationLost):
                    logger.debug(
                        "Connectors worker lost source reservation for source {} job {}",
                        source_id,
                        jid,
                    )
                    if lease_id is not None and jm.owns_live_lease(jid, lease_id):
                        jm.fail_job(
                            jid,
                            error=str(_e) or "source_reservation_lost",
                            retryable=False,
                            worker_id=worker_id,
                            lease_id=lease_id,
                            completion_token=lease_id,
                            enforce=True,
                        )
                    continue
                with contextlib.suppress(*_CONNECTOR_STATE_ERRORS):
                    if source_id:
                        from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
                        from tldw_Server_API.app.core.External_Sources.connectors_service import finish_source_sync_job

                        pool = await get_db_pool()
                        async with pool.transaction() as db:
                            await finish_source_sync_job(
                                db,
                                source_id=source_id,
                                job_id=str(jid),
                                outcome="failure",
                                error=str(_e),
                            )
                jm.fail_job(
                    jid,
                    error=str(_e),
                    retryable=isinstance(
                        _e,
                        (_ConnectorPDFConversionError, _FileBootstrapIncomplete, MembershipReadError),
                    ),
                    worker_id=worker_id,
                    lease_id=lease_id,
                    completion_token=lease_id,
                )
        except _CONNECTOR_STATE_ERRORS:
            await asyncio.sleep(poll_sleep)


async def start_connectors_worker(stop_event: asyncio.Event | None = None) -> asyncio.Task | None:
    enabled = env_flag_enabled("CONNECTORS_WORKER_ENABLED")
    if not enabled:
        return None
    managed_stop_event = stop_event or asyncio.Event()
    task = asyncio.create_task(run_connectors_worker(managed_stop_event), name="connectors-worker")
    return task


def _is_unauthorized(err: Exception) -> bool:
    """Use a structured provider status when available."""
    status = _extract_error_status_code(err)
    if status is not None:
        return status == 401
    # Older provider adapters report the status in their error message.
    message = str(err).lower()
    return "401" in message or "unauthorized" in message


async def _unbound_change_in_source(
    change: FileSyncChange,
    *,
    source_type: str | None,
    remote_id: str,
    recursive: bool,
    fetch_metadata,
) -> bool:
    """Account-wide feeds can introduce files in an unrelated folder during the scan."""
    if source_type == "file":
        return change.remote_id == remote_id
    if remote_id == "root" and recursive:
        return True
    parent = change.remote_parent_id
    if not parent:
        return False
    folder = remote_id
    if folder == "root":
        root = await fetch_metadata("root")
        folder = (root or {}).get("remote_id")
    visited: set[str] = set()
    while parent and parent not in visited:
        if parent == folder:
            return True
        if not recursive:
            return False
        visited.add(parent)
        try:
            ancestor = await fetch_metadata(parent) or {}
        except httpx.HTTPStatusError as exc:
            if getattr(exc.response, "status_code", None) in {403, 404}:
                return False
            raise
        parent = ancestor.get("remote_parent_id") or (ancestor.get("parents") or [None])[0]
    return False


async def _load_import_policy(
    pool: Any, db: Any, user_id: int, policy_org_id: int | None,
) -> dict[str, Any]:
    """Recheck the selected organization at execution without silently changing scope."""
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import list_memberships_for_user
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.External_Sources.connectors_service import get_policy
    from tldw_Server_API.app.core.External_Sources.policy import get_default_policy_from_env

    if policy_org_id is None:
        # Keep the legacy best-effort fallback only for jobs with no request scope.
        try:
            org_ids: set[int] = set()
            if pool is not None:
                try:
                    org_rows = await AuthnzOrgsTeamsRepo(pool).list_org_memberships_for_user(user_id, conn=db)
                    org_ids = {
                        int(row["org_id"])
                        for row in org_rows
                        if row.get("status") is None or str(row.get("status")).strip().lower() == "active"
                    }
                except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
                    org_ids = set()
            if not org_ids:
                memberships = await list_memberships_for_user(user_id)
                org_ids = {int(m["org_id"]) for m in memberships}
            if len(org_ids) <= 1:
                org_id = next(iter(org_ids), 1)
                return await get_policy(db, org_id) or get_default_policy_from_env(org_id)
        except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
            return get_default_policy_from_env(1)
        raise ValueError("Ambiguous connector organization membership")

    repo = AuthnzOrgsTeamsRepo(pool)
    rows = await repo.list_org_memberships_for_user(user_id, conn=db)
    active = any(
        row["org_id"] == policy_org_id
        and (row.get("status") is None or str(row.get("status")).strip().lower() == "active")
        and row.get("org_is_active", True) is not False
        for row in rows
    )
    if active and pool is not None and hasattr(pool, "fetchall"):
        active_scope_rows = await repo.list_active_scope_memberships_for_user(user_id)
        active = any(int(row["org_id"]) == policy_org_id for row in active_scope_rows)
    if not active:
        settings = get_settings()
        if rows or policy_org_id != 1 or settings.AUTH_MODE != "single_user" or user_id != settings.SINGLE_USER_FIXED_ID:
            raise ValueError("Connector organization membership is no longer active")
    return await get_policy(db, policy_org_id) or get_default_policy_from_env(policy_org_id)


async def _process_import_job(
    jm: Any,
    jid: int,
    lease_id: str | None,
    worker_id: str,
    source_id: int,
    user_id: int,
    *,
    job_type: str = "import",
    policy_org_id: int | None = None,
) -> bool | None:
    """Own the media handle for the complete attempt, including cancellation and acknowledgement."""
    policy_token = _CONNECTOR_POLICY_ORG_ID.set(policy_org_id)
    try:
        with contextlib.ExitStack() as resources:
            return await _import_connector_source(
                jm, jid, lease_id, worker_id, source_id, user_id,
                job_type=job_type, resources=resources,
            )
    finally:
        _CONNECTOR_POLICY_ORG_ID.reset(policy_token)


async def _enumerate_connector_pages(
    *,
    provider: str,
    src: dict[str, Any],
    remote_id: str | None,
    options: dict[str, Any],
    source_id: int,
    conn: Any,
    acct: Any,
    graph_items: list[dict[str, Any]],
    attempt_with_refresh: Any,
    gmail_previous_cursor: str | None,
    gmail_cursor_recovery_window_days: int,
    gmail_cursor_recovery_max_messages: int,
    gmail_state: dict[str, Any],
) -> AsyncIterator[list[dict[str, Any]]]:
    """Stream independent pages. Graph and history must resolve cross-page changes first."""
    page_size = 100
    recursive = bool(options.get("recursive", True))
    if provider == "onedrive":
        yield graph_items
    elif provider == "drive" and src.get("type") == "file":
        item = await attempt_with_refresh(conn.get_item_metadata, acct, remote_id)
        if item and not item.get("trashed"):
            yield [
                {
                    "id": item["remote_id"],
                    "name": item.get("remote_name"),
                    "mimeType": item.get("mime_type"),
                    "size": item.get("size"),
                    "modifiedTime": item.get("modified_time"),
                    "remote_revision": item.get("remote_revision"),
                    "md5Checksum": item.get("remote_hash"),
                    "remote_parent_id": (item.get("parents") or [None])[0],
                }
            ]
    elif provider == "drive":
        queue = deque([remote_id or "root"])
        seen_folders = set(queue)
        while queue:
            parent = queue.popleft()
            cursor = None
            while True:
                batch, cursor = await attempt_with_refresh(
                    conn.list_files, acct, parent, page_size=page_size, cursor=cursor
                )
                page = []
                for row in batch or ():
                    page.append({**row, "remote_parent_id": row.get("remote_parent_id") or parent})
                    if recursive and row.get("is_folder") and row.get("id"):
                        folder = str(row["id"])
                        if folder not in seen_folders:
                            seen_folders.add(folder)
                            queue.append(folder)
                yield page
                if not cursor:
                    break
    elif provider == "notion":
        typ = str(src.get("type"))
        if typ == "page":
            yield [{"id": remote_id, "name": src.get("path") or remote_id, "mimeType": "text/markdown"}]
            return
        cursor = None
        while True:
            batch, cursor = await attempt_with_refresh(
                conn.list_sources,
                acct,
                parent_remote_id=remote_id if typ == "database" else None,
                page_size=page_size,
                cursor=cursor,
            )
            yield batch or []
            if not cursor:
                break
    elif provider == "gmail":
        cursor = None
        query = str(options.get("query") or "").strip() or None
        max_messages = _safe_int_or_zero(options.get("max_messages"))
        label_id = None
        remote_hint = (remote_id or "").strip()
        if remote_hint and remote_hint.lower() not in {"root", "all"}:
            label_id = remote_hint
        can_use_history_api = bool(
            gmail_previous_cursor and hasattr(conn, "list_history")
        )
        if can_use_history_api:
            from tldw_Server_API.app.core.External_Sources.gmail import merge_gmail_history_item

            history_items: dict[str, dict[str, Any]] = {}
            while True:
                try:
                    batch, cursor, history_cursor = await attempt_with_refresh(
                        conn.list_history,
                        acct,
                        start_history_id=gmail_previous_cursor,
                        label_id=label_id,
                        page_size=page_size,
                        cursor=cursor,
                    )
                except _GMAIL_OPERATION_ERRORS as exc:
                    if not _is_gmail_history_cursor_invalid(exc):
                        raise
                    gmail_state["cursor_candidate"] = None
                    gmail_state["cursor_recovery_active"] = True
                    logger.warning("Gmail history cursor invalid for source {} ({})", source_id, type(exc).__name__)
                    break
                gmail_state["cursor_candidate"] = _merge_gmail_history_cursor(
                    gmail_state["cursor_candidate"],
                    history_cursor,
                )
                for row in batch or ():
                    if isinstance(row, dict):
                        merge_gmail_history_item(history_items, row)
                if not cursor:
                    gmail_state["history_enumerated"] = True
                    yield list(history_items.values())
                    return
        if gmail_state["cursor_recovery_active"] or not can_use_history_api:
            replay_query = query
            replay_limit = max_messages
            if gmail_state["cursor_recovery_active"]:
                replay_query = _append_query_term(
                    query,
                    f"newer_than:{gmail_cursor_recovery_window_days}d",
                )
                replay_limit = gmail_cursor_recovery_max_messages
                if max_messages > 0:
                    replay_limit = min(replay_limit, max_messages)
            seen_ids: set[str] = set()
            cursor = None
            while True:
                batch, cursor = await attempt_with_refresh(
                    conn.list_messages,
                    acct,
                    label_id=label_id,
                    page_size=page_size,
                    cursor=cursor,
                    query=replay_query,
                )
                page = []
                for row in batch or ():
                    if not isinstance(row, dict):
                        continue
                    msg_id = str(row.get("id") or "").strip()
                    if not msg_id or msg_id in seen_ids:
                        continue
                    seen_ids.add(msg_id)
                    page.append(row)
                    if replay_limit > 0 and len(seen_ids) >= replay_limit:
                        break
                yield page
                if not cursor or (replay_limit > 0 and len(seen_ids) >= replay_limit):
                    break


async def _import_connector_source(
    jm,
    jid: int,
    lease_id: str | None,
    worker_id: str,
    source_id: int,
    user_id: int,
    *,
    job_type: str,
    resources: contextlib.ExitStack,
) -> bool | None:
    """Ingest a source and report whether Gmail acknowledged its own source reservation."""
    policy_org_id = _CONNECTOR_POLICY_ORG_ID.get()
    managed_gmail_ctx = _GMAIL_MANAGED_RUN_CONTEXT.get()
    manage_gmail_source = managed_gmail_ctx is not None
    previous_source = managed_gmail_ctx.previous_source if managed_gmail_ctx is not None else None
    # DB access
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.External_Sources import get_connector_by_name
    from tldw_Server_API.app.core.External_Sources.connectors_service import (
        FILE_SYNC_PROVIDERS,
        REFERENCE_MANAGER_PROVIDERS,
        get_account_for_user,
        get_account_tokens,
        get_external_item_binding,
        get_source_by_id,
        get_source_sync_state,
        record_ingested_item,
        should_ingest_item,
        update_account_tokens,
        upsert_source_sync_state,
    )

    pool = await get_db_pool()
    async with pool.transaction() as db:
        src = await get_source_by_id(db, user_id, source_id)
        if not src:
            raise ValueError("source not found or not owned by user")
        provider = str(src.get("provider"))
        account_id = int(src.get("account_id"))
        options = src.get("options") or {}
        remote_id = str(src.get("remote_id"))
        account_row = {}
        if provider in REFERENCE_MANAGER_PROVIDERS:
            account_row = await get_account_for_user(db, user_id, account_id) or {}
        tokens = await get_account_tokens(db, user_id, account_id)
        acct = dict(account_row)
        acct["tokens"] = dict(tokens or {})
        acct.setdefault("email", src.get("email"))
        for key, value in dict(tokens or {}).items():
            if key in {"access_token", "refresh_token"} or value in (None, ""):
                continue
            acct.setdefault(str(key), value)
        policy = await _load_import_policy(pool, db, user_id, policy_org_id)

    # Prepare connector
    conn = get_connector_by_name(provider)

    async def _attempt_with_refresh(call_coro, *args, **kwargs):
        try:
            return await call_coro(*args, **kwargs)
        except _CONNECTOR_NONCRITICAL_EXCEPTIONS as err:
            refresh = getattr(conn, "refresh_access_token", None)
            refresh_token = acct["tokens"].get("refresh_token")
            if not _is_unauthorized(err) or not refresh_token or not callable(refresh):
                raise
            new_tokens = await refresh(refresh_token)
            if not new_tokens or not new_tokens.get("access_token"):
                raise
            async with pool.transaction() as db:
                saved = await update_account_tokens(db, user_id, account_id, new_tokens)
            if not saved:
                raise
            acct["tokens"].update(new_tokens)
            return await call_coro(*args, **kwargs)

    async def _renew_reference_manager_lease_until_stopped(stop_event: asyncio.Event) -> None:
        if not lease_id:
            return

        while not stop_event.is_set():
            try:
                renewed = jm.renew_job_lease(
                    jid,
                    seconds=120,
                    worker_id=worker_id,
                    lease_id=lease_id,
                )
                if not renewed:
                    logger.warning("Lease renewal failed for job {}, stopping heartbeat", jid)
                    return
            except _CONNECTOR_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Lease renewal error for job {}: {}", jid, exc)

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=30)
            except TimeoutError:
                continue

    # Prepare DB instance
    mdb = _create_connector_media_db(user_id)
    resources.callback(_close_connector_media_db, mdb)

    gmail_sync_state_supported = bool(
        provider == "gmail"
        and hasattr(mdb, "get_email_sync_state")
        and hasattr(mdb, "mark_email_sync_run_started")
        and hasattr(mdb, "mark_email_sync_run_succeeded")
        and hasattr(mdb, "mark_email_sync_run_failed")
    )
    gmail_previous_cursor: str | None = None
    gmail_cursor_candidate: str | None = None
    gmail_sync_errors: set[str] = set()
    gmail_sync_source_key = str(source_id)
    gmail_sync_tenant_id = str(user_id)
    gmail_previous_success_at: datetime | None = None
    gmail_latest_message_internal_at: datetime | None = None
    gmail_run_status: str | None = None
    gmail_failure_reason: str | None = None
    gmail_failure_detail: str | None = None
    gmail_history_enumerated = False
    gmail_cursor_recovery_active = False
    gmail_cursor_recovery_window_days = _safe_positive_int(
        os.getenv("EMAIL_SYNC_CURSOR_RECOVERY_WINDOW_DAYS"),
        7,
    )
    gmail_cursor_recovery_max_messages = _safe_positive_int(
        os.getenv("EMAIL_SYNC_CURSOR_RECOVERY_MAX_MESSAGES"),
        2000,
    )
    state: dict[str, Any] | None = None
    gmail_ctx = _GmailSettlementContext(
        jm=jm, pool=pool, mdb=mdb, jid=jid, lease_id=lease_id, worker_id=worker_id, source_id=source_id,
        user_id=user_id, manage_gmail_source=manage_gmail_source,
        gmail_sync_state_supported=gmail_sync_state_supported, previous_source=previous_source,
    )

    if gmail_sync_state_supported:
        try:
            state = mdb.get_email_sync_state(
                provider="gmail",
                source_key=gmail_sync_source_key,
                tenant_id=gmail_sync_tenant_id,
            )
            retry_count = int((state or {}).get("retry_backoff_count") or 0)
            last_error = str((state or {}).get("error_state") or "").strip()
            if retry_count > 0 and last_error:
                max_attempts, base_seconds, max_backoff_seconds = _gmail_retry_policy()
                backoff_seconds = _compute_exponential_backoff_seconds(
                    retry_count,
                    base_seconds=base_seconds,
                    max_backoff_seconds=max_backoff_seconds,
                )
                skipped_result = None
                if retry_count >= max_attempts:
                    logger.warning(
                        "gmail sync retry budget exhausted for source_id={} user_id={} "
                        "(retry_count={}, max_attempts={})",
                        source_id,
                        user_id,
                        retry_count,
                        max_attempts,
                    )
                    skipped_result = {
                        "processed": 0,
                        "total": 0,
                        "skipped": "retry_budget_exhausted",
                        "retry_backoff_count": retry_count,
                        "retry_backoff_seconds": backoff_seconds,
                        "last_error": last_error,
                    }

                last_run_at = _parse_iso_utc((state or {}).get("last_run_at"))
                if skipped_result is None and last_run_at is not None:
                    retry_after_ts = last_run_at.timestamp() + float(backoff_seconds)
                    now_ts = datetime.now(timezone.utc).timestamp()
                    if now_ts < retry_after_ts:
                        retry_after_iso = datetime.fromtimestamp(
                            retry_after_ts,
                            tz=timezone.utc,
                        ).isoformat()
                        logger.info(
                            "gmail sync backoff active for source_id={} user_id={} (retry_count={}, retry_after={})",
                            source_id,
                            user_id,
                            retry_count,
                            retry_after_iso,
                        )
                        skipped_result = {
                            "processed": 0,
                            "total": 0,
                            "skipped": "backoff_active",
                            "retry_backoff_count": retry_count,
                            "retry_backoff_seconds": backoff_seconds,
                            "retry_after": retry_after_iso,
                            "last_error": last_error,
                        }
                if skipped_result is not None:
                    await _settle_gmail_source(replace(gmail_ctx, previous_state=state), "skipped", skipped_result, last_error)
                    if not manage_gmail_source:
                        jm.complete_job(jid, result=skipped_result, worker_id=worker_id, lease_id=lease_id,
                                        completion_token=lease_id)
                    _email_sync_metrics_increment(
                        "email_sync_runs_total",
                        labels=_email_sync_metric_labels(provider="gmail", status="skipped"),
                    )
                    return manage_gmail_source

            gmail_previous_cursor = _normalize_gmail_history_cursor((state or {}).get("cursor"))
            gmail_previous_success_at = _parse_iso_utc((state or {}).get("last_success_at"))
            mdb.mark_email_sync_run_started(
                provider="gmail",
                source_key=gmail_sync_source_key,
                tenant_id=gmail_sync_tenant_id,
                cursor=gmail_previous_cursor,
            )
        except (_GmailSyncFailure, _GmailLeaseLost):
            raise
        except _GMAIL_OPERATION_ERRORS:
            _mark_gmail_sync_failed(gmail_ctx, "checkpoint_start_failed")
            raise _GmailSyncFailure("checkpoint_start_failed", {"processed": 0, "total": 0, "failed": 0},
                                    mailbox_error="checkpoint_start_failed") from None

    async def _enumerate_items() -> AsyncIterator[tuple[int, int, dict[str, Any]]]:
        """Count discovered items including policy skips, without reading ahead."""
        nonlocal gmail_cursor_candidate
        nonlocal gmail_cursor_recovery_active, gmail_history_enumerated
        gmail_state: dict[str, Any] = {
            "cursor_candidate": gmail_cursor_candidate,
            "cursor_recovery_active": gmail_cursor_recovery_active,
            "history_enumerated": gmail_history_enumerated,
        }
        discovered = 0
        async for page in _enumerate_connector_pages(
            provider=provider,
            src=src,
            remote_id=remote_id,
            options=options,
            source_id=source_id,
            conn=conn,
            acct=acct,
            graph_items=graph_items,
            attempt_with_refresh=_attempt_with_refresh,
            gmail_previous_cursor=gmail_previous_cursor,
            gmail_cursor_recovery_window_days=gmail_cursor_recovery_window_days,
            gmail_cursor_recovery_max_messages=gmail_cursor_recovery_max_messages,
            gmail_state=gmail_state,
        ):
            gmail_cursor_candidate = gmail_state["cursor_candidate"]
            gmail_cursor_recovery_active = gmail_state["cursor_recovery_active"]
            gmail_history_enumerated = gmail_state["history_enumerated"]
            start = discovered
            discovered += len(page)
            for index, item in enumerate(page, start):
                yield index, discovered, item

    graph_items: list[dict[str, Any]] = []
    processed = 0
    total = 0 if provider == "gmail" else 1
    failed = 0
    degraded = 0
    deferred = 0
    retryable_files = 0
    bootstrap_sync_storage_enabled = False
    bootstrap_cursor = None
    file_sync_state: dict[str, Any] = {}
    # Policy helpers
    allowed_export_formats = [str(f).lower() for f in (policy.get("allowed_export_formats") or [])]
    allowed_export_set = set(allowed_export_formats)
    allowed_file_types = [str(t).lower() for t in (policy.get("allowed_file_types") or [])]
    max_file_size_mb = int(policy.get("max_file_size_mb") or 0)
    max_bytes = max_file_size_mb * 1024 * 1024 if max_file_size_mb > 0 else None
    include_types = [str(x).lower() for x in (options.get("include_types") or [])]
    exclude_patterns = [str(x) for x in (options.get("exclude_patterns") or [])]
    export_overrides = {str(k): str(v).lower() for k, v in (options.get("export_format_overrides") or {}).items()}
    file_policy = _FileSyncPolicy(
        include_types=include_types,
        exclude_patterns=exclude_patterns,
        allowed_file_types=allowed_file_types,
        allowed_export_formats=allowed_export_formats,
        allowed_export_set=allowed_export_set,
        export_overrides=export_overrides,
        max_bytes=max_bytes,
    )
    try:
        from tldw_Server_API.app.core.config import settings as app_settings

        email_native_persist_enabled = bool(
            app_settings.get("EMAIL_NATIVE_PERSIST_ENABLED", True)
        )
    except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
        email_native_persist_enabled = True

    async def _process_subscription_renewal() -> bool:
        if job_type != "subscription_renewal":
            return False
        if provider not in FILE_SYNC_PROVIDERS or not hasattr(conn, "renew_webhook"):
            jm.complete_job(
                jid,
                result={"processed": 0, "total": 0, "skipped": "unsupported_provider"},
                worker_id=worker_id,
                lease_id=lease_id,
                completion_token=lease_id,
            )
            return True

        from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncWebhookSubscription

        async with pool.transaction() as db:
            sync_state = await get_source_sync_state(db, source_id=source_id) or {}
        subscription_id = str(sync_state.get("webhook_subscription_id") or "").strip() or None
        expires_at = str(sync_state.get("webhook_expires_at") or "").strip() or None
        webhook_metadata = dict(sync_state.get("webhook_metadata") or {})
        if not subscription_id:
            jm.complete_job(
                jid,
                result={"processed": 0, "total": 0, "skipped": "missing_subscription"},
                worker_id=worker_id,
                lease_id=lease_id,
                completion_token=lease_id,
            )
            return True

        current = FileSyncWebhookSubscription(
            subscription_id=subscription_id,
            expires_at=expires_at,
            metadata=webhook_metadata,
        )
        if provider == "drive":
            from tldw_Server_API.app.core.External_Sources.drive_watch import handoff_drive_watch

            renewed = await handoff_drive_watch(
                pool,
                source_id=source_id,
                job_id=str(jid),
                current=current,
                register=lambda watch: _attempt_with_refresh(conn.renew_webhook, acct, subscription=watch),
                stop=lambda watch: _attempt_with_refresh(conn.revoke_webhook, acct, subscription=watch),
                check_lease=require_file_lease,
            )
        else:
            renewed = await _attempt_with_refresh(conn.renew_webhook, acct, subscription=current)
            if not renewed or not renewed.subscription_id:
                message = f"Webhook renewal failed for provider={provider} source_id={source_id}"
                raise ValueError(message)

            async with pool.transaction() as db:
                await upsert_source_sync_state(
                    db,
                    source_id=source_id,
                    webhook_status="active",
                    webhook_subscription_id=renewed.subscription_id,
                    webhook_expires_at=renewed.expires_at,
                    webhook_metadata=renewed.metadata or webhook_metadata,
                    last_error=None,
                )
        completion_options: dict[str, Any] = {}
        if provider == "drive":
            completion_options = {"enforce": True, "require_live_lease": True}
        acknowledged = jm.complete_job(
            jid,
            result={
                "processed": 1,
                "total": 1,
                "subscription_id": renewed.subscription_id,
                "webhook_expires_at": renewed.expires_at,
            },
            worker_id=worker_id,
            lease_id=lease_id,
            completion_token=lease_id,
            **completion_options,
        )
        if provider == "drive" and acknowledged is False:
            raise _FileSyncLeaseLost
        return True

    def require_file_lease() -> None:
        if jm.renew_job_lease(jid, seconds=120, worker_id=worker_id, lease_id=lease_id, enforce=True) is False:
            raise _FileSyncLeaseLost

    try:
        if await _process_subscription_renewal():
            return None
        file_sync_counts, file_sync_state = await _process_file_sync_changes(
            pool=pool,
            mdb=mdb,
            conn=conn,
            acct=acct,
            jm=jm,
            jid=jid,
            lease_id=lease_id,
            worker_id=worker_id,
            source_id=source_id,
            provider=provider,
            source=src,
            attempt_with_refresh=_attempt_with_refresh,
            require_file_lease=require_file_lease,
            file_policy=file_policy,
        )
        if file_sync_counts is not None:
            processed = file_sync_counts["processed"]
            total = file_sync_counts["total"]
            failed = file_sync_counts["failed"]
            degraded = file_sync_counts["degraded"]
            deferred = file_sync_counts["deferred"]
            retryable_files = file_sync_counts["retryable_files"]
        else:
            if provider in REFERENCE_MANAGER_PROVIDERS:
                from tldw_Server_API.app.core.External_Sources.reference_manager_import import (
                    sync_reference_manager_source,
                )

                async with pool.transaction() as db:
                    reference_sync_state = await get_source_sync_state(
                        db,
                        source_id=source_id,
                    ) or {}
                    await upsert_source_sync_state(
                        db,
                        source_id=source_id,
                        last_sync_started_at=_utc_now_db_text(),
                        last_error=None,
                    )
                heartbeat_stop = asyncio.Event()
                heartbeat_task = asyncio.create_task(
                    _renew_reference_manager_lease_until_stopped(heartbeat_stop)
                )
                try:
                    reference_result = await sync_reference_manager_source(
                        connectors_pool=pool,
                        connector=conn,
                        account=acct,
                        source=src,
                        sync_state=reference_sync_state,
                        media_db=mdb,
                        job_id=str(jid),
                        convert_bytes_to_text=_convert_document_bytes_to_text,
                        allowed_file_types=allowed_file_types,
                        max_bytes=max_bytes,
                    )
                finally:
                    heartbeat_stop.set()
                    await heartbeat_task

                processed = int(reference_result.get("processed") or 0)
                total = int(reference_result.get("total") or 0)
                failed = int(reference_result.get("failed") or 0)
                if "cursor" in reference_result:
                    cursor_value = reference_result.get("cursor")
                else:
                    cursor_value = reference_sync_state.get("cursor")
                final_cursor = str(cursor_value).strip() or None if cursor_value is not None else None
                result_payload = {
                    "processed": processed,
                    "total": total,
                    "failed": failed,
                    "imported": int(reference_result.get("imported") or 0),
                    "duplicates": int(reference_result.get("duplicates") or 0),
                    "metadata_only": int(reference_result.get("metadata_only") or 0),
                    "attachment_skips": reference_result.get("attachment_skips", {}),
                }
                async with pool.transaction() as db:
                    await upsert_source_sync_state(
                        db,
                        source_id=source_id,
                        cursor=final_cursor,
                        last_sync_succeeded_at=_utc_now_db_text(),
                        last_error=None,
                    )
                jm.complete_job(
                    jid,
                    result=result_payload,
                    worker_id=worker_id,
                    lease_id=lease_id,
                    completion_token=lease_id,
                )
                return None
            bootstrap_file_sync_scan = provider in FILE_SYNC_PROVIDERS
            if bootstrap_file_sync_scan:
                async with pool.transaction() as db:
                    bootstrap_sync_storage_enabled = _supports_connector_sync_storage(db)
            if bootstrap_file_sync_scan and bootstrap_sync_storage_enabled:
                bootstrap_cursor = file_sync_state.get("bootstrap_cursor")
                if (
                    not bootstrap_cursor
                    and provider == "drive"
                    and not file_sync_state.get("last_bootstrap_at")
                    and not bool(file_sync_state.get("needs_full_rescan"))
                ):
                    bootstrap_cursor = file_sync_state.get("cursor")
                try:
                    if provider == "drive":
                        if not bootstrap_cursor:
                            bootstrap_cursor = await _attempt_with_refresh(conn.get_start_page_token, acct)
                        if not bootstrap_cursor:
                            raise _FileBootstrapIncomplete("Drive did not return a starting change position")
                    else:
                        graph_items, graph_cursor = await _attempt_with_refresh(
                            conn.list_snapshot,
                            acct,
                            remote_id,
                            recursive=bool(options.get("recursive", True)),
                            source_type=str(src.get("type")),
                        )
                        bootstrap_cursor = bootstrap_cursor or graph_cursor
                    async with pool.transaction() as db:
                        require_file_lease()
                        await upsert_source_sync_state(
                            db, source_id=source_id, bootstrap_cursor=bootstrap_cursor,
                            last_sync_started_at=_utc_now_db_text(), last_error=None,
                        )
                except (asyncio.CancelledError, _FileSyncLeaseLost, _FileBootstrapIncomplete, *_CONNECTOR_PROVIDER_ERRORS):
                    raise
                except _CONNECTOR_NONCRITICAL_EXCEPTIONS as exc:
                    raise _FileBootstrapIncomplete("Connector catalog enumeration failed") from exc
            pct = 0
            async for idx, total, it in _enumerate_items():
                try:
                    # A newly discovered page must not move the progress indicator backwards.
                    pct = max(pct, idx * 100 // total)
                    jm.renew_job_lease(
                        jid,
                        seconds=120,
                        worker_id=worker_id,
                        lease_id=lease_id,
                        progress_percent=pct,
                    )
                except _CONNECTOR_NONCRITICAL_EXCEPTIONS:
                    pass
                if provider == "gmail":
                    fid = str(it.get("id") or "").strip()
                    if not fid:
                        continue
                    history_id_hint = _normalize_gmail_history_cursor(it.get("historyId"))
                    gmail_cursor_candidate = _merge_gmail_history_cursor(
                        gmail_cursor_candidate,
                        history_id_hint,
                    )
                    history_message_added = bool(it.get("message_added"))
                    history_message_deleted = bool(it.get("message_deleted"))

                    labels_added_raw = it.get("labels_added")
                    labels_removed_raw = it.get("labels_removed")
                    labels_added: list[str] = []
                    labels_removed: list[str] = []
                    if isinstance(labels_added_raw, list):
                        seen_added: set[str] = set()
                        for label in labels_added_raw:
                            label_text = str(label or "").strip()
                            key = label_text.lower()
                            if not label_text or key in seen_added:
                                continue
                            seen_added.add(key)
                            labels_added.append(label_text)
                    if isinstance(labels_removed_raw, list):
                        seen_removed: set[str] = set()
                        for label in labels_removed_raw:
                            label_text = str(label or "").strip()
                            key = label_text.lower()
                            if not label_text or key in seen_removed:
                                continue
                            seen_removed.add(key)
                            labels_removed.append(label_text)

                    if (
                        history_message_deleted
                        and not history_message_added
                        and hasattr(mdb, "reconcile_email_message_state")
                    ):
                        try:
                            state_res = mdb.reconcile_email_message_state(
                                provider="gmail",
                                source_key=str(source_id),
                                source_message_id=fid,
                                tenant_id=str(user_id),
                                deleted=True,
                            )
                            if bool((state_res or {}).get("applied")):
                                processed += 1
                            elif (state_res or {}).get("reason") == "delete_failed":
                                failed += _record_gmail_item_error(gmail_sync_errors, source_id, "state_reconcile")
                            continue
                        except _GMAIL_OPERATION_ERRORS as e:
                            failed += _record_gmail_item_error(gmail_sync_errors, source_id, "state_reconcile", e)
                            continue

                    if (
                        not history_message_added
                        and not history_message_deleted
                        and (labels_added or labels_removed)
                        and hasattr(mdb, "apply_email_label_delta")
                    ):
                        try:
                            delta_res = mdb.apply_email_label_delta(
                                provider="gmail",
                                source_key=str(source_id),
                                source_message_id=fid,
                                labels_added=labels_added,
                                labels_removed=labels_removed,
                                tenant_id=str(user_id),
                            )
                            if bool((delta_res or {}).get("applied")):
                                processed += 1
                                continue
                            # If we cannot resolve the local message yet, fall back to full fetch.
                            delta_reason = str((delta_res or {}).get("reason") or "").strip().lower()
                            if delta_reason not in {"message_not_found", "source_not_found"}:
                                continue
                        except _GMAIL_OPERATION_ERRORS as e:
                            failed += _record_gmail_item_error(gmail_sync_errors, source_id, "label_delta", e)
                            continue

                    try:
                        message = await _attempt_with_refresh(conn.get_message, acct, message_id=fid, format="full")
                    except _GMAIL_OPERATION_ERRORS as e:
                        failed += _record_gmail_item_error(gmail_sync_errors, source_id, "get_message", e)
                        continue

                    payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
                    headers_map = _gmail_headers_map(payload)
                    subject = str(headers_map.get("subject") or "").strip() or f"Gmail message {fid}"
                    from_text = str(headers_map.get("from") or "").strip() or None
                    to_text = str(headers_map.get("to") or "").strip() or None
                    cc_text = str(headers_map.get("cc") or "").strip() or None
                    bcc_text = str(headers_map.get("bcc") or "").strip() or None
                    message_id_header = str(headers_map.get("message-id") or "").strip() or None
                    date_header = str(headers_map.get("date") or "").strip() or None

                    body_text = _collect_gmail_body_text(payload)
                    if not body_text:
                        body_text = str(message.get("snippet") or "").strip()

                    attachments = _collect_gmail_attachments(payload)
                    label_ids: list[str] = []
                    seen_labels: set[str] = set()
                    for label in (message.get("labelIds") or []):
                        label_text = str(label).strip()
                        if not label_text:
                            continue
                        key = label_text.lower()
                        if key in seen_labels:
                            continue
                        seen_labels.add(key)
                        label_ids.append(label_text)
                    internal_date = _gmail_internal_date_iso(message)
                    internal_date_dt = _parse_iso_utc(internal_date)
                    if internal_date_dt is not None:
                        if (
                            gmail_latest_message_internal_at is None
                            or internal_date_dt > gmail_latest_message_internal_at
                        ):
                            gmail_latest_message_internal_at = internal_date_dt
                    history_id = str(message.get("historyId") or "").strip() or None
                    if not gmail_history_enumerated:
                        # A full-message read may be newer than the enumerated history window.
                        gmail_cursor_candidate = _merge_gmail_history_cursor(gmail_cursor_candidate, history_id)
                    content_hash = hashlib.sha256(body_text.encode()).hexdigest() if body_text else None

                    try:
                        async with pool.transaction() as db:
                            # Labels and other native metadata can change without a new body or delivery date,
                            # while a body hash change still requires reimport even if historyId is unchanged.
                            use_native_revision = email_native_persist_enabled and bool(history_id)
                            should = await should_ingest_item(
                                db, source_id=source_id, provider=provider, external_id=fid, version=history_id,
                                modified_at=None if use_native_revision else internal_date,
                                content_hash=None if use_native_revision else content_hash,
                            )
                            if not should and use_native_revision and content_hash:
                                should = await should_ingest_item(
                                    db, source_id=source_id, provider=provider, external_id=fid,
                                    version=None, modified_at=None, content_hash=content_hash,
                                )
                        if not should and (
                            not email_native_persist_enabled
                            or has_persisted_email_graph(
                                mdb, tenant_id=str(user_id), provider=provider, source_key=str(source_id), message_id=fid,
                                revision=history_id,
                            )
                        ):
                            continue
                    except _GMAIL_OPERATION_ERRORS as e:
                        failed += _record_gmail_item_error(gmail_sync_errors, source_id, "revision_check", e)
                        continue

                    metadata_map: dict[str, Any] = {
                        "source": "gmail_connector",
                        "labels": label_ids,
                        "email": {
                            "source_message_id": fid,
                            "message_id": message_id_header,
                            "subject": subject,
                            "date": date_header,
                            "internal_date": internal_date,
                            "body_was_empty": not bool(body_text),
                            "from": from_text,
                            "to": to_text,
                            "cc": cc_text,
                            "bcc": bcc_text,
                            "labels": label_ids,
                            "headers_map": headers_map,
                            "attachments": attachments,
                        },
                    }
                    safe_metadata_json = json.dumps(metadata_map, ensure_ascii=False)

                    url = f"gmail://{source_id}/{fid}"
                    try:
                        media_id, _, _ = _ingest_connector_media(
                            media_db=mdb,
                            url=url,
                            title=subject,
                            media_type="email",
                            content=body_text or f"[empty content for gmail:{fid}]",
                            keywords=[],
                            safe_metadata=safe_metadata_json,
                            author=from_text,
                            ingestion_date=internal_date,
                            overwrite=False,
                        )
                    except _GMAIL_OPERATION_ERRORS as e:
                        failed += _record_gmail_item_error(gmail_sync_errors, source_id, "ingest", e)
                        continue

                    if not media_id:
                        failed += _record_gmail_item_error(gmail_sync_errors, source_id, "ingest")
                        continue

                    if email_native_persist_enabled:
                        try:
                            saved_metadata, saved_body = read_persisted_email_content(
                                mdb, int(media_id), tenant_id=str(user_id),
                            )
                            # Labels are live provider state, even when immutable mail content is retained.
                            saved_metadata["labels"] = label_ids
                            saved_metadata["gmail_history_id"] = history_id
                            saved_metadata["email"] = dict(saved_metadata.get("email") or {})
                            saved_metadata["email"]["labels"] = label_ids
                            if saved_metadata["email"].get(
                                "body_was_empty", saved_body == f"[empty content for gmail:{fid}]"
                            ):
                                saved_body = ""
                            mdb.upsert_email_message_graph(
                                media_id=int(media_id),
                                metadata=saved_metadata,
                                body_text=saved_body,
                                tenant_id=str(user_id),
                                provider="gmail",
                                source_key=str(source_id),
                                source_message_id=fid,
                                labels=label_ids,
                            )
                        except _GMAIL_OPERATION_ERRORS as e:
                            failed += _record_gmail_item_error(gmail_sync_errors, source_id, "native_graph", e)
                            continue

                    try:
                        async with pool.transaction() as db:
                            await record_ingested_item(
                                db,
                                source_id=source_id,
                                provider=provider,
                                external_id=fid,
                                name=subject,
                                mime="message/rfc822",
                                size=None,
                                version=history_id,
                                modified_at=internal_date,
                                content_hash=content_hash,
                            )
                    except _GMAIL_OPERATION_ERRORS as e:
                        failed += _record_gmail_item_error(gmail_sync_errors, source_id, "revision_marker", e)
                        continue
                    processed += 1
                    continue
                fid = str(it.get("id"))
                name = str(it.get("name") or fid)
                modified_at = it.get("modifiedTime") or it.get("last_edited_time")
                size = it.get("size")
                mime = it.get("mimeType") or ("text/markdown" if provider == "notion" else None)
                revision = it.get("remote_revision")
                # Graph can supply a weak ETag. Do not use it to skip the download
                # or as an immutable replay key for different document bodies.
                if not isinstance(revision, str) or not revision.strip() or revision.lstrip().startswith('W/"'):
                    revision = None
                version = revision or it.get("md5Checksum") or None

                skip_reason = _file_sync_skip_reason(
                    name=name,
                    mime=mime,
                    size=size,
                    is_folder=bool(it.get("is_folder"))
                    or str(it.get("mimeType") or "").startswith("application/vnd.google-apps.folder"),
                    include_types=include_types,
                    exclude_patterns=exclude_patterns,
                    allowed_file_types=allowed_file_types,
                    max_bytes=max_bytes,
                )
                if skip_reason:
                    continue

                # Determine desired export for Drive Google types according to policy/overrides
                export_mime = None
                if provider == "drive":
                    export_mime = _determine_drive_export_mime(
                        mime=mime,
                        allowed_export_formats=allowed_export_formats,
                        allowed_export_set=allowed_export_set,
                        export_overrides=export_overrides,
                    )

                binding = None
                revision_key = None
                if bootstrap_sync_storage_enabled:
                    if revision:
                        revision_key = _file_revision_effect_key(provider, source_id, fid, revision, export_mime)
                    try:
                        async with pool.transaction() as db:
                            binding = await get_external_item_binding(
                                db, source_id=source_id, provider=provider, external_id=fid
                            )
                        # Metadata-only updates can advance the binding revision without
                        # replacing the document. Verify its native receipt before skipping.
                        if (
                            revision_key
                            and binding
                            and binding.get("version") == revision
                            and binding.get("name") == name
                            and binding.get("mime") == mime
                            and binding.get("remote_parent_id") == it.get("remote_parent_id")
                            and binding.get("remote_path") == it.get("remote_path")
                            and (binding.get("provider_metadata") or {}).get("export_mime") == export_mime
                            and _live_file_version_uuid(mdb, binding) == revision_key
                        ):
                            continue
                    except (asyncio.CancelledError, _FileSyncLeaseLost):
                        raise
                    except Exception as exc:
                        logger.warning(
                            "File binding lookup failed for source={} item={} ({})", source_id, fid, type(exc).__name__
                        )
                        failed += 1
                        retryable_files += 1
                        continue

                # Download/export
                download_failed = False
                try:
                    if provider == "drive":
                        raw = await _attempt_with_refresh(conn.download_file, acct, fid, mime_type=mime, export_mime=export_mime)
                    else:
                        raw = await _attempt_with_refresh(conn.download_file, acct, fid) if provider == "notion" else await _attempt_with_refresh(conn.download_file, acct, fid, mime_type=mime)
                except (asyncio.CancelledError, _FileSyncLeaseLost):
                    raise
                except Exception as e:
                    provider_error = isinstance(e, _CONNECTOR_PROVIDER_ERRORS)
                    bootstrap = provider in FILE_SYNC_PROVIDERS and bootstrap_sync_storage_enabled
                    if provider_error and (not bootstrap or not _retryable_provider_error(e)):
                        raise
                    if bootstrap:
                        logger.warning("Connector download failed for {}:{} ({})", provider, fid, type(e).__name__)
                        failed += 1
                        retryable_files += 1
                        degraded += await _degrade_bootstrap_file_download_failure(
                            pool=pool,
                            jid=jid,
                            source_id=source_id,
                            provider=provider,
                            fid=fid,
                            name=name,
                            mime=mime,
                            size=size,
                            version=version,
                            modified_at=modified_at,
                            error=e,
                            require_file_lease=require_file_lease,
                        )
                        continue
                    if not isinstance(e, _CONNECTOR_NONCRITICAL_EXCEPTIONS):
                        raise
                    logger.warning(f"download failed for {provider}:{fid}: {e}")
                    raw = b""
                    download_failed = True

                effective_mime = (export_mime or mime or "").lower()
                try:
                    content_text = await _convert_document_bytes_to_text(
                        raw=raw,
                        name=name,
                        effective_mime=effective_mime,
                    )
                    content_hash = (
                        None
                        if download_failed
                        else hashlib.sha256(content_text.encode()).hexdigest()
                        if (content_text or bootstrap_sync_storage_enabled)
                        else None
                    )
                    if bootstrap_sync_storage_enabled:
                        # A weak version or matching timestamp cannot prove equal content.
                        # A degraded, missing, or metadata-drifted binding still needs reconciliation.
                        binding_metadata_matches = bool(
                            binding
                            and binding.get("name") == name
                            and binding.get("mime") == mime
                            and binding.get("remote_parent_id") == it.get("remote_parent_id")
                            and binding.get("remote_path") == it.get("remote_path")
                            and (binding.get("provider_metadata") or {}).get("export_mime") == export_mime
                            and (not revision or binding.get("version") == revision)
                        )
                        should = not (
                            binding is not None
                            and binding_metadata_matches
                            and binding.get("hash") == content_hash
                            and _live_file_version_uuid(mdb, binding)
                        )
                    else:
                        async with pool.transaction() as db:
                            should = await should_ingest_item(
                                db,
                                source_id=source_id,
                                provider=provider,
                                external_id=fid,
                                version=version,
                                modified_at=modified_at,
                                content_hash=content_hash,
                            )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    if not bootstrap_sync_storage_enabled:
                        raise
                    logger.warning("File snapshot conversion or deduplication failed for source={} item={}: {}", source_id, fid, type(e).__name__)
                    failed += 1
                    retryable_files += 1
                    continue
                if not should:
                    continue
                if provider in FILE_SYNC_PROVIDERS and bootstrap_sync_storage_enabled:
                    p_delta, f_delta, d_delta, r_delta = await _reconcile_bootstrap_file_item(
                        pool=pool,
                        mdb=mdb,
                        jid=jid,
                        source_id=source_id,
                        provider=provider,
                        item=it,
                        existing_binding=binding,
                        revision_key=revision_key,
                        fid=fid,
                        name=name,
                        mime=mime,
                        size=size,
                        version=version,
                        modified_at=modified_at,
                        content_text=content_text,
                        content_hash=content_hash,
                        export_mime=export_mime,
                        require_file_lease=require_file_lease,
                    )
                    processed += p_delta
                    failed += f_delta
                    degraded += d_delta
                    retryable_files += r_delta
                    continue

                # Ingest minimal record
                title = name
                url = f"{provider}://{fid}"
                ingested = False
                try:
                    _mid, _m_uuid, _msg = _ingest_connector_media(
                        media_db=mdb,
                        url=url,
                        title=title,
                        media_type="document",
                        content=content_text or f"[empty content for {provider}:{fid}]",
                        keywords=[],
                        overwrite=False,
                    )
                    processed += 1
                    ingested = True
                except _CONNECTOR_NONCRITICAL_EXCEPTIONS as e:
                    logger.warning(f"add_media_with_keywords failed: {e}")
                if ingested:
                    # Record ingestion cache
                    async with pool.transaction() as db:
                        await record_ingested_item(
                            db,
                            source_id=source_id,
                            provider=provider,
                            external_id=fid,
                            name=name,
                            mime=mime,
                            size=size,
                            version=version,
                            modified_at=modified_at,
                            content_hash=content_hash,
                        )

            if bootstrap_file_sync_scan and bootstrap_sync_storage_enabled:
                if failed or retryable_files:
                    raise _FileBootstrapIncomplete(
                        f"Connector catalog has {failed or retryable_files} incomplete file transfers",
                        counts={
                            "processed": processed,
                            "total": total,
                            "failed": failed,
                            "degraded": degraded,
                            "deferred": deferred,
                        },
                    )
                async with pool.transaction() as db:
                    require_file_lease()
                    await upsert_source_sync_state(
                        db,
                        source_id=source_id,
                        cursor=bootstrap_cursor,
                        cursor_kind=_file_sync_cursor_kind(provider),
                        bootstrap_cursor=None,
                        needs_full_rescan=False,
                        last_bootstrap_at=_utc_now_db_text(),
                        last_sync_succeeded_at=_utc_now_db_text(),
                        last_error=None,
                    )
        if provider in FILE_SYNC_PROVIDERS:
            counts = {"processed": processed, "total": total, "failed": failed, "degraded": degraded}
            if retryable_files:
                raise _FileSyncIncomplete({**counts, "deferred": deferred})
            if jm.complete_job(
                jid, result=counts, worker_id=worker_id, lease_id=lease_id, completion_token=lease_id, enforce=True,
            ) is False:
                raise _FileSyncLeaseLost
            return None
    except (asyncio.CancelledError, _FileSyncLeaseLost, _FileSyncIncomplete, _GmailSyncFailure, _GmailLeaseLost):
        raise
    except Exception as e:
        if (
            provider in FILE_SYNC_PROVIDERS and job_type != "subscription_renewal"
            and not isinstance(e, _CONNECTOR_PROVIDER_ERRORS)
        ):
            raise _FileSyncIncomplete({
                "processed": processed, "total": total, "failed": failed + 1,
                "degraded": degraded, "deferred": deferred,
            }) from e
        if not isinstance(e, _GMAIL_OPERATION_ERRORS):
            raise
        if provider == "gmail":
            _mark_gmail_sync_failed(gmail_ctx, "run_exception")
            if not manage_gmail_source:
                _record_gmail_run_failure("run_exception")
        if provider == "gmail":
            raise _GmailSyncFailure(
                "run_exception", {"processed": processed, "total": total, "failed": failed, "degraded": degraded},
                mailbox_error="run_exception",
            ) from e
        raise

    cursor_recovery_full_backfill_required = bool(
        provider == "gmail"
        and gmail_cursor_recovery_active
        and not bool(_normalize_gmail_history_cursor(gmail_cursor_candidate))
    )
    result_payload: dict[str, Any] = {
        "processed": processed, "total": total, "failed": failed, "degraded": degraded,
    }
    if provider == "gmail" and gmail_cursor_recovery_active:
        result_payload["cursor_recovery"] = "full_backfill_required" if cursor_recovery_full_backfill_required else "bounded_replay"
        result_payload["cursor_recovery_window_days"] = gmail_cursor_recovery_window_days

    if provider == "gmail":
        if cursor_recovery_full_backfill_required:
            gmail_failure_reason = "cursor_invalid_full_backfill_required"
        elif gmail_sync_errors:
            gmail_failure_reason = "partial_failure"
        if not gmail_failure_reason:
            try:
                await _settle_gmail_source(
                    replace(
                        gmail_ctx,
                        previous_state=state,
                        previous_cursor=gmail_previous_cursor,
                        cursor_candidate=gmail_cursor_candidate,
                    ),
                    "success",
                    result_payload,
                )
            except _GmailLeaseLost:
                raise
            except _GmailSyncFailure as exc:
                gmail_failure_reason = str(exc)
        if gmail_failure_reason:
            gmail_failure_detail = gmail_failure_reason
            if gmail_sync_errors:
                gmail_failure_detail += ":" + ",".join(sorted(gmail_sync_errors))
            elif cursor_recovery_full_backfill_required:
                gmail_failure_detail += f":window={gmail_cursor_recovery_window_days}d"
            if gmail_failure_reason != "source_reservation_lost":
                _mark_gmail_sync_failed(gmail_ctx, gmail_failure_detail)
        gmail_run_status = "failed" if gmail_failure_reason else "success"

        if gmail_run_status == "failed" and not manage_gmail_source:
            _record_gmail_run_failure(gmail_failure_reason or "sync_failed")
        elif gmail_run_status == "success":
            _email_sync_metrics_increment(
                "email_sync_runs_total",
                labels=_email_sync_metric_labels(
                    provider="gmail",
                    status="success",
                ),
            )
            lag_reference = gmail_latest_message_internal_at or gmail_previous_success_at
            lag_seconds = 0.0
            if lag_reference is not None:
                lag_seconds = max(
                    0.0,
                    (datetime.now(timezone.utc) - lag_reference).total_seconds(),
                )
            _email_sync_metrics_observe(
                "email_sync_lag_seconds",
                lag_seconds,
                labels=_email_sync_metric_labels(provider="gmail"),
            )
        if gmail_cursor_recovery_active:
            _email_sync_metrics_increment(
                "email_sync_recovery_events_total",
                labels=_email_sync_metric_labels(
                    provider="gmail",
                    outcome=(
                        "full_backfill_required"
                        if cursor_recovery_full_backfill_required
                        else "bounded_replay"
                    ),
                ),
            )

    if gmail_failure_reason:
        result_payload["reason"] = gmail_failure_reason
        if gmail_sync_errors:
            result_payload["item_errors"] = sorted(gmail_sync_errors)
        raise _GmailSyncFailure(gmail_failure_detail or gmail_failure_reason, result_payload,
                                mailbox_error=None if gmail_failure_reason == "source_reservation_lost" else gmail_failure_detail)
    # Complete job
    if provider != "gmail" or not manage_gmail_source:
        jm.complete_job(jid, result=result_payload, worker_id=worker_id, lease_id=lease_id, completion_token=lease_id)
    return provider == "gmail" and manage_gmail_source


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_connectors_worker())
