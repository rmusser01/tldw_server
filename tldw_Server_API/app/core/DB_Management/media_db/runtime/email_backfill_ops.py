"""Package-owned email backfill coordinator helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import AuthorizationDeniedError
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    DatabaseError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.DB_Management.retry_policy import is_retryable_contention

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS
# SQLite binds out-of-range attachment sizes with OverflowError instead of a driver error.
_GRAPH_WRITE_ERRORS: tuple[type[BaseException], ...] = (*_MEDIA_NONCRITICAL_EXCEPTIONS, OverflowError)


@contextmanager
def _backfill_row_transaction(db: Any) -> Iterator[Any]:
    """Isolate the graph and checkpoint if an outer caller catches a row failure."""
    conn = db._get_txn_conn()
    if conn is None:
        with db.transaction() as conn:
            try:
                yield conn
            except BaseException:
                # SQLite's MediaDatabase.transaction() only catches MEDIA_NONCRITICAL_EXCEPTIONS;
                # ensure BaseException/cancellation never leaves an uncommitted persistent conn.
                if getattr(conn, "in_transaction", False):
                    conn.rollback()
                raise
        return

    db._execute_with_connection(conn, "SAVEPOINT email_backfill_row")
    try:
        yield conn
    except BaseException:
        db._execute_with_connection(conn, "ROLLBACK TO SAVEPOINT email_backfill_row")
        db._execute_with_connection(conn, "RELEASE SAVEPOINT email_backfill_row")
        raise
    db._execute_with_connection(conn, "RELEASE SAVEPOINT email_backfill_row")


def _backfill_graph(self: Any, row: dict[str, Any], media_id: int, resolved_tenant: str) -> None:
    """Populate the normalized graph from the latest legacy metadata."""
    metadata_map = self._parse_email_backfill_safe_metadata(row.get("safe_metadata_json"))
    email_meta = metadata_map.get("email")
    if not isinstance(email_meta, dict):
        email_meta = {}
        metadata_map["email"] = email_meta

    subject_fallback = str(row.get("title") or "").strip()
    from_fallback = str(row.get("author") or "").strip()
    date_fallback = str(row.get("ingestion_date") or "").strip()
    if subject_fallback and not str(email_meta.get("subject") or "").strip():
        email_meta["subject"] = subject_fallback
    if from_fallback and not str(email_meta.get("from") or "").strip():
        email_meta["from"] = from_fallback
    if date_fallback and not str(email_meta.get("date") or "").strip():
        email_meta["date"] = date_fallback

    provider, source_key, source_message_id = self._derive_email_backfill_source_fields(
        metadata_map=metadata_map,
        media_url=row.get("url"),
        tenant_id=resolved_tenant,
    )
    if source_message_id and not str(email_meta.get("source_message_id") or "").strip():
        email_meta["source_message_id"] = source_message_id

    body_text = str(row.get("content") or "")
    labels = self._collect_email_labels(metadata_map)

    self.upsert_email_message_graph(
        media_id=media_id,
        metadata=metadata_map,
        body_text=body_text,
        tenant_id=resolved_tenant,
        provider=provider,
        source_key=source_key,
        source_message_id=source_message_id,
        labels=labels,
    )


@dataclass(frozen=True)
class LegacyEmailTarget:
    """Restrict the runner to one owner, with a verified fallback for unscoped Media."""

    tenant_id: str
    fallback: str | None


def run_email_legacy_backfill_batch(
    self,
    *,
    batch_size: int = 500,
    tenant_id: str | None = None,
    backfill_key: str = "legacy_media_email",
    target: LegacyEmailTarget | None = None,
) -> dict[str, Any]:
    """
    Backfill one batch of legacy email Media rows into normalized email tables.

    Progress is checkpointed in `email_backfill_state` by `(tenant_id, backfill_key)`
    so repeated calls resume from the prior `last_media_id`. Each iteration
    locks that checkpoint before selecting the next row. Overlapping batches
    can alternate rows, but only count work by this caller. When a caller
    supplies an outer transaction, it owns the commit and each row has a
    savepoint covering both the graph and its checkpoint.
    """

    try:
        batch_size_int = int(batch_size)
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        raise InputError("batch_size must be an integer.") from exc  # noqa: TRY003
    if batch_size_int <= 0:
        raise InputError("batch_size must be greater than zero.")  # noqa: TRY003

    resolved_tenant = self._resolve_email_tenant_id(tenant_id)
    resolved_key = self._normalize_email_backfill_key(backfill_key)
    if target and target.tenant_id != resolved_tenant:
        raise InputError("Backfill target must match its checkpoint owner.")
    scope_params = (int(target is None), target.fallback if target else None, resolved_tenant)

    scanned = ingested = skipped = failed = 0
    cursor_start = 0
    while True:
        with _backfill_row_transaction(self) as conn:
            if not scanned:
                self._ensure_email_backfill_state_row(conn, tenant_id=resolved_tenant, backfill_key=resolved_key)
            state = self._fetch_email_backfill_state_row(
                conn,
                tenant_id=resolved_tenant,
                backfill_key=resolved_key,
                for_update=True,
            )
            if state is None:
                message = "Failed to load email backfill state."
                raise DatabaseError(message)
            cursor_end = state["last_media_id"]
            if not scanned:
                cursor_start = cursor_end

            row = self._fetchone_with_connection(
                conn,
                (
                    "SELECT m.id, m.url, m.title, m.content, m.author, m.ingestion_date, "
                    "(SELECT dv.safe_metadata "
                    " FROM DocumentVersions dv "
                    " WHERE dv.media_id = m.id AND dv.deleted = 0 "
                    " ORDER BY dv.version_number DESC, dv.id DESC "
                    " LIMIT 1) AS safe_metadata_json, "
                    "EXISTS(SELECT 1 FROM email_messages em WHERE em.media_id = m.id) AS already_backfilled "
                    "FROM Media m "
                    "WHERE m.deleted = 0 "
                    "AND m.system_operation_id IS NULL "
                    "AND lower(COALESCE(m.type, '')) = 'email' "
                    "AND (? = 1 OR CASE WHEN m.org_id IS NOT NULL THEN 'org:' || m.org_id "
                    "WHEN m.owner_user_id IS NOT NULL THEN 'user:' || m.owner_user_id ELSE ? END = ?) "
                    "AND m.id > ? "
                    "ORDER BY m.id ASC LIMIT 1"
                ),
                (*scope_params, cursor_end),
            )
            if row:
                cursor_end = int(row["id"])
                already_backfilled = bool(row["already_backfilled"])
                row_error = None
                if not already_backfilled:
                    # Nested graph transactions share this connection. Roll back
                    # partial writes and clear PostgreSQL errors before recording failure.
                    self._execute_with_connection(conn, "SAVEPOINT email_backfill_graph")
                    try:
                        _backfill_graph(self, row, cursor_end, resolved_tenant)
                    except _GRAPH_WRITE_ERRORS as exc:
                        if (
                            is_retryable_contention(exc)
                            or isinstance(exc, AuthorizationDeniedError)
                            or isinstance(exc.__cause__, AuthorizationDeniedError)
                        ):
                            raise
                        self._execute_with_connection(conn, "ROLLBACK TO SAVEPOINT email_backfill_graph")
                        row_error = f"{type(exc).__name__}: {exc}"
                    self._execute_with_connection(conn, "RELEASE SAVEPOINT email_backfill_graph")

                success = not already_backfilled and row_error is None
                advanced = self._update_email_backfill_progress(
                    tenant_id=resolved_tenant,
                    backfill_key=resolved_key,
                    last_media_id=cursor_end,
                    delta_processed=1,
                    delta_success=int(success),
                    delta_skipped=int(already_backfilled),
                    delta_failed=int(row_error is not None),
                    status="running",
                    last_error=row_error,
                )
                if not advanced:
                    message = "Failed to advance the locked email backfill checkpoint."
                    raise DatabaseError(message)
                scanned += 1
                ingested += int(success)
                skipped += int(already_backfilled)
                failed += int(row_error is not None)
                if scanned < batch_size_int:
                    continue

            # Finalize under the same lock, including the empty and retry paths.
            has_more = bool(row) and bool(
                self._fetchone_with_connection(
                    conn,
                    (
                        "SELECT id FROM Media WHERE deleted = 0 AND system_operation_id IS NULL "
                        "AND lower(COALESCE(type, '')) = 'email' "
                        "AND (? = 1 OR CASE WHEN org_id IS NOT NULL THEN 'org:' || org_id "
                        "WHEN owner_user_id IS NOT NULL THEN 'user:' || owner_user_id ELSE ? END = ?) "
                        "AND id > ? LIMIT 1"
                    ),
                    (*scope_params, cursor_end),
                )
            )
            if not has_more:
                now_iso = datetime.now(timezone.utc).isoformat()
                self._execute_with_connection(
                    conn,
                    (
                        "UPDATE email_backfill_state SET "
                        "status = CASE WHEN failed_count > 0 THEN 'completed_with_errors' ELSE 'completed' END, "
                        "started_at = COALESCE(started_at, ?), completed_at = COALESCE(completed_at, ?), "
                        "updated_at = CURRENT_TIMESTAMP WHERE tenant_id = ? AND backfill_key = ?"
                    ),
                    (now_iso, now_iso, resolved_tenant, resolved_key),
                )
            state_after = self._fetch_email_backfill_state_row(
                conn,
                tenant_id=resolved_tenant,
                backfill_key=resolved_key,
            )
            if state_after is None:
                message = "Failed to load final email backfill state."
                raise DatabaseError(message)
            break

    return {
        "tenant_id": resolved_tenant,
        "backfill_key": resolved_key,
        "batch_size": batch_size_int,
        "cursor_start": cursor_start,
        "cursor_end": cursor_end,
        "scanned": scanned,
        "ingested": ingested,
        "skipped": skipped,
        "failed": failed,
        "completed": not has_more,
        "status": state_after["status"],
        "state": state_after,
    }


def run_email_legacy_backfill_worker(
    self,
    *,
    batch_size: int = 500,
    tenant_id: str | None = None,
    backfill_key: str = "legacy_media_email",
    target: LegacyEmailTarget | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """
    Worker-style loop for the legacy email backfill.

    Runs `run_email_legacy_backfill_batch` repeatedly until completion or
    until `max_batches` is reached.
    """

    max_batches_int: int | None = None
    if max_batches is not None:
        try:
            max_batches_int = int(max_batches)
        except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
            raise InputError("max_batches must be an integer or None.") from exc  # noqa: TRY003
        if max_batches_int <= 0:
            raise InputError("max_batches must be greater than zero when provided.")  # noqa: TRY003

    resolved_tenant = self._resolve_email_tenant_id(tenant_id)
    resolved_key = self._normalize_email_backfill_key(backfill_key)

    batches_run = 0
    scanned_total = 0
    ingested_total = 0
    skipped_total = 0
    failed_total = 0
    completed = False
    stop_reason = "max_batches"
    last_batch: dict[str, Any] | None = None

    while True:
        if max_batches_int is not None and batches_run >= max_batches_int:
            break

        batch_result = self.run_email_legacy_backfill_batch(
            batch_size=batch_size,
            tenant_id=resolved_tenant,
            backfill_key=resolved_key,
            **({"target": target} if target is not None else {}),
        )
        last_batch = batch_result
        batches_run += 1
        scanned_total += int(batch_result.get("scanned") or 0)
        ingested_total += int(batch_result.get("ingested") or 0)
        skipped_total += int(batch_result.get("skipped") or 0)
        failed_total += int(batch_result.get("failed") or 0)

        if bool(batch_result.get("completed")):
            completed = True
            stop_reason = "completed"
            break

        # Safety valve: avoid infinite loops if a batch made no forward progress.
        if int(batch_result.get("scanned") or 0) <= 0:
            completed = True
            stop_reason = "no_progress"
            break

    final_state = self.get_email_legacy_backfill_state(
        tenant_id=resolved_tenant,
        backfill_key=resolved_key,
    )
    return {
        "tenant_id": resolved_tenant,
        "backfill_key": resolved_key,
        "batch_size": int(batch_size),
        "max_batches": max_batches_int,
        "batches_run": batches_run,
        "scanned": scanned_total,
        "ingested": ingested_total,
        "skipped": skipped_total,
        "failed": failed_total,
        "completed": completed,
        "stop_reason": stop_reason,
        "last_batch": last_batch,
        "state": final_state,
    }


__all__ = [
    "LegacyEmailTarget",
    "run_email_legacy_backfill_batch",
    "run_email_legacy_backfill_worker",
]
