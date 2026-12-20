"""SQLite-backed Jobs single-job lifecycle operations."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import Any

from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import (
    workflow_enrollment_projection,
)
from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    begin_immediate_if_needed,
)
from tldw_Server_API.app.core.Jobs.migrations import (
    SlidesArchiveNormalizationError,
    normalize_slides_archive_projection,
    slides_archive_values_equal,
)
from tldw_Server_API.app.core.Jobs.operations.contracts import (
    AcquireJobCommand,
    ApplyPreparedDispositionCommand,
    BatchRenewLeasesCommand,
    BatchRenewLeasesResult,
    EnsureLeaseHorizonCommand,
    FindJobByIdentityCommand,
    JobIdentityLookupResult,
    JobIdentityLookupState,
    LeaseHorizonResult,
    LifecycleResult,
    NoTransitionReason,
    OperationOutcome,
    PreparedDispositionKind,
    PreparedDispositionOrigin,
    PreparedDispositionResult,
    ReleaseJobCommand,
    RenewLeaseCommand,
    canonical_admin_webhook_row_matches,
    is_admin_webhook_delivery_queue,
    prepared_disposition_fingerprint,
)

_ORDER_CLAUSES = {
    ("ASC", "ASC"): (
        " ORDER BY priority ASC, COALESCE(available_at, created_at) ASC, id ASC LIMIT 1"
    ),
    ("ASC", "DESC"): (
        " ORDER BY priority ASC, COALESCE(available_at, created_at) DESC, id DESC LIMIT 1"
    ),
    ("DESC", "ASC"): (
        " ORDER BY priority DESC, COALESCE(available_at, created_at) ASC, id ASC LIMIT 1"
    ),
    ("DESC", "DESC"): (
        " ORDER BY priority DESC, COALESCE(available_at, created_at) DESC, id DESC LIMIT 1"
    ),
}

_RENEW_SQL_VARIANTS = {
    (False, False, False): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')) "
        "WHERE id = ? AND status = 'processing'"
    ),
    (False, True, False): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_percent = ? WHERE id = ? AND status = 'processing'"
    ),
    (False, False, True): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_message = ? WHERE id = ? AND status = 'processing'"
    ),
    (False, True, True): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_percent = ?, progress_message = ? "
        "WHERE id = ? AND status = 'processing'"
    ),
    (True, False, False): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')) "
        "WHERE id = ? AND status = 'processing' AND worker_id = ? AND lease_id = ?"
    ),
    (True, True, False): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_percent = ? "
        "WHERE id = ? AND status = 'processing' AND worker_id = ? AND lease_id = ?"
    ),
    (True, False, True): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_message = ? "
        "WHERE id = ? AND status = 'processing' AND worker_id = ? AND lease_id = ?"
    ),
    (True, True, True): (
        "UPDATE jobs SET leased_until = "
        "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds')), "
        "progress_percent = ?, progress_message = ? "
        "WHERE id = ? AND status = 'processing' AND worker_id = ? AND lease_id = ?"
    ),
}

_RELEASE_SQL = (
    "UPDATE jobs SET status = 'queued', available_at = ?, leased_until = NULL, "
    "worker_id = NULL, lease_id = NULL, acquired_at = NULL, started_at = NULL, "
    "completion_token = NULL, updated_at = DATETIME('now') "
    "WHERE id = ? AND status = 'processing'"
)
_RELEASE_ENFORCED_SQL = (
    _RELEASE_SQL + " AND worker_id = ? AND lease_id = ?"
    " AND (? = 0 OR JULIANDAY(leased_until) > JULIANDAY(?))"
)

_RELEASE_COUNTER_SQL = (
    "INSERT INTO job_counters(domain, queue, job_type, ready_count, scheduled_count, "
    "processing_count, quarantined_count) VALUES(?, ?, ?, ?, ?, 0, 0) "
    "ON CONFLICT(domain, queue, job_type) DO UPDATE SET "
    "ready_count = ready_count + excluded.ready_count, scheduled_count = scheduled_count + excluded.scheduled_count, "
    "processing_count = CASE WHEN processing_count > 0 THEN processing_count - 1 ELSE 0 END, "
    "updated_at = DATETIME('now')"
)


def _sqlite_timestamp(value: datetime) -> str:
    """Return the UTC timestamp representation used by the Jobs table."""

    normalized = value
    if value.tzinfo is not None:
        normalized = value.astimezone(timezone.utc).replace(tzinfo=None)
    return normalized.strftime("%Y-%m-%d %H:%M:%S")


def _dependency_condition() -> str:
    return (
        " AND (status != 'queued' OR NOT EXISTS ("
        "SELECT 1 FROM job_dependencies jd "
        "LEFT JOIN jobs dep ON dep.uuid = jd.depends_on_job_uuid "
        "WHERE jd.job_uuid = jobs.uuid AND "
        "COALESCE(dep.status, jd.depends_on_terminal_status, 'missing') <> 'completed'"
        "))"
    )


def _candidate_sql(
    conn: sqlite3.Connection,
    *,
    command: AcquireJobCommand,
    now_sql: str,
    vector_deployment_id: str | None = None,
) -> tuple[str, list[Any]]:
    from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import workflow_enrollment_projection

    sql = (
        "SELECT id FROM jobs WHERE domain = ? AND queue = ? "
        "AND status = 'queued' AND (available_at IS NULL OR available_at <= DATETIME(?))"
    )
    if workflow_enrollment_projection(conn, backend="sqlite") == "workflow_capability_version":
        sql = (
            "SELECT id FROM jobs WHERE domain = ? AND queue = ? "
            "AND status = 'queued' AND (available_at IS NULL OR "
            "(workflow_capability_version=1 AND JULIANDAY(available_at)<=JULIANDAY('now')) OR "
            "(workflow_capability_version IS NULL AND available_at<=DATETIME(?)))"
        )
    sql += _dependency_condition()
    params: list[Any] = [command.domain, command.queue, now_sql]
    if command.owner_user_id:
        sql += " AND owner_user_id = ?"
        params.append(command.owner_user_id)
    if command.job_type:
        sql += " AND job_type = ?"
        params.append(command.job_type)
    elif command.job_types is not None:
        sql += " AND job_type IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(command.job_types))
    if vector_deployment_id:
        from ..vector_execution import vector_candidate_filter

        sql += vector_candidate_filter(postgres=False)
        params.append(vector_deployment_id)
    if command.excluded_owner_ids:
        sql += " AND (owner_user_id IS NULL OR owner_user_id NOT IN (SELECT value FROM json_each(?)))"
        params.append(json.dumps(command.excluded_owner_ids))

    if command.tie_break == "fifo":
        tie_direction = "ASC"
    elif command.tie_break == "lifo":
        tie_direction = "DESC"
    elif command.single_update or command.domain != "chatbooks":
        tie_direction = "ASC"
    else:
        scheduled_sql = (
            "SELECT 1 FROM jobs WHERE domain=? AND queue=? "
            "AND status='queued' AND available_at IS NOT NULL AND available_at > DATETIME(?)"
        )
        if workflow_enrollment_projection(conn, backend="sqlite") == "workflow_capability_version":
            scheduled_sql = (
                "SELECT 1 FROM jobs WHERE domain=? AND queue=? "
                "AND status='queued' AND available_at IS NOT NULL AND ("
                "(workflow_capability_version=1 AND JULIANDAY(available_at)>JULIANDAY('now')) OR "
                "(workflow_capability_version IS NULL AND available_at>DATETIME(?)))"
            )
        scheduled_params: list[Any] = [command.domain, command.queue, now_sql]
        if command.owner_user_id:
            scheduled_sql += " AND owner_user_id=?"
            scheduled_params.append(command.owner_user_id)
        if command.job_type:
            scheduled_sql += " AND job_type=?"
            scheduled_params.append(command.job_type)
        elif command.job_types is not None:
            scheduled_sql += " AND job_type IN (SELECT value FROM json_each(?))"
            scheduled_params.append(json.dumps(command.job_types))
        scheduled_sql += " LIMIT 1"
        tie_direction = "ASC" if conn.execute(scheduled_sql, scheduled_params).fetchone() else "DESC"

    sql += _ORDER_CLAUSES[(command.priority_direction, tie_direction)]
    return sql, params


def _bump_acquired_counters(conn: sqlite3.Connection, *, acquired: dict[str, Any]) -> None:
    is_scheduled = acquired.get("available_at") is not None
    conn.execute(
        (
            "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,"
            "quarantined_count) VALUES(?,?,?,?,?,?,?) ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
            "ready_count = MAX(ready_count + ?, 0), "
            "scheduled_count = MAX(scheduled_count + ?, 0), "
            "processing_count = processing_count + 1, updated_at = DATETIME('now')"
        ),
        (
            acquired.get("domain"),
            acquired.get("queue"),
            acquired.get("job_type"),
            0,
            0,
            1,
            0,
            -1 if not is_scheduled else 0,
            -1 if is_scheduled else 0,
        ),
    )


def _classify_lifecycle_no_transition(
    conn: sqlite3.Connection,
    *,
    job_id: int,
    enforce: bool,
    worker_id: str | None,
    lease_id: str | None,
) -> LifecycleResult:
    """Classify why a SQLite lifecycle update did not change a row."""

    row = conn.execute(
        "SELECT id, status, worker_id, lease_id FROM jobs WHERE id = ?",
        (job_id,),
    ).fetchone()
    if row is None:
        return LifecycleResult.no_transition(NoTransitionReason.MISSING)
    current = dict(row)
    if current.get("status") != "processing":
        return LifecycleResult.no_transition(NoTransitionReason.WRONG_STATUS, row=current)
    if enforce and (
        current.get("worker_id") != worker_id or current.get("lease_id") != lease_id
    ):
        return LifecycleResult.no_transition(NoTransitionReason.STALE_LEASE, row=current)
    return LifecycleResult.no_transition(NoTransitionReason.WRONG_STATUS, row=current)


def _renew_lease_statement(
    command: RenewLeaseCommand,
    *,
    now: datetime,
    enrollment_column: bool = False,
    require_unexpired: bool = False,
) -> tuple[str, tuple[Any, ...]]:
    """Build the SQLite statement for one lease renewal attempt."""

    now_sql = _sqlite_timestamp(now)
    has_percent = command.progress_percent is not None
    has_message = command.progress_message is not None
    sql = _RENEW_SQL_VARIANTS[(command.enforce, has_percent, has_message)]
    params: list[Any] = [now_sql, now_sql, command.seconds]
    if enrollment_column or require_unexpired:
        # Ordinary, unguarded renewals keep their legacy clock and representation.
        if require_unexpired:
            legacy_deadline = (
                "CASE WHEN JULIANDAY(leased_until)>=JULIANDAY('now','+' || ? || ' seconds') THEN leased_until "
                "ELSE STRFTIME('%Y-%m-%d %H:%M:%f','now','+' || ? || ' seconds') END"
            )
            params = [command.seconds, command.seconds]
        else:
            legacy_deadline = "MAX(COALESCE(leased_until, DATETIME(?)), DATETIME(?, '+' || ? || ' seconds'))"
        sql = "UPDATE jobs SET leased_until = "
        if enrollment_column and not require_unexpired:
            sql += (
                "CASE WHEN workflow_capability_version IS NULL THEN " + legacy_deadline +
                " WHEN JULIANDAY(leased_until)>=JULIANDAY('now','+' || ? || ' seconds') THEN leased_until "
                "ELSE STRFTIME('%Y-%m-%d %H:%M:%f','now','+' || ? || ' seconds') END"
            )
            params.extend((command.seconds, command.seconds))
        else:
            sql += legacy_deadline
        if has_percent:
            sql += ", progress_percent = ?"
        if has_message:
            sql += ", progress_message = ?"
        sql += " WHERE id = ? AND status = 'processing'"
        if command.enforce:
            sql += " AND worker_id = ? AND lease_id = ?"
    if has_percent:
        params.append(float(command.progress_percent))
    if has_message:
        params.append(str(command.progress_message))
    params.append(command.job_id)
    if command.enforce:
        params.extend((command.worker_id, command.lease_id))
    if enrollment_column:
        sql += (
            " AND (workflow_capability_version IS NULL OR "
            "(typeof(workflow_capability_version)='integer' AND workflow_capability_version=1 "
            "AND worker_id=? AND lease_id=? AND worker_id<>'' AND lease_id<>'' "
            "AND JULIANDAY(leased_until)>JULIANDAY('now')))"
        )
        params.extend((command.worker_id, command.lease_id))
    if require_unexpired:
        sql += " AND JULIANDAY(leased_until) > JULIANDAY('now')"
    return sql, tuple(params)


@contextmanager
def _batch_renew_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Own a transaction or isolate the batch inside the caller's transaction."""

    if not conn.in_transaction:
        with conn:
            yield
        return

    conn.execute("SAVEPOINT jobs_batch_renew_leases")
    try:
        yield
    except BaseException as primary_error:
        try:
            conn.execute("ROLLBACK TO SAVEPOINT jobs_batch_renew_leases")
            conn.execute("RELEASE SAVEPOINT jobs_batch_renew_leases")
        except BaseException as cleanup_error:
            raise primary_error from cleanup_error
        raise
    else:
        conn.execute("RELEASE SAVEPOINT jobs_batch_renew_leases")


def _observed_lease_deadline(conn: sqlite3.Connection, leased_until: str) -> float:
    """Translate database remaining time into a conservative local deadline."""
    started = monotonic()
    row = conn.execute("SELECT (JULIANDAY(?) - JULIANDAY('now')) * 86400.0", (leased_until,)).fetchone()
    return started + float(row[0])


def renew_lease(
    conn: sqlite3.Connection,
    *,
    command: RenewLeaseCommand,
    now: datetime,
    require_unexpired: bool = False,
) -> LifecycleResult:
    """Renew one processing SQLite job lease without shortening it."""

    transaction = nullcontext(conn) if conn.in_transaction else conn
    with transaction:
        if require_unexpired:
            begin_immediate_if_needed(conn)
        sql, params = _renew_lease_statement(
            command,
            now=now,
            enrollment_column=workflow_enrollment_projection(conn, backend="sqlite") == "workflow_capability_version",
            require_unexpired=require_unexpired,
        )
        changed = conn.execute(sql, params)
        if changed.rowcount != 1:
            return _classify_lifecycle_no_transition(
                conn,
                job_id=command.job_id,
                enforce=command.enforce,
                worker_id=command.worker_id,
                lease_id=command.lease_id,
            )
        row = conn.execute(
            (
                "SELECT id, leased_until, progress_percent, progress_message "
                "FROM jobs WHERE id = ?"
            ),
            (command.job_id,),
        ).fetchone()
        if row is None:
            return LifecycleResult.no_transition(NoTransitionReason.MISSING)
        renewed = dict(row)
        if require_unexpired:
            renewed["lease_deadline_monotonic"] = _observed_lease_deadline(conn, renewed["leased_until"])
        return LifecycleResult.applied(row=renewed)


def renew_leases_batch(
    conn: sqlite3.Connection,
    *,
    command: BatchRenewLeasesCommand,
    clock: Callable[[], datetime],
) -> BatchRenewLeasesResult:
    """Renew an ordered SQLite lease batch in one atomic scope."""

    applied_count = 0
    with _batch_renew_transaction(conn):
        enrollment_column = workflow_enrollment_projection(conn, backend="sqlite") == "workflow_capability_version"
        for item in command.items:
            item_command = RenewLeaseCommand(
                job_id=item.job_id,
                seconds=item.seconds,
                enforce=command.enforce,
                worker_id=item.worker_id,
                lease_id=item.lease_id,
            )
            sql, params = _renew_lease_statement(item_command, now=clock(), enrollment_column=enrollment_column)
            changed = conn.execute(sql, params)
            applied_count += int(changed.rowcount or 0)
        return BatchRenewLeasesResult(
            requested_count=len(command.items),
            applied_count=applied_count,
        )


def release_job(
    conn: sqlite3.Connection,
    *,
    command: ReleaseJobCommand,
    counters_enabled: bool,
    clock: Callable[[], datetime] | None = None,
) -> LifecycleResult:
    """Release one processing SQLite job back to the queue at its next eligible time."""

    from ..resource import resource_mutation

    owns_transaction = begin_immediate_if_needed(conn)
    transaction = conn if owns_transaction else nullcontext(conn)
    with transaction, resource_mutation(conn, where="id=?", params=(command.job_id,), clock=clock) as mutation:
        if mutation.vector_phase(command.job_id) == "dispatched" or not mutation.worker_allowed(
            command.job_id, command.worker_id, command.lease_id
        ):
            return LifecycleResult.no_transition(NoTransitionReason.STALE_LEASE)
        enrollment = workflow_enrollment_projection(conn, backend="sqlite")
        selected_sql = "SELECT id, domain, queue, job_type, status, worker_id, lease_id FROM jobs WHERE id = ?"
        if enrollment == "workflow_capability_version":
            selected_sql = (
                "SELECT id, domain, queue, job_type, status, worker_id, lease_id, "
                "workflow_capability_version FROM jobs WHERE id = ?"
            )
        selected = conn.execute(selected_sql, (command.job_id,)).fetchone()
        if selected is None:
            return LifecycleResult.no_transition(NoTransitionReason.MISSING)
        current = dict(selected)
        if current.get("workflow_capability_version") is not None:
            # Generic release cannot close a workflow episode or attest domain
            # facts. Leave it live for CONTINUE, or bounded expiry recovery.
            return LifecycleResult.no_transition(NoTransitionReason.WRONG_STATUS, row=current)
        if current.get("status") != "processing":
            return LifecycleResult.no_transition(NoTransitionReason.WRONG_STATUS, row=current)
        if command.enforce and (
            current.get("worker_id") != command.worker_id
            or current.get("lease_id") != command.lease_id
        ):
            return LifecycleResult.no_transition(NoTransitionReason.STALE_LEASE, row=current)

        now_sql = available_at = None
        if command.delay_seconds:
            now = clock() if clock is not None else datetime.now(timezone.utc)
            now_sql = _sqlite_timestamp(now)
            available_at = _sqlite_timestamp(now + timedelta(seconds=command.delay_seconds))
        if command.enforce:
            changed = conn.execute(
                _RELEASE_ENFORCED_SQL,
                (available_at, command.job_id, command.worker_id, command.lease_id, command.delay_seconds, now_sql),
            )
        else:
            changed = conn.execute(_RELEASE_SQL, (available_at, command.job_id))
        if changed.rowcount != 1:
            return _classify_lifecycle_no_transition(
                conn,
                job_id=command.job_id,
                enforce=command.enforce,
                worker_id=command.worker_id,
                lease_id=command.lease_id,
            )
        if counters_enabled:
            conn.execute(
                _RELEASE_COUNTER_SQL,
                (
                    current["domain"], current["queue"], current["job_type"],
                    int(available_at is None), int(available_at is not None),
                ),
            )
        row = conn.execute(
            (
                "SELECT id, domain, queue, job_type, status, available_at, leased_until, "
                "worker_id, lease_id, acquired_at, started_at, completion_token, updated_at "
                "FROM jobs WHERE id = ?"
            ),
            (command.job_id,),
        ).fetchone()
        if row is None:
            return LifecycleResult.no_transition(NoTransitionReason.MISSING)
        return LifecycleResult.applied(row=dict(row))


def acquire_job(
    conn: sqlite3.Connection,
    *,
    command: AcquireJobCommand,
    counters_enabled: bool,
    now: datetime,
    decode_payload: Callable[..., Any] | None = None,
    cooperative: bool = False,
    vector_deployment_id: str | None = None,
) -> LifecycleResult:
    """Atomically acquire the next eligible SQLite job."""

    now_sql = _sqlite_timestamp(now)
    with conn:
        # Selection and transition must exclude concurrent dependency writers.
        conn.execute("BEGIN IMMEDIATE")
        if cooperative:
            now_sql = conn.execute("SELECT DATETIME('now')").fetchone()[0]
        if command.max_inflight_quota and command.owner_user_id:
            from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import workflow_enrollment_projection

            inflight_sql = (
                "SELECT COUNT(*) FROM jobs WHERE domain=? AND owner_user_id=? AND status='processing' "
                "AND leased_until IS NOT NULL AND leased_until > DATETIME(?)"
            )
            if workflow_enrollment_projection(conn, backend="sqlite") == "workflow_capability_version":
                inflight_sql = (
                    "SELECT COUNT(*) FROM jobs WHERE domain=? AND owner_user_id=? AND status='processing' "
                    "AND leased_until IS NOT NULL AND ("
                    "(workflow_capability_version=1 AND JULIANDAY(leased_until)>JULIANDAY('now')) OR "
                    "(workflow_capability_version IS NULL AND leased_until > DATETIME(?)))"
                )
            inflight_row = conn.execute(
                inflight_sql,
                (command.domain, command.owner_user_id, now_sql),
            ).fetchone()
            if int(inflight_row[0] or 0) >= command.max_inflight_quota:
                return LifecycleResult.no_transition(NoTransitionReason.NO_ELIGIBLE_JOB)

        candidate_sql, candidate_params = _candidate_sql(
            conn, command=command, now_sql=now_sql, vector_deployment_id=vector_deployment_id
        )
        job_id: int | None = None
        if command.single_update:
            update_sql = "".join(
                [
                    "UPDATE jobs SET status='processing', claim_count = claim_count + 1, ",
                    "retry_count = CASE WHEN status='processing' THEN retry_count + 1 ELSE retry_count END, ",
                    "started_at = COALESCE(started_at, DATETIME(?)), ",
                    "acquired_at = COALESCE(acquired_at, DATETIME(?)), ",
                    "leased_until = DATETIME(?, ?), worker_id = ?, lease_id = ?, ",
                    "completion_token = NULL, no_attempt_recovery_fingerprint = NULL ",
                    "WHERE id IN (",
                    candidate_sql,
                    ")",
                ]
            )
            changed = conn.execute(
                update_sql,
                (
                    now_sql,
                    now_sql,
                    now_sql,
                    f"+{command.lease_seconds} seconds",
                    command.worker_id,
                    command.lease_id,
                    *candidate_params,
                ),
            )
            if changed.rowcount != 1:
                return LifecycleResult.no_transition(NoTransitionReason.NO_ELIGIBLE_JOB)
            row = conn.execute(
                "SELECT * FROM jobs WHERE lease_id = ?",
                (command.lease_id,),
            ).fetchone()
        else:
            candidate = conn.execute(candidate_sql, candidate_params).fetchone()
            if not candidate:
                return LifecycleResult.no_transition(NoTransitionReason.NO_ELIGIBLE_JOB)
            job_id = int(candidate[0])
            changed = conn.execute(
                (
                    "UPDATE jobs SET status = 'processing', claim_count = claim_count + 1, "
                    "retry_count = CASE WHEN status = 'processing' THEN retry_count + 1 ELSE retry_count END, "
                    "started_at = COALESCE(started_at, DATETIME(?)), "
                    "acquired_at = COALESCE(acquired_at, DATETIME(?)), "
                    "leased_until = DATETIME(?, ?), worker_id = ?, lease_id = ?, "
                    "completion_token = NULL, no_attempt_recovery_fingerprint = NULL "
                    "WHERE id = ? AND status = 'queued'"
                ),
                (
                    now_sql,
                    now_sql,
                    now_sql,
                    f"+{command.lease_seconds} seconds",
                    command.worker_id,
                    command.lease_id,
                    job_id,
                ),
            )
            if changed.rowcount != 1:
                return LifecycleResult.no_transition(NoTransitionReason.NO_ELIGIBLE_JOB)
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

        if not row:
            return LifecycleResult.no_transition(NoTransitionReason.NO_ELIGIBLE_JOB)
        acquired = dict(row)
        from ..vector_execution import validate_vector_claim

        validate_vector_claim(conn, acquired, vector_deployment_id, postgres=False)
        if cooperative or acquired.get("workflow_capability_version") == 1:
            conn.execute(
                "UPDATE jobs SET leased_until=STRFTIME('%Y-%m-%d %H:%M:%f','now',?) WHERE id=?",
                (f"+{command.lease_seconds} seconds", acquired["id"]),
            )
            acquired["leased_until"] = conn.execute(
                "SELECT leased_until FROM jobs WHERE id=?", (acquired["id"],)
            ).fetchone()[0]
        from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import (
            record_workflow_acquisition_in_transaction,
        )

        record_workflow_acquisition_in_transaction(
            conn, backend="sqlite", acquired=acquired, decode_payload=decode_payload
        )
        if counters_enabled:
            _bump_acquired_counters(conn, acquired=acquired)
        if cooperative:
            acquired["lease_deadline_monotonic"] = _observed_lease_deadline(conn, acquired["leased_until"])
        return LifecycleResult.applied(row=acquired)


def _parse_json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _aware_sqlite_timestamp(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _database_times(conn: sqlite3.Connection) -> tuple[datetime, datetime]:
    row = conn.execute(
        "SELECT STRFTIME('%Y-%m-%dT%H:%M:%fZ','now'), "
        "STRFTIME('%Y-%m-%dT%H:%M:%fZ','now','+30 seconds')"
    ).fetchone()
    if row is None:
        raise RuntimeError("Jobs database clock unavailable")
    now = _aware_sqlite_timestamp(row[0])
    deferred = _aware_sqlite_timestamp(row[1])
    if now is None or deferred is None:
        raise RuntimeError("Jobs database clock returned an invalid timestamp")
    return now, deferred


def _marker_not_before(marker: dict[str, Any]) -> datetime | None:
    return _aware_sqlite_timestamp(marker.get("original_not_before_at"))


def _marker_matches(
    marker: dict[str, Any],
    command: ApplyPreparedDispositionCommand,
) -> bool:
    if _aware_sqlite_timestamp(marker.get("applied_at")) is None:
        return False
    disposition = command.disposition
    expected = {
        "schema_version": 1,
        "token": disposition.token,
        "kind": disposition.kind.value,
        "origin": disposition.origin.value,
        "delivery_id": disposition.delivery_id,
    }
    if disposition.attempt_id is not None:
        expected["attempt_id"] = disposition.attempt_id
    if disposition.not_before_at is not None:
        expected["original_not_before_at"] = disposition.not_before_at.isoformat()
    elif disposition.origin is PreparedDispositionOrigin.INFRASTRUCTURE:
        if _marker_not_before(marker) is None:
            return False
        expected["original_not_before_at"] = marker["original_not_before_at"]
    comparable = {key: marker.get(key) for key in expected}
    return comparable == expected and set(marker) == {*expected, "applied_at"}


def _identity_matches(
    row: dict[str, Any],
    *,
    domain: str,
    queue: str,
    job_type: str,
    expected_payload: dict[str, Any],
    archived: bool = False,
) -> bool:
    payload = _parse_json_object(row.get("payload"))
    if is_admin_webhook_delivery_queue(domain, queue):
        return canonical_admin_webhook_row_matches(
            {**row, "payload": payload},
            expected_payload=expected_payload,
            archived=archived,
        )
    return (
        row.get("domain") == domain
        and row.get("queue") == queue
        and row.get("job_type") == job_type
        and slides_archive_values_equal(payload, expected_payload)
    )


def _prepared_counter_transition(
    conn: sqlite3.Connection,
    *,
    row: dict[str, Any],
    new_status: str,
    queued_scheduled: bool = True,
) -> None:
    old_status = str(row.get("status") or "")
    old_scheduled = old_status == "queued" and row.get("available_at") is not None
    ready_delta = int(new_status == "queued") - int(old_status == "queued" and not old_scheduled)
    scheduled_delta = int(new_status == "queued") - int(old_scheduled)
    if new_status == "queued":
        ready_delta = 0 if queued_scheduled else 1 - int(old_status == "queued" and not old_scheduled)
        scheduled_delta = int(queued_scheduled) - int(old_scheduled)
    processing_delta = -int(old_status == "processing")
    quarantined_delta = int(new_status == "quarantined") - int(old_status == "quarantined")
    conn.execute(
        "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,"
        "processing_count,quarantined_count) VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
        "ready_count=MAX(job_counters.ready_count + excluded.ready_count,0), "
        "scheduled_count=MAX(job_counters.scheduled_count + excluded.scheduled_count,0), "
        "processing_count=MAX(job_counters.processing_count + excluded.processing_count,0), "
        "quarantined_count=MAX(job_counters.quarantined_count + excluded.quarantined_count,0), "
        "updated_at=DATETIME('now')",
        (
            row.get("domain"),
            row.get("queue"),
            row.get("job_type"),
            ready_delta,
            scheduled_delta,
            processing_delta,
            quarantined_delta,
        ),
    )


def _insert_prepared_event(
    conn: sqlite3.Connection,
    *,
    row: dict[str, Any],
    event_type: str,
    marker: dict[str, Any],
    reason_code: str | None,
) -> None:
    attrs = {
        "kind": marker["kind"],
        "origin": marker["origin"],
        "reason_code": reason_code,
    }
    conn.execute(
        "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,"
        "owner_user_id,request_id,trace_id,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,DATETIME('now'))",
        (
            row.get("id"),
            row.get("domain"),
            row.get("queue"),
            row.get("job_type"),
            event_type,
            json.dumps(attrs, separators=(",", ":"), sort_keys=True),
            row.get("owner_user_id"),
            row.get("request_id"),
            row.get("trace_id"),
        ),
    )


def apply_prepared_disposition(
    conn: sqlite3.Connection,
    *,
    command: ApplyPreparedDispositionCommand,
    counters_enabled: bool,
    outbox_enabled: bool,
) -> PreparedDispositionResult:
    """Apply one exact prepared transition under a SQLite write transaction."""

    conn.execute("BEGIN IMMEDIATE")
    try:
        selected = conn.execute(
            "SELECT * FROM jobs WHERE id=?",
            (command.job_id,),
        ).fetchone()
        if selected is None:
            conn.commit()
            return PreparedDispositionResult.no_transition(NoTransitionReason.MISSING)
        row = dict(selected)
        if not _identity_matches(
            row,
            domain=command.domain,
            queue=command.queue,
            job_type=command.job_type,
            expected_payload=command.expected_payload,
        ):
            conn.commit()
            return PreparedDispositionResult.conflict(state=str(row.get("status")))

        facts_fingerprint = prepared_disposition_fingerprint(command.disposition)
        marker = _parse_json_object(row.get("result"))
        if marker is not None and marker.get("token") == command.disposition.token:
            if (
                not _marker_matches(marker, command)
                or row.get("prepared_disposition_fingerprint") != facts_fingerprint
            ):
                conn.commit()
                return PreparedDispositionResult.conflict(state=str(row.get("status")))
            result = PreparedDispositionResult.applied(
                state=str(row.get("status")),
                metadata=marker,
                already_applied=True,
                not_before_at=(
                    _aware_sqlite_timestamp(row.get("available_at"))
                    or _marker_not_before(marker)
                ),
            )
            conn.commit()
            return result

        disposition = command.disposition
        status = str(row.get("status") or "")
        queued_cancel = (
            disposition.kind is PreparedDispositionKind.CANCEL
            and status == "queued"
            and command.worker_id is None
            and command.lease_id is None
        )
        if not queued_cancel:
            if status != "processing":
                conn.commit()
                return PreparedDispositionResult.no_transition(
                    NoTransitionReason.WRONG_STATUS,
                    state=status,
                )
            if (
                command.worker_id is None
                or command.lease_id is None
                or row.get("worker_id") != command.worker_id
                or row.get("lease_id") != command.lease_id
            ):
                conn.commit()
                return PreparedDispositionResult.no_transition(
                    NoTransitionReason.STALE_LEASE,
                    state=status,
                )

        database_now, infrastructure_not_before = _database_times(conn)
        not_before: datetime | None = None
        if disposition.kind is PreparedDispositionKind.RETRY:
            not_before = max(database_now, disposition.not_before_at)
        elif disposition.origin is PreparedDispositionOrigin.INFRASTRUCTURE:
            not_before = infrastructure_not_before
        elif disposition.origin is PreparedDispositionOrigin.RECOVERY:
            not_before = max(database_now, disposition.not_before_at)

        marker = {
            "schema_version": 1,
            "token": disposition.token,
            "kind": disposition.kind.value,
            "origin": disposition.origin.value,
            "delivery_id": disposition.delivery_id,
        }
        if disposition.attempt_id is not None:
            marker["attempt_id"] = disposition.attempt_id
        if not_before is not None:
            marker["original_not_before_at"] = (
                disposition.not_before_at.isoformat()
                if disposition.not_before_at is not None
                else not_before.isoformat()
            )
        marker["applied_at"] = database_now.isoformat()
        marker_json = json.dumps(marker, separators=(",", ":"), sort_keys=True)

        event_type: str
        new_status: str
        if disposition.kind is PreparedDispositionKind.COMPLETE:
            new_status = "completed"
            event_type = "job.completed"
            changed = conn.execute(
                "UPDATE jobs SET status='completed', result=?, "
                "prepared_disposition_fingerprint=?, completed_at=DATETIME('now'), "
                "leased_until=NULL,worker_id=NULL,lease_id=NULL,completion_token=? "
                "WHERE id=? AND status='processing' AND worker_id=? AND lease_id=?",
                (
                    marker_json,
                    facts_fingerprint,
                    disposition.token,
                    command.job_id,
                    command.worker_id,
                    command.lease_id,
                ),
            )
        elif disposition.kind is PreparedDispositionKind.RETRY:
            current_streak = int(row.get("failure_streak_count") or 0)
            next_streak = (
                current_streak + 1
                if row.get("failure_streak_code") == disposition.reason_code
                else 1
            )
            threshold = row.get("quarantine_threshold")
            quarantine = threshold is not None and next_streak >= int(threshold)
            new_status = "quarantined" if quarantine else "queued"
            event_type = "job.quarantined" if quarantine else "job.retry_scheduled"
            changed = conn.execute(
                "UPDATE jobs SET status=?, result=?, prepared_disposition_fingerprint=?, "
                "retry_count=COALESCE(retry_count,0)+1, "
                "failure_streak_code=?, failure_streak_count=?, error_code=?, "
                "available_at=?, quarantined_at=CASE WHEN ? THEN DATETIME('now') ELSE quarantined_at END, "
                "completed_at=CASE WHEN ? THEN DATETIME('now') ELSE completed_at END, "
                "leased_until=NULL,worker_id=NULL,lease_id=NULL,completion_token=?, "
                "acquired_at=NULL,started_at=NULL WHERE id=? AND status='processing' "
                "AND worker_id=? AND lease_id=?",
                (
                    new_status,
                    marker_json,
                    facts_fingerprint,
                    disposition.reason_code,
                    next_streak,
                    disposition.reason_code,
                    _sqlite_timestamp(not_before),
                    int(quarantine),
                    int(quarantine),
                    disposition.token if quarantine else None,
                    command.job_id,
                    command.worker_id,
                    command.lease_id,
                ),
            )
        elif disposition.kind is PreparedDispositionKind.FAIL:
            new_status = "failed"
            event_type = "job.failed"
            changed = conn.execute(
                "UPDATE jobs SET status='failed', result=?, "
                "prepared_disposition_fingerprint=?, error_code=?, error_message=?, "
                "last_error=?, completed_at=DATETIME('now'), leased_until=NULL,worker_id=NULL,"
                "lease_id=NULL,completion_token=? WHERE id=? AND status='processing' "
                "AND worker_id=? AND lease_id=?",
                (
                    marker_json,
                    facts_fingerprint,
                    disposition.reason_code,
                    disposition.reason_code,
                    disposition.reason_code,
                    disposition.token,
                    command.job_id,
                    command.worker_id,
                    command.lease_id,
                ),
            )
        elif disposition.kind is PreparedDispositionKind.CANCEL:
            new_status = "cancelled"
            event_type = "job.cancelled"
            if queued_cancel:
                changed = conn.execute(
                    "UPDATE jobs SET status='cancelled', result=?, "
                    "prepared_disposition_fingerprint=?, cancellation_reason=?, "
                    "cancelled_at=DATETIME('now'), completed_at=DATETIME('now'), "
                    "completion_token=?, no_attempt_recovery_fingerprint=NULL "
                    "WHERE id=? AND status='queued'",
                    (
                        marker_json,
                        facts_fingerprint,
                        disposition.reason_code,
                        disposition.token,
                        command.job_id,
                    ),
                )
            else:
                changed = conn.execute(
                    "UPDATE jobs SET status='cancelled', result=?, "
                    "prepared_disposition_fingerprint=?, cancellation_reason=?, "
                    "cancelled_at=DATETIME('now'), completed_at=DATETIME('now'), "
                    "leased_until=NULL,worker_id=NULL,lease_id=NULL,completion_token=? "
                    "WHERE id=? AND status='processing' AND worker_id=? AND lease_id=?",
                    (
                        marker_json,
                        facts_fingerprint,
                        disposition.reason_code,
                        disposition.token,
                        command.job_id,
                        command.worker_id,
                        command.lease_id,
                    ),
                )
        else:
            new_status = "queued"
            event_type = "job.deferred"
            changed = conn.execute(
                "UPDATE jobs SET status='queued', result=?, "
                "prepared_disposition_fingerprint=?, available_at=?, "
                "leased_until=NULL,worker_id=NULL,lease_id=NULL,completion_token=NULL, "
                "acquired_at=NULL,started_at=NULL WHERE id=? AND status='processing' "
                "AND worker_id=? AND lease_id=?",
                (
                    marker_json,
                    facts_fingerprint,
                    _sqlite_timestamp(not_before),
                    command.job_id,
                    command.worker_id,
                    command.lease_id,
                ),
            )

        if changed.rowcount != 1:
            conn.rollback()
            return PreparedDispositionResult.no_transition(
                NoTransitionReason.STALE_LEASE,
                state=status,
            )
        if counters_enabled:
            _prepared_counter_transition(conn, row=row, new_status=new_status)
        updated = dict(
            conn.execute("SELECT * FROM jobs WHERE id=?", (command.job_id,)).fetchone()
        )
        if outbox_enabled:
            _insert_prepared_event(
                conn,
                row=updated,
                event_type=event_type,
                marker=marker,
                reason_code=disposition.reason_code,
            )
        conn.commit()
        persisted_not_before = (
            _aware_sqlite_timestamp(updated.get("available_at"))
            if new_status == "queued"
            else None
        )
        return PreparedDispositionResult.applied(
            state=new_status,
            metadata=marker,
            already_applied=False,
            not_before_at=persisted_not_before,
        )
    except Exception:
        conn.rollback()
        raise


def ensure_lease_horizon(
    conn: sqlite3.Connection,
    *,
    command: EnsureLeaseHorizonCommand,
) -> LeaseHorizonResult:
    """Extend but never shorten one exact SQLite processing lease."""

    conn.execute("BEGIN IMMEDIATE")
    try:
        selected = conn.execute(
            "SELECT * FROM jobs WHERE id=?",
            (command.job_id,),
        ).fetchone()
        if selected is None:
            conn.commit()
            return LeaseHorizonResult.no_transition(NoTransitionReason.MISSING)
        row = dict(selected)
        observed = _aware_sqlite_timestamp(row.get("leased_until"))
        if not _identity_matches(
            row,
            domain=command.domain,
            queue=command.queue,
            job_type=command.job_type,
            expected_payload=command.expected_payload,
        ):
            conn.commit()
            return LeaseHorizonResult(
                outcome=OperationOutcome.BACKEND_CONFLICT,
                ensured=False,
                leased_until=observed,
            )
        if row.get("status") != "processing":
            conn.commit()
            return LeaseHorizonResult.no_transition(
                NoTransitionReason.WRONG_STATUS,
                leased_until=observed,
            )
        if row.get("worker_id") != command.worker_id or row.get("lease_id") != command.lease_id:
            conn.commit()
            return LeaseHorizonResult.no_transition(
                NoTransitionReason.STALE_LEASE,
                leased_until=observed,
            )
        conn.execute(
            "UPDATE jobs SET leased_until=MAX(COALESCE(leased_until,"
            "STRFTIME('%Y-%m-%d %H:%M:%f','now')), "
            "STRFTIME('%Y-%m-%d %H:%M:%f','now','+' || ? || ' seconds')) "
            "WHERE id=? AND status='processing' AND worker_id=? AND lease_id=?",
            (
                command.minimum_seconds,
                command.job_id,
                command.worker_id,
                command.lease_id,
            ),
        )
        leased_until = _aware_sqlite_timestamp(
            conn.execute(
                "SELECT leased_until FROM jobs WHERE id=?",
                (command.job_id,),
            ).fetchone()[0]
        )
        conn.commit()
        return LeaseHorizonResult.applied(
            leased_until=leased_until,
            guaranteed_seconds=command.minimum_seconds,
        )
    except Exception:
        conn.rollback()
        raise


def find_job_by_identity(
    conn: sqlite3.Connection,
    *,
    command: FindJobByIdentityCommand,
) -> JobIdentityLookupResult:
    """Find one exact active or archived SQLite job without inserting work."""

    with conn:
        active_rows = conn.execute(
            "SELECT * FROM jobs WHERE domain=? AND queue=? AND job_type=? "
            "AND idempotency_key=?",
            (
                command.domain,
                command.queue,
                command.job_type,
                command.idempotency_key,
            ),
        ).fetchall()
        archived_rows = conn.execute(
            "SELECT * FROM jobs_archive WHERE domain=? AND queue=? AND job_type=? "
            "AND idempotency_key=?",
            (
                command.domain,
                command.queue,
                command.job_type,
                command.idempotency_key,
            ),
        ).fetchall()
    matches = [
        (JobIdentityLookupState.ACTIVE, dict(row)) for row in active_rows
    ] + [
        (JobIdentityLookupState.ARCHIVED, dict(row)) for row in archived_rows
    ]
    if not matches:
        return JobIdentityLookupResult.missing()
    if len(matches) != 1:
        return JobIdentityLookupResult.conflict()
    state, raw_row = matches[0]
    try:
        row = (
            normalize_slides_archive_projection(raw_row)
            if state is JobIdentityLookupState.ARCHIVED
            else raw_row
        )
    except SlidesArchiveNormalizationError:
        return JobIdentityLookupResult.conflict()
    if not _identity_matches(
        row,
        domain=command.domain,
        queue=command.queue,
        job_type=command.job_type,
        expected_payload=command.expected_payload,
        archived=state is JobIdentityLookupState.ARCHIVED,
    ):
        return JobIdentityLookupResult.conflict()
    payload = _parse_json_object(row.get("payload"))
    row["payload"] = payload
    result = _parse_json_object(row.get("result"))
    if result is not None:
        row["result"] = result
    return JobIdentityLookupResult.found(state, row)
