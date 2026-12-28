from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid as _uuid
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from datetime import timezone as _tz
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger

from tldw_Server_API.app.core.config_sections.jobs import jobs_events_outbox_enabled, jobs_lease_max_seconds
from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import (
    EmbeddingsDLQRecovery,
)
from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import (
    retry_failed_job_admission as _retry_failed_job_admission,
)
from tldw_Server_API.app.core.DB_Management.jobs_lifecycle_persistence import (
    _insert_lifecycle_event,
    _reconcile_lifecycle_counter_row,
)
from tldw_Server_API.app.core.DB_Management.jobs_sql_fragments import (
    fetch_slides_archive_collision_rows,
    job_event_filter_fragment,
)
from tldw_Server_API.app.core.DB_Management.jobs_transaction_helpers import (
    _commit_postgres_transaction,
)
from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    configure_sqlite_connection,
)
from tldw_Server_API.app.core.exceptions import BadRequestError, DailyJobQuotaExceeded
from tldw_Server_API.app.core.Security.crypto import (
    decrypt_json_blob,
    decrypt_json_blob_with_key,
    encrypt_json_blob,
    encrypt_json_blob_with_key,
    rotation_changes_key,
)
from tldw_Server_API.app.core.testing import (
    is_test_mode as _is_test_mode,
)
from tldw_Server_API.app.core.testing import (
    is_truthy as _shared_is_truthy,
)
from tldw_Server_API.app.core.Utils import recovery_fence
from tldw_Server_API.app.core.Utils.jobs_errors import JobPayloadDecryptionError

from .. import workspace_vector_contract as vector
from .audio_stages import AudioStageSuccessor
from .audit_bridge import submit_job_audit_event
from .event_stream import emit_job_event, observe_job_event
from .fair_share import FairShareScheduler
from .metrics import (
    ensure_jobs_metrics_registered,
    increment_cancelled,
    increment_completed,
    increment_created,
    increment_failures,
    increment_json_truncated,
    increment_retries,
    increment_sla_breach,
    observe_duration,
    observe_queue_latency,
    set_queue_flag,
    set_queue_gauges,
)
from .migrations import (
    SLIDES_ARCHIVE_EXACT_FIELDS,
    SLIDES_ARCHIVE_PAYLOAD_PRESENT,
    SLIDES_ARCHIVE_RESULT_PRESENT,
    SQLITE_ARCHIVE_CURSOR_OUTPUT_SQL,
    SQLITE_ARCHIVE_CURSOR_TIME_SQL,
    SlidesArchiveNormalizationError,
    _ensure_sqlite_archive_batch_read_indexes,
    ensure_jobs_tables,
    normalize_slides_archive_projection,
    slides_archive_indexes_ready_sqlite,
    slides_archive_projection_ready_sqlite,
    slides_archive_values_equal,
)
from .notes_semantic_health import validate_notes_semantic_health_checkpoint
from .operations.contracts import (
    ADMIN_WEBHOOK_DELIVERY_DOMAIN,
    ADMIN_WEBHOOK_DELIVERY_JOB_TYPE,
    ADMIN_WEBHOOK_DELIVERY_MAX_RETRIES,
    ADMIN_WEBHOOK_DELIVERY_PRIORITY,
    ADMIN_WEBHOOK_DELIVERY_QUARANTINE_THRESHOLD,
    ADMIN_WEBHOOK_DELIVERY_QUEUE,
    AcquireJobCommand,
    AdmissionRejectionReason,
    AdmissionResult,
    ApplyPreparedDispositionCommand,
    BatchRenewLeaseItem,
    BatchRenewLeasesCommand,
    CreateJobCommand,
    EnsureLeaseHorizonCommand,
    ExpiredLeasePolicy,
    FindJobByIdentityCommand,
    IdempotentOperationAdmission,
    IdempotentOperationCommand,
    IdempotentOperationDisposition,
    IdempotentOperationPayloadRejectedError,
    IdempotentOperationUnavailableError,
    JobIdentityLookupResult,
    LeaseHorizonResult,
    LifecycleResult,
    OperationOutcome,
    PreparedDispositionKind,
    PreparedDispositionResult,
    ReleaseJobCommand,
    RenewLeaseCommand,
    TerminalOperationResultPatchCommand,
    TerminalOperationResultPatchOutcome,
    canonical_admin_webhook_delivery_id,
    canonical_admin_webhook_idempotency_key,
    canonical_admin_webhook_row_matches,
    is_admin_webhook_delivery_queue,
    normalize_acquire_job_types,
)
from .operations.postgres import acquire_job as _postgres_acquire_job
from .operations.postgres import admit_idempotent_operation as _postgres_admit_idempotent_operation
from .operations.postgres import apply_prepared_disposition as _postgres_apply_prepared_disposition
from .operations.postgres import create_job_admission as _postgres_create_job_admission
from .operations.postgres import ensure_lease_horizon as _postgres_ensure_lease_horizon
from .operations.postgres import find_job_by_identity as _postgres_find_job_by_identity
from .operations.postgres import (
    get_job_or_archived_by_idempotency_key as _postgres_get_job_or_archived_by_idempotency_key,
)
from .operations.postgres import (
    get_job_or_archived_by_uuid as _postgres_get_job_or_archived_by_uuid,
)
from .operations.postgres import (
    patch_terminal_operation_result as _postgres_patch_terminal_operation_result,
)
from .operations.postgres import release_job as _postgres_release_job
from .operations.postgres import renew_lease as _postgres_renew_lease
from .operations.postgres import renew_leases_batch as _postgres_renew_leases_batch
from .operations.postgres import replay_idempotent_operation as _postgres_replay_idempotent_operation
from .operations.resource import ResourceAdmissionStore, ResourceMutation, resource_mutation
from .operations.sqlite import acquire_job as _sqlite_acquire_job
from .operations.sqlite import admit_idempotent_operation as _sqlite_admit_idempotent_operation
from .operations.sqlite import apply_prepared_disposition as _sqlite_apply_prepared_disposition
from .operations.sqlite import create_job_admission as _sqlite_create_job_admission
from .operations.sqlite import ensure_lease_horizon as _sqlite_ensure_lease_horizon
from .operations.sqlite import find_job_by_identity as _sqlite_find_job_by_identity
from .operations.sqlite import (
    get_job_or_archived_by_idempotency_key as _sqlite_get_job_or_archived_by_idempotency_key,
)
from .operations.sqlite import (
    get_job_or_archived_by_uuid as _sqlite_get_job_or_archived_by_uuid,
)
from .operations.sqlite import (
    patch_terminal_operation_result as _sqlite_patch_terminal_operation_result,
)
from .operations.sqlite import release_job as _sqlite_release_job
from .operations.sqlite import renew_lease as _sqlite_renew_lease
from .operations.sqlite import renew_leases_batch as _sqlite_renew_leases_batch
from .operations.sqlite import replay_idempotent_operation as _sqlite_replay_idempotent_operation
from .operations.vector_execution import VectorClaimUnavailable, advance_vector_attempt
from .pg_migrations import (
    POSTGRES_ARCHIVE_CURSOR_TIME_SQL,
    ensure_jobs_tables_pg,
    slides_archive_indexes_ready_pg,
    slides_archive_projection_ready_pg,
)
from .poller_claims import current_poller_claims
from .resource_contracts import RESOURCE_METADATA_FIELDS, ResourceAdmission, ResourceAdmissionRequest, ResourceAttempt
from .resource_policy import (
    reject_dedicated_work,
    reject_reserved_queue,
    reject_resource_required,
    validate_resource_command,
)
from .tracing import job_span

if TYPE_CHECKING:
    from .operations.workflow_contracts import (
        WorkflowAdmissionCommand,
        WorkflowAdmissionInputs,
        WorkflowEffect,
        WorkflowPolicy,
        WorkflowReceipt,
    )
    from .workflow_capability import PreparedWorkflowCapability

# Keep optional-driver initialization after the existing Jobs imports.
# isort: split
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import (
    _JOB_NONCRITICAL_EXCEPTIONS,
    _PG_ERRORS,
)

if _PG_ERRORS:
    from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import psycopg as psycopg

_LEASE_EXPIRED_ERROR_CODE = "lease_expired"
_LEASE_EXPIRED_ERROR_MESSAGE = "Job lease expired; retry budget exhausted"
_DEFAULT_MAX_RETRIES = 3
_EXPIRED_RECOVERY_BATCH_DEFAULT = 100
_EXPIRED_RECOVERY_BATCH_MAX = 1000
# Bound both lifecycle row snapshots and compressed archive RETURNING payloads.
_PRUNE_BATCH_SIZE = 100
OWNER_SCOPE_ACTIVE_LIMIT_EXCEEDED = "jobs_owner_scope_active_limit_exceeded"
OWNER_SCOPE_ADMISSION_LIMIT_EXCEEDED = "jobs_owner_scope_admission_limit_exceeded"


class JobCancellationTooLate(Exception):
    """An irreversible job phase has already been admitted."""


class MediaUploadConflict(Exception):
    """The single-file upload was cancelled or already published."""


class MediaUploadCancelled(MediaUploadConflict):
    """A Stop for this upload was recorded before this submission could publish."""


@dataclass(frozen=True, slots=True)
class OwnerScopeAdmissionPolicy:
    """Atomic active-work and rolling-admission limits for one owner/job scope."""

    active_statuses: tuple[str, ...]
    active_limit: int
    admission_limit: int
    created_after: datetime

    def __post_init__(self) -> None:
        if (
            not self.active_statuses
            or len(set(self.active_statuses)) != len(self.active_statuses)
            or any(not isinstance(status, str) or not status for status in self.active_statuses)
            or self.active_limit < 1
            or self.admission_limit < 1
            or not isinstance(self.created_after, datetime)
            or self.created_after.tzinfo is None
            or self.created_after.utcoffset() is None
        ):
            raise ValueError("owner scope admission policy is invalid")


_SLIDES_GENERATION_DOMAIN = "slides"
_SLIDES_GENERATION_QUEUE = "default"
_SLIDES_GENERATION_JOB_TYPE = "presentation.generate"
_SLIDES_GENERATION_CORRELATION_LOCK_PARTS = (
    _SLIDES_GENERATION_DOMAIN,
    _SLIDES_GENERATION_QUEUE,
    _SLIDES_GENERATION_JOB_TYPE,
    "correlation",
)


class SlidesGenerationJobsUnavailableError(ValueError):
    """Raised when standalone generation correlation cannot be trusted."""


def _is_slides_generation_scope(domain: object, queue: object, job_type: object) -> bool:
    return (
        domain == _SLIDES_GENERATION_DOMAIN
        and queue == _SLIDES_GENERATION_QUEUE
        and job_type == _SLIDES_GENERATION_JOB_TYPE
    )


def _require_canonical_admin_webhook_identity(
    *,
    domain: object,
    queue: object,
    job_type: object,
    payload: object,
) -> str:
    """Validate the fixed canonical delivery identity before backend access."""

    if (
        domain != ADMIN_WEBHOOK_DELIVERY_DOMAIN
        or queue != ADMIN_WEBHOOK_DELIVERY_QUEUE
        or job_type != ADMIN_WEBHOOK_DELIVERY_JOB_TYPE
    ):
        raise ValueError("canonical admin webhook identity is invalid")
    try:
        return canonical_admin_webhook_delivery_id(payload)
    except ValueError as exc:
        raise ValueError("canonical admin webhook identity is invalid") from exc


def _require_unchanged_canonical_admin_webhook_payload(
    payload: object,
    *,
    delivery_id: str,
) -> None:
    """Reject any shared admission transform that changes canonical payload."""

    try:
        transformed_delivery_id = canonical_admin_webhook_delivery_id(payload)
    except ValueError as exc:
        raise ValueError("canonical admin webhook payload was transformed") from exc
    if transformed_delivery_id != delivery_id:
        raise ValueError("canonical admin webhook payload was transformed")


def _require_aware_utc(value: datetime | None, *, field_name: str) -> datetime:
    if value is None:
        value = datetime.now(tz=_tz.utc)
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must be an aware UTC timestamp")
    return value


def _sqlite_utc(value: datetime) -> str:
    return value.astimezone(_tz.utc).isoformat(timespec="microseconds")


# Module-level fair-share scheduler instance (lazy singleton)
_fair_share: FairShareScheduler | None = None
_fair_share_limits: tuple[int, int] | None = None


def _safe_increment_created_metric(*, domain: str, queue: str, job_type: str) -> None:
    """Keep job creation non-fatal while surfacing metric update failures."""
    try:
        increment_created({"domain": domain, "queue": queue, "job_type": job_type})
    except _JOB_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Non-critical jobs created metric update failed for {}:{}:{}: {}",
            domain,
            queue,
            job_type,
            exc,
        )


def _close_connection_nonfatal(conn: Any, *, operation: str) -> None:
    """Close after a transaction without masking committed post-commit work."""
    try:
        conn.close()
    except _JOB_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Non-critical Jobs connection close failed after {}: {}",
            operation,
            type(exc).__name__,
        )


def _run_post_commit_side_effects(
    side_effects: list[tuple[Any, tuple[Any, ...], dict[str, Any]]],
) -> None:
    """Run non-critical observers only after the owning transaction commits."""

    for callback, args, kwargs in side_effects:
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            callback(*args, **kwargs)


def _record_job_span(
    operation: str,
    job: dict[str, Any],
    attrs: dict[str, Any] | None = None,
) -> None:
    """Finish a terminal tracing span after durable state is visible."""

    with job_span(operation, job=job, attrs=attrs):
        pass


def _queue_lifecycle_event_observer(
    side_effects: list[tuple[Any, tuple[Any, ...], dict[str, Any]]],
    *,
    event_type: str,
    job: dict[str, Any],
    attrs: dict[str, Any] | None = None,
) -> None:
    """Schedule exactly one non-durable observer path after commit."""

    side_effects.append(
        (observe_job_event, (event_type,), {"job": job, "attrs": attrs})
    )


def _log_optional_sla_persistence_failure(job_id: int, error_type: str) -> None:
    """Report a recovered optional SLA write failure after the core commit."""

    logger.warning(
        "Optional SLA persistence failed for job {}: {}",
        job_id,
        error_type,
    )


def _fair_share_enabled() -> bool:
    """Return whether fair-share admission/priority logic is explicitly enabled."""
    return any(
        os.getenv(name) is not None
        for name in ("JOBS_MAX_PER_USER", "JOBS_MAX_PER_ORG")
    )


def _get_fair_share_limits() -> tuple[int, int]:
    """Return the effective env-backed fair-share limits."""
    return (
        int(os.getenv("JOBS_MAX_PER_USER", "5") or "5"),
        int(os.getenv("JOBS_MAX_PER_ORG", "20") or "20"),
    )


def _get_fair_share() -> FairShareScheduler:
    """Return the module-level FairShareScheduler, refreshing when limits change."""
    global _fair_share
    global _fair_share_limits

    limits = _get_fair_share_limits()
    if _fair_share is None or _fair_share_limits != limits:
        _fair_share = FairShareScheduler(
            max_per_user=limits[0],
            max_per_org=limits[1],
        )
        _fair_share_limits = limits
    return _fair_share


def _parse_dt(v: Any) -> datetime | None:
    """Parse a datetime from common storage formats."""
    if v is None:
        return None
    if isinstance(v, datetime):
        return v
    try:
        # Accept ISO8601 or SQLite default format
        s = str(v).replace("Z", "+00:00")
        # Try fromisoformat
        return datetime.fromisoformat(s)
    except _JOB_NONCRITICAL_EXCEPTIONS:
        return None


def _as_utc_datetime(value: Any) -> datetime | None:
    """Return a parsed datetime normalized to timezone-aware UTC."""

    parsed = _parse_dt(value)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=_tz.utc)
    return parsed.astimezone(_tz.utc)


def _bounded_completion_result(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Apply the configured JSON size cap before opening a completion transaction."""
    max_bytes = int(os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576")
    truncate = _shared_is_truthy(os.getenv("JOBS_JSON_TRUNCATE", ""))
    if result is None:
        return None
    try:
        serialized = json.dumps(result)
    except (TypeError, ValueError):
        return result
    size = len(serialized.encode("utf-8"))
    if size > max_bytes:
        if truncate:
            return {"_truncated": True, "len_bytes": size}
        raise ValueError(f"Result too large: {size} bytes > limit {max_bytes}")  # noqa: TRY003
    return result


def _record_ttl_group_counts(
    rows: list[Any],
    *,
    reason: str,
    counter_deltas: dict[tuple[str, str, str], list[int]],
    queued: bool,
    metric_facts: list[tuple[str, tuple[str, str, str], int]],
) -> int:
    """Accumulate counter deltas and deferred metric facts from selected TTL rows."""
    def value(row: Any, key: str) -> Any:
        return row.get(key) if isinstance(row, dict) else row[key]

    affected = 0
    for row in rows:
        key = (str(value(row, "domain")), str(value(row, "queue")), str(value(row, "job_type")))
        total = int(value(row, "total_count") or 0)
        ready = int(value(row, "ready_count") or 0)
        scheduled = int(value(row, "scheduled_count") or 0)
        affected += total
        deltas = counter_deltas.setdefault(key, [0, 0, 0])
        if queued:
            deltas[0] += ready
            deltas[1] += scheduled
        else:
            deltas[2] += total
        metric_facts.append((reason, key, total))
    return affected


def _ttl_resource_filter(
    *, postgres: bool, reference_time: datetime, age_seconds: int | None,
    runtime_seconds: int | None, domain: str | None, queue: str | None,
    job_type: str | None,
) -> tuple[str, list[Any]]:
    """Select the complete TTL population before entering the resource guard."""
    marker = "%s" if postgres else "?"
    candidates = []
    params: list[Any] = []
    for status, column, seconds in (
        ("queued", "created_at", age_seconds),
        ("processing", "COALESCE(started_at, acquired_at)", runtime_seconds),
    ):
        if seconds is None:
            continue
        if postgres:
            candidates.append(f"(status='{status}' AND {column} <= (%s - (%s || ' seconds')::interval))")
            params.extend((reference_time, seconds))
        else:
            candidates.append(f"(status='{status}' AND {column} <= DATETIME(?, ?))")
            params.extend((reference_time.strftime("%Y-%m-%d %H:%M:%S.%f"), f"-{seconds} seconds"))
    where = ["(" + " OR ".join(candidates) + ")"]
    for column, value in (("domain", domain), ("queue", queue), ("job_type", job_type)):
        if value is not None:
            where.append(f"{column}={marker}")
            params.append(value)
    return " AND ".join(where), params


def _job_archive_projections() -> tuple[str, str]:
    """Keep archived resource metadata while clearing obsolete terminal leases."""
    columns = ("id", *SLIDES_ARCHIVE_EXACT_FIELDS, *RESOURCE_METADATA_FIELDS, "error_class", "error_stack")
    projection = ", ".join(columns)
    selection = ", ".join(
        (
            "CASE WHEN status IN ('completed','failed','cancelled','quarantined') "
            f"THEN NULL ELSE {column} END AS {column}"
            if column in {"leased_until", "lease_id", "worker_id"}
            else column
        )
        for column in columns
    )
    return projection, selection


def _reschedule_filter(
    *, marker: str, domain: str | None, queue: str | None,
    job_type: str | None, status: str | None, set_now: bool,
) -> tuple[str, list[Any]]:
    """Build the same administrative selection for both reschedule backends."""
    where = ["1=1"]
    params: list[Any] = []
    for column, value in (("domain", domain), ("queue", queue), ("job_type", job_type), ("status", status)):
        if value:
            where.append(f"{column}={marker}")
            params.append(value)
    if set_now:
        where.append("available_at IS NOT NULL")
    return " AND ".join(where), params


class JobManager:
    """DB-backed Job Manager with leasing, retries, and cancellation.

    Supports SQLite by default and PostgreSQL when `JOBS_DB_URL` (or `db_url`)
    is provided with a Postgres DSN. Provides helpers to create, list, acquire,
    renew, complete, fail, and cancel jobs in a generic, domain-agnostic way.

    Notes on lease enforcement:
    - Methods that acknowledge or extend work (renew/complete/fail) accept
      optional `worker_id` and `lease_id` parameters. If the environment
      variable `JOBS_ENFORCE_LEASE_ACK` is set to a truthy value, these values
      must match the current job lease or the operation is rejected.
    - Enforcement is enabled by default (unless disabled via
      `JOBS_DISABLE_LEASE_ENFORCEMENT`).
    """

    class Clock:
        def __init__(self):
            try:
                _env = os.getenv("JOBS_TEST_NOW_EPOCH")
                self._fixed_epoch = float(_env) if _env else None
            except _JOB_NONCRITICAL_EXCEPTIONS:
                self._fixed_epoch = None

        def now_utc(self) -> datetime:
            if self._fixed_epoch is not None:
                return datetime.fromtimestamp(self._fixed_epoch, tz=_tz.utc)
            return datetime.now(tz=_tz.utc)

    # In-process debounce map for gauge updates
    _GAUGE_LAST_TS: dict[tuple[str, str, str | None], float] = {}
    # RLS context (per-task via contextvars). Defaults are non-admin, unset filters.
    _RLS_IS_ADMIN: ContextVar[bool] = ContextVar("jobs_rls_is_admin", default=False)
    _RLS_DOMAIN_ALLOWLIST: ContextVar[str | None] = ContextVar("jobs_rls_domain_allowlist", default=None)
    _RLS_OWNER_USER_ID: ContextVar[str | None] = ContextVar("jobs_rls_owner_user_id", default=None)
    _WORKFLOW_TRANSACTION: ContextVar[Any | None] = ContextVar("jobs_workflow_transaction", default=None)

    # Test-mode only: remember last acquired job per (domain,queue) to stabilize duplicate acquires
    _LAST_ACQUIRED_TEST: dict[tuple[str, str], dict[str, Any]] = {}

    @staticmethod
    def _is_truthy(val: str | None) -> bool:
        return _shared_is_truthy(val)

    @staticmethod
    def _expired_recovery_batch_size() -> int:
        """Return the bounded expired-lease maintenance batch size."""

        try:
            configured = int(
                os.getenv(
                    "JOBS_EXPIRED_RECOVERY_BATCH_SIZE",
                    str(_EXPIRED_RECOVERY_BATCH_DEFAULT),
                )
            )
        except (TypeError, ValueError):
            configured = _EXPIRED_RECOVERY_BATCH_DEFAULT
        return max(1, min(configured, _EXPIRED_RECOVERY_BATCH_MAX))

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        backend: str | None = None,
        db_url: str | None = None,
        clock: JobManager.Clock | None = None,
        enforce_leases: bool | None = None,
    ):
        """Initialize JobManager.

        Currently supports SQLite. A future path will add Postgres support via db_url.
        """
        recovery_fence.start_worker()
        # Pagination hint only; the Jobs transaction revalidates every candidate.
        self._vector_recovery_after: tuple[tuple[str, str], datetime | str, int] | None = None
        # Determine backend from explicit arg or env URL
        if backend is None:
            env_url = os.getenv("JOBS_DB_URL", "")
            if (db_url and str(db_url).startswith("postgres")) or env_url.startswith("postgres"):
                self.backend = "postgres"
                self.db_url = db_url or env_url
            else:
                self.backend = "sqlite"
                self.db_url = db_url
        else:
            self.backend = backend.lower()
            self.db_url = db_url
        # Time provider
        self._clock: JobManager.Clock = clock or JobManager.Clock()
        # Ensure schema for selected backend
        if self.backend == "postgres":
            if not (self.db_url and str(self.db_url).startswith("postgres")):
                raise ValueError(  # noqa: TRY003
                    "Postgres backend selected but no valid db_url provided; set JOBS_DB_URL or pass db_url"
                )
            # Normalize DSN and negotiate options for server compatibility
            try:
                from .pg_util import negotiate_pg_dsn

                self.db_url = negotiate_pg_dsn(self.db_url)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass
            skip_schema = JobManager._is_truthy(os.getenv("JOBS_PG_SKIP_SCHEMA_INIT"))
            if not skip_schema:
                ensure_jobs_tables_pg(self.db_url)
            self.db_path = Path(":memory:")  # unused
        else:
            # Prefer explicit db_path, then env override for tests (JOBS_DB_PATH), otherwise default
            if db_path is not None:
                self.db_path = ensure_jobs_tables(db_path)
            else:
                env_db_path = os.getenv("JOBS_DB_PATH")
                if env_db_path:
                    self.db_path = ensure_jobs_tables(Path(env_db_path))
                else:
                    self.db_path = ensure_jobs_tables(db_path)
        self._conn = None  # Lazily opened per operation

        self._enforce_override = enforce_leases
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            ensure_jobs_metrics_registered()

    # Standard queues across domains
    STANDARD_QUEUES = ("default", "high", "low")
    DOMAIN_ALLOWED_QUEUES: ClassVar[dict[str, tuple[str, ...]]] = {
        "llamacpp": ("acquisition",),
        "reading": ("reading-digest",),
        "vn_assets": ("generation",),
        "persona_visuals": ("generation",),
        "sharing": ("workspace-clone",),
        "writing": ("writing-review", "writing-ai"),
        "scheduled_tasks": ("scheduled-tasks",),
        "admin_webhooks": ("delivery",),
        # Long-form TTS jobs (off "default", read unfiltered by the pipeline); GPU transcription.
        "audio": ("tts", "transcribe"),
        "notes": ("graph-suggestions", "semantic-index"),
    }

    # --- Shutdown/acquisition gate (process-wide) ---
    _ACQUIRE_GATE_ENABLED: bool = False

    @classmethod
    def set_acquire_gate(cls, enabled: bool) -> None:
        """Globally gate new acquisitions during graceful shutdown."""
        cls._ACQUIRE_GATE_ENABLED = bool(enabled)

    def _count_active_jobs_for_user(self, user_id: str) -> int:
        """Count jobs with active status (queued or processing) for a user.

        Args:
            user_id: The owner_user_id to count active jobs for.

        Returns:
            Number of active jobs for this user.
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                # Fair-share is per tenant across domains. Broaden only this
                # scalar aggregate's domain filter, never a non-admin's owner.
                # An existing admin claim can be narrowed to the requested owner.
                aggregate_owner = user_id if self._RLS_IS_ADMIN.get() else self._RLS_OWNER_USER_ID.get()
                with (
                    self.scoped_rls_context(is_admin=False, domain_allowlist=None, owner_user_id=aggregate_owner),
                    self._pg_cursor(conn) as cur,
                ):
                    cur.execute(
                        "SELECT COUNT(*) AS c FROM jobs WHERE owner_user_id = %s AND status IN ('queued', 'processing')",
                        (user_id,),
                    )
                    row = cur.fetchone()
                    return int(row["c"] if isinstance(row, dict) else (row[0] if row else 0))
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE owner_user_id = ? AND status IN ('queued', 'processing')",
                    (user_id,),
                ).fetchone()
                return int(row[0] if row else 0)
        except _JOB_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"Failed to count active jobs for user {user_id}: {exc}")
            return 0
        finally:
            conn.close()

    @staticmethod
    def _map_fair_share_score_to_priority(score: int) -> int:
        """Convert a higher fair-share score into a higher queue priority.

        Queue priority is stored as 1..10 where lower numbers run first.
        """
        clamped_score = max(0, min(100, int(score)))
        return max(1, 10 - min(9, clamped_score // 10))

    def _get_allowed_queues(self, domain: str | None = None) -> list[str]:
        allowed = list(self.STANDARD_QUEUES)
        if domain:
            domain_key = str(domain).strip().lower()
            allowed.extend(self.DOMAIN_ALLOWED_QUEUES.get(domain_key, ()))
        extra = os.getenv("JOBS_ALLOWED_QUEUES", "").strip()
        if extra:
            allowed.extend([q.strip() for q in extra.split(",") if q.strip()])
        if domain:
            key = f"JOBS_ALLOWED_QUEUES_{str(domain).upper()}"
            extra_d = os.getenv(key, "").strip()
            if extra_d:
                allowed.extend([q.strip() for q in extra_d.split(",") if q.strip()])
        # Deduplicate preserving order
        dedup: list[str] = []
        seen = set()
        for q in allowed:
            if q not in seen:
                dedup.append(q)
                seen.add(q)
        return dedup

    def _assert_invariants(self, row: dict[str, Any]) -> None:
        try:
            status = str(row.get("status") or "")
            lease_id = row.get("lease_id")
            leased_until = _parse_dt(row.get("leased_until"))
            acquired_at = _parse_dt(row.get("acquired_at"))
            if status != "processing" and lease_id:
                logger.warning(f"Jobs invariant: non-processing job has lease_id (id={row.get('id')}, status={status})")
            if leased_until and acquired_at and leased_until < acquired_at:
                logger.warning(
                    f"Jobs invariant: leased_until < acquired_at (id={row.get('id')}, leased_until={leased_until}, acquired_at={acquired_at})"
                )
        except _JOB_NONCRITICAL_EXCEPTIONS:
            # Never raise from invariant checks
            pass

    # Connection helper
    def _connect(self, *, check_same_thread: bool = True):
        recovery_fence.require_connection()
        if self.backend == "postgres":
            import psycopg

            conn = psycopg.connect(self.db_url)
            return conn
        conn = sqlite3.connect(self.db_path, check_same_thread=check_same_thread)
        # Apply pragmatic SQLite settings for concurrent read/write under tests and dev
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            configure_sqlite_connection(conn)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _sqlite_missing_column_error(exc: Exception, column: str) -> bool:
        if not isinstance(exc, sqlite3.OperationalError):
            return False
        msg = str(exc).lower()
        return f"no column named {column}" in msg or f"no such column: {column}" in msg

    def _sqlite_ensure_batch_group(self, conn: sqlite3.Connection) -> bool:
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "batch_group" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN batch_group TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_batch_group "
                "ON jobs(batch_group)"
            )
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='jobs_archive'"
            ).fetchone()
            if row:
                cols_arch = {r[1] for r in conn.execute("PRAGMA table_info(jobs_archive)").fetchall()}
                if "batch_group" not in cols_arch:
                    conn.execute("ALTER TABLE jobs_archive ADD COLUMN batch_group TEXT")
                _ensure_sqlite_archive_batch_read_indexes(conn)
            conn.commit()
            return True  # noqa: TRY300
        except sqlite3.Error as exc:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.rollback()
            logger.warning(f"Jobs schema backfill for batch_group failed: {exc}")
            return False

    @staticmethod
    def _pg_transaction(conn: Any) -> Any:
        """Open a PostgreSQL transaction without closing ``conn``.

        In psycopg3, ``with conn:`` closes unpooled connections on exit, whereas
        ``with conn.transaction():`` commits/rolls back and leaves ``conn`` open
        and ``IDLE``. Minimal test doubles that omit ``transaction()`` fall back
        to ``conn`` itself as a context manager.
        """
        tx = getattr(conn, "transaction", None)
        return tx() if callable(tx) else conn

    def _pg_cursor(self, conn):
        from psycopg.rows import dict_row  # type: ignore

        cur = conn.cursor(row_factory=dict_row)

        def _is_serialization_failure(exc: Exception) -> bool:
            try:
                from psycopg import errors as pg_errors  # type: ignore
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return False
            return isinstance(exc, pg_errors.SerializationFailure)

        # Apply per-transaction RLS via SET LOCAL to avoid cross-request leakage
        role = str(os.getenv("JOBS_PG_RLS_ROLE", "")).strip()
        if role:
            try:
                import re as _re

                if _re.match(r"^[A-Za-z0-9_]+$", role):
                    cur.execute(f"SET ROLE {role}")
            except _JOB_NONCRITICAL_EXCEPTIONS as exc:
                if _is_serialization_failure(exc):
                    raise
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    conn.rollback()
        try:
            from psycopg import sql as _sql  # type: ignore

            def _set_local(name: str, value: str | None) -> None:
                """Bind a tenant GUC for this transaction only.

                SET LOCAL dies with the transaction, so a value cannot ride a
                pooled connection into the next request. An absent value is
                written as the empty string rather than RESET: the policies
                NULLIF it and fail closed, so "unset" now means "no rows".
                """
                cur.execute(
                    _sql.SQL("SET LOCAL {} = {}").format(
                        _sql.SQL(name),
                        _sql.Literal("" if value is None else str(value)),
                    )
                )

            is_admin = bool(JobManager._RLS_IS_ADMIN.get())
            _set_local("app.is_admin", "true" if is_admin else "false")
            _set_local("app.domain_allowlist", JobManager._RLS_DOMAIN_ALLOWLIST.get())
            _set_local("app.owner_user_id", JobManager._RLS_OWNER_USER_ID.get())
            if JobManager._is_truthy(os.getenv("JOBS_PG_RLS_DEBUG", "")):
                try:
                    cur.execute(
                        "SELECT "
                        "current_setting('app.is_admin', true) AS is_admin, "
                        "current_setting('app.domain_allowlist', true) AS domain_allowlist, "
                        "current_setting('app.owner_user_id', true) AS owner_user_id"
                    )
                    row = cur.fetchone()
                    print(f"[jobs-rls-debug] settings={row}")
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    pass
        except _JOB_NONCRITICAL_EXCEPTIONS as exc:
            if _is_serialization_failure(exc):
                raise
            # Non-fatal: continue without RLS context if GUCs unavailable.
            # Some Postgres installations reject unknown GUCs (custom parameters).
            # If any SET LOCAL fails, the transaction enters an aborted state.
            # Roll back to clear the error so subsequent statements can proceed.
            # Safe to continue because the owner predicate is fail-closed: an
            # unset app.owner_user_id yields no rows rather than every row.
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.rollback()
        return cur

    @staticmethod
    def _normalize_notes_semantic_health_sweep_row(row: Any) -> dict[str, Any]:
        data = dict(row)
        data.pop("singleton_id", None)
        data["revision"] = int(data.get("revision") or 0)
        for field_name in ("updated_at", "last_completed_at"):
            value = _parse_dt(data.get(field_name))
            if value is not None:
                value = value.replace(tzinfo=_tz.utc) if value.tzinfo is None else value.astimezone(_tz.utc)
            data[field_name] = value
        return data

    def get_notes_semantic_health_sweep(self) -> dict[str, Any]:
        """Read the durable singleton cursor for Notes semantic health aggregation."""

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM notes_semantic_health_sweep WHERE singleton_id=1")
                    row = cur.fetchone()
            else:
                row = conn.execute("SELECT * FROM notes_semantic_health_sweep WHERE singleton_id=1").fetchone()
            if row is None:
                raise RuntimeError("Notes semantic health sweep singleton is missing")
            return self._normalize_notes_semantic_health_sweep_row(row)
        finally:
            conn.close()

    def checkpoint_notes_semantic_health_sweep(
        self,
        *,
        expected_revision: int,
        after_owner_id: int | None,
        after_dataset_id: str | None,
        totals_json: str,
        completed: bool,
        now: datetime,
    ) -> bool:
        """CAS one content-free partial page or reset one completed sweep."""

        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
            raise ValueError("semantic health revision must be nonnegative")
        validate_notes_semantic_health_checkpoint(
            after_owner_id=after_owner_id,
            after_dataset_id=after_dataset_id,
            totals_json=totals_json,
        )
        if completed and after_owner_id is not None:
            raise ValueError("completed semantic health checkpoint must be reset")
        now_utc = _require_aware_utc(now, field_name="now")
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "UPDATE notes_semantic_health_sweep SET revision=revision+1,"
                        "after_owner_id=%s,after_dataset_id=%s,"
                        "totals_json=%s,updated_at=%s,"
                        "last_completed_at=CASE WHEN %s THEN %s ELSE last_completed_at END "
                        "WHERE singleton_id=1 AND revision=%s",
                        (
                            after_owner_id,
                            after_dataset_id,
                            totals_json,
                            now_utc,
                            completed,
                            now_utc,
                            expected_revision,
                        ),
                    )
                    return bool(cur.rowcount == 1)
            with conn:
                result = conn.execute(
                    "UPDATE notes_semantic_health_sweep SET revision=revision+1,"
                    "after_owner_id=?,after_dataset_id=?,"
                    "totals_json=?,updated_at=?,"
                    "last_completed_at=CASE WHEN ? THEN ? ELSE last_completed_at END "
                    "WHERE singleton_id=1 AND revision=?",
                    (
                        after_owner_id,
                        after_dataset_id,
                        totals_json,
                        _sqlite_utc(now_utc),
                        int(completed),
                        _sqlite_utc(now_utc),
                        expected_revision,
                    ),
                )
                return bool(result.rowcount == 1)
        finally:
            conn.close()

    @staticmethod
    def _normalize_slides_reconciliation_row(row: Any) -> dict[str, Any]:
        data = dict(row)
        for field_name in (
            "lease_expires_at",
            "diagnostic_at",
            "sweep_started_at",
            "sweep_completed_at",
        ):
            value = _parse_dt(data.get(field_name))
            if value is not None:
                if value.tzinfo is None:
                    value = value.replace(tzinfo=_tz.utc)
                else:
                    value = value.astimezone(_tz.utc)
            data[field_name] = value
        data["fencing_token"] = int(data.get("fencing_token") or 0)
        data["lag"] = int(data.get("lag") or 0)
        data["diagnostic_count"] = int(data.get("diagnostic_count") or 0)
        data["sweep_complete"] = bool(data.get("sweep_complete"))
        data["unexpired_reference_count"] = int(data.get("unexpired_reference_count") or 0)
        return data

    @staticmethod
    def _validate_slides_coordination_identity(*, holder_uuid: str, config_revision: str) -> None:
        if not isinstance(holder_uuid, str) or not holder_uuid.strip() or len(holder_uuid) > 128:
            raise ValueError("holder_uuid must be a bounded nonblank identifier")
        if not isinstance(config_revision, str) or not config_revision or len(config_revision) > 512:
            raise ValueError("config_revision must be a bounded opaque token")

    def get_slides_reconciliation_state(self) -> dict[str, Any]:
        """Read the singleton standalone-generation coordination state."""
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1")
                    row = cur.fetchone()
            else:
                row = conn.execute("SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1").fetchone()
            if row is None:
                raise RuntimeError("standalone reconciliation singleton is missing")
            return self._normalize_slides_reconciliation_row(row)
        finally:
            conn.close()

    @recovery_fence.claim
    def acquire_slides_reconciliation_lease(
        self,
        *,
        holder_uuid: str,
        lease_seconds: int,
        config_revision: str,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Acquire an expired/unheld singleton lease and advance its fence."""
        self._validate_slides_coordination_identity(
            holder_uuid=holder_uuid,
            config_revision=config_revision,
        )
        if isinstance(lease_seconds, bool) or int(lease_seconds) <= 0:
            raise ValueError("lease_seconds must be positive")
        now_utc = _require_aware_utc(now, field_name="now")
        expires_at = now_utc + timedelta(seconds=int(lease_seconds))
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM slides_standalone_reconciliation " "WHERE singleton_id=1 FOR UPDATE")
                    row = cur.fetchone()
                    if row is None:
                        return None
                    cur.execute(
                        "SELECT config_revision FROM slides_standalone_key_registry " "ORDER BY key_id FOR UPDATE"
                    )
                    registry_revisions = {item["config_revision"] for item in cur.fetchall()}
                    if registry_revisions and registry_revisions != {config_revision}:
                        return None
                    observed = dict(row)
                    observed_expiry = _parse_dt(observed.get("lease_expires_at"))
                    if observed_expiry is not None and observed_expiry.tzinfo is None:
                        observed_expiry = observed_expiry.replace(tzinfo=_tz.utc)
                    same_revision = observed.get("config_revision") == config_revision
                    if same_revision and observed_expiry is not None and observed_expiry > now_utc:
                        return None
                    if same_revision:
                        cur.execute(
                            """
                            UPDATE slides_standalone_reconciliation
                            SET holder_uuid=%s, lease_expires_at=%s,
                                fencing_token=fencing_token + 1,
                                sweep_key_id=NULL, sweep_started_at=NULL,
                                sweep_completed_at=NULL, sweep_complete=FALSE,
                                unexpired_reference_count=0
                            WHERE singleton_id=1
                              AND fencing_token=%s
                              AND config_revision IS NOT DISTINCT FROM %s
                              AND holder_uuid IS NOT DISTINCT FROM %s
                            RETURNING *
                            """,
                            (
                                holder_uuid,
                                expires_at,
                                int(observed.get("fencing_token") or 0),
                                observed.get("config_revision"),
                                observed.get("holder_uuid"),
                            ),
                        )
                    else:
                        cur.execute(
                            """
                            UPDATE slides_standalone_reconciliation
                            SET holder_uuid=%s, lease_expires_at=%s,
                                fencing_token=fencing_token + 1,
                                config_revision=%s, cursor=NULL,
                                startup_complete_epoch=NULL, last_complete_epoch=NULL,
                                lag=0, sweep_key_id=NULL, sweep_started_at=NULL,
                                sweep_completed_at=NULL, sweep_complete=FALSE,
                                unexpired_reference_count=0
                            WHERE singleton_id=1
                              AND fencing_token=%s
                              AND config_revision IS NOT DISTINCT FROM %s
                              AND holder_uuid IS NOT DISTINCT FROM %s
                            RETURNING *
                            """,
                            (
                                holder_uuid,
                                expires_at,
                                config_revision,
                                int(observed.get("fencing_token") or 0),
                                observed.get("config_revision"),
                                observed.get("holder_uuid"),
                            ),
                        )
                    updated = cur.fetchone()
                    return self._normalize_slides_reconciliation_row(updated) if updated is not None else None

            conn.execute("BEGIN IMMEDIATE")
            registry_revisions = {
                item[0]
                for item in conn.execute(
                    "SELECT DISTINCT config_revision " "FROM slides_standalone_key_registry"
                ).fetchall()
            }
            if registry_revisions and registry_revisions != {config_revision}:
                conn.rollback()
                return None
            row = conn.execute("SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1").fetchone()
            if row is None:
                conn.rollback()
                return None
            observed = dict(row)
            observed_expiry = _parse_dt(observed.get("lease_expires_at"))
            if observed_expiry is not None and observed_expiry.tzinfo is None:
                observed_expiry = observed_expiry.replace(tzinfo=_tz.utc)
            same_revision = observed.get("config_revision") == config_revision
            if same_revision and observed_expiry is not None and observed_expiry > now_utc:
                conn.rollback()
                return None
            common_where = (
                int(observed.get("fencing_token") or 0),
                observed.get("config_revision"),
                observed.get("holder_uuid"),
            )
            if same_revision:
                result = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET holder_uuid=?, lease_expires_at=?, fencing_token=fencing_token + 1,
                        sweep_key_id=NULL, sweep_started_at=NULL,
                        sweep_completed_at=NULL, sweep_complete=0,
                        unexpired_reference_count=0
                    WHERE singleton_id=1 AND fencing_token=?
                      AND config_revision IS ? AND holder_uuid IS ?
                    """,
                    (holder_uuid, _sqlite_utc(expires_at), *common_where),
                )
            else:
                result = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET holder_uuid=?, lease_expires_at=?, fencing_token=fencing_token + 1,
                        config_revision=?, cursor=NULL, startup_complete_epoch=NULL,
                        last_complete_epoch=NULL, lag=0, sweep_key_id=NULL,
                        sweep_started_at=NULL, sweep_completed_at=NULL,
                        sweep_complete=0, unexpired_reference_count=0
                    WHERE singleton_id=1 AND fencing_token=?
                      AND config_revision IS ? AND holder_uuid IS ?
                    """,
                    (
                        holder_uuid,
                        _sqlite_utc(expires_at),
                        config_revision,
                        *common_where,
                    ),
                )
            if result.rowcount != 1:
                conn.rollback()
                return None
            updated = conn.execute("SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1").fetchone()
            conn.commit()
            return self._normalize_slides_reconciliation_row(updated)
        except Exception:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        finally:
            conn.close()

    def renew_slides_reconciliation_lease(
        self,
        *,
        holder_uuid: str,
        fencing_token: int,
        config_revision: str,
        lease_seconds: int,
        now: datetime | None = None,
    ) -> bool:
        """Renew a still-live lease using holder, fence, and revision CAS."""
        self._validate_slides_coordination_identity(
            holder_uuid=holder_uuid,
            config_revision=config_revision,
        )
        if isinstance(fencing_token, bool) or int(fencing_token) <= 0:
            raise ValueError("fencing_token must be positive")
        if isinstance(lease_seconds, bool) or int(lease_seconds) <= 0:
            raise ValueError("lease_seconds must be positive")
        now_utc = _require_aware_utc(now, field_name="now")
        expires_at = now_utc + timedelta(seconds=int(lease_seconds))
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        UPDATE slides_standalone_reconciliation
                        SET lease_expires_at=%s
                        WHERE singleton_id=1 AND holder_uuid=%s AND fencing_token=%s
                          AND config_revision=%s AND lease_expires_at > %s
                        """,
                        (expires_at, holder_uuid, int(fencing_token), config_revision, now_utc),
                    )
                    return cur.rowcount == 1
            with conn:
                result = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET lease_expires_at=?
                    WHERE singleton_id=1 AND holder_uuid=? AND fencing_token=?
                      AND config_revision=? AND lease_expires_at > ?
                    """,
                    (
                        _sqlite_utc(expires_at),
                        holder_uuid,
                        int(fencing_token),
                        config_revision,
                        _sqlite_utc(now_utc),
                    ),
                )
                return result.rowcount == 1
        finally:
            conn.close()

    def checkpoint_slides_reconciliation(
        self,
        *,
        holder_uuid: str,
        fencing_token: int,
        config_revision: str,
        cursor: str | None,
        startup_complete_epoch: str | None,
        last_complete_epoch: float | None,
        lag: int,
        now: datetime | None = None,
        completed: bool = False,
        sweep_key_id: str | None = None,
        sweep_started_at: datetime | None = None,
        unexpired_reference_count: int | None = None,
    ) -> bool:
        """Publish fenced reconciliation progress or one completed full sweep."""
        self._validate_slides_coordination_identity(
            holder_uuid=holder_uuid,
            config_revision=config_revision,
        )
        if isinstance(fencing_token, bool) or int(fencing_token) <= 0:
            raise ValueError("fencing_token must be positive")
        if startup_complete_epoch not in (None, config_revision):
            raise ValueError("startup_complete_epoch must exactly match config_revision")
        if cursor is not None and (not isinstance(cursor, str) or len(cursor) > 1024):
            raise ValueError("cursor must be a bounded string")
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
            raise ValueError("lag must be a nonnegative integer")
        if last_complete_epoch is not None and float(last_complete_epoch) < 0:
            raise ValueError("last_complete_epoch must be nonnegative")
        now_utc = _require_aware_utc(now, field_name="now")
        update_sweep = sweep_key_id is not None
        if update_sweep and (
            isinstance(unexpired_reference_count, bool)
            or not isinstance(unexpired_reference_count, int)
            or unexpired_reference_count < 0
        ):
            raise ValueError("unexpired_reference_count must be a nonnegative integer for a sweep")
        if not update_sweep and unexpired_reference_count is not None:
            raise ValueError("sweep_key_id is required with unexpired_reference_count")
        if sweep_started_at is not None:
            sweep_started_at = _require_aware_utc(
                sweep_started_at,
                field_name="sweep_started_at",
            )
        if completed:
            cursor = None
            lag = 0
            if last_complete_epoch is None:
                last_complete_epoch = now_utc.timestamp()
        sweep_complete = bool(completed and update_sweep)
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        UPDATE slides_standalone_reconciliation
                        SET cursor=%s, startup_complete_epoch=%s,
                            last_complete_epoch=%s, lag=%s,
                            sweep_key_id=CASE WHEN %s THEN %s ELSE sweep_key_id END,
                            sweep_started_at=CASE WHEN %s THEN %s ELSE sweep_started_at END,
                            sweep_completed_at=CASE WHEN %s THEN %s ELSE sweep_completed_at END,
                            sweep_complete=CASE WHEN %s THEN %s ELSE sweep_complete END,
                            unexpired_reference_count=CASE WHEN %s THEN %s ELSE unexpired_reference_count END
                        WHERE singleton_id=1 AND holder_uuid=%s AND fencing_token=%s
                          AND config_revision=%s AND lease_expires_at > %s
                        """,
                        (
                            cursor,
                            startup_complete_epoch,
                            last_complete_epoch,
                            lag,
                            update_sweep,
                            sweep_key_id,
                            update_sweep,
                            sweep_started_at,
                            update_sweep,
                            now_utc if completed else None,
                            update_sweep,
                            sweep_complete,
                            update_sweep,
                            unexpired_reference_count,
                            holder_uuid,
                            int(fencing_token),
                            config_revision,
                            now_utc,
                        ),
                    )
                    return cur.rowcount == 1
            with conn:
                result = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET cursor=?, startup_complete_epoch=?, last_complete_epoch=?, lag=?,
                        sweep_key_id=CASE WHEN ? THEN ? ELSE sweep_key_id END,
                        sweep_started_at=CASE WHEN ? THEN ? ELSE sweep_started_at END,
                        sweep_completed_at=CASE WHEN ? THEN ? ELSE sweep_completed_at END,
                        sweep_complete=CASE WHEN ? THEN ? ELSE sweep_complete END,
                        unexpired_reference_count=CASE WHEN ? THEN ? ELSE unexpired_reference_count END
                    WHERE singleton_id=1 AND holder_uuid=? AND fencing_token=?
                      AND config_revision=? AND lease_expires_at > ?
                    """,
                    (
                        cursor,
                        startup_complete_epoch,
                        last_complete_epoch,
                        lag,
                        int(update_sweep),
                        sweep_key_id,
                        int(update_sweep),
                        _sqlite_utc(sweep_started_at) if sweep_started_at else None,
                        int(update_sweep),
                        _sqlite_utc(now_utc) if completed else None,
                        int(update_sweep),
                        int(sweep_complete),
                        int(update_sweep),
                        unexpired_reference_count,
                        holder_uuid,
                        int(fencing_token),
                        config_revision,
                        _sqlite_utc(now_utc),
                    ),
                )
                return result.rowcount == 1
        finally:
            conn.close()

    def release_slides_reconciliation_lease(
        self,
        *,
        holder_uuid: str,
        fencing_token: int,
        config_revision: str,
        now: datetime | None = None,
    ) -> bool:
        """Release the unchanged lease, including an expired non-taken-over lease."""
        self._validate_slides_coordination_identity(
            holder_uuid=holder_uuid,
            config_revision=config_revision,
        )
        if isinstance(fencing_token, bool) or int(fencing_token) <= 0:
            raise ValueError("fencing_token must be positive")
        _require_aware_utc(now, field_name="now")
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        UPDATE slides_standalone_reconciliation
                        SET holder_uuid=NULL, lease_expires_at=NULL
                        WHERE singleton_id=1 AND holder_uuid=%s AND fencing_token=%s
                          AND config_revision=%s
                        """,
                        (holder_uuid, int(fencing_token), config_revision),
                    )
                    return cur.rowcount == 1
            with conn:
                result = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET holder_uuid=NULL, lease_expires_at=NULL
                    WHERE singleton_id=1 AND holder_uuid=? AND fencing_token=?
                      AND config_revision=?
                    """,
                    (holder_uuid, int(fencing_token), config_revision),
                )
                return result.rowcount == 1
        finally:
            conn.close()

    def get_slides_generation_readiness(self) -> dict[str, Any]:
        """Return standalone-only migration/index readiness diagnostics."""
        state = self.get_slides_reconciliation_state()
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    projection_ready = slides_archive_projection_ready_pg(cur)
                    index_ready = slides_archive_indexes_ready_pg(cur)
            else:
                projection_ready = slides_archive_projection_ready_sqlite(conn)
                index_ready = slides_archive_indexes_ready_sqlite(conn)
        finally:
            conn.close()
        return {
            "ready": (
                state.get("diagnostic_code") is None
                and projection_ready
                and index_ready
            ),
            "diagnostic_code": state.get("diagnostic_code"),
            "diagnostic_count": state.get("diagnostic_count", 0),
            "diagnostic_at": state.get("diagnostic_at"),
            "archive_indexes_ready": index_ready,
            "archive_projection_ready": projection_ready,
        }

    def list_active_slides_generation_owner_ids(
        self,
        *,
        after_owner_user_id: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        """List distinct owners with active standalone generation jobs."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer between 1 and 1000")
        if after_owner_user_id is not None:
            if (
                not isinstance(after_owner_user_id, str)
                or not after_owner_user_id.strip()
                or len(after_owner_user_id.encode("utf-8")) > 512
            ):
                raise ValueError("after_owner_user_id must be a nonblank UTF-8 string of at most 512 bytes")

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        SELECT owner_user_id
                        FROM (
                            SELECT DISTINCT owner_user_id
                            FROM jobs
                            WHERE domain=%s AND queue=%s AND job_type=%s
                              AND status IN ('queued', 'processing')
                              AND owner_user_id IS NOT NULL
                              AND BTRIM(owner_user_id) <> ''
                        ) AS active_owners
                        WHERE (CAST(%s AS TEXT) IS NULL
                               OR owner_user_id COLLATE "C" > %s)
                        ORDER BY owner_user_id COLLATE "C" ASC
                        LIMIT %s
                        """,
                        (
                            _SLIDES_GENERATION_DOMAIN,
                            _SLIDES_GENERATION_QUEUE,
                            _SLIDES_GENERATION_JOB_TYPE,
                            after_owner_user_id,
                            after_owner_user_id,
                            limit,
                        ),
                    )
                    return [str(row["owner_user_id"]) for row in cur.fetchall()]

            rows = conn.execute(
                """
                SELECT owner_user_id
                FROM (
                    SELECT DISTINCT owner_user_id
                    FROM jobs
                    WHERE domain=? AND queue=? AND job_type=?
                      AND status IN ('queued', 'processing')
                      AND owner_user_id IS NOT NULL
                      AND TRIM(owner_user_id) <> ''
                ) AS active_owners
                WHERE (? IS NULL OR owner_user_id COLLATE BINARY > ?)
                ORDER BY owner_user_id COLLATE BINARY ASC
                LIMIT ?
                """,
                (
                    _SLIDES_GENERATION_DOMAIN,
                    _SLIDES_GENERATION_QUEUE,
                    _SLIDES_GENERATION_JOB_TYPE,
                    after_owner_user_id,
                    after_owner_user_id,
                    limit,
                ),
            ).fetchall()
            return [str(row["owner_user_id"]) for row in rows]
        finally:
            conn.close()

    def _slides_generation_ready_in_connection(
        self,
        conn: Any,
        *,
        cursor: Any | None = None,
    ) -> bool:
        """Check standalone readiness on the already-serialized create connection."""
        if self.backend == "postgres":
            if cursor is None:
                raise RuntimeError("PostgreSQL readiness check requires a cursor")
            cursor.execute(
                "SELECT diagnostic_code FROM slides_standalone_reconciliation "
                "WHERE singleton_id=1 FOR SHARE"
            )
            row = cursor.fetchone()
            diagnostic = row.get("diagnostic_code") if isinstance(row, dict) else (row[0] if row else None)
            return (
                row is not None
                and diagnostic is None
                and slides_archive_projection_ready_pg(cursor)
                and slides_archive_indexes_ready_pg(cursor)
            )
        row = conn.execute(
            "SELECT diagnostic_code FROM slides_standalone_reconciliation WHERE singleton_id=1"
        ).fetchone()
        return (
            row is not None
            and row[0] is None
            and slides_archive_projection_ready_sqlite(conn)
            and slides_archive_indexes_ready_sqlite(conn)
        )

    def _serialized_slides_generation_replay(
        self,
        *,
        owner_user_id: str,
        idempotency_key: str,
        expected_expired_lease_policy: ExpiredLeasePolicy | None = None,
        expected_quarantine_threshold: int | None = None,
        validate_execution_controls: bool = False,
        expected_job_uuid: str | None = None,
        expected_job_id: int | None = None,
        rejection: Exception | None = None,
    ) -> dict[str, Any] | None:
        """Resolve one replay under the create/prune lock or raise its rejection."""
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (
                            self._pg_advisory_key(
                                *_SLIDES_GENERATION_CORRELATION_LOCK_PARTS
                            ),
                        ),
                    )
                    if not self._slides_generation_ready_in_connection(
                        conn,
                        cursor=cur,
                    ):
                        raise SlidesGenerationJobsUnavailableError(
                            "presentation.generate Jobs coordination is unavailable"
                        )
                    existing = self._lookup_slides_generation_job_in_connection(
                        conn,
                        owner_user_id=owner_user_id,
                        idempotency_key=idempotency_key,
                        expected_job_uuid=expected_job_uuid,
                        expected_job_id=expected_job_id,
                        cursor=cur,
                    )
                    if existing is not None:
                        if validate_execution_controls:
                            self._validate_slides_generation_admission(
                                conn,
                                existing,
                                owner_user_id=owner_user_id,
                                idempotency_key=idempotency_key,
                                expired_lease_policy=expected_expired_lease_policy,
                                quarantine_threshold=expected_quarantine_threshold,
                            )
                        return existing
                    if rejection is not None:
                        raise rejection
                    return None

            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if not self._slides_generation_ready_in_connection(conn):
                    raise SlidesGenerationJobsUnavailableError(
                        "presentation.generate Jobs coordination is unavailable"
                    )
                existing = self._lookup_slides_generation_job_in_connection(
                    conn,
                    owner_user_id=owner_user_id,
                    idempotency_key=idempotency_key,
                    expected_job_uuid=expected_job_uuid,
                    expected_job_id=expected_job_id,
                )
                if existing is not None:
                    if validate_execution_controls:
                        self._validate_slides_generation_admission(
                            conn,
                            existing,
                            owner_user_id=owner_user_id,
                            idempotency_key=idempotency_key,
                            expired_lease_policy=expected_expired_lease_policy,
                            quarantine_threshold=expected_quarantine_threshold,
                        )
                    return existing
                if rejection is not None:
                    raise rejection
                return None
        finally:
            conn.close()

    def _lookup_ready_slides_generation_job_in_connection(
        self,
        conn: Any,
        *,
        owner_user_id: str,
        idempotency_key: str,
        expired_lease_policy: ExpiredLeasePolicy,
        quarantine_threshold: int | None,
        cursor: Any | None = None,
    ) -> dict[str, Any] | None:
        """Check readiness and resolve one correlation under the same fence."""

        if not self._slides_generation_ready_in_connection(
            conn,
            cursor=cursor,
        ):
            raise SlidesGenerationJobsUnavailableError(
                "presentation.generate Jobs coordination is unavailable"
            )
        existing = self._lookup_slides_generation_job_in_connection(
            conn,
            owner_user_id=owner_user_id,
            idempotency_key=idempotency_key,
            cursor=cursor,
        )
        if existing is not None:
            self._validate_slides_generation_admission(
                conn,
                existing,
                owner_user_id=owner_user_id,
                idempotency_key=idempotency_key,
                expired_lease_policy=expired_lease_policy,
                quarantine_threshold=quarantine_threshold,
            )
        return existing

    def _record_slides_generation_diagnostic(
        self,
        conn: Any,
        *,
        code: str,
        count: int,
    ) -> None:
        """Persist a bounded standalone-only archive diagnostic before failing closed."""
        if self.backend == "postgres":
            with self._pg_cursor(conn) as cur:
                cur.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET diagnostic_code=CASE
                          WHEN diagnostic_code='duplicate_archive_uuid'
                          THEN diagnostic_code ELSE %s END,
                        diagnostic_count=CASE
                          WHEN diagnostic_code='duplicate_archive_uuid'
                          THEN diagnostic_count ELSE %s END,
                        diagnostic_at=CASE
                          WHEN diagnostic_code='duplicate_archive_uuid'
                          THEN diagnostic_at ELSE NOW() END
                    WHERE singleton_id=1
                    """,
                    (code, max(1, int(count))),
                )
        else:
            conn.execute(
                """
                UPDATE slides_standalone_reconciliation
                SET diagnostic_code=CASE
                      WHEN diagnostic_code='duplicate_archive_uuid'
                      THEN diagnostic_code ELSE ? END,
                    diagnostic_count=CASE
                      WHEN diagnostic_code='duplicate_archive_uuid'
                      THEN diagnostic_count ELSE ? END,
                    diagnostic_at=CASE
                      WHEN diagnostic_code='duplicate_archive_uuid'
                      THEN diagnostic_at ELSE DATETIME('now') END
                WHERE singleton_id=1
                """,
                (code, max(1, int(count))),
            )
        conn.commit()

    def _lookup_slides_generation_job_in_connection(
        self,
        conn: Any,
        *,
        owner_user_id: str,
        idempotency_key: str,
        expected_job_uuid: str | None = None,
        expected_job_id: int | None = None,
        cursor: Any | None = None,
    ) -> dict[str, Any] | None:
        if self.backend == "postgres":
            cur = cursor
            if cur is None:
                raise RuntimeError("PostgreSQL generation lookup requires a cursor")
            cur.execute(
                "SELECT * FROM jobs WHERE domain='slides' AND queue='default' "
                "AND job_type='presentation.generate' AND owner_user_id=%s "
                "AND idempotency_key=%s LIMIT 2",
                (owner_user_id, idempotency_key),
            )
            rows = list(cur.fetchall() or [])
            archived = False
            if not rows:
                if expected_job_uuid is None:
                    cur.execute(
                        "SELECT *, payload IS NOT NULL AS __slides_archive_payload_present, "
                        "result IS NOT NULL AS __slides_archive_result_present "
                        "FROM jobs_archive WHERE domain='slides' AND queue='default' "
                        "AND job_type='presentation.generate' AND owner_user_id=%s "
                        "AND idempotency_key=%s ORDER BY archived_at DESC, uuid LIMIT 1",
                        (owner_user_id, idempotency_key),
                    )
                else:
                    cur.execute(
                        "SELECT *, payload IS NOT NULL AS __slides_archive_payload_present, "
                        "result IS NOT NULL AS __slides_archive_result_present "
                        "FROM jobs_archive WHERE domain='slides' AND queue='default' "
                        "AND job_type='presentation.generate' AND owner_user_id=%s "
                        "AND idempotency_key=%s AND uuid=%s "
                        "ORDER BY archived_at DESC, uuid LIMIT 2",
                        (owner_user_id, idempotency_key, expected_job_uuid),
                    )
                rows = list(cur.fetchall() or [])
                archived = bool(rows)
        else:
            rows = list(
                conn.execute(
                    "SELECT * FROM jobs WHERE domain='slides' AND queue='default' "
                    "AND job_type='presentation.generate' AND owner_user_id=? "
                    "AND idempotency_key=? LIMIT 2",
                    (owner_user_id, idempotency_key),
                ).fetchall()
            )
            archived = False
            if not rows:
                if expected_job_uuid is None:
                    archived_query = (
                        "SELECT * FROM jobs_archive WHERE domain='slides' AND queue='default' "
                        "AND job_type='presentation.generate' AND owner_user_id=? "
                        "AND idempotency_key=? ORDER BY archived_at DESC, uuid LIMIT 1"
                    )
                    archived_params: tuple[str, ...] = (owner_user_id, idempotency_key)
                else:
                    archived_query = (
                        "SELECT * FROM jobs_archive WHERE domain='slides' AND queue='default' "
                        "AND job_type='presentation.generate' AND owner_user_id=? "
                        "AND idempotency_key=? AND uuid=? "
                        "ORDER BY archived_at DESC, uuid LIMIT 2"
                    )
                    archived_params = (
                        owner_user_id,
                        idempotency_key,
                        expected_job_uuid,
                    )
                rows = list(conn.execute(archived_query, archived_params).fetchall())
                archived = bool(rows)
        if not rows:
            return None
        uuid_values = [str(dict(row).get("uuid") or "").strip() for row in rows]
        if not archived and len(rows) > 1:
            self._record_slides_generation_diagnostic(
                conn,
                code="ambiguous_generation_legacy_row",
                count=len(rows),
            )
            raise SlidesGenerationJobsUnavailableError("presentation.generate correlation is unsafe")
        if any(not value for value in uuid_values):
            self._record_slides_generation_diagnostic(
                conn,
                code="ambiguous_generation_legacy_row",
                count=len(rows),
            )
            raise SlidesGenerationJobsUnavailableError("presentation.generate correlation is unsafe")
        if archived and len(set(uuid_values)) < len(uuid_values):
            self._record_slides_generation_diagnostic(
                conn,
                code="duplicate_archive_uuid",
                count=len(rows),
            )
            raise SlidesGenerationJobsUnavailableError("presentation.generate correlation is unsafe")
        selected = rows[0]
        if archived and expected_job_uuid is not None:
            matching_rows = [
                row
                for row, candidate_uuid in zip(rows, uuid_values)
                if candidate_uuid == expected_job_uuid
            ]
            if not matching_rows:
                return None
            selected = matching_rows[0]
        result = self._normalize_archived_job(selected) if archived else dict(selected)
        job_uuid = str(result.get("uuid") or "").strip()
        if not job_uuid:
            self._record_slides_generation_diagnostic(
                conn,
                code="ambiguous_generation_legacy_row",
                count=1,
            )
            raise SlidesGenerationJobsUnavailableError("presentation.generate correlation is unsafe")
        if expected_job_uuid is not None and job_uuid != expected_job_uuid:
            return None
        if expected_job_id is not None:
            try:
                if result.get("id") is None or int(result["id"]) != int(expected_job_id):
                    return None
            except (TypeError, ValueError):
                return None
        if not archived:
            result["payload"] = self._maybe_decrypt_json(self._parse_json_value(result.get("payload")))
            result["result"] = self._maybe_decrypt_json(self._parse_json_value(result.get("result")))
            result["archived"] = False
        return result

    def lookup_slides_generation_job(
        self,
        *,
        owner_user_id: str,
        idempotency_key: str,
        expected_job_uuid: str | None = None,
        expected_job_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Resolve the authoritative active-first generation row without requiring its UUID."""
        if not all(isinstance(value, str) and value.strip() for value in (owner_user_id, idempotency_key)):
            raise ValueError("owner_user_id and idempotency_key must be nonblank strings")
        return self._serialized_slides_generation_replay(
            owner_user_id=owner_user_id,
            idempotency_key=idempotency_key,
            expected_job_uuid=expected_job_uuid,
            expected_job_id=expected_job_id,
        )

    def resolve_slides_generation_job(
        self,
        *,
        job_uuid: str,
        owner_user_id: str,
        idempotency_key: str,
        job_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Resolve one generation correlation with optional UUID and numeric-ID checks."""
        if not all(isinstance(value, str) and value.strip() for value in (job_uuid, owner_user_id, idempotency_key)):
            return None
        return self.lookup_slides_generation_job(
            owner_user_id=owner_user_id,
            idempotency_key=idempotency_key,
            expected_job_uuid=job_uuid,
            expected_job_id=job_id,
        )

    def _normalize_archived_job(self, row: Any) -> dict[str, Any]:
        """Decode one archived Jobs row without relying on its reusable numeric id."""
        result = None
        with contextlib.suppress(SlidesArchiveNormalizationError):
            result = normalize_slides_archive_projection(row)
        if result is None:
            raise SlidesGenerationJobsUnavailableError(
                "presentation.generate archive projection is unavailable"
            )
        result["payload"] = self._maybe_decrypt_json(self._parse_json_value(result.get("payload")))
        result["result"] = self._maybe_decrypt_json(self._parse_json_value(result.get("result")))
        result["archived"] = True
        return result

    def _idempotent_slides_archive_collisions(
        self,
        conn: Any,
        *,
        where_clause: str,
        params: tuple[Any, ...],
        cursor: Any | None = None,
    ) -> set[str]:
        """Validate matching UUID collisions and return exact re-archive UUIDs."""
        exact_collisions: set[str] = set()
        collision_rows = fetch_slides_archive_collision_rows(
            conn,
            backend=self.backend,
            where_clause=where_clause,
            params=params,
            cursor=cursor,
        )
        for active_row, archived_rows in collision_rows:
            active = None
            with contextlib.suppress(SlidesArchiveNormalizationError):
                active = normalize_slides_archive_projection(active_row)
            if active is None:
                raise SlidesGenerationJobsUnavailableError(
                    "presentation.generate archive projection is unavailable"
                )
            job_uuid = str(active.get("uuid") or "").strip()
            if not archived_rows:
                continue
            if len(archived_rows) != 1:
                raise SlidesGenerationJobsUnavailableError("unsafe presentation.generate archive collision")
            archived = self._normalize_archived_job(archived_rows[0])
            active["payload"] = self._maybe_decrypt_json(
                self._parse_json_value(active.get("payload"))
            )
            active["result"] = self._maybe_decrypt_json(
                self._parse_json_value(active.get("result"))
            )
            if any(
                not slides_archive_values_equal(
                    archived.get(field),
                    active.get(field),
                )
                for field in SLIDES_ARCHIVE_EXACT_FIELDS
            ):
                raise SlidesGenerationJobsUnavailableError("unsafe presentation.generate archive collision")
            exact_collisions.add(job_uuid)
        return exact_collisions

    @staticmethod
    def _normalize_slides_key_record(row: Any) -> dict[str, Any]:
        record = dict(row)
        for field_name in ("activated_at", "retired_at"):
            value = _parse_dt(record.get(field_name))
            if value is not None:
                if value.tzinfo is None:
                    value = value.replace(tzinfo=_tz.utc)
                else:
                    value = value.astimezone(_tz.utc)
            record[field_name] = value
        return record

    @classmethod
    def _slides_key_state_from_rows(cls, rows: list[Any]) -> dict[str, Any]:
        records = [cls._normalize_slides_key_record(row) for row in rows]
        revisions = {record["config_revision"] for record in records}
        if len(revisions) > 1:
            raise RuntimeError("standalone key registry has conflicting revisions")
        return {
            "records": records,
            "config_revision": next(iter(revisions), None),
        }

    def load_slides_digest_key_registry(self) -> dict[str, Any]:
        """Load source-free digest-key IDs, states, timestamps, and revision."""
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT * FROM slides_standalone_key_registry "
                        "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                    )
                    rows = list(cur.fetchall())
            else:
                rows = list(
                    conn.execute(
                        "SELECT * FROM slides_standalone_key_registry "
                        "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                    ).fetchall()
                )
            return self._slides_key_state_from_rows(rows)
        finally:
            conn.close()

    @staticmethod
    def _validate_slides_key_cas_values(*, key_id: str, config_revision: str, changed_at: datetime) -> datetime:
        if not isinstance(key_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}", key_id):
            raise ValueError("digest key ID is invalid")
        if not isinstance(config_revision, str) or not config_revision or len(config_revision) > 512:
            raise ValueError("config revision is invalid")
        return _require_aware_utc(changed_at, field_name="changed_at")

    def compare_and_swap_slides_current_key(
        self,
        *,
        expected_current_key_id: str | None,
        expected_config_revision: str | None,
        new_current_key_id: str,
        new_config_revision: str,
        changed_at: datetime,
    ) -> dict[str, Any] | None:
        """Rotate source-free key metadata under one transactional CAS."""
        changed_at = self._validate_slides_key_cas_values(
            key_id=new_current_key_id,
            config_revision=new_config_revision,
            changed_at=changed_at,
        )
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM slides_standalone_reconciliation " "WHERE singleton_id=1 FOR UPDATE")
                    reconciliation = cur.fetchone()
                    if reconciliation is None:
                        return None
                    reconciliation_revision = reconciliation.get("config_revision")
                    cur.execute("SELECT * FROM slides_standalone_key_registry ORDER BY key_id FOR UPDATE")
                    rows = list(cur.fetchall())
                    before = self._slides_key_state_from_rows(rows)
                    current = next(
                        (row for row in before["records"] if row["state"] == "current"),
                        None,
                    )
                    current_id = current["key_id"] if current else None
                    if current_id == new_current_key_id and before["config_revision"] == new_config_revision:
                        if reconciliation_revision != new_config_revision:
                            return None
                        return {"state": before, "applied_here": False}
                    if (
                        current_id != expected_current_key_id
                        or before["config_revision"] != expected_config_revision
                        or reconciliation_revision != expected_config_revision
                    ):
                        return None
                    if current_id and current_id != new_current_key_id:
                        cur.execute(
                            """
                            UPDATE slides_standalone_key_registry
                            SET state='retiring', retired_at=%s
                            WHERE key_id=%s AND state='current'
                            """,
                            (changed_at, current_id),
                        )
                    cur.execute(
                        "SELECT 1 FROM slides_standalone_key_registry WHERE key_id=%s",
                        (new_current_key_id,),
                    )
                    if cur.fetchone():
                        if current_id == new_current_key_id:
                            cur.execute(
                                """
                                UPDATE slides_standalone_key_registry
                                SET state='current', retired_at=NULL
                                WHERE key_id=%s
                                """,
                                (new_current_key_id,),
                            )
                        else:
                            cur.execute(
                                """
                                UPDATE slides_standalone_key_registry
                                SET state='current', activated_at=%s, retired_at=NULL
                                WHERE key_id=%s
                                """,
                                (changed_at, new_current_key_id),
                            )
                    else:
                        cur.execute(
                            """
                            INSERT INTO slides_standalone_key_registry(
                              key_id, state, activated_at, retired_at, config_revision
                            ) VALUES (%s, 'current', %s, NULL, %s)
                            """,
                            (new_current_key_id, changed_at, new_config_revision),
                        )
                    cur.execute(
                        "UPDATE slides_standalone_key_registry SET config_revision=%s",
                        (new_config_revision,),
                    )
                    if reconciliation_revision != new_config_revision:
                        cur.execute(
                            """
                            UPDATE slides_standalone_reconciliation
                            SET holder_uuid=NULL, lease_expires_at=NULL,
                                fencing_token=fencing_token + 1,
                                config_revision=%s, cursor=NULL,
                                startup_complete_epoch=NULL, last_complete_epoch=NULL,
                                lag=0, sweep_key_id=NULL, sweep_started_at=NULL,
                                sweep_completed_at=NULL, sweep_complete=FALSE,
                                unexpired_reference_count=0
                            WHERE singleton_id=1
                              AND config_revision IS NOT DISTINCT FROM %s
                            """,
                            (new_config_revision, expected_config_revision),
                        )
                        if cur.rowcount != 1:
                            return None
                    cur.execute(
                        "SELECT * FROM slides_standalone_key_registry "
                        "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                    )
                    after = self._slides_key_state_from_rows(list(cur.fetchall()))
                    return {"state": after, "applied_here": True}

            conn.execute("BEGIN IMMEDIATE")
            reconciliation = conn.execute(
                "SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1"
            ).fetchone()
            if reconciliation is None:
                conn.rollback()
                return None
            reconciliation_revision = reconciliation["config_revision"]
            rows = list(conn.execute("SELECT * FROM slides_standalone_key_registry ORDER BY key_id").fetchall())
            before = self._slides_key_state_from_rows(rows)
            current = next(
                (row for row in before["records"] if row["state"] == "current"),
                None,
            )
            current_id = current["key_id"] if current else None
            if current_id == new_current_key_id and before["config_revision"] == new_config_revision:
                conn.rollback()
                if reconciliation_revision != new_config_revision:
                    return None
                return {"state": before, "applied_here": False}
            if (
                current_id != expected_current_key_id
                or before["config_revision"] != expected_config_revision
                or reconciliation_revision != expected_config_revision
            ):
                conn.rollback()
                return None
            changed_sql = _sqlite_utc(changed_at)
            if current_id and current_id != new_current_key_id:
                conn.execute(
                    """
                    UPDATE slides_standalone_key_registry
                    SET state='retiring', retired_at=?
                    WHERE key_id=? AND state='current'
                    """,
                    (changed_sql, current_id),
                )
            exists = conn.execute(
                "SELECT 1 FROM slides_standalone_key_registry WHERE key_id=?",
                (new_current_key_id,),
            ).fetchone()
            if exists:
                if current_id == new_current_key_id:
                    conn.execute(
                        """
                        UPDATE slides_standalone_key_registry
                        SET state='current', retired_at=NULL
                        WHERE key_id=?
                        """,
                        (new_current_key_id,),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE slides_standalone_key_registry
                        SET state='current', activated_at=?, retired_at=NULL
                        WHERE key_id=?
                        """,
                        (changed_sql, new_current_key_id),
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO slides_standalone_key_registry(
                      key_id, state, activated_at, retired_at, config_revision
                    ) VALUES (?, 'current', ?, NULL, ?)
                    """,
                    (new_current_key_id, changed_sql, new_config_revision),
                )
            conn.execute(
                "UPDATE slides_standalone_key_registry SET config_revision=?",
                (new_config_revision,),
            )
            if reconciliation_revision != new_config_revision:
                reconciled = conn.execute(
                    """
                    UPDATE slides_standalone_reconciliation
                    SET holder_uuid=NULL, lease_expires_at=NULL,
                        fencing_token=fencing_token + 1,
                        config_revision=?, cursor=NULL,
                        startup_complete_epoch=NULL, last_complete_epoch=NULL,
                        lag=0, sweep_key_id=NULL, sweep_started_at=NULL,
                        sweep_completed_at=NULL, sweep_complete=0,
                        unexpired_reference_count=0
                    WHERE singleton_id=1 AND config_revision IS ?
                    """,
                    (new_config_revision, expected_config_revision),
                )
                if reconciled.rowcount != 1:
                    conn.rollback()
                    return None
            after_rows = list(
                conn.execute(
                    "SELECT * FROM slides_standalone_key_registry "
                    "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                ).fetchall()
            )
            conn.commit()
            return {
                "state": self._slides_key_state_from_rows(after_rows),
                "applied_here": True,
            }
        except Exception:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        finally:
            conn.close()

    def compare_and_swap_remove_slides_key(
        self,
        *,
        key_id: str,
        expected_retired_at: datetime,
        expected_config_revision: str | None,
    ) -> dict[str, Any] | None:
        """Remove one unchanged retiring key metadata row."""
        expected_retired_at = _require_aware_utc(
            expected_retired_at,
            field_name="expected_retired_at",
        )
        checked_at = datetime.now(_tz.utc)
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM slides_standalone_reconciliation " "WHERE singleton_id=1 FOR UPDATE")
                    reconciliation = cur.fetchone()
                    cur.execute(
                        "SELECT * FROM slides_standalone_key_registry WHERE key_id=%s FOR UPDATE",
                        (key_id,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        cur.execute("SELECT * FROM slides_standalone_key_registry ORDER BY key_id")
                        return self._slides_key_state_from_rows(list(cur.fetchall()))
                    record = self._normalize_slides_key_record(row)
                    if (
                        reconciliation is None
                        or record["state"] != "retiring"
                        or record["retired_at"] != expected_retired_at
                        or record["config_revision"] != expected_config_revision
                        or not self._slides_zero_reference_proof_is_current(
                            reconciliation,
                            key_id=key_id,
                            config_revision=expected_config_revision,
                            retired_at=record["retired_at"],
                            checked_at=checked_at,
                        )
                    ):
                        return None
                    cur.execute(
                        "DELETE FROM slides_standalone_key_registry WHERE key_id=%s",
                        (key_id,),
                    )
                    cur.execute(
                        "SELECT * FROM slides_standalone_key_registry "
                        "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                    )
                    return self._slides_key_state_from_rows(list(cur.fetchall()))

            conn.execute("BEGIN IMMEDIATE")
            reconciliation = conn.execute(
                "SELECT * FROM slides_standalone_reconciliation WHERE singleton_id=1"
            ).fetchone()
            row = conn.execute(
                "SELECT * FROM slides_standalone_key_registry WHERE key_id=?",
                (key_id,),
            ).fetchone()
            if row is None:
                rows = list(conn.execute("SELECT * FROM slides_standalone_key_registry").fetchall())
                conn.rollback()
                return self._slides_key_state_from_rows(rows)
            record = self._normalize_slides_key_record(row)
            if (
                reconciliation is None
                or record["state"] != "retiring"
                or record["retired_at"] != expected_retired_at
                or record["config_revision"] != expected_config_revision
                or not self._slides_zero_reference_proof_is_current(
                    reconciliation,
                    key_id=key_id,
                    config_revision=expected_config_revision,
                    retired_at=record["retired_at"],
                    checked_at=checked_at,
                )
            ):
                conn.rollback()
                return None
            conn.execute(
                "DELETE FROM slides_standalone_key_registry WHERE key_id=?",
                (key_id,),
            )
            rows = list(
                conn.execute(
                    "SELECT * FROM slides_standalone_key_registry "
                    "ORDER BY CASE state WHEN 'current' THEN 0 ELSE 1 END, key_id"
                ).fetchall()
            )
            conn.commit()
            return self._slides_key_state_from_rows(rows)
        except Exception:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _slides_zero_reference_proof_is_current(
        reconciliation: Any,
        *,
        key_id: str,
        config_revision: str | None,
        retired_at: datetime,
        checked_at: datetime,
    ) -> bool:
        state = JobManager._normalize_slides_reconciliation_row(reconciliation)
        started_at = state.get("sweep_started_at")
        completed_at = state.get("sweep_completed_at")
        return bool(
            state.get("config_revision") == config_revision
            and state.get("sweep_key_id") == key_id
            and state.get("fencing_token", 0) > 0
            and state.get("sweep_complete")
            and state.get("unexpired_reference_count") == 0
            and started_at is not None
            and completed_at is not None
            and retired_at + timedelta(days=32) <= started_at <= completed_at <= checked_at
        )

    def load_slides_dormant_sweep_proof(self, *, key_id: str) -> dict[str, Any] | None:
        """Load the currently stored completed fenced dormant-reference proof."""
        state = self.get_slides_reconciliation_state()
        if not state.get("sweep_complete") or state.get("sweep_key_id") != key_id:
            return None
        started_at = state.get("sweep_started_at")
        completed_at = state.get("sweep_completed_at")
        if started_at is None or completed_at is None or state.get("config_revision") is None:
            return None
        return {
            "key_id": key_id,
            "config_revision": state["config_revision"],
            "fencing_token": state["fencing_token"],
            "sweep_started_at": started_at,
            "sweep_completed_at": completed_at,
            "complete": True,
            "unexpired_reference_count": state["unexpired_reference_count"],
        }

    # --- Acquire ordering policy (env-driven overrides) ---
    def _priority_dir_for(self, domain: str | None, backend: str) -> str:
        """Return 'ASC' or 'DESC' for priority ordering based on env.

        Env (checked in order):
          - JOBS_{BACKEND}_ACQUIRE_PRIORITY_DESC_DOMAINS (comma list)
          - JOBS_{ALIAS}_ACQUIRE_PRIORITY_DESC_DOMAINS (comma list)  # e.g., BACKEND=pg -> ALIAS=postgres
          - JOBS_ACQUIRE_PRIORITY_DESC_DOMAINS (comma list)
        If domain is listed => DESC; otherwise ASC.
        """
        try:
            dom = (domain or "").strip()
            b = (backend or "").strip().lower()
            key_backend = f"JOBS_{b.upper()}_ACQUIRE_PRIORITY_DESC_DOMAINS"
            # Support alternate alias names (e.g., pg -> postgres)
            alias = "postgres" if b == "pg" else None
            key_alias = f"JOBS_{alias.upper()}_ACQUIRE_PRIORITY_DESC_DOMAINS" if alias else None
            key_global = "JOBS_ACQUIRE_PRIORITY_DESC_DOMAINS"
            raw = os.getenv(key_backend) or (os.getenv(key_alias) if key_alias else None) or os.getenv(key_global) or ""
            listed = {d.strip().lower() for d in raw.split(",") if d.strip()}
            if dom.lower() in listed:
                return "DESC"
            # Default behavior across domains (including 'chatbooks'):
            # lower numeric value means higher priority -> ASC
            return "ASC"  # noqa: TRY300
        except _JOB_NONCRITICAL_EXCEPTIONS:
            return "ASC"

    def _tie_break_for(self, domain: str | None, backend: str) -> str | None:
        """Return 'fifo' or 'lifo' if explicitly configured, else None for default behavior.

        Env (checked in order):
          - JOBS_{BACKEND}_ACQUIRE_TIE_BREAK_{DOMAIN}
          - JOBS_{BACKEND}_ACQUIRE_TIE_BREAK
          - JOBS_ACQUIRE_TIE_BREAK_{DOMAIN}
          - JOBS_ACQUIRE_TIE_BREAK
        """
        try:
            dom = (domain or "").strip()
            b = (backend or "").strip().lower()
            # Build alias list mirroring _priority_dir_for semantics and adding common variants
            aliases: list[str] = []
            if b in {"pg", "postgres", "postgresql"}:
                # Preserve caller's preferred token first
                base_order = [b, "postgres", "postgresql", "pg"]
                seen = set()
                for t in base_order:
                    if t not in seen:
                        aliases.append(t)
                        seen.add(t)
            else:
                aliases = [b]

            cands: list[str] = []
            # Backend/alias-scoped overrides (domain-specific then general)
            for a in aliases:
                cands.append(f"JOBS_{a.upper()}_ACQUIRE_TIE_BREAK_{dom.upper()}")
            for a in aliases:
                cands.append(f"JOBS_{a.upper()}_ACQUIRE_TIE_BREAK")
            # Global fallbacks (domain-specific then general)
            cands.append(f"JOBS_ACQUIRE_TIE_BREAK_{dom.upper()}")
            cands.append("JOBS_ACQUIRE_TIE_BREAK")
            for k in cands:
                v = os.getenv(k)
                if v:
                    v2 = v.strip().lower()
                    if v2 in {"fifo", "lifo"}:
                        return v2
            return None  # noqa: TRY300
        except _JOB_NONCRITICAL_EXCEPTIONS:
            return None

    @classmethod
    def set_rls_context(cls, *, is_admin: bool, domain_allowlist: str | None, owner_user_id: str | None) -> None:
        try:
            cls._RLS_IS_ADMIN.set(bool(is_admin))
            cls._RLS_DOMAIN_ALLOWLIST.set(domain_allowlist if (domain_allowlist or "").strip() else None)
            cls._RLS_OWNER_USER_ID.set(owner_user_id if (owner_user_id or "").strip() else None)
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass

    @classmethod
    @contextlib.contextmanager
    def scoped_rls_context(
        cls, *, is_admin: bool, domain_allowlist: str | None, owner_user_id: str | None
    ) -> Iterator[None]:
        """Temporarily bind Jobs scope, not authorization; restore tokens locally.

        Enter and exit inside the same synchronous/threadpool call. A token
        cannot be reset from a different execution context.
        """
        domain = domain_allowlist if (domain_allowlist or "").strip() else None
        owner = owner_user_id if (owner_user_id or "").strip() else None
        admin_token = cls._RLS_IS_ADMIN.set(bool(is_admin))
        domain_token = cls._RLS_DOMAIN_ALLOWLIST.set(domain)
        owner_token = cls._RLS_OWNER_USER_ID.set(owner)
        try:
            yield
        finally:
            cls._RLS_OWNER_USER_ID.reset(owner_token)
            cls._RLS_DOMAIN_ALLOWLIST.reset(domain_token)
            cls._RLS_IS_ADMIN.reset(admin_token)

    @classmethod
    def clear_rls_context(cls) -> None:
        try:
            cls._RLS_IS_ADMIN.set(False)
            cls._RLS_DOMAIN_ALLOWLIST.set(None)
            cls._RLS_OWNER_USER_ID.set(None)
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass

    def _should_enforce_ack(self) -> bool:
        if self._enforce_override is not None:
            return bool(self._enforce_override)
        env_force = os.getenv("JOBS_ENFORCE_LEASE_ACK")
        if env_force is not None:
            return JobManager._is_truthy(env_force)
        env_disable = os.getenv("JOBS_DISABLE_LEASE_ENFORCEMENT")
        if env_disable is not None:
            return not JobManager._is_truthy(env_disable)
        return True

    def should_enforce_leases(self) -> bool:
        return self._should_enforce_ack()

    # --- Queue controls (pause/drain) ---
    def get_queue_flags(self, domain: str, queue: str) -> dict[str, bool]:
        """The queue's control flags (paused, drain)."""
        return self._get_queue_flags(domain, queue)

    def _get_queue_flags(self, domain: str, queue: str, *, conn: Any | None = None) -> dict[str, bool]:
        owns_conn = conn is None
        if owns_conn:
            conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT paused, drain FROM job_queue_controls WHERE domain=%s AND queue=%s", (domain, queue)
                    )
                    row = cur.fetchone()
                    if not row:
                        return {"paused": False, "drain": False}
                    return {"paused": bool(row.get("paused")), "drain": bool(row.get("drain"))}
            else:
                row = conn.execute(
                    "SELECT paused, drain FROM job_queue_controls WHERE domain=? AND queue=?", (domain, queue)
                ).fetchone()
                if not row:
                    return {"paused": False, "drain": False}
                return {"paused": bool(int(row[0] or 0)), "drain": bool(int(row[1] or 0))}
        finally:
            if owns_conn:
                conn.close()

    def set_queue_control(self, domain: str, queue: str, action: str) -> dict[str, bool]:
        action = str(action or "").lower()
        paused = drain = None
        if action == "pause":
            paused, drain = True, False
        elif action == "resume":
            paused, drain = False, False
        elif action == "drain":
            paused, drain = True, True
        else:
            raise ValueError("Unsupported action; expected pause|resume|drain")  # noqa: TRY003
        conn = self._connect()
        _test_mode = _is_test_mode()
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._pg_cursor(conn) as cur:
                        cur.execute(
                            (
                                "INSERT INTO job_queue_controls(domain,queue,paused,drain,updated_at) VALUES(%s,%s,%s,%s,NOW()) "
                                "ON CONFLICT(domain,queue) DO UPDATE SET paused=EXCLUDED.paused, drain=EXCLUDED.drain, updated_at=NOW() RETURNING paused,drain"
                            ),
                            (domain, queue, bool(paused), bool(drain)),
                        )
                        row = cur.fetchone()
                        flags = {"paused": bool(row.get("paused")), "drain": bool(row.get("drain"))}
                        try:
                            set_queue_flag(domain, queue, "paused", flags["paused"])
                            set_queue_flag(domain, queue, "drain", flags["drain"])
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        return flags
            else:
                with conn:
                    conn.execute(
                        (
                            "INSERT INTO job_queue_controls(domain,queue,paused,drain,updated_at) VALUES(?,?,?,?,DATETIME('now')) "
                            "ON CONFLICT(domain,queue) DO UPDATE SET paused=excluded.paused, drain=excluded.drain, updated_at=DATETIME('now')"
                        ),
                        (domain, queue, 1 if paused else 0, 1 if drain else 0),
                    )
                    row = conn.execute(
                        "SELECT paused, drain FROM job_queue_controls WHERE domain=? AND queue=?", (domain, queue)
                    ).fetchone()
                    flags = {"paused": bool(int(row[0] or 0)), "drain": bool(int(row[1] or 0))}
                    try:
                        set_queue_flag(domain, queue, "paused", flags["paused"])
                        set_queue_flag(domain, queue, "drain", flags["drain"])
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                    return flags
        finally:
            conn.close()

    def update_gauges(self, *, domain: str, queue: str, job_type: str | None = None) -> None:
        """Refresh the queue gauges for one (domain, queue[, job_type]) after an out-of-band change."""
        self._update_gauges(domain=domain, queue=queue, job_type=job_type)

    def _update_gauges(self, *, domain: str, queue: str, job_type: str | None = None) -> None:
        # Optional lightweight debounce to reduce high-churn writes
        try:
            debounce_ms = int(os.getenv("JOBS_GAUGES_DEBOUNCE_MS", "0") or "0")
        except _JOB_NONCRITICAL_EXCEPTIONS:
            debounce_ms = 0
        if debounce_ms > 0:
            key = (str(domain), str(queue), str(job_type) if job_type is not None else None)
            now = time.time()
            last = JobManager._GAUGE_LAST_TS.get(key)
            if last is not None and (now - last) < (debounce_ms / 1000.0):
                return
            JobManager._GAUGE_LAST_TS[key] = now
        try:
            conn = self._connect()
            try:
                counters_enabled = JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", ""))
                if self.backend == "postgres":
                    with self._pg_cursor(conn) as cur:
                        if counters_enabled:
                            cur.execute(
                                "SELECT ready_count, scheduled_count, processing_count FROM job_counters WHERE domain=%s AND queue=%s AND job_type=%s",
                                (domain, queue, job_type),
                            )
                            rowc = cur.fetchone()
                            if rowc:
                                q_ready = int((rowc.get("ready_count") if isinstance(rowc, dict) else 0) or 0)
                                q_sched = int((rowc.get("scheduled_count") if isinstance(rowc, dict) else 0) or 0)
                                p = int((rowc.get("processing_count") if isinstance(rowc, dict) else 0) or 0)
                            else:
                                q_ready = q_sched = p = 0
                        else:
                            # Ready queued jobs use the stable NULL bucket marker.
                            cur.execute(
                                "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND queue=%s AND job_type=%s AND status='queued' AND available_at IS NULL",
                                (domain, queue, job_type),
                            )
                            q_ready_row = cur.fetchone()
                            q_ready = int(
                                (q_ready_row.get("c") if isinstance(q_ready_row, dict) else 0)
                                if q_ready_row is not None
                                else 0
                            )
                            # Scheduled queued jobs retain a non-NULL timestamp until transition.
                            cur.execute(
                                "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND queue=%s AND job_type=%s AND status='queued' AND available_at IS NOT NULL",
                                (domain, queue, job_type),
                            )
                            q_sched_row = cur.fetchone()
                            q_sched = int(
                                (q_sched_row.get("c") if isinstance(q_sched_row, dict) else 0)
                                if q_sched_row is not None
                                else 0
                            )
                            cur.execute(
                                "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND queue=%s AND job_type=%s AND status='processing'",
                                (domain, queue, job_type),
                            )
                            p_row = cur.fetchone()
                            p = int((p_row.get("c") if isinstance(p_row, dict) else 0) if p_row is not None else 0)
                else:
                    if counters_enabled:
                        rowc = conn.execute(
                            "SELECT ready_count, scheduled_count, processing_count FROM job_counters WHERE domain=? AND queue=? AND job_type=?",
                            (domain, queue, job_type),
                        ).fetchone()
                        if rowc:
                            q_ready = int(rowc[0] or 0)
                            q_sched = int(rowc[1] or 0)
                            p = int(rowc[2] or 0)
                        else:
                            q_ready = q_sched = p = 0
                    else:
                        q_ready = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM jobs WHERE domain=? AND queue=? AND job_type=? AND status='queued' AND available_at IS NULL",
                                (domain, queue, job_type),
                            ).fetchone()[0]
                        )
                        q_sched = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM jobs WHERE domain=? AND queue=? AND job_type=? AND status='queued' AND available_at IS NOT NULL",
                                (domain, queue, job_type),
                            ).fetchone()[0]
                        )
                        p = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM jobs WHERE domain=? AND queue=? AND job_type=? AND status='processing'",
                                (domain, queue, job_type),
                            ).fetchone()[0]
                        )
                set_queue_gauges(domain, queue, job_type, q_ready, p, backlog=(q_ready + q_sched), scheduled=q_sched)
            finally:
                conn.close()
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass

    # --- SLA policies ---
    def upsert_sla_policy(
        self,
        *,
        domain: str,
        queue: str,
        job_type: str,
        max_queue_latency_seconds: int | None = None,
        max_duration_seconds: int | None = None,
        enabled: bool = True,
    ) -> None:
        conn = self._connect()
        _test_mode = _is_test_mode()
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._pg_cursor(conn) as cur:
                        if _test_mode:
                            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                                logger.info(
                                    f"[JM TEST MUT] upsert_sla_policy domain={domain} queue={queue} job_type={job_type} backend=pg"
                                )
                        cur.execute(
                            (
                                "INSERT INTO job_sla_policies(domain,queue,job_type,max_queue_latency_seconds,max_duration_seconds,enabled,updated_at) "
                                "VALUES(%s,%s,%s,%s,%s,%s,NOW()) ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
                                "max_queue_latency_seconds=EXCLUDED.max_queue_latency_seconds, max_duration_seconds=EXCLUDED.max_duration_seconds, enabled=EXCLUDED.enabled, updated_at=NOW()"
                            ),
                            (domain, queue, job_type, max_queue_latency_seconds, max_duration_seconds, enabled),
                        )
            else:
                with conn:
                    conn.execute(
                        (
                            "INSERT INTO job_sla_policies(domain,queue,job_type,max_queue_latency_seconds,max_duration_seconds,enabled,updated_at) "
                            "VALUES(?,?,?,?,?, ?, DATETIME('now')) ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
                            "max_queue_latency_seconds=excluded.max_queue_latency_seconds, max_duration_seconds=excluded.max_duration_seconds, enabled=excluded.enabled, updated_at=DATETIME('now')"
                        ),
                        (domain, queue, job_type, max_queue_latency_seconds, max_duration_seconds, 1 if enabled else 0),
                    )
        finally:
            conn.close()

    def delete_sla_policy(
        self,
        *,
        domain: str,
        queue: str,
        job_type: str,
    ) -> bool:
        """Delete an SLA policy. Returns True if a row was deleted."""
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "DELETE FROM job_sla_policies WHERE domain=%s AND queue=%s AND job_type=%s",
                        (domain, queue, job_type),
                    )
                    return (cur.rowcount or 0) > 0
            else:
                with conn:
                    cur = conn.execute(
                        "DELETE FROM job_sla_policies WHERE domain=? AND queue=? AND job_type=?",
                        (domain, queue, job_type),
                    )
                    return (cur.rowcount or 0) > 0
        finally:
            conn.close()

    def _get_sla_policy(self, domain: str, queue: str, job_type: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT * FROM job_sla_policies WHERE domain=%s AND queue=%s AND job_type=%s",
                        (domain, queue, job_type),
                    )
                    row = cur.fetchone()
                    return dict(row) if row else None
            else:
                row = conn.execute(
                    "SELECT * FROM job_sla_policies WHERE domain=? AND queue=? AND job_type=?",
                    (domain, queue, job_type),
                ).fetchone()
                return dict(row) if row else None
        finally:
            conn.close()

    def _observe_initial_queue_wait(self, job: dict[str, Any]) -> None:
        """Publish the wait from admission to the first committed claim."""
        created_at = _as_utc_datetime(job.get("created_at"))
        acquired_at = _as_utc_datetime(job.get("acquired_at"))
        if created_at is None or acquired_at is None:
            return
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            observe_queue_latency(job, acquired_at, created_at)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            domain, queue, job_type = job["domain"], job["queue"], job["job_type"]
            policy = self._get_sla_policy(domain, queue, job_type)
            if not policy or not policy.get("enabled"):
                return
            threshold = policy.get("max_queue_latency_seconds")
            wait = max(0.0, (acquired_at - created_at).total_seconds())
            if threshold is not None and wait > float(threshold):
                self._record_sla_breach(job, "queue_latency", wait, float(threshold))

    def _duration_sla_breach(
        self,
        job: dict[str, Any],
    ) -> tuple[float, float] | None:
        """Return duration and threshold when a completed job breached its SLA."""

        try:
            policy = self._get_sla_policy(
                str(job.get("domain")),
                str(job.get("queue")),
                str(job.get("job_type")),
            )
            if not (
                policy
                and policy.get("enabled") in (True, 1)
                and policy.get("max_duration_seconds") is not None
            ):
                return None
            started_at = _as_utc_datetime(
                job.get("started_at") or job.get("acquired_at")
            )
            now = _as_utc_datetime(self._clock.now_utc())
            if started_at is None or now is None:
                return None
            duration = max(0.0, (now - started_at).total_seconds())
            threshold = float(policy["max_duration_seconds"])
            if duration <= threshold:
                return None
            return duration, threshold
        except _JOB_NONCRITICAL_EXCEPTIONS:
            return None

    def _stage_completion_sla_breach(
        self,
        executor: Any,
        *,
        job_id: int,
        job: dict[str, Any],
        outbox_enabled: bool,
        side_effects: list[tuple[Any, tuple[Any, ...], dict[str, Any]]],
    ) -> None:
        """Isolate optional SLA writes from the caller's completion transaction."""
        breach = self._duration_sla_breach(job)
        if breach is None:
            return
        duration, threshold = breach
        executor.execute("SAVEPOINT job_completion_sla")
        try:
            self._persist_sla_breach(
                executor, job={**job, "id": job_id}, kind="duration", value=duration,
                threshold=threshold, outbox_enabled=outbox_enabled, side_effects=side_effects,
            )
        except _JOB_NONCRITICAL_EXCEPTIONS as exc:
            executor.execute("ROLLBACK TO SAVEPOINT job_completion_sla")
            executor.execute("RELEASE SAVEPOINT job_completion_sla")
            side_effects.append((_log_optional_sla_persistence_failure, (job_id, type(exc).__name__), {}))
            return
        executor.execute("RELEASE SAVEPOINT job_completion_sla")

    def _persist_sla_breach(
        self,
        executor: Any,
        *,
        job: dict[str, Any],
        kind: str,
        value: float,
        threshold: float,
        outbox_enabled: bool,
        side_effects: list[tuple[Any, tuple[Any, ...], dict[str, Any]]],
    ) -> None:
        """Write the tag and enabled outbox row together; publish observers after commit."""
        event_job = {
            "id": int(job["id"]),
            "domain": job.get("domain"),
            "queue": job.get("queue"),
            "job_type": job.get("job_type"),
            "owner_user_id": job.get("owner_user_id"),
            "request_id": job.get("request_id"),
            "trace_id": job.get("trace_id"),
        }
        attrs = {
            "kind": kind,
            "value": float(value),
            "threshold": float(threshold),
        }
        message = f"SLA breach: {kind}={value:.3f}s > {threshold:.3f}s"
        bind = "%s" if self.backend == "postgres" else "?"
        result = executor.execute(
            "INSERT INTO job_attachments(job_id,job_uuid,kind,content_text) "
            f"SELECT id, uuid, {bind}, {bind} FROM jobs "  # nosec B608 - backend placeholders only
            f"WHERE id = {bind} AND domain = {bind} AND uuid = {bind}",
            ("tag", message, int(job["id"]), job["domain"], job["uuid"]),
        )
        # A post-commit queue observation can race archival or ID reuse.
        cursor = executor if self.backend == "postgres" else result
        if cursor.rowcount != 1:
            return
        if outbox_enabled:
            _insert_lifecycle_event(
                executor,
                backend=self.backend,
                event_type="job.sla_breached",
                job=event_job,
                attrs=attrs,
            )
        _queue_lifecycle_event_observer(
            side_effects,
            event_type="job.sla_breached",
            job=event_job,
            attrs=attrs,
        )
        side_effects.append(
            (
                increment_sla_breach,
                (
                    {
                        "domain": job.get("domain"),
                        "queue": job.get("queue"),
                        "job_type": job.get("job_type"),
                    },
                    kind,
                ),
                {},
            )
        )

    def _record_sla_breach(
        self, job: dict[str, Any], kind: str, value: float, threshold: float,
    ) -> None:
        """Record a post-claim breach in this manager's Jobs store."""
        side_effects: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
        with contextlib.closing(self._connect()) as conn, conn:
            cursor = self._pg_cursor(conn) if self.backend == "postgres" else conn.cursor()
            with contextlib.closing(cursor):
                self._persist_sla_breach(
                    cursor, job=job, kind=kind, value=value, threshold=threshold,
                    outbox_enabled=jobs_events_outbox_enabled(),
                    side_effects=side_effects,
                )
        _run_post_commit_side_effects(side_effects)

    # --- Encryption helpers ---
    def _should_encrypt(self, domain: str | None) -> bool:
        try:
            if JobManager._is_truthy(os.getenv("JOBS_ENCRYPT", "")):
                return True
            if domain:  # noqa: SIM102
                if JobManager._is_truthy(os.getenv(f"JOBS_ENCRYPT_{str(domain).upper()}", "")):
                    return True
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass
        return False

    def _maybe_encrypt_json(self, obj: dict[str, Any] | None, domain: str | None) -> dict[str, Any] | None:
        if obj is None:
            return None
        try:
            if self._should_encrypt(domain):
                env = encrypt_json_blob(obj)
                if env:
                    return {"_encrypted": env}
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass
        return obj

    def _maybe_decrypt_json(
        self,
        obj: Any | None,
        *,
        fail_on_error: bool = False,
        field_name: str = "JSON value",
    ) -> Any | None:
        env: dict[str, Any] | None = None
        try:
            if isinstance(obj, dict):
                if obj.get("_enc") == "aesgcm:v1":
                    env = obj
                elif isinstance(obj.get("_encrypted"), dict):
                    env = obj.get("_encrypted")
                if env:
                    dec = decrypt_json_blob(env)  # returns dict or None
                    if dec is not None:
                        return dec
                    if fail_on_error:
                        raise JobPayloadDecryptionError(field_name)
                    return obj
        except JobPayloadDecryptionError:
            raise
        except _JOB_NONCRITICAL_EXCEPTIONS:
            if fail_on_error and env is not None:
                raise JobPayloadDecryptionError(field_name) from None
            return obj
        return obj

    @staticmethod
    def _parse_json_value(value: Any) -> Any:
        """Normalize JSON-ish values from DB rows into Python objects."""
        if value is None:
            return None
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, memoryview):
            value = value.tobytes()
        if isinstance(value, (bytes, bytearray)):
            try:
                return JobManager._parse_json_value(bytes(value).decode("utf-8"))
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return value
        return value

    @staticmethod
    def _decode_archive_blob(value: Any) -> Any:
        """Decode compressed archive payload/result values."""
        if value is None:
            return None
        if isinstance(value, memoryview):
            value = value.tobytes()
        if isinstance(value, (bytes, bytearray)):
            try:
                import gzip

                decoded = gzip.decompress(bytes(value)).decode("utf-8")
                return JobManager._parse_json_value(decoded)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return JobManager._parse_json_value(value)
        if isinstance(value, str) and value.startswith("gzip64:"):
            try:
                import base64
                import gzip

                payload = value[len("gzip64:") :]
                decoded = gzip.decompress(base64.b64decode(payload)).decode("utf-8")
                return JobManager._parse_json_value(decoded)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return JobManager._parse_json_value(value)
        return JobManager._parse_json_value(value)

    # --- Secret hygiene helpers ---
    def _secret_patterns(self) -> tuple[list[re.Pattern], list[str]]:
        """Return compiled regex patterns and sensitive keys for secret detection."""
        # Default key denylist (lowercased)
        default_keys = [
            "api_key",
            "apikey",
            "x-api-key",
            "authorization",
            "auth",
            "password",
            "pass",
            "secret",
            "token",
            "access_token",
            "refresh_token",
            "session",
            "cookie",
            "jwt",
        ]
        extra_keys = os.getenv("JOBS_SECRET_DENY_KEYS", "").strip()
        if extra_keys:
            default_keys.extend([k.strip().lower() for k in extra_keys.split(",") if k.strip()])
        # Default regexes for common tokens
        defaults = [
            r"sk-[A-Za-z0-9]{20,}",  # OpenAI-like
            r"AKIA[0-9A-Z]{16}",  # AWS Access Key ID
            r"ghp_[A-Za-z0-9]{36}",  # GitHub PAT
            r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",  # JWT
            r"AIza[0-9A-Za-z\-_]{35}",  # Google API key
            r"xox[abpr]-[0-9A-Za-z-]{10,}",  # Slack tokens
        ]
        extra = os.getenv("JOBS_SECRET_PATTERNS", "").strip()
        if extra:
            defaults.extend([p.strip() for p in extra.split(";") if p.strip()])
        try:
            compiled = [re.compile(p, re.IGNORECASE) for p in defaults]
        except _JOB_NONCRITICAL_EXCEPTIONS:
            compiled = [re.compile(p) for p in defaults if p]
        return compiled, default_keys

    def _scan_and_redact_secrets(self, obj: Any) -> tuple[Any, bool, list[str]]:
        """Scan object for secrets. Optionally redact based on env flags.

        Returns (possibly-redacted-object, found_any, findings).
        """
        redact = JobManager._is_truthy(os.getenv("JOBS_SECRET_REDACT", ""))
        patterns, deny_keys = self._secret_patterns()
        findings: list[str] = []

        def _is_secret_str(s: str) -> bool:
            try:
                return any(pat.search(s or "") for pat in patterns)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return False

        def _recurse(x: Any, key_path: str = "") -> Any:
            nonlocal findings
            try:
                if isinstance(x, dict):
                    out: dict[str, Any] = {}
                    for k, v in x.items():
                        lk = str(k).lower()
                        kp = f"{key_path}.{k}" if key_path else str(k)
                        if lk in deny_keys:
                            findings.append(kp)
                            out[k] = "***REDACTED***" if redact else v
                        else:
                            out[k] = _recurse(v, kp)
                    return out
                if isinstance(x, list):
                    return [_recurse(v, f"{key_path}[{i}]") for i, v in enumerate(x)]
                if isinstance(x, str):
                    if _is_secret_str(x):
                        findings.append(key_path or "<root>")
                        return "***REDACTED***" if redact else x
                    return x
                return x  # noqa: TRY300
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return x

        new_obj = _recurse(obj)
        return new_obj, bool(findings), findings

    # --- Quotas helpers ---
    def _quota_get(self, base: str, domain: str | None, user_id: str | None) -> int:
        def _parse(v: str | None) -> int:
            try:
                return int(str(v or "").strip() or 0)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                return 0

        dom = str(domain or "").upper()
        uid = str(user_id or "").strip()
        # Precedence: domain+user, user global, domain global, global
        if dom and uid:
            v = os.getenv(f"{base}_{dom}_USER_{uid}")
            if v is not None:
                return _parse(v)
        if uid:
            v = os.getenv(f"{base}_USER_{uid}")
            if v is not None:
                return _parse(v)
        if dom:
            v = os.getenv(f"{base}_{dom}")
            if v is not None:
                return _parse(v)
        return _parse(os.getenv(base))

    @staticmethod
    def _build_create_job_command(
        *,
        domain: str,
        queue: str,
        job_type: str,
        payload: dict[str, Any],
        owner_user_id: str | None,
        project_id: int | None,
        batch_group: str | None,
        priority: int,
        max_retries: int,
        available_at: datetime | None,
        idempotency_key: str | None,
        request_id: str | None,
        trace_id: str | None,
        expired_lease_policy: ExpiredLeasePolicy,
        quarantine_threshold: int | None,
    ) -> CreateJobCommand:
        """Build the backend-neutral create command after facade validation."""

        return CreateJobCommand(
            domain=domain,
            queue=queue,
            job_type=job_type,
            payload=payload,
            owner_user_id=owner_user_id,
            idempotency_key=idempotency_key,
            priority=priority,
            max_retries=max_retries,
            available_at=available_at,
            project_id=project_id,
            batch_group=batch_group,
            request_id=request_id,
            trace_id=trace_id,
            expired_lease_policy=expired_lease_policy,
            quarantine_threshold=quarantine_threshold,
        )

    def _owner_scope_admission_lookup(
        self,
        executor: Any,
        *,
        command: CreateJobCommand,
        policy: OwnerScopeAdmissionPolicy,
    ) -> dict[str, Any] | None:
        """Replay or enforce owner/job-scope limits in the admission transaction."""

        owner_user_id = command.owner_user_id
        if not owner_user_id:
            raise ValueError("owner scope admission requires owner_user_id")
        postgres = self.backend == "postgres"
        marker = "%s" if postgres else "?"
        scope = (command.domain, command.queue, command.job_type, owner_user_id)

        def fetchone(sql: str, params: tuple[Any, ...]) -> Any:
            cursor = executor.execute(sql, params)
            return executor.fetchone() if postgres else cursor.fetchone()

        if command.idempotency_key:
            replay_sql = (
                f"SELECT * FROM jobs WHERE domain = {marker} AND queue = {marker} "  # nosec B608
                f"AND job_type = {marker} AND owner_user_id = {marker} "
                f"AND idempotency_key = {marker}"
            )
            if postgres:
                replay_sql += " FOR KEY SHARE"
            replay = fetchone(replay_sql, (*scope, command.idempotency_key))
            if replay is not None:
                return dict(replay)

        status_markers = ",".join(marker for _ in policy.active_statuses)
        active_row = fetchone(
            f"SELECT COUNT(*) AS c FROM jobs WHERE domain = {marker} "  # nosec B608
            f"AND queue = {marker} AND job_type = {marker} "
            f"AND owner_user_id = {marker} AND status IN ({status_markers})",
            (*scope, *policy.active_statuses),
        )
        active_count = int(active_row["c"] if hasattr(active_row, "keys") else active_row[0])
        if active_count >= policy.active_limit:
            raise ValueError(OWNER_SCOPE_ACTIVE_LIMIT_EXCEEDED)

        cutoff: datetime | str = policy.created_after
        if not postgres:
            cutoff = cutoff.astimezone(_tz.utc).replace(tzinfo=None)
            cutoff = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        admission_row = fetchone(
            f"SELECT COUNT(*) AS c FROM jobs WHERE domain = {marker} "  # nosec B608
            f"AND queue = {marker} AND job_type = {marker} "
            f"AND owner_user_id = {marker} AND created_at >= {marker}",
            (*scope, cutoff),
        )
        admission_count = int(
            admission_row["c"] if hasattr(admission_row, "keys") else admission_row[0]
        )
        if admission_count >= policy.admission_limit:
            raise ValueError(OWNER_SCOPE_ADMISSION_LIMIT_EXCEEDED)
        return None

    @staticmethod
    def _map_admission_result(result: AdmissionResult) -> dict[str, Any]:
        """Map an admission result to the public create_job return row."""

        if result.outcome is OperationOutcome.ADMISSION_REJECTED:
            if result.admission_rejection_reason is AdmissionRejectionReason.DAILY_QUOTA_EXCEEDED:
                raise DailyJobQuotaExceeded(result.message)
            if result.admission_rejection_reason is AdmissionRejectionReason.QUOTA_EXCEEDED:
                raise ValueError(result.message or "Quota exceeded")  # noqa: TRY003
            raise ValueError(result.message or "Admission rejected")  # noqa: TRY003
        if result.outcome is OperationOutcome.BACKEND_CONFLICT:
            raise RuntimeError(result.message or "Job admission conflict")  # noqa: TRY003
        if result.outcome not in {OperationOutcome.APPLIED, OperationOutcome.NO_TRANSITION}:
            raise RuntimeError(result.message or "Job admission failed")  # noqa: TRY003
        if result.row is None:
            raise RuntimeError("Job admission did not return a row")  # noqa: TRY003
        return result.row

    def _validate_slides_generation_admission(
        self,
        conn: Any,
        row: dict[str, Any],
        *,
        owner_user_id: str,
        idempotency_key: str,
        expired_lease_policy: ExpiredLeasePolicy | None,
        quarantine_threshold: int | None,
    ) -> None:
        """Reject an idempotent replay that is not the exact Slides authority."""

        identity_valid = (
            str(row.get("uuid") or "").strip() != ""
            and row.get("domain") == _SLIDES_GENERATION_DOMAIN
            and row.get("queue") == _SLIDES_GENERATION_QUEUE
            and row.get("job_type") == _SLIDES_GENERATION_JOB_TYPE
            and row.get("owner_user_id") == owner_user_id
            and row.get("idempotency_key") == idempotency_key
        )
        stored_policy = row.get(
            "expired_lease_policy",
            ExpiredLeasePolicy.CONSUME_RETRY.value,
        )
        stored_threshold = row.get("quarantine_threshold")
        if identity_valid and (
            expired_lease_policy is not None
            and stored_policy == expired_lease_policy.value
            and stored_threshold == quarantine_threshold
        ):
            return
        if identity_valid:
            raise SlidesGenerationJobsUnavailableError(
                "presentation.generate immutable execution controls conflict"
            )
        self._record_slides_generation_diagnostic(
            conn,
            code="ambiguous_generation_legacy_row",
            count=1,
        )
        raise SlidesGenerationJobsUnavailableError(
            "presentation.generate correlation is unsafe"
        )

    def _emit_create_side_effects(
        self,
        result: AdmissionResult,
        *,
        backend: str,
        idempotency_key: str | None,
    ) -> None:
        """Emit create metrics and facade-owned event/audit side effects."""

        row = result.row
        if row is None:
            return

        if result.inserted:
            _safe_increment_created_metric(
                domain=str(row.get("domain")),
                queue=str(row.get("queue")),
                job_type=str(row.get("job_type")),
            )

        for event in result.durable_events:
            if event.get("event_type") != "job.created":
                continue
            attrs = dict(event.get("attrs") or {})
            request_id = event.get("request_id")
            trace_id = event.get("trace_id")
            outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))

            def _run_create_side_effect(
                operation: str,
                job: dict[str, Any],
                emit_func: Any,
                event_attrs: dict[str, Any],
            ) -> None:
                try:
                    emit_func("job.created", job=job, attrs=event_attrs)
                except _JOB_NONCRITICAL_EXCEPTIONS as exc:
                    logger.warning(
                        "Non-critical Jobs create side effect {} failed for backend={} job_id={} domain={} queue={} job_type={}: {}",
                        operation,
                        backend,
                        job.get("id"),
                        job.get("domain"),
                        job.get("queue"),
                        job.get("job_type"),
                        exc,
                    )

            if backend == "sqlite":
                emitted_job = {**row, "request_id": request_id, "trace_id": trace_id}
                if idempotency_key:
                    if outbox_enabled:
                        _run_create_side_effect(
                            "submit_job_audit_event",
                            emitted_job,
                            submit_job_audit_event,
                            attrs,
                        )
                    else:
                        _run_create_side_effect(
                            "emit_job_event",
                            emitted_job,
                            emit_job_event,
                            attrs,
                        )
                    continue

                if not outbox_enabled:
                    _run_create_side_effect(
                        "emit_job_event",
                        emitted_job,
                        emit_job_event,
                        attrs,
                    )
                else:
                    _run_create_side_effect(
                        "submit_job_audit_event",
                        emitted_job,
                        submit_job_audit_event,
                        attrs,
                    )
                continue

            emitted_job = {**row, "request_id": request_id, "trace_id": trace_id}
            if not outbox_enabled:
                _run_create_side_effect(
                    "emit_job_event",
                    emitted_job,
                    emit_job_event,
                    attrs,
                )
            else:
                _run_create_side_effect(
                    "submit_job_audit_event",
                    emitted_job,
                    submit_job_audit_event,
                    attrs,
                )

    # --- Advisory lock helpers (Postgres) ---
    def _pg_advisory_key(self, *parts: str) -> int:
        """Compute a signed 64-bit advisory lock key from parts."""
        s = (":".join(["jobs"] + [p or "" for p in parts])).encode("utf-8", "ignore")
        h = int.from_bytes(hashlib.sha1(s, usedforsecurity=False).digest()[:8], "big", signed=False)
        # Fit into signed BIGINT range used by pg advisory locks
        if h >= 2**63:
            h = h - 2**63
        return int(h)

    def _pg_try_advisory_lock(self, key: int) -> bool:
        if self.backend != "postgres":
            return True
        conn = self._connect()
        try:
            with self._pg_cursor(conn) as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", (int(key),))
                row = cur.fetchone()
                return bool(row[0]) if row is not None else False
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    def _pg_advisory_unlock(self, key: int) -> None:
        if self.backend != "postgres":
            return
        conn = self._connect()
        try:
            with self._pg_cursor(conn) as cur, contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                cur.execute("SELECT pg_advisory_unlock(%s)", (int(key),))
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    # CRUD / queries
    def replay_idempotent_operation(
        self,
        command: IdempotentOperationCommand,
    ) -> IdempotentOperationAdmission | None:
        """Read an exact owner-scoped receipt without applying admission policy."""

        reject_resource_required(command.job.domain, command.job.job_type)
        reject_reserved_queue(command.job.queue)
        conn = self._connect()
        try:
            if self.backend == "postgres":
                return _postgres_replay_idempotent_operation(
                    conn,
                    self._pg_cursor,
                    command,
                )
            return _sqlite_replay_idempotent_operation(conn, command)
        finally:
            conn.close()

    @recovery_fence.admission()
    def admit_idempotent_operation(
        self,
        command: IdempotentOperationCommand,
    ) -> IdempotentOperationAdmission:
        """Atomically admit or replay one owner-scoped user operation."""

        reject_resource_required(command.job.domain, command.job.job_type)
        reject_reserved_queue(command.job.queue)
        job = command.job
        replay = self.replay_idempotent_operation(command)
        if replay is not None:
            return replay

        allowed_queues = self._get_allowed_queues(job.domain)
        if job.queue not in allowed_queues:
            raise ValueError(  # noqa: TRY003
                f"Queue '{job.queue}' not allowed for domain '{job.domain}'. "
                f"Allowed: {allowed_queues}"
            )

        allowed_job_types: list[str] = []
        env_all = os.getenv("JOBS_ALLOWED_JOB_TYPES", "").strip()
        if env_all:
            allowed_job_types.extend(
                item.strip() for item in env_all.split(",") if item.strip()
            )
        env_domain = os.getenv(
            f"JOBS_ALLOWED_JOB_TYPES_{str(job.domain).upper()}",
            "",
        ).strip()
        if env_domain:
            allowed_job_types.extend(
                item.strip() for item in env_domain.split(",") if item.strip()
            )
        if allowed_job_types and job.job_type not in allowed_job_types:
            raise ValueError(  # noqa: TRY003
                f"Job type '{job.job_type}' not allowed for domain "
                f"'{job.domain}'. Allowed: {sorted(set(allowed_job_types))}"
            )

        now = self._clock.now_utc()
        payload = job.payload
        try:
            cleaned, found, where = self._scan_and_redact_secrets(payload)
        except _JOB_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Jobs secret hygiene scan error during idempotent admission: {}",
                type(exc).__name__,
            )
        else:
            if found:
                reject_secrets = JobManager._is_truthy(os.getenv("JOBS_SECRET_REJECT", ""))
                if command.require_exact_payload and (reject_secrets or cleaned != payload):
                    raise IdempotentOperationPayloadRejectedError("Jobs secret policy rejected the exact payload")
                if reject_secrets:
                    suffix = "..." if len(where) > 3 else ""
                    raise ValueError(
                        f"Payload appears to contain secrets at: {where[:3]}{suffix}"
                    )
                payload = cleaned

        payload = self._maybe_encrypt_json(payload, job.domain)
        payload_json = json.dumps(payload)
        payload_bytes = len(payload_json.encode("utf-8"))
        max_bytes = int(os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576")
        if payload_bytes > max_bytes:
            if command.require_exact_payload:
                raise IdempotentOperationPayloadRejectedError("Exact payload exceeds the Jobs size limit")
            if JobManager._is_truthy(os.getenv("JOBS_JSON_TRUNCATE", "")):
                payload = {"_truncated": True, "len_bytes": payload_bytes}
            else:
                raise ValueError(  # noqa: TRY003
                    f"Payload too large: {payload_bytes} bytes > limit {max_bytes}"
                )
        if command.require_exact_payload and self._maybe_decrypt_json(payload) != job.payload:
            raise IdempotentOperationPayloadRejectedError("Jobs could not preserve the exact payload")

        if job.owner_user_id and _fair_share_enabled():
            scheduler = _get_fair_share()
            active_count = self._count_active_jobs_for_user(job.owner_user_id)
            if not scheduler.can_submit(job.owner_user_id, active_count):
                raise BadRequestError(
                    f"User {job.owner_user_id} has reached the maximum concurrent "
                    f"job limit ({scheduler.max_per_user})"
                )
            fair_priority = scheduler.calculate_priority(
                job.owner_user_id,
                active_count,
            )
            job = replace(
                job,
                priority=min(
                    job.priority,
                    self._map_fair_share_score_to_priority(fair_priority),
                ),
            )

        if not job.trace_id:
            job = replace(job, trace_id=str(_uuid.uuid4()))
        if payload is not job.payload:
            job = replace(job, payload=payload)
        command = replace(command, job=job)

        conn = self._connect()
        try:
            admission_kwargs = {
                "command": command,
                "uuid_value": str(_uuid.uuid4()),
                "now": now,
                "max_queued_quota": self._quota_get(
                    "JOBS_QUOTA_MAX_QUEUED",
                    job.domain,
                    job.owner_user_id,
                ),
                "submits_per_minute_quota": self._quota_get(
                    "JOBS_QUOTA_SUBMITS_PER_MIN",
                    job.domain,
                    job.owner_user_id,
                ),
                "counters_enabled": JobManager._is_truthy(
                    os.getenv("JOBS_COUNTERS_ENABLED", "")
                ),
            }
            if self.backend == "postgres":
                result = _postgres_admit_idempotent_operation(
                    conn,
                    self._pg_cursor,
                    **admission_kwargs,
                )
            else:
                result = _sqlite_admit_idempotent_operation(
                    conn,
                    **admission_kwargs,
                )
        finally:
            conn.close()

        if result.disposition is IdempotentOperationDisposition.CREATED:
            _safe_increment_created_metric(
                domain=job.domain,
                queue=job.queue,
                job_type=job.job_type,
            )
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(
                domain=job.domain,
                queue=job.queue,
                job_type=job.job_type,
            )
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._assert_invariants(result.job)
        return result

    def workflow_capability(self, policy: WorkflowPolicy) -> PreparedWorkflowCapability:
        """Construct an inert trusted-policy facade without opening a database."""
        from .workflow_capability import PreparedWorkflowCapability

        return PreparedWorkflowCapability(self, policy)

    def _prepare_workflow_admission(
        self, command: WorkflowAdmissionCommand, policy: WorkflowPolicy
    ) -> WorkflowAdmissionInputs:
        """Reuse admission policy leaves without inserting or committing work."""
        from .operations.workflow_contracts import WorkflowAdmissionInputs

        scope = policy.scope
        expected = {policy.payload_field: command.reference_id}
        # Validate both logical sides of secret/encryption policy. A reference
        # root cannot adopt truncation or a policy-rewritten reference.
        payload = dict(expected)
        if scope.queue not in self._get_allowed_queues(scope.domain):
            raise ValueError("workflow queue is not allowed")
        priority = 5
        if _fair_share_enabled():
            scheduler = _get_fair_share()
            transaction = self._WORKFLOW_TRANSACTION.get()
            active_count = (
                transaction.count_active_jobs()
                if transaction is not None and transaction.manager is self
                else self._count_active_jobs_for_user(command.owner_user_id)
            )
            if not scheduler.can_submit(command.owner_user_id, active_count):
                raise ValueError("workflow fair-share limit exceeded")
            priority = min(
                priority,
                self._map_fair_share_score_to_priority(
                    scheduler.calculate_priority(command.owner_user_id, active_count)
                ),
            )
        cleaned, found, _where = self._scan_and_redact_secrets(payload)
        if found and self._is_truthy(os.getenv("JOBS_SECRET_REJECT", "")):
            raise ValueError("workflow secret policy rejected payload")
        payload = cleaned if found else payload
        if payload != expected:
            raise ValueError("workflow logical payload changed")
        payload = self._maybe_encrypt_json(payload, scope.domain)
        if self._maybe_decrypt_json(payload, fail_on_error=True) != expected:
            raise ValueError("workflow logical payload changed")
        if len(json.dumps(payload).encode("utf-8")) > int(os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576"):
            raise ValueError("workflow payload exceeds size limit")
        allowed_types = []
        for name in ("JOBS_ALLOWED_JOB_TYPES", f"JOBS_ALLOWED_JOB_TYPES_{scope.domain.upper()}"):
            allowed_types.extend(value.strip() for value in os.getenv(name, "").split(",") if value.strip())
        if allowed_types and scope.job_type not in allowed_types:
            raise ValueError("workflow job type is not allowed")
        job = self._build_create_job_command(
            domain=scope.domain,
            queue=scope.queue,
            job_type=scope.job_type,
            payload=payload,
            owner_user_id=command.owner_user_id,
            project_id=None,
            batch_group=None,
            available_at=None,
            request_id=None,
            trace_id=str(_uuid.uuid4()),
            idempotency_key=command.idempotency_key,
            priority=priority,
            max_retries=command.controls.max_retries,
            expired_lease_policy=command.controls.expired_lease_policy,
            quarantine_threshold=command.controls.quarantine_threshold,
        )
        return WorkflowAdmissionInputs(
            job,
            self._quota_get("JOBS_QUOTA_MAX_QUEUED", scope.domain, command.owner_user_id),
            self._quota_get("JOBS_QUOTA_SUBMITS_PER_MIN", scope.domain, command.owner_user_id),
            self._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
            self._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", "")),
        )

    def _prepare_job_admission(
        self,
        command: CreateJobCommand,
        *,
        fair_share_exempt: bool = False,
        canonical_delivery_id: str | None = None,
        resource_request: ResourceAdmissionRequest | None = None,
    ) -> tuple[CreateJobCommand, BadRequestError | None] | AdmissionResult:
        """Apply the shared creation-only preparation, after resource lookup."""
        domain, queue, job_type = command.domain, command.queue, command.job_type
        payload, owner_user_id = command.payload, command.owner_user_id
        priority, idempotency_key = command.priority, command.idempotency_key
        expired_lease_policy = command.expired_lease_policy
        quarantine_threshold = command.quarantine_threshold
        slides_generation = _is_slides_generation_scope(domain, queue, job_type)
        slides_replay_controls = {
            "expected_expired_lease_policy": expired_lease_policy,
            "expected_quarantine_threshold": quarantine_threshold,
            "validate_execution_controls": True,
        }
        # Queue name policy
        allowed_queues = self._get_allowed_queues(domain)
        if queue not in allowed_queues:
            error = ValueError(
                f"Queue '{queue}' not allowed for domain '{domain}'. Allowed: {allowed_queues}"
            )
            if slides_generation:
                existing = self._serialized_slides_generation_replay(
                    owner_user_id=owner_user_id,
                    idempotency_key=idempotency_key,
                    **slides_replay_controls,
                    rejection=error,
                )
                if existing is not None:
                    return AdmissionResult.existing(row=existing)
            raise error  # noqa: TRY003

        replay_only_error = None
        # Fair-share scheduling: enforce per-user concurrency limits and adjust priority
        if owner_user_id and _fair_share_enabled():
            try:
                scheduler = _get_fair_share()
                active_count = self._count_active_jobs_for_user(owner_user_id)
                if not fair_share_exempt and not scheduler.can_submit(owner_user_id, active_count):
                    if resource_request is not None:
                        return AdmissionResult.rejected(AdmissionRejectionReason.FAIR_SHARE_LIMIT)
                    error = BadRequestError(
                        f"User {owner_user_id} has reached the maximum concurrent job limit "
                        f"({scheduler.max_per_user})"
                    )
                    if not idempotency_key or slides_generation:
                        raise error
                    # The adapter may only return the locked, exact owner's already-admitted row.
                    replay_only_error = error
                fair_priority = scheduler.calculate_priority(owner_user_id, active_count)
                fair_priority_mapped = self._map_fair_share_score_to_priority(fair_priority)
                priority = min(priority, fair_priority_mapped)
            except BadRequestError as exc:
                if slides_generation:
                    existing = self._serialized_slides_generation_replay(
                        owner_user_id=owner_user_id,
                        idempotency_key=idempotency_key,
                        **slides_replay_controls,
                        rejection=exc,
                    )
                    if existing is not None:
                        return AdmissionResult.existing(row=existing)
                raise
            except _JOB_NONCRITICAL_EXCEPTIONS as _fs_exc:
                logger.warning(f"Fair-share scheduling check skipped: {_fs_exc}")

        # Secret hygiene (reject/redact)
        try:
            cleaned, found, where = self._scan_and_redact_secrets(payload)
        except _JOB_NONCRITICAL_EXCEPTIONS as _sec_e:
            logger.debug(
                "Jobs secret hygiene scan error: {}",
                type(_sec_e).__name__,
            )
        else:
            if found and JobManager._is_truthy(os.getenv("JOBS_SECRET_REJECT", "")):
                suffix = "..." if len(where) > 3 else ""
                raise ValueError(
                    f"Payload appears to contain secrets at: {where[:3]}{suffix}"
                )  # noqa: TRY003 - public rejection text is an API compatibility contract.
            if found:
                payload = cleaned
        if canonical_delivery_id is not None:
            _require_unchanged_canonical_admin_webhook_payload(
                payload,
                delivery_id=canonical_delivery_id,
            )

        # JSON payload size cap
        max_bytes = int(os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576")
        truncate = JobManager._is_truthy(os.getenv("JOBS_JSON_TRUNCATE", ""))
        # Optional encryption at rest for payload
        if resource_request is not None:
            validate_resource_command(replace(command, payload=payload), resource_request)
        payload = self._maybe_encrypt_json(payload, domain)
        if canonical_delivery_id is not None:
            _require_unchanged_canonical_admin_webhook_payload(
                payload,
                delivery_id=canonical_delivery_id,
            )
        try:
            payload_json = json.dumps(payload)
        except (TypeError, ValueError) as exc:
            if slides_generation:
                existing = self._serialized_slides_generation_replay(
                    owner_user_id=owner_user_id,
                    idempotency_key=idempotency_key,
                    **slides_replay_controls,
                    rejection=exc,
                )
                if existing is not None:
                    return AdmissionResult.existing(row=existing)
            raise
        payload_bytes = len(payload_json.encode("utf-8"))
        if payload_bytes > max_bytes:
            if truncate and resource_request is None:
                payload = {"_truncated": True, "len_bytes": payload_bytes}
                if canonical_delivery_id is not None:
                    _require_unchanged_canonical_admin_webhook_payload(
                        payload,
                        delivery_id=canonical_delivery_id,
                    )
                payload_json = json.dumps(payload)
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    increment_json_truncated({"domain": domain, "queue": queue, "job_type": job_type}, "payload")
            else:
                error = ValueError(
                    f"Payload too large: {payload_bytes} bytes > limit {max_bytes}"
                )
                if slides_generation:
                    existing = self._serialized_slides_generation_replay(
                        owner_user_id=owner_user_id,
                        idempotency_key=idempotency_key,
                        **slides_replay_controls,
                        rejection=error,
                    )
                    if existing is not None:
                        return AdmissionResult.existing(row=existing)
                raise error  # noqa: TRY003

        if canonical_delivery_id is not None:
            _require_unchanged_canonical_admin_webhook_payload(
                payload,
                delivery_id=canonical_delivery_id,
            )
        # Note: completion_token enforcement applies to finalize paths (complete/fail), not creation.
        # Optional job_type allowlist
        allowed_job_types: list[str] = []
        env_all = os.getenv("JOBS_ALLOWED_JOB_TYPES", "").strip()
        if env_all:
            allowed_job_types.extend([x.strip() for x in env_all.split(",") if x.strip()])
        if domain:
            env_dom = os.getenv(f"JOBS_ALLOWED_JOB_TYPES_{str(domain).upper()}", "").strip()
            if env_dom:
                allowed_job_types.extend([x.strip() for x in env_dom.split(",") if x.strip()])
        if allowed_job_types and job_type not in allowed_job_types:
            error = ValueError(
                f"Job type '{job_type}' not allowed for domain '{domain}'. Allowed: {sorted(set(allowed_job_types))}"
            )
            if slides_generation:
                existing = self._serialized_slides_generation_replay(
                    owner_user_id=owner_user_id,
                    idempotency_key=idempotency_key,
                    **slides_replay_controls,
                    rejection=error,
                )
                if existing is not None:
                    return AdmissionResult.existing(row=existing)
            raise error  # noqa: TRY003

        return replace(command, payload=payload, priority=priority), replay_only_error

    @recovery_fence.admission()
    def admit_resource_job(self, command: CreateJobCommand, *, request: ResourceAdmissionRequest) -> ResourceAdmission:
        """Atomically replay, reuse, conflict or admit a registered resource Job.

        This does not authorize callers. Enter scoped_rls_context inside the
        executing call when using owner-facing PostgreSQL reads/admission.
        """
        command, request = validate_resource_command(command, request)

        def prepare(candidate: CreateJobCommand) -> CreateJobCommand | AdmissionResult:
            prepared = self._prepare_job_admission(candidate, resource_request=request)
            if isinstance(prepared, AdmissionResult):
                if prepared.outcome is OperationOutcome.ADMISSION_REJECTED:
                    return prepared
                raise RuntimeError("unexpected resource preparation replay")
            ready, _ = prepared
            if not ready.trace_id:
                ready = replace(ready, trace_id=str(_uuid.uuid4()))
            return ready

        conn = self._connect()
        try:
            kwargs = {
                "command": command,
                "uuid_value": str(_uuid.uuid4()),
                "now": self._clock.now_utc(),
                "max_queued_quota": self._quota_get("JOBS_QUOTA_MAX_QUEUED", command.domain, command.owner_user_id),
                "submits_per_minute_quota": self._quota_get(
                    "JOBS_QUOTA_SUBMITS_PER_MIN", command.domain, command.owner_user_id
                ),
                "counters_enabled": JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                "resource_request": request,
                "prepare_command": prepare,
            }
            if self.backend == "postgres":
                result = _postgres_create_job_admission(conn, self._pg_cursor, **kwargs)
            else:
                result = _sqlite_create_job_admission(conn, **kwargs)
        finally:
            conn.close()
        if isinstance(result, ResourceAdmission):
            return result
        if result.outcome is not OperationOutcome.APPLIED:
            return ResourceAdmission("rejected", None, result)
        self._emit_create_side_effects(result, backend=self.backend, idempotency_key=None)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(domain=command.domain, queue=command.queue, job_type=command.job_type)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._assert_invariants(result.row)
        return ResourceAdmission("created", result.row, None)

    def _media_upload_lock_key(self, owner_user_id: str, batch_group: str) -> int:
        return self._pg_advisory_key("media-upload", owner_user_id, batch_group)

    def _media_upload_job_uuids(self, executor: Any, params: tuple[str | None, str | None]) -> list[str]:
        """Find published candidates across an atomic move to the archive."""
        placeholder = "%s" if self.backend == "postgres" else "?"
        scope = (
            "domain='media_ingest' AND job_type='media_ingest_item' "
            f"AND owner_user_id={placeholder} AND batch_group={placeholder}"
        )
        rows = executor.execute(
            f"SELECT uuid FROM jobs WHERE {scope} UNION ALL SELECT uuid FROM jobs_archive WHERE {scope} LIMIT 2",  # nosec B608
            params + params,
        ).fetchall()
        return [str(row["uuid"]) for row in rows]

    def record_media_upload_cancellation(self, *, owner_user_id: str, batch_group: str) -> list[str]:
        """Stop future publication for 30 minutes and return already-published candidates."""
        conn = self._connect()
        params = (owner_user_id, batch_group)
        try:
            if self.backend == "postgres":
                from psycopg import IsolationLevel

                conn.isolation_level = IsolationLevel.READ_COMMITTED
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SELECT pg_advisory_xact_lock(%s)", (self._media_upload_lock_key(*params),))
                    cur.execute(
                        "DELETE FROM media_ingest_upload_cancellations WHERE owner_user_id = %s AND expires_at <= clock_timestamp()",
                        (owner_user_id,),
                    )
                    cur.execute(
                        """
                        INSERT INTO media_ingest_upload_cancellations (owner_user_id, batch_group, expires_at)
                        VALUES (%s, %s, clock_timestamp() + interval '30 minutes')
                        ON CONFLICT (owner_user_id, batch_group) DO UPDATE SET expires_at = excluded.expires_at
                        """,
                        params,
                    )
                    return self._media_upload_job_uuids(cur, params)
            else:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "DELETE FROM media_ingest_upload_cancellations WHERE owner_user_id = ? AND expires_at <= datetime('now')",
                        (owner_user_id,),
                    )
                    conn.execute(
                        """
                        INSERT INTO media_ingest_upload_cancellations (owner_user_id, batch_group, expires_at)
                        VALUES (?, ?, datetime('now', '+30 minutes'))
                        ON CONFLICT (owner_user_id, batch_group) DO UPDATE SET expires_at = excluded.expires_at
                        """,
                        params,
                    )
                    return self._media_upload_job_uuids(conn, params)
        finally:
            conn.close()

    def _check_media_upload_admission(self, executor: Any, command: CreateJobCommand) -> None:
        """Check an upload under the same lock as cancellation intent writes."""
        postgres = self.backend == "postgres"
        placeholder = "%s" if postgres else "?"
        now = "clock_timestamp()" if postgres else "datetime('now')"
        params = (command.owner_user_id, command.batch_group)
        result = executor.execute(
            f"SELECT 1 FROM media_ingest_upload_cancellations WHERE owner_user_id = {placeholder}"
            f" AND batch_group = {placeholder} AND expires_at > {now}",  # nosec B608
            params,
        )
        if result.fetchone() is not None:
            raise MediaUploadCancelled("Upload was cancelled")
        if self._media_upload_job_uuids(executor, params):
            raise MediaUploadConflict("Upload was already submitted")

    @recovery_fence.admission()
    def admit_job(
        self,
        *,
        domain: str,
        queue: str,
        job_type: str,
        payload: dict[str, Any],
        owner_user_id: str | None,
        project_id: int | None = None,
        batch_group: str | None = None,
        priority: int = 5,
        max_retries: int = 3,
        available_at: datetime | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
        trace_id: str | None = None,
        owner_scope_admission: OwnerScopeAdmissionPolicy | None = None,
        submits_per_day_quota: int = 0,
        expired_lease_policy: ExpiredLeasePolicy = ExpiredLeasePolicy.CONSUME_RETRY,
        quarantine_threshold: int | None = None,
        fair_share_exempt: bool = False,
        quota_exempt: bool = False,
        job_uuid: _uuid.UUID | None = None,
    ) -> AdmissionResult:
        """Run the complete admission pipeline and return its typed outcome.

        Args:
            domain: Logical domain (e.g., "chatbooks", "prompt_studio").
            queue: Queue name within the domain.
            job_type: Free-form job type string.
            payload: Opaque payload to be interpreted by the worker.
            owner_user_id: Owner of the job for scoping/quotas.
            project_id: Optional project association.
            batch_group: Optional batch identifier for client-managed grouping.
            priority: Lower number means higher priority (default 5).
            max_retries: Maximum automatic retries on failure.
            available_at: Optional schedule time before the job becomes acquirable.
            idempotency_key: If provided, duplicate creates return the same row.
            job_uuid: Server-generated identity for a producer that stages input before admission.
            owner_scope_admission: Optional transactional owner/job-scope limits.
            submits_per_day_quota: Positive per-owner/domain creation limit for the UTC day (zero disables).
            expired_lease_policy: Behavior when a processing lease expires.
            quarantine_threshold: Optional consecutive-failure quarantine limit.
            fair_share_exempt: Skip the per-user fair-share limit (not the priority adjustment,
                which still applies), for a next stage queued by a job that is still running and
                is about to complete (it replaces that job).
            quota_exempt: Skip the submit quotas (JOBS_QUOTA_MAX_QUEUED*, JOBS_QUOTA_SUBMITS_PER_MIN*), for
                the same next stage: it continues a job the owner already submitted.

        ``create_job`` delegates here and maps only the final typed outcome to
        its legacy dict/exception contract.
        """
        reject_dedicated_work(domain, job_type, queue)
        cancellable_upload = job_uuid is not None and isinstance(payload, dict) and bool(payload.get("upload_batch_id"))
        if cancellable_upload and (
            domain != "media_ingest"
            or job_type != "media_ingest_item"
            or payload.get("source_kind") != "file"
            or not owner_user_id
            or not batch_group
            or owner_scope_admission is not None
        ):
            raise ValueError("Cancellable uploads require one owned media intake batch")
        try:
            expired_lease_policy = ExpiredLeasePolicy(expired_lease_policy)
        except (TypeError, ValueError):
            raise ValueError("expired_lease_policy is invalid") from None
        if quarantine_threshold is not None and (
            isinstance(quarantine_threshold, bool)
            or not isinstance(quarantine_threshold, int)
            or quarantine_threshold <= 0
        ):
            raise ValueError("quarantine_threshold must be a positive integer")
        canonical_delivery_id: str | None = None
        if is_admin_webhook_delivery_queue(domain, queue):
            canonical_delivery_id = _require_canonical_admin_webhook_identity(
                domain=domain,
                queue=queue,
                job_type=job_type,
                payload=payload,
            )
            canonical = (
                idempotency_key == canonical_admin_webhook_idempotency_key(canonical_delivery_id)
                and owner_user_id is None
                and project_id is None
                and batch_group is None
                and available_at is None
                and priority == ADMIN_WEBHOOK_DELIVERY_PRIORITY
                and max_retries == ADMIN_WEBHOOK_DELIVERY_MAX_RETRIES
                and expired_lease_policy is ExpiredLeasePolicy.REQUEUE_NO_ATTEMPT
                and quarantine_threshold == ADMIN_WEBHOOK_DELIVERY_QUARANTINE_THRESHOLD
            )
            if not canonical:
                raise ValueError("canonical admin webhook admission facts are invalid")
        slides_generation = _is_slides_generation_scope(domain, queue, job_type)
        slides_replay_controls = {
            "expected_expired_lease_policy": expired_lease_policy,
            "expected_quarantine_threshold": quarantine_threshold,
            "validate_execution_controls": True,
        }
        if slides_generation:
            if not isinstance(owner_user_id, str) or not owner_user_id.strip():
                raise ValueError("presentation.generate jobs require owner_user_id")
            if not isinstance(idempotency_key, str) or not idempotency_key.strip():
                raise ValueError("presentation.generate jobs require idempotency_key")
            existing = self._serialized_slides_generation_replay(
                owner_user_id=owner_user_id,
                idempotency_key=idempotency_key,
                **slides_replay_controls,
            )
            if existing is not None:
                return AdmissionResult.existing(row=existing)

        prepared = self._prepare_job_admission(
            self._build_create_job_command(
                domain=domain,
                queue=queue,
                job_type=job_type,
                payload=payload,
                owner_user_id=owner_user_id,
                project_id=project_id,
                batch_group=batch_group,
                priority=priority,
                max_retries=max_retries,
                available_at=available_at,
                idempotency_key=idempotency_key,
                request_id=request_id,
                trace_id=trace_id,
                expired_lease_policy=expired_lease_policy,
                quarantine_threshold=quarantine_threshold,
            ),
            fair_share_exempt=fair_share_exempt,
            canonical_delivery_id=canonical_delivery_id,
        )
        if isinstance(prepared, AdmissionResult):
            return prepared
        ready, replay_only_error = prepared
        payload, priority = ready.payload, ready.priority
        conn = self._connect()
        try:
            try:
                with job_span(
                    "job.create",
                    job={"uuid": None, "domain": domain, "queue": queue, "job_type": job_type},
                    attrs={"idempotency_key": idempotency_key},
                ):
                    pass
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass
            # Use consistent clock
            _now_dt = self._clock.now_utc()
            uuid_val = str(job_uuid or _uuid.uuid4())
            if not trace_id:
                try:
                    trace_id = str(_uuid.uuid4())
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    trace_id = None
            # Ensure PG receives timezone-aware timestamps
            avail_param = available_at
            if avail_param is not None and getattr(avail_param, "tzinfo", None) is None:
                avail_param = avail_param.replace(tzinfo=_tz.utc)
            # SQLite persists timestamp strings without timezone; normalize aware
            # datetimes to UTC naive to preserve the correct instant.
            avail_param_sqlite = avail_param
            if avail_param_sqlite is not None and getattr(avail_param_sqlite, "tzinfo", None) is not None:
                avail_param_sqlite = avail_param_sqlite.astimezone(_tz.utc).replace(tzinfo=None)
            max_queued_quota = 0 if quota_exempt else self._quota_get("JOBS_QUOTA_MAX_QUEUED", domain, owner_user_id)
            submits_per_minute_quota = (
                0 if quota_exempt else self._quota_get("JOBS_QUOTA_SUBMITS_PER_MIN", domain, owner_user_id)
            )
            if self.backend == "postgres":
                if cancellable_upload:
                    from psycopg import IsolationLevel

                    conn.isolation_level = IsolationLevel.READ_COMMITTED
                command = self._build_create_job_command(
                    domain=domain,
                    queue=queue,
                    job_type=job_type,
                    payload=payload,
                    owner_user_id=owner_user_id,
                    project_id=project_id,
                    batch_group=batch_group,
                    priority=priority,
                    max_retries=max_retries,
                    available_at=avail_param,
                    idempotency_key=idempotency_key,
                    request_id=request_id,
                    trace_id=trace_id,
                    expired_lease_policy=expired_lease_policy,
                    quarantine_threshold=quarantine_threshold,
                )
                advisory_xact_lock_key = None
                pre_admission_lookup: Callable[[Any], dict[str, Any] | None] | None = None
                if cancellable_upload:
                    advisory_xact_lock_key = self._media_upload_lock_key(str(owner_user_id), str(batch_group))

                    def check_pg_upload(cur: Any) -> None:
                        self._check_media_upload_admission(cur, command)

                    pre_admission_lookup = check_pg_upload

                elif owner_scope_admission is not None:
                    advisory_xact_lock_key = self._pg_advisory_key(
                        "owner-scope-admission",
                        str(owner_user_id),
                        domain,
                        queue,
                        job_type,
                    )

                    def lookup_pg_owner(cur: Any) -> dict[str, Any] | None:
                        return self._owner_scope_admission_lookup(
                            cur,
                            command=command,
                            policy=owner_scope_admission,
                        )

                    pre_admission_lookup = lookup_pg_owner

                elif slides_generation:
                    advisory_xact_lock_key = self._pg_advisory_key(
                        *_SLIDES_GENERATION_CORRELATION_LOCK_PARTS
                    )

                    def lookup_pg_slides(cur: Any) -> dict[str, Any] | None:
                        return self._lookup_ready_slides_generation_job_in_connection(
                            conn,
                            owner_user_id=str(owner_user_id),
                            idempotency_key=str(idempotency_key),
                            expired_lease_policy=expired_lease_policy,
                            quarantine_threshold=quarantine_threshold,
                            cursor=cur,
                        )

                    pre_admission_lookup = lookup_pg_slides

                result = _postgres_create_job_admission(
                    conn,
                    self._pg_cursor,
                    command=command,
                    uuid_value=uuid_val,
                    now=_now_dt,
                    max_queued_quota=max_queued_quota,
                    submits_per_minute_quota=submits_per_minute_quota,
                    submits_per_day_quota=submits_per_day_quota,
                    counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                    advisory_xact_lock_key=advisory_xact_lock_key,
                    replay_only_error=replay_only_error,
                    pre_admission_lookup=pre_admission_lookup,
                )
                if not isinstance(result, AdmissionResult):
                    raise RuntimeError("Unexpected resource admission for an ordinary job")
                if result.outcome not in {
                    OperationOutcome.APPLIED,
                    OperationOutcome.NO_TRANSITION,
                }:
                    return result
                if result.row is None:
                    raise RuntimeError("Job admission did not return a row")  # noqa: TRY003
                d = result.row
                if slides_generation:
                    self._validate_slides_generation_admission(
                        conn,
                        d,
                        owner_user_id=str(owner_user_id),
                        idempotency_key=str(idempotency_key),
                        expired_lease_policy=expired_lease_policy,
                        quarantine_threshold=quarantine_threshold,
                    )
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    self._assert_invariants(d)
                self._emit_create_side_effects(result, backend="postgres", idempotency_key=idempotency_key)
                return result
            else:
                command = self._build_create_job_command(
                    domain=domain,
                    queue=queue,
                    job_type=job_type,
                    payload=payload,
                    owner_user_id=owner_user_id,
                    project_id=project_id,
                    batch_group=batch_group,
                    priority=priority,
                    max_retries=max_retries,
                    available_at=avail_param_sqlite,
                    idempotency_key=idempotency_key,
                    request_id=request_id,
                    trace_id=trace_id,
                    expired_lease_policy=expired_lease_policy,
                    quarantine_threshold=quarantine_threshold,
                )
                pre_admission_lookup = None
                if cancellable_upload:
                    def check_sqlite_upload(active_conn: Any) -> None:
                        self._check_media_upload_admission(active_conn, command)

                    pre_admission_lookup = check_sqlite_upload

                elif owner_scope_admission is not None:
                    def lookup_sqlite_owner(active_conn: Any) -> dict[str, Any] | None:
                        return self._owner_scope_admission_lookup(
                            active_conn,
                            command=command,
                            policy=owner_scope_admission,
                        )

                    pre_admission_lookup = lookup_sqlite_owner

                elif slides_generation:
                    def lookup_sqlite_slides(active_conn: Any) -> dict[str, Any] | None:
                        return self._lookup_ready_slides_generation_job_in_connection(
                            active_conn,
                            owner_user_id=str(owner_user_id),
                            idempotency_key=str(idempotency_key),
                            expired_lease_policy=expired_lease_policy,
                            quarantine_threshold=quarantine_threshold,
                        )

                    pre_admission_lookup = lookup_sqlite_slides

                for attempt in range(2):
                    try:
                        result = _sqlite_create_job_admission(
                            conn,
                            command=command,
                            uuid_value=uuid_val,
                            now=_now_dt,
                            max_queued_quota=max_queued_quota,
                            submits_per_minute_quota=submits_per_minute_quota,
                            submits_per_day_quota=submits_per_day_quota,
                            counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                            replay_only_error=replay_only_error,
                            begin_immediate=(
                                slides_generation or owner_scope_admission is not None or cancellable_upload
                            ),
                            pre_admission_lookup=pre_admission_lookup,
                        )
                        if not isinstance(result, AdmissionResult):
                            raise RuntimeError("Unexpected resource admission for an ordinary job")
                        if result.outcome not in {
                            OperationOutcome.APPLIED,
                            OperationOutcome.NO_TRANSITION,
                        }:
                            return result
                        if result.row is None:
                            raise RuntimeError("Job admission did not return a row")  # noqa: TRY003
                        d = result.row
                        if slides_generation:
                            self._validate_slides_generation_admission(
                                conn,
                                d,
                                owner_user_id=str(owner_user_id),
                                idempotency_key=str(idempotency_key),
                                expired_lease_policy=expired_lease_policy,
                                quarantine_threshold=quarantine_threshold,
                            )
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            self._update_gauges(domain=domain, queue=queue, job_type=job_type)
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            self._assert_invariants(d)
                        self._emit_create_side_effects(result, backend="sqlite", idempotency_key=idempotency_key)
                        return result
                    except sqlite3.OperationalError as exc:
                        if attempt == 0 and self._sqlite_missing_column_error(exc, "batch_group"):  # noqa: SIM102
                            if self._sqlite_ensure_batch_group(conn):
                                continue
                        raise
        finally:
            conn.close()

    def create_job(
        self,
        *,
        domain: str,
        queue: str,
        job_type: str,
        payload: dict[str, Any],
        owner_user_id: str | None,
        project_id: int | None = None,
        batch_group: str | None = None,
        priority: int = 5,
        max_retries: int = 3,
        available_at: datetime | None = None,
        idempotency_key: str | None = None,
        request_id: str | None = None,
        trace_id: str | None = None,
        owner_scope_admission: OwnerScopeAdmissionPolicy | None = None,
        submits_per_day_quota: int = 0,
        expired_lease_policy: ExpiredLeasePolicy = ExpiredLeasePolicy.CONSUME_RETRY,
        quarantine_threshold: int | None = None,
        fair_share_exempt: bool = False,
        quota_exempt: bool = False,
        job_uuid: _uuid.UUID | None = None,
    ) -> dict[str, Any]:
        """Create a job using the typed admission pipeline and legacy mapping."""

        result = self.admit_job(
            domain=domain,
            queue=queue,
            job_type=job_type,
            payload=payload,
            owner_user_id=owner_user_id,
            project_id=project_id,
            batch_group=batch_group,
            priority=priority,
            max_retries=max_retries,
            available_at=available_at,
            idempotency_key=idempotency_key,
            request_id=request_id,
            trace_id=trace_id,
            owner_scope_admission=owner_scope_admission,
            submits_per_day_quota=submits_per_day_quota,
            expired_lease_policy=expired_lease_policy,
            quarantine_threshold=quarantine_threshold,
            fair_share_exempt=fair_share_exempt,
            quota_exempt=quota_exempt,
            job_uuid=job_uuid,
        )
        return self._map_admission_result(result)

    @recovery_fence.admission()
    def retry_failed_job_admission(
        self,
        *,
        job_id: int,
        owner_user_id: str,
        expected_uuid: str,
        domain: str,
        queue: str,
        job_type: str,
        expected_payload: dict[str, Any],
        idempotency_key: str | None,
        embeddings_dlq_failure: EmbeddingsDLQRecovery | None = None,
    ) -> dict[str, Any]:
        """Admit an explicit retry of an exactly matched failed Job, even exhausted.

        Call from an unfinished VN receipt, an exact failed producer dispatch or
        an Embeddings worker redeeming a verified admin DLQ receipt. Ordinary
        worker redelivery has no authority to reopen terminal stage failures.
        Readmission preserves identity and immutable controls and renews the
        bounded attempt budget. Concurrent queued/processing calls replay
        without consuming quota or emitting another event.
        Rejections, cancellations and bookkeeping errors make no transition.

        Raises:
            BadRequestError: Invalid identity/payload or facade admission policy;
                remains compatible with callers catching ValueError.
        """
        if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
            raise BadRequestError("Jobs retry requires a positive job ID")
        if embeddings_dlq_failure is not None:
            if ((domain, job_type) != ("embeddings", "embeddings_pipeline")
                or not embeddings_dlq_failure.error or not embeddings_dlq_failure.next_token):
                raise BadRequestError("Invalid embeddings DLQ admission")
        elif not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise BadRequestError("Jobs retry identity must be nonempty")
        for value in (owner_user_id, expected_uuid, domain, queue, job_type):
            if not isinstance(value, str) or not value.strip():
                raise BadRequestError("Jobs retry identity must be nonempty")
        if not isinstance(expected_payload, dict):
            raise BadRequestError("Jobs retry payload must be an object")
        if (domain, job_type) not in {("vn_assets", "vn_asset_enqueue_batch"), ("embeddings", "embeddings_pipeline")}:
            raise BadRequestError("Jobs explicit retry requires a VN receipt parent or embeddings pipeline root")
        if domain == "vn_assets" and (
            set(expected_payload) != {"pack_id", "batch_id", "user_id"}
            or any(type(value) is not int or value <= 0 for value in expected_payload.values())
            or str(expected_payload["user_id"]) != owner_user_id
        ):
            raise BadRequestError("Jobs retry requires an exact owned VN parent payload")
        command = CreateJobCommand(
            domain=domain, queue=queue, job_type=job_type, owner_user_id=owner_user_id,
            payload=expected_payload, idempotency_key=idempotency_key,
        )

        def check_policy() -> None:
            """Reuse facade admission policy without rewriting immutable payload."""
            if queue not in self._get_allowed_queues(domain):
                raise BadRequestError("Jobs retry queue is not allowed")
            allowed_types = []
            for variable in ("JOBS_ALLOWED_JOB_TYPES", f"JOBS_ALLOWED_JOB_TYPES_{domain.upper()}"):
                allowed_types.extend(value.strip() for value in os.getenv(variable, "").split(",") if value.strip())
            if allowed_types and job_type not in allowed_types:
                raise BadRequestError("Jobs retry type is not allowed")
            if owner_user_id and _fair_share_enabled():
                scheduler = _get_fair_share()
                if not scheduler.can_submit(owner_user_id, self._count_active_jobs_for_user(owner_user_id)):
                    raise BadRequestError("Jobs retry exceeds fair-share concurrency")

        conn = self._connect()
        try:
            result = _retry_failed_job_admission(
                conn, backend=self.backend, cursor_factory=self._pg_cursor, command=command,
                job_id=job_id, expected_uuid=expected_uuid, now=self._clock.now_utc(),
                max_queued_quota=self._quota_get("JOBS_QUOTA_MAX_QUEUED", domain, owner_user_id),
                submits_per_minute_quota=self._quota_get("JOBS_QUOTA_SUBMITS_PER_MIN", domain, owner_user_id),
                counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                decode_payload=self._maybe_decrypt_json, check_policy=check_policy,
                embeddings_dlq_failure=embeddings_dlq_failure,
            )
            return self._map_admission_result(result)
        finally:
            conn.close()

    def find_job_by_identity(
        self,
        command: FindJobByIdentityCommand,
    ) -> JobIdentityLookupResult:
        """Read one exact active/archive identity without creating work."""

        delivery_id = _require_canonical_admin_webhook_identity(
            domain=command.domain,
            queue=command.queue,
            job_type=command.job_type,
            payload=command.expected_payload,
        )
        if command.idempotency_key != canonical_admin_webhook_idempotency_key(
            delivery_id
        ):
            raise ValueError("canonical admin webhook idempotency key is invalid")
        conn = self._connect()
        try:
            if self.backend == "postgres":
                return _postgres_find_job_by_identity(
                    conn,
                    self._pg_cursor,
                    command=command,
                )
            return _sqlite_find_job_by_identity(conn, command=command)
        finally:
            conn.close()

    def ensure_lease_horizon(
        self,
        command: EnsureLeaseHorizonCommand,
    ) -> LeaseHorizonResult:
        """Ensure an exact processing lease horizon within the configured cap."""

        _require_canonical_admin_webhook_identity(
            domain=command.domain,
            queue=command.queue,
            job_type=command.job_type,
            payload=command.expected_payload,
        )
        max_seconds = max(
            1,
            jobs_lease_max_seconds(),
        )
        capped_command = replace(
            command,
            minimum_seconds=min(command.minimum_seconds, max_seconds),
        )
        conn = self._connect()
        try:
            if self.backend == "postgres":
                return _postgres_ensure_lease_horizon(
                    conn,
                    self._pg_cursor,
                    command=capped_command,
                )
            return _sqlite_ensure_lease_horizon(conn, command=capped_command)
        finally:
            conn.close()

    def _emit_workflow_effect_side_effects(
        self,
        effect: WorkflowEffect,
        receipt: WorkflowReceipt,
        job_facts: tuple[tuple[str, Any], ...],
        outbox_enabled: bool,
    ) -> None:
        """Best-effort postcommit observers from immutable UUID-bound facts."""
        from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import effect_event_type

        from .operations.workflow_contracts import WorkflowAction

        job = dict(job_facts)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            if effect.action is WorkflowAction.COMPLETE:
                increment_completed(job)
            elif receipt.resulting_status in {"failed", "quarantined"}:
                increment_failures(job, reason="terminal")
            elif effect.action is WorkflowAction.RETRY:
                increment_retries(job)
            elif effect.action is WorkflowAction.CANCEL:
                increment_cancelled(job)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._assert_invariants(job)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(domain=job["domain"], queue=job["queue"], job_type=job["job_type"])
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            attrs = {"kind": effect.action.value, "origin": "workflow"}
            if effect.reason_code is not None:
                attrs["reason_code"] = effect.reason_code
            if outbox_enabled:
                submit_job_audit_event(effect_event_type(receipt), job=job, attrs=attrs)
            else:
                emit_job_event(effect_event_type(receipt), job=job, attrs=attrs)

    def apply_prepared_disposition(
        self,
        command: ApplyPreparedDispositionCommand,
    ) -> PreparedDispositionResult:
        """Apply one exact prepared transition and observe it once post-commit."""

        if command.disposition.kind in (PreparedDispositionKind.RETRY, PreparedDispositionKind.DEFER):
            with recovery_fence.admission():
                return self._apply_prepared_disposition(command)
        return self._apply_prepared_disposition(command)

    def _apply_prepared_disposition(
        self, command: ApplyPreparedDispositionCommand,
    ) -> PreparedDispositionResult:
        delivery_id = _require_canonical_admin_webhook_identity(
            domain=command.domain,
            queue=command.queue,
            job_type=command.job_type,
            payload=command.expected_payload,
        )
        if command.disposition.delivery_id != delivery_id:
            raise ValueError("canonical admin webhook disposition delivery_id is invalid")
        counters_enabled = JobManager._is_truthy(
            os.getenv("JOBS_COUNTERS_ENABLED", "")
        )
        outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
        conn = self._connect()
        try:
            if self.backend == "postgres":
                result = _postgres_apply_prepared_disposition(
                    conn,
                    self._pg_cursor,
                    command=command,
                    counters_enabled=counters_enabled,
                    outbox_enabled=outbox_enabled,
                )
            else:
                result = _sqlite_apply_prepared_disposition(
                    conn,
                    command=command,
                    counters_enabled=counters_enabled,
                    outbox_enabled=outbox_enabled,
                )
        finally:
            conn.close()

        if result.outcome is not OperationOutcome.APPLIED or result.already_applied:
            return result

        job = self.get_job(command.job_id)
        if job is None:
            return result
        disposition = command.disposition
        if disposition.kind is PreparedDispositionKind.COMPLETE:
            event_type = "job.completed"
        elif disposition.kind is PreparedDispositionKind.RETRY:
            event_type = (
                "job.quarantined"
                if result.state == "quarantined"
                else "job.retry_scheduled"
            )
        elif disposition.kind is PreparedDispositionKind.FAIL:
            event_type = "job.failed"
        elif disposition.kind is PreparedDispositionKind.CANCEL:
            event_type = "job.cancelled"
        else:
            event_type = "job.deferred"
        attrs = {
            "kind": disposition.kind.value,
            "origin": disposition.origin.value,
        }
        if disposition.reason_code is not None:
            attrs["reason_code"] = disposition.reason_code

        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            if disposition.kind is PreparedDispositionKind.COMPLETE:
                increment_completed(job)
            elif (
                disposition.kind is PreparedDispositionKind.RETRY
                and result.state == "queued"
            ):
                increment_retries(job)
            elif disposition.kind is PreparedDispositionKind.FAIL:
                increment_failures(job, reason="terminal")
            elif disposition.kind is PreparedDispositionKind.CANCEL:
                increment_cancelled(job)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._assert_invariants(job)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(
                domain=command.domain,
                queue=command.queue,
                job_type=command.job_type,
            )
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            if outbox_enabled:
                submit_job_audit_event(event_type, job=job, attrs=attrs)
            else:
                emit_job_event(event_type, job=job, attrs=attrs)
        return result

    def _dependency_path_exists_in_transaction(
        self,
        executor: Any,
        start_uuid: str,
        target_uuid: str,
    ) -> bool:
        """Check graph reachability using the caller's locked transaction."""

        if self.backend == "postgres":
            query = (
                "WITH RECURSIVE dependency_path(job_uuid) AS ("
                "SELECT depends_on_job_uuid FROM job_dependencies "
                "WHERE job_uuid = %s UNION "
                "SELECT edge.depends_on_job_uuid FROM job_dependencies AS edge "
                "JOIN dependency_path AS path ON edge.job_uuid = path.job_uuid"
                ") SELECT 1 FROM dependency_path WHERE job_uuid = %s LIMIT 1"
            )
        else:
            query = (
                "WITH RECURSIVE dependency_path(job_uuid) AS ("
                "SELECT depends_on_job_uuid FROM job_dependencies "
                "WHERE job_uuid = ? UNION "
                "SELECT edge.depends_on_job_uuid FROM job_dependencies AS edge "
                "JOIN dependency_path AS path ON edge.job_uuid = path.job_uuid"
                ") SELECT 1 FROM dependency_path WHERE job_uuid = ? LIMIT 1"
            )
        cursor = executor.execute(query, (str(start_uuid), str(target_uuid)))
        return cursor.fetchone() is not None

    def add_job_dependency(self, job_uuid: str, depends_on_job_uuid: str) -> bool:
        if not job_uuid or not depends_on_job_uuid:
            raise ValueError("job_uuid and depends_on_job_uuid are required")  # noqa: TRY003
        if str(job_uuid) == str(depends_on_job_uuid):
            raise ValueError("Job cannot depend on itself")  # noqa: TRY003
        job = self.get_job_by_uuid(str(job_uuid))
        dep = self.get_job_by_uuid(str(depends_on_job_uuid))
        if not job or not dep:
            raise ValueError("Both jobs must exist to create dependency")  # noqa: TRY003
        if str(job.get("domain")) != str(dep.get("domain")):
            raise ValueError("Dependencies must share domain")  # noqa: TRY003
        if str(job.get("owner_user_id")) != str(dep.get("owner_user_id")):
            raise ValueError("Dependencies must share owner_user_id")  # noqa: TRY003

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (self._pg_advisory_key("dependency-graph"),),
                    )
                    if self._dependency_path_exists_in_transaction(
                        cur,
                        str(depends_on_job_uuid),
                        str(job_uuid),
                    ):
                        raise ValueError(
                            "Dependency would create a cycle"
                        )  # noqa: TRY003
                    cur.execute(
                        (
                            "WITH locked_jobs AS ("
                            "SELECT child.uuid AS job_uuid, "
                            "dependency.uuid AS depends_on_job_uuid, "
                            "CASE WHEN dependency.status IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN dependency.status END AS terminal_status, "
                            "CASE WHEN dependency.status IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN dependency.cancellation_reason END AS cancellation_reason "
                            "FROM jobs AS child CROSS JOIN jobs AS dependency "
                            "WHERE child.uuid = %s AND dependency.uuid = %s "
                            "AND child.status = 'queued' "
                            "AND child.domain = dependency.domain "
                            "AND child.owner_user_id IS NOT DISTINCT FROM "
                            "dependency.owner_user_id "
                            "FOR UPDATE OF child, dependency) "
                            "INSERT INTO job_dependencies "
                            "(job_uuid, depends_on_job_uuid, "
                            "depends_on_terminal_status, "
                            "depends_on_cancellation_reason) "
                            "SELECT job_uuid, depends_on_job_uuid, terminal_status, "
                            "cancellation_reason FROM locked_jobs "
                            "ON CONFLICT (job_uuid, depends_on_job_uuid) DO NOTHING"
                        ),
                        (str(job_uuid), str(depends_on_job_uuid)),
                    )
                    return cur.rowcount > 0
            else:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if self._dependency_path_exists_in_transaction(
                        conn,
                        str(depends_on_job_uuid),
                        str(job_uuid),
                    ):
                        raise ValueError(
                            "Dependency would create a cycle"
                        )  # noqa: TRY003
                    cur = conn.execute(
                        (
                            "INSERT OR IGNORE INTO job_dependencies "
                            "(job_uuid, depends_on_job_uuid, "
                            "depends_on_terminal_status, "
                            "depends_on_cancellation_reason) "
                            "SELECT child.uuid, dependency.uuid, "
                            "CASE WHEN dependency.status IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN dependency.status END, "
                            "CASE WHEN dependency.status IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN dependency.cancellation_reason END "
                            "FROM jobs AS child CROSS JOIN jobs AS dependency "
                            "WHERE child.uuid = ? AND dependency.uuid = ? "
                            "AND child.status = 'queued' "
                            "AND child.domain = dependency.domain "
                            "AND child.owner_user_id IS dependency.owner_user_id"
                        ),
                        (str(job_uuid), str(depends_on_job_uuid)),
                    )
                    return (cur.rowcount or 0) > 0
        finally:
            conn.close()

    def _cancel_dependent_jobs(self, job_uuid: str | None, *, reason: str) -> None:
        if not job_uuid:
            return
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        (
                            "SELECT j.id, j.uuid, j.domain, j.job_type FROM job_dependencies jd "
                            "JOIN jobs j ON j.uuid = jd.job_uuid "
                            "WHERE jd.depends_on_job_uuid = %s AND j.status IN ('queued','processing')"
                        ),
                        (str(job_uuid),),
                    )
                    dependents = [dict(row) for row in (cur.fetchall() or [])]
            else:
                with conn:
                    rows = conn.execute(
                        (
                            "SELECT j.id, j.uuid, j.domain, j.job_type FROM job_dependencies jd "
                            "JOIN jobs j ON j.uuid = jd.job_uuid "
                            "WHERE jd.depends_on_job_uuid = ? AND j.status IN ('queued','processing')"
                        ),
                        (str(job_uuid),),
                    ).fetchall()
                    dependents = [dict(row) for row in rows]
        finally:
            conn.close()
        for dependent in dependents:
            try:
                self.cancel_job(
                    int(dependent["id"]),
                    reason=reason,
                    expected_uuid=str(dependent["uuid"]),
                    expected_domain=str(dependent["domain"]),
                    expected_job_type=str(dependent["job_type"]),
                )
            except _JOB_NONCRITICAL_EXCEPTIONS:
                continue

    def _reconcile_terminal_dependents(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        conn: Any | None = None,
    ) -> int:
        """Cancel one bounded batch of jobs blocked by terminal dependencies."""

        batch_size = JobManager._expired_recovery_batch_size()
        owns_conn = conn is None
        if owns_conn:
            conn = self._connect()
        try:
            if self.backend == "postgres":
                where = [
                    "child.status IN ('queued','processing')",
                    "COALESCE(dependency.status, jd.depends_on_terminal_status, 'missing') "
                    "IN ('failed','cancelled','quarantined','missing')",
                ]
                params: list[Any] = []
                if domain is not None:
                    where.append("child.domain = %s")
                    params.append(domain)
                if queue is not None:
                    where.append("child.queue = %s")
                    params.append(queue)
                if owner_user_id is not None:
                    where.append("child.owner_user_id = %s")
                    params.append(owner_user_id)
                if job_type is not None:
                    where.append("child.job_type = %s")
                    params.append(job_type)
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    cur.execute(
                        (
                            "SELECT child.id, child.uuid, child.domain, child.job_type, "
                            "MAX(CASE WHEN COALESCE(dependency.status, "
                            "jd.depends_on_terminal_status, 'missing') "
                            "IN ('failed','quarantined','missing') "
                            "OR (COALESCE(dependency.status, jd.depends_on_terminal_status) = 'cancelled' "
                            "AND COALESCE(dependency.cancellation_reason, "
                            "jd.depends_on_cancellation_reason) = 'dependency_failed') "
                            "THEN 1 ELSE 0 END) AS dependency_failed "
                            "FROM job_dependencies jd "
                            "JOIN jobs child ON child.uuid = jd.job_uuid "
                            "LEFT JOIN jobs dependency ON dependency.uuid = jd.depends_on_job_uuid "
                            f"WHERE {' AND '.join(where)} "  # nosec B608
                            "GROUP BY child.id, child.uuid, child.domain, child.job_type "
                            "ORDER BY child.id ASC LIMIT %s"
                        ),
                        (*params, batch_size),
                    )
                    candidates = [dict(row) for row in (cur.fetchall() or [])]
            else:
                where = [
                    "child.status IN ('queued','processing')",
                    "COALESCE(dependency.status, jd.depends_on_terminal_status, 'missing') "
                    "IN ('failed','cancelled','quarantined','missing')",
                ]
                params = []
                if domain is not None:
                    where.append("child.domain = ?")
                    params.append(domain)
                if queue is not None:
                    where.append("child.queue = ?")
                    params.append(queue)
                if owner_user_id is not None:
                    where.append("child.owner_user_id = ?")
                    params.append(owner_user_id)
                if job_type is not None:
                    where.append("child.job_type = ?")
                    params.append(job_type)
                candidates = [
                    dict(row)
                    for row in conn.execute(
                        (
                            "SELECT child.id, child.uuid, child.domain, child.job_type, "
                            "MAX(CASE WHEN COALESCE(dependency.status, "
                            "jd.depends_on_terminal_status, 'missing') "
                            "IN ('failed','quarantined','missing') "
                            "OR (COALESCE(dependency.status, jd.depends_on_terminal_status) = 'cancelled' "
                            "AND COALESCE(dependency.cancellation_reason, "
                            "jd.depends_on_cancellation_reason) = 'dependency_failed') "
                            "THEN 1 ELSE 0 END) AS dependency_failed "
                            "FROM job_dependencies jd "
                            "JOIN jobs child ON child.uuid = jd.job_uuid "
                            "LEFT JOIN jobs dependency ON dependency.uuid = jd.depends_on_job_uuid "
                            f"WHERE {' AND '.join(where)} "  # nosec B608
                            "GROUP BY child.id, child.uuid, child.domain, child.job_type "
                            "ORDER BY child.id ASC LIMIT ?"
                        ),
                        (*params, batch_size),
                    ).fetchall()
                ]
        finally:
            if owns_conn:
                conn.close()

        reconciled = 0
        for candidate in candidates:
            reason = (
                "dependency_failed"
                if int(candidate.get("dependency_failed") or 0)
                else "dependency_cancelled"
            )
            try:
                cancelled = self.cancel_job(
                    int(candidate["id"]),
                    reason=reason,
                    expected_uuid=str(candidate["uuid"]),
                    expected_domain=str(candidate["domain"]),
                    expected_job_type=str(candidate["job_type"]),
                    cascade_dependents=False,
                )
            except _JOB_NONCRITICAL_EXCEPTIONS:
                continue
            if cancelled:
                reconciled += 1
        return reconciled

    def get_job(
        self, job_id: int, *, owner_user_id: str | None = None
    ) -> dict[str, Any] | None:
        """Fetch a job by numeric id.

        Returns None if not found. JSON payload/result are normalized to dicts
        for SQLite; Postgres returns native JSON via the driver.

        ``owner_user_id`` scopes the lookup to a single owner and is how
        request-handling code must call this. Omitting it returns the job
        regardless of owner, which is correct only for workers and schedulers
        that process other users' jobs by design. A blank owner is rejected
        rather than silently widening the query -- callers that cannot
        establish an owner must not reach a scoped read.
        """
        owner: str | None = None
        if owner_user_id is not None:
            owner = str(owner_user_id).strip()
            if not owner:
                raise ValueError(
                    "owner_user_id must be a non-empty string when scoping get_job"
                )
        # Read-only helper; no completion_token semantics apply
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    if owner is None:
                        cur.execute("SELECT * FROM jobs WHERE id = %s", (int(job_id),))
                    else:
                        cur.execute(
                            "SELECT * FROM jobs WHERE id = %s AND owner_user_id = %s",
                            (int(job_id), owner),
                        )
                    row = cur.fetchone()
                if not row:
                    return None
                d = dict(row)
                try:
                    d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                    d["result"] = self._maybe_decrypt_json(d.get("result"))
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    pass
                return d
            else:
                if owner is None:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE id = ?", (job_id,)
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE id = ? AND owner_user_id = ?",
                        (job_id, owner),
                    ).fetchone()
                if not row:
                    return None
                d = dict(row)
                try:
                    if isinstance(d.get("payload"), str):
                        d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
                    if isinstance(d.get("result"), str):
                        d["result"] = json.loads(d["result"]) if d["result"] else None
                    d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                    d["result"] = self._maybe_decrypt_json(d.get("result"))
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    pass
                return d
        finally:
            conn.close()

    def has_live_processing_lease(self, job_id: int, *, owner_user_id: str) -> bool:
        """Read whether an owned Job has a live, uncancelled processing lease.

        Jobs owns the clock and lease interpretation. This point-in-time read
        does not renew, reconcile or requeue anything; expired processing rows
        remain for normal Jobs maintenance; missing, terminal, cancel-requested or
        malformed/unheld leases return False. Invalid identity raises BadRequestError (ValueError).
        """
        if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
            raise BadRequestError("Jobs lease health requires a positive job ID")
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise BadRequestError("Jobs lease health requires an owner")
        row = self.get_job(job_id, owner_user_id=owner_user_id)
        if (
            row is None or row.get("status") != "processing"
            or row.get("cancel_requested_at") is not None
            or not row.get("worker_id") or not row.get("lease_id")
        ):
            return False
        deadline = _as_utc_datetime(row.get("leased_until"))
        now = _as_utc_datetime(self._clock.now_utc())
        return deadline is not None and now is not None and deadline > now

    def get_job_by_uuid(self, job_uuid: str) -> dict[str, Any] | None:
        """Fetch a job by UUID string.

        Returns None if not found. JSON payload/result are normalized to dicts
        for SQLite; Postgres returns native JSON via the driver.
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute("SELECT * FROM jobs WHERE uuid = %s", (str(job_uuid),))
                    row = cur.fetchone()
                if not row:
                    return None
                d = dict(row)
                try:
                    d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                    d["result"] = self._maybe_decrypt_json(d.get("result"))
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    pass
                return d
            else:
                row = conn.execute("SELECT * FROM jobs WHERE uuid = ?", (str(job_uuid),)).fetchone()
                if not row:
                    return None
                d = dict(row)
                try:
                    if isinstance(d.get("payload"), str):
                        d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
                    if isinstance(d.get("result"), str):
                        d["result"] = json.loads(d["result"]) if d["result"] else None
                    d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                    d["result"] = self._maybe_decrypt_json(d.get("result"))
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    pass
                return d
        finally:
            conn.close()

    def get_job_or_archived_by_uuid(
        self,
        job_uuid: str,
        *,
        domain: str | None = None,
        owner_user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch exactly one scoped Job by UUID across active/archive storage.

        The backend performs one union query so a concurrent transactional
        archive move cannot create a false missing result. Duplicate authority
        across the two stores fails closed.
        """

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    job = _postgres_get_job_or_archived_by_uuid(
                        cur,
                        job_uuid,
                        domain=domain,
                        owner_user_id=owner_user_id,
                    )
            else:
                job = _sqlite_get_job_or_archived_by_uuid(
                    conn,
                    job_uuid,
                    domain=domain,
                    owner_user_id=owner_user_id,
                )
            if job is None:
                return None
            if job.get("archived"):
                return self._normalize_archived_job_row(job)
            normalized = self._normalize_active_job_row(job)
            normalized["archived"] = False
            return normalized
        finally:
            conn.close()

    def get_keyed_job_activity(
        self, *, domain: str, job_type: str, owner_user_id: str, idempotency_key: str,
    ) -> tuple[bool, datetime | str | None]:
        """Return nonterminal presence and latest creation across queues and archive storage.

        Legacy producers can reuse a key in several queues after reconfiguration.
        This summary neither selects a replay target nor decodes its payload.
        """
        query = """
            SELECT MAX(created_at) AS latest,
                   MAX(CASE WHEN status IN ('completed', 'failed', 'cancelled', 'quarantined')
                            THEN 0 ELSE 1 END) AS active
            FROM (
                SELECT status, created_at FROM jobs
                WHERE domain=? AND job_type=? AND owner_user_id=? AND idempotency_key=?
                UNION ALL
                SELECT status, created_at FROM jobs_archive
                WHERE domain=? AND job_type=? AND owner_user_id=? AND idempotency_key=?
            ) AS history
        """
        params = (domain, job_type, owner_user_id, idempotency_key) * 2
        with contextlib.closing(self._connect()) as conn:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(query.replace("?", "%s"), params)
                    row = cur.fetchone()
            else:
                row = conn.execute(query, params).fetchone()
        return bool(row["active"]), row["latest"]

    def get_job_or_archived_by_idempotency_key(
        self,
        *,
        idempotency_key: str,
        domain: str,
        queue: str | None,
        job_type: str,
        owner_user_id: str | None,
    ) -> dict[str, Any] | None:
        """Fetch an exact owner or ownerless receipt, across queues when queue is None."""

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    job = _postgres_get_job_or_archived_by_idempotency_key(
                        cur,
                        idempotency_key=idempotency_key,
                        domain=domain,
                        queue=queue,
                        job_type=job_type,
                        owner_user_id=owner_user_id,
                    )
            else:
                job = _sqlite_get_job_or_archived_by_idempotency_key(
                    conn,
                    idempotency_key=idempotency_key,
                    domain=domain,
                    queue=queue,
                    job_type=job_type,
                    owner_user_id=owner_user_id,
                )
            if job is None:
                return None
            if job.get("archived"):
                return self._normalize_archived_job_row(job)
            normalized = self._normalize_active_job_row(job)
            normalized["archived"] = False
            return normalized
        finally:
            conn.close()

    def patch_terminal_operation_result(
        self,
        command: TerminalOperationResultPatchCommand,
    ) -> TerminalOperationResultPatchOutcome:
        """Replace one exact terminal operation result across active/archive storage."""

        try:
            replacement_json = json.dumps(
                command.replacement_result,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Terminal operation result must be JSON-serializable"
            ) from exc
        max_bytes = int(
            os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576"
        )
        result_bytes = len(replacement_json.encode("utf-8"))
        if result_bytes > max_bytes:
            raise ValueError(
                f"Terminal operation result too large: {result_bytes} bytes > limit {max_bytes}"
            )
        stored_replacement = self._maybe_encrypt_json(
            command.replacement_result,
            command.domain,
        )
        if not isinstance(stored_replacement, dict):
            raise ValueError("Terminal operation result must be an object")

        def decode_result(raw_result: Any, compressed_result: Any) -> Any:
            parsed = self._parse_json_value(raw_result)
            if parsed is None and compressed_result is not None:
                parsed = self._decode_archive_blob(compressed_result)
            if parsed is None:
                parsed = {}
            return self._maybe_decrypt_json(
                parsed,
                fail_on_error=True,
                field_name="terminal operation result",
            )

        conn = self._connect()
        try:
            if self.backend == "postgres":
                return _postgres_patch_terminal_operation_result(
                    conn,
                    self._pg_cursor,
                    command=command,
                    stored_replacement=stored_replacement,
                    decode_result=decode_result,
                )
            return _sqlite_patch_terminal_operation_result(
                conn,
                command=command,
                stored_replacement=stored_replacement,
                decode_result=decode_result,
            )
        finally:
            conn.close()

    def _serialize_replacement_payload(
        self,
        payload: dict[str, Any],
        *,
        domain: str,
        queue: str,
        job_type: str,
    ) -> str:
        """Apply Jobs payload policy and serialize one replacement value."""

        if not isinstance(payload, dict):
            raise ValueError("Job payload must be an object")  # noqa: TRY003

        cleaned, found, where = self._scan_and_redact_secrets(payload)
        if found and JobManager._is_truthy(os.getenv("JOBS_SECRET_REJECT", "")):
            raise ValueError(  # noqa: TRY003
                "Payload appears to contain secrets at: "
                f"{where[:3]}{'...' if len(where) > 3 else ''}"
            )
        selected = cleaned if found else payload
        stored = self._maybe_encrypt_json(selected, domain)
        serialized = json.dumps(stored)
        payload_bytes = len(serialized.encode("utf-8"))
        max_bytes = int(
            os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576"
        )
        if payload_bytes <= max_bytes:
            return serialized
        if not JobManager._is_truthy(os.getenv("JOBS_JSON_TRUNCATE", "")):
            raise ValueError(  # noqa: TRY003
                f"Payload too large: {payload_bytes} bytes > limit {max_bytes}"
            )
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            increment_json_truncated(
                {"domain": domain, "queue": queue, "job_type": job_type},
                "payload",
            )
        return json.dumps({"_truncated": True, "len_bytes": payload_bytes})

    def _secured_prompt_archive_payload(
        self,
        payload_value: Any,
        *,
        queue: str,
    ) -> str | None:
        """Return a secret-free replacement for a legacy Prompt payload."""

        payload = self._parse_json_value(payload_value)
        payload = self._maybe_decrypt_json(
            payload,
            fail_on_error=True,
            field_name="payload",
        )
        if not isinstance(payload, dict):
            raise ValueError("Prompt Studio optimization payload must be an object")  # noqa: TRY003

        from tldw_Server_API.app.core.Prompt_Management.optimization_model_config import (
            strip_sensitive_durable_mapping,
        )

        secured = strip_sensitive_durable_mapping(payload)
        if secured == payload:
            return None
        return self._serialize_replacement_payload(
            secured,
            domain="prompt_studio",
            queue=queue,
            job_type="optimization",
        )

    @contextlib.contextmanager
    def _resource_pg_cursor(self, conn: Any, **kwargs: Any) -> Iterator[tuple[Any, ResourceMutation]]:
        """Keep lifecycle head and exact-row locks inside the caller's transaction."""
        with self._pg_cursor(conn) as cur, self._resource_mutation(cur, postgres=True, **kwargs) as mutation:
            yield cur, mutation

    def _resource_mutation(self, executor: Any, **kwargs: Any) -> contextlib.AbstractContextManager[ResourceMutation]:
        """Use Jobs' injected clock at the executing, locked lifecycle boundary."""
        return resource_mutation(executor, clock=self._clock.now_utc, **kwargs)

    def _preview_resource_mutation(self, conn: Any, **kwargs: Any) -> int:
        """Count what a mutation would change, on a fresh connection's one unlocked snapshot."""
        if self.backend == "postgres":
            from psycopg import IsolationLevel

            # Heads, Jobs and pointers are separate reads. Without locks they must still agree.
            conn.isolation_level = IsolationLevel.REPEATABLE_READ
            with self._resource_pg_cursor(conn, preview=True, **kwargs) as (_, mutation):
                return len(mutation.rows)
        conn.execute("BEGIN")
        with self._resource_mutation(conn, preview=True, **kwargs) as mutation:
            return len(mutation.rows)

    @contextlib.contextmanager
    def _resource_sqlite_transaction(self, conn: Any, **kwargs: Any) -> Iterator[ResourceMutation]:
        """Reserve SQLite's writer before discovering resource mutation targets."""
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            with self._resource_mutation(conn, **kwargs) as mutation:
                yield mutation

    @contextlib.contextmanager
    def _vector_store(self) -> Iterator[ResourceAdmissionStore]:
        """Run a short Jobs operation in the caller's current RLS scope."""
        with contextlib.closing(self._connect()) as conn:
            if self.backend == "postgres":
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    yield ResourceAdmissionStore(cur, postgres=True)
            else:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    yield ResourceAdmissionStore(conn)

    def register_vector_worker(self, *, worker_id: str, queue: str, deployment_id: str, version: int = 1) -> None:
        """Refresh the preflighted worker's short-lived capability."""
        from .operations.vector_capabilities import register_vector_worker

        with self._vector_store() as store:
            register_vector_worker(store, worker_id=worker_id, queue=queue, deployment_id=deployment_id, version=version)

    def withdraw_vector_worker(self, *, worker_id: str, queue: str) -> None:
        """Withdraw this instance's capability on shutdown."""
        from .operations.vector_capabilities import withdraw_vector_worker

        with self._vector_store() as store:
            withdraw_vector_worker(store, worker_id=worker_id, queue=queue)

    def vector_worker_available(self, *, queue: str, deployment_id: str) -> bool:
        """Check deployment compatibility at database time."""
        from .operations.vector_capabilities import vector_worker_available

        with self._vector_store() as store:
            return vector_worker_available(store, queue=queue, deployment_id=deployment_id)

    def find_vector_replay(
        self, *, owner_user_id: str, workspace_id: str, source_id: str, offer_revision: str
    ) -> dict[str, Any] | None:
        """Resolve a retained vector command without admission, routing or quota checks."""
        from .operations.workspace_vector import find_vector_replay

        with self._vector_store() as store:
            return find_vector_replay(
                store, owner_user_id=owner_user_id, workspace_id=workspace_id, source_id=source_id,
                offer_revision=offer_revision, now=self._clock.now_utc(),
            )

    def read_vector_attempts(
        self, *, owner_user_id: str, workspace_id: str, source_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Read current receipts without scanning job history."""
        from .operations.workspace_vector import read_vector_attempts

        with self._vector_store() as store:
            return read_vector_attempts(
                store, owner_user_id=owner_user_id, workspace_id=workspace_id, source_ids=source_ids
            )

    def mark_vector_removed(self, *, owner_user_id: str, workspace_id: str, source_id: str, job_uuid: str) -> bool:
        """Start retention only for the specified removed source and attempt."""
        from .operations.workspace_vector import mark_vector_removed

        with self._vector_store() as store:
            return mark_vector_removed(
                store, owner_user_id=owner_user_id, workspace_id=workspace_id, source_id=source_id, job_uuid=job_uuid
            )

    def prune_vector_attempts(self) -> int:
        """Prune only expired receipts for explicitly removed sources."""
        from .operations.workspace_vector import prune_vector_attempts

        with self._vector_store() as store:
            return prune_vector_attempts(store)

    def acquire_vector_job(
        self, *, worker_id: str, queue: str, deployment_id: str, lease_seconds: int = 60
    ) -> dict[str, Any] | None:
        """Claim only a reserved route, checking capability inside the claim transaction."""
        if not vector.is_vector_queue(queue) or not self._is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
            return None
        return self.acquire_next_job(
            domain=vector.DOMAIN, queue=queue, job_type=vector.JOB_TYPE, worker_id=worker_id,
            lease_seconds=lease_seconds, _vector_deployment_id=deployment_id,
        )

    def acquire_vector_reconciliation(
        self, *, worker_id: str, queue: str, deployment_id: str, lease_seconds: int = 60
    ) -> dict[str, Any] | None:
        """Recover an expired post-dispatch attempt for reconciliation only."""
        from .operations.vector_recovery import acquire_vector_reconciliation

        acquired: dict[str, Any] | None = None
        poller = current_poller_claims.get()
        if poller is not None:
            poller.begin()
        try:
            # Shutdown waits for this lease too, so none may start once the gate has closed.
            if not JobManager._ACQUIRE_GATE_ENABLED:
                acquired = acquire_vector_reconciliation(
                    self, worker_id=worker_id, queue=queue, deployment_id=deployment_id, lease_seconds=lease_seconds
                )
            return acquired
        finally:
            if poller is not None:
                poller.finish(self, worker_id, acquired)

    def mark_vector_dispatched(self, attempt: ResourceAttempt) -> bool:
        """Record provider dispatch once, before crossing the provider boundary."""
        return advance_vector_attempt(self, attempt, "dispatched")

    def begin_vector_publication(self, attempt: ResourceAttempt) -> bool:
        """Race cancellation under the same head and live Job locks."""
        return advance_vector_attempt(self, attempt, "publishing")

    def settle_vector_attempt(self, attempt: ResourceAttempt, *, published: bool) -> bool:
        """Close a publication or reconciliation against the exact lease."""
        return advance_vector_attempt(self, attempt, "completed" if published else "failed")

    def validate_resource_attempt(self, attempt: ResourceAttempt) -> bool:
        """Read exact live Jobs authority, not a cross-store cancellation promise."""
        if not isinstance(attempt, ResourceAttempt):
            return False
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with (
                    conn,
                    self._resource_pg_cursor(
                        conn, where="id=%s AND uuid=%s", params=(attempt.job_id, attempt.job_uuid), read_only=True
                    ) as (_, mutation),
                ):
                    return self._resource_attempt_matches(mutation, attempt)
            with self._resource_sqlite_transaction(
                conn, where="id=? AND uuid=?", params=(attempt.job_id, attempt.job_uuid), read_only=True
            ) as mutation:
                return self._resource_attempt_matches(mutation, attempt)
        except (ValueError, RuntimeError, KeyError, TypeError):
            return False
        finally:
            conn.close()

    @staticmethod
    def _resource_attempt_matches(mutation: ResourceMutation, attempt: ResourceAttempt) -> bool:
        """Compare the immutable binding as well as the current acquired lease."""
        row = mutation.rows.get(attempt.job_id)
        return bool(
            row
            and row["status"] == "processing"
            and mutation.bound.get(attempt.job_id) == attempt.binding.scope
            and row["resource_authority_uuid"] == attempt.binding.authority_uuid
            and row["resource_generation"] == attempt.binding.generation
            and mutation.worker_allowed(attempt.job_id, attempt.worker_id, attempt.lease_id, attempt.job_uuid)
        )

    def _validate_resource_payload_replacement(self, row: dict[str, Any], payload: Any) -> Any:
        """Return an equal decrypted contract, leaving opted-out payloads unchanged."""
        from tldw_Server_API.app.core.claims_cluster_rebuild_contract import validate_cluster_rebuild_payload

        from .operations.resource import resource_scope_for
        from .resource_contracts import canonical_settings_json, settings_fingerprint

        try:
            scope = resource_scope_for(row)
            if scope is None:
                return payload
            if scope.resource == vector.RESOURCE:
                raise ValueError("resource_payload_conflict")
            old_payload = row.get("payload")
            if old_payload is None and row.get("payload_compressed") is not None:
                old_payload = self._decode_archive_blob(row["payload_compressed"])

            def validated(value: Any) -> dict[str, Any]:
                """Decode encryption before neutral contract validation."""
                return validate_cluster_rebuild_payload(
                    self._maybe_decrypt_json(
                        self._parse_json_value(value),
                        fail_on_error=True,
                        field_name="payload",
                    )
                )

            old, new = validated(old_payload), validated(payload)
            if (
                row.get("payload_compressed") is not None
                and validated(self._decode_archive_blob(row["payload_compressed"])) != old
            ):
                raise ValueError("resource_payload_conflict")
            settings = {key: value for key, value in old.items() if key != "owner_user_id"}
            if settings["method"] == "exact":
                settings.pop("similarity_threshold")
            if (
                old != new
                or old["owner_user_id"] != scope.owner_user_id
                or canonical_settings_json(settings) != row["resource_settings_json"]
                or settings_fingerprint(settings) != row["resource_settings_fingerprint"]
            ):
                raise ValueError("resource_payload_conflict")
            return new
        except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
            raise ValueError("resource_payload_conflict") from exc

    def replace_job_payload(
        self,
        job_id: int,
        *,
        payload: dict[str, Any],
        expected_uuid: str | None = None,
        expected_domain: str | None = None,
        expected_worker_id: str | None = None,
        expected_lease_id: str | None = None,
        expected_payload: dict[str, Any] | None = None,
    ) -> bool:
        """Atomically replace one guarded live Jobs payload."""
        if not isinstance(payload, dict):
            raise ValueError("Job payload must be an object")  # noqa: TRY003

        conn = self._connect()
        try:
            if self.backend == "postgres":
                clauses = ["id = %s"]
                guards: list[Any] = [int(job_id)]
                if expected_uuid is not None:
                    clauses.append("uuid = %s")
                    guards.append(str(expected_uuid))
                if expected_domain is not None:
                    clauses.append("domain = %s")
                    guards.append(str(expected_domain))
                if expected_worker_id is not None:
                    clauses.append("worker_id = %s")
                    guards.append(expected_worker_id)
                if expected_lease_id is not None:
                    clauses.append("lease_id = %s")
                    guards.append(expected_lease_id)
                if expected_worker_id is not None or expected_lease_id is not None:
                    clauses.append("status = 'processing'")
                where_sql = " AND ".join(clauses)
                with conn:
                    with self._resource_pg_cursor(
                        conn, where=where_sql, params=tuple(guards), archived=False, payload_replacement=True
                    ) as (cur, mutation):
                        where_sql, guards = mutation.where, list(mutation.params)
                        cur.execute(
                            f"SELECT * FROM jobs WHERE {where_sql} FOR UPDATE",  # nosec B608
                            tuple(guards),
                        )
                        row = cur.fetchone()
                        if not row:
                            return False
                        if expected_payload is not None:
                            current_payload = self._maybe_decrypt_json(self._parse_json_value(row["payload"]))
                            if json.dumps(current_payload, sort_keys=True, allow_nan=False) != json.dumps(expected_payload, sort_keys=True, allow_nan=False):
                                return False
                        payload = self._validate_resource_payload_replacement(dict(row), payload)
                        serialized = self._serialize_replacement_payload(
                            payload,
                            domain=str(row["domain"]),
                            queue=str(row["queue"]),
                            job_type=str(row["job_type"]),
                        )
                        self._validate_resource_payload_replacement(dict(row), serialized)
                        from .study_anchors import stored_anchor_key

                        key = stored_anchor_key(row["domain"], row["job_type"], serialized)
                        cur.execute(
                            "UPDATE jobs SET payload = %s::jsonb, study_anchor_key = %s, "
                            f"updated_at = NOW() WHERE {where_sql}",  # nosec B608
                            (serialized, key, *guards),
                        )
                        return cur.rowcount == 1

            clauses = ["id = ?"]
            guards = [int(job_id)]
            if expected_uuid is not None:
                clauses.append("uuid = ?")
                guards.append(str(expected_uuid))
            if expected_domain is not None:
                clauses.append("domain = ?")
                guards.append(str(expected_domain))
            if expected_worker_id is not None:
                clauses.append("worker_id = ?")
                guards.append(expected_worker_id)
            if expected_lease_id is not None:
                clauses.append("lease_id = ?")
                guards.append(expected_lease_id)
            if expected_worker_id is not None or expected_lease_id is not None:
                clauses.append("status = 'processing'")
            where_sql = " AND ".join(clauses)
            with self._resource_sqlite_transaction(
                conn, where=where_sql, params=tuple(guards), archived=False, payload_replacement=True
            ) as mutation:
                where_sql, guards = mutation.where, list(mutation.params)
                row = conn.execute(
                    f"SELECT * FROM jobs WHERE {where_sql}",  # nosec B608
                    tuple(guards),
                ).fetchone()
                if not row:
                    return False
                if expected_payload is not None:
                    current_payload = self._maybe_decrypt_json(self._parse_json_value(row["payload"]))
                    if json.dumps(current_payload, sort_keys=True, allow_nan=False) != json.dumps(expected_payload, sort_keys=True, allow_nan=False):
                        return False
                payload = self._validate_resource_payload_replacement(dict(row), payload)
                serialized = self._serialize_replacement_payload(
                    payload,
                    domain=str(row["domain"]),
                    queue=str(row["queue"]),
                    job_type=str(row["job_type"]),
                )
                self._validate_resource_payload_replacement(dict(row), serialized)
                from .study_anchors import stored_anchor_key

                key = stored_anchor_key(row["domain"], row["job_type"], serialized)
                cursor = conn.execute(
                    "UPDATE jobs SET payload = ?, study_anchor_key = ?, updated_at = DATETIME('now') "
                    f"WHERE {where_sql}",  # nosec B608
                    (serialized, key, *guards),
                )
                return cursor.rowcount == 1
        finally:
            conn.close()

    def replace_archived_job_payload(
        self,
        job_id: int,
        *,
        payload: dict[str, Any],
        expected_uuid: str | None = None,
        expected_domain: str | None = None,
        expected_archive_locator: str | int | None = None,
    ) -> bool:
        """Atomically replace one guarded archive payload and stale blob copy."""
        if not isinstance(payload, dict):
            raise ValueError("Job payload must be an object")  # noqa: TRY003

        conn = self._connect()
        try:
            if self.backend == "postgres":
                clauses = ["id = %s"]
                guards: list[Any] = [int(job_id)]
                if expected_uuid is not None:
                    clauses.append("uuid = %s")
                    guards.append(str(expected_uuid))
                if expected_domain is not None:
                    clauses.append("domain = %s")
                    guards.append(str(expected_domain))
                if expected_archive_locator is not None:
                    clauses.append("archive_id = %s")
                    guards.append(int(expected_archive_locator))
                where_sql = " AND ".join(clauses)
                with conn:
                    with self._resource_pg_cursor(
                        conn, where=where_sql, params=tuple(guards), archived=True, payload_replacement=True
                    ) as (cur, mutation):
                        where_sql, guards = mutation.where, list(mutation.params)
                        cur.execute(
                            f"SELECT * FROM jobs_archive WHERE {where_sql} FOR UPDATE",  # nosec B608
                            tuple(guards),
                        )
                        row = cur.fetchone()
                        if not row:
                            return False
                        payload = self._validate_resource_payload_replacement(dict(row), payload)
                        serialized = self._serialize_replacement_payload(
                            payload,
                            domain=str(row["domain"]),
                            queue=str(row["queue"]),
                            job_type=str(row["job_type"]),
                        )
                        self._validate_resource_payload_replacement(dict(row), serialized)
                        cur.execute(
                            "UPDATE jobs_archive SET payload = %s::jsonb, "
                            f"payload_compressed = NULL WHERE {where_sql}",  # nosec B608
                            (serialized, *guards),
                        )
                        return cur.rowcount > 0

            clauses = ["id = ?"]
            guards = [int(job_id)]
            if expected_uuid is not None:
                clauses.append("uuid = ?")
                guards.append(str(expected_uuid))
            if expected_domain is not None:
                clauses.append("domain = ?")
                guards.append(str(expected_domain))
            if expected_archive_locator is not None:
                clauses.append("archive_id = ?")
                guards.append(int(expected_archive_locator))
            where_sql = " AND ".join(clauses)
            with self._resource_sqlite_transaction(
                conn, where=where_sql, params=tuple(guards), archived=True, payload_replacement=True
            ) as mutation:
                where_sql, guards = mutation.where, list(mutation.params)
                row = conn.execute(
                    f"SELECT * FROM jobs_archive WHERE {where_sql}",  # nosec B608
                    tuple(guards),
                ).fetchone()
                if not row:
                    return False
                payload = self._validate_resource_payload_replacement(dict(row), payload)
                serialized = self._serialize_replacement_payload(
                    payload,
                    domain=str(row["domain"]),
                    queue=str(row["queue"]),
                    job_type=str(row["job_type"]),
                )
                self._validate_resource_payload_replacement(dict(row), serialized)
                cursor = conn.execute(
                    "UPDATE jobs_archive SET payload = ?, payload_compressed = NULL "
                    f"WHERE {where_sql}",  # nosec B608
                    (serialized, *guards),
                )
                return cursor.rowcount > 0
        finally:
            conn.close()

    def _normalize_archived_job_row(
        self,
        row: Any,
        *,
        fail_on_decryption_error: bool = False,
    ) -> dict[str, Any]:
        """Decode one archive row using the same policy as single-row reads."""

        job_data = dict(row)
        raw_payload = job_data.get("payload")
        raw_payload_compressed = job_data.get("payload_compressed")
        payload = self._parse_json_value(raw_payload)
        compressed_payload = self._decode_archive_blob(raw_payload_compressed)
        result = self._parse_json_value(job_data.get("result"))
        payload = self._maybe_decrypt_json(
            payload,
            fail_on_error=fail_on_decryption_error,
            field_name="payload",
        )
        compressed_payload = self._maybe_decrypt_json(
            compressed_payload,
            fail_on_error=fail_on_decryption_error,
            field_name="compressed payload",
        )
        if (
            str(job_data.get("domain") or "") == "prompt_studio"
            and str(job_data.get("job_type") or "") == "optimization"
        ):
            primary_is_object = isinstance(payload, dict)
            compressed_is_object = isinstance(compressed_payload, dict)
            if not primary_is_object:
                payload = compressed_payload if compressed_is_object else {}
            if not primary_is_object or raw_payload_compressed is not None:
                job_data["_archive_payload_rewrite_required"] = True
        elif payload is None:
            payload = compressed_payload
        if result is None:
            result = self._decode_archive_blob(job_data.get("result_compressed"))
        job_data["payload"] = payload
        job_data["result"] = self._maybe_decrypt_json(
            result,
            fail_on_error=fail_on_decryption_error,
            field_name="result",
        )
        job_data["archived"] = True
        return job_data

    def list_archived_jobs(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        status: str | None = None,
        job_type: str | None = None,
        created_before: datetime | None = None,
        before_id: int | None = None,
        before_uuid: str | None = None,
        before_archive_locator: str | int | None = None,
        fail_on_decryption_error: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List archived jobs for bounded migration and repair passes."""

        cursor_values = (
            created_before,
            before_id,
            before_uuid,
            before_archive_locator,
        )
        if any(value is not None for value in cursor_values) and not all(
            value is not None for value in cursor_values
        ):
            raise BadRequestError(
                "A complete archive cursor requires created_before, before_id, "
                "before_uuid, and before_archive_locator"
            )
        conn = self._connect()
        try:
            if self.backend == "postgres":
                cursor_time_sql = POSTGRES_ARCHIVE_CURSOR_TIME_SQL
                cursor_output_time_sql = cursor_time_sql
                archive_locator_sql = "archive_id"
                select_sql = (
                    "SELECT *, archive_id AS _archive_locator, "  # nosec B608
                    f"{cursor_output_time_sql} AS _archive_cursor_created_at, "
                    "COALESCE(uuid, '') AS _archive_cursor_uuid "
                    "FROM jobs_archive WHERE 1=1"
                )
            else:
                cursor_output_time_sql = SQLITE_ARCHIVE_CURSOR_OUTPUT_SQL
                cursor_time_sql = SQLITE_ARCHIVE_CURSOR_TIME_SQL
                archive_locator_sql = "archive_id"
                select_sql = (
                    "SELECT *, archive_id AS _archive_locator, "  # nosec B608
                    f"{cursor_output_time_sql} AS _archive_cursor_created_at, "
                    "COALESCE(uuid, '') AS _archive_cursor_uuid "
                    "FROM jobs_archive WHERE 1=1"
                )
            query = select_sql
            params: list[Any] = []
            placeholder = "%s" if self.backend == "postgres" else "?"
            cursor_placeholder = (
                placeholder
                if self.backend == "postgres"
                else f"julianday({placeholder})"
            )
            for column, value in (
                ("domain", domain),
                ("queue", queue),
                ("status", status),
                ("job_type", job_type),
            ):
                if value:
                    query += f" AND {column} = {placeholder}"  # nosec B608
                    params.append(value)
            if created_before is not None:
                cursor_value: Any = created_before
                if self.backend != "postgres":
                    if created_before.tzinfo is not None:
                        created_before = created_before.astimezone(_tz.utc).replace(
                            tzinfo=None
                        )
                    cursor_value = created_before.isoformat(
                        sep=" ",
                        timespec="microseconds",
                    )
                if before_id is None:
                    query += f" AND {cursor_time_sql} <= {cursor_placeholder}"  # nosec B608
                    params.append(cursor_value)
                elif before_uuid is None:
                    query += (
                        f" AND ({cursor_time_sql} < {cursor_placeholder} OR "  # nosec B608
                        f"({cursor_time_sql} = {cursor_placeholder} AND id < {placeholder}))"
                    )
                    params.extend([cursor_value, cursor_value, int(before_id)])
                elif before_archive_locator is None:
                    query += (
                        f" AND ({cursor_time_sql} < {cursor_placeholder} OR "  # nosec B608
                        f"({cursor_time_sql} = {cursor_placeholder} AND "
                        f"(id < {placeholder} OR (id = {placeholder} AND "
                        f"COALESCE(uuid, '') < {placeholder}))))"
                    )
                    params.extend(
                        [
                            cursor_value,
                            cursor_value,
                            int(before_id),
                            int(before_id),
                            str(before_uuid),
                        ]
                    )
                else:
                    query += (
                        f" AND ({cursor_time_sql} < {cursor_placeholder} OR "  # nosec B608
                        f"({cursor_time_sql} = {cursor_placeholder} AND "
                        f"(id < {placeholder} OR (id = {placeholder} AND "
                        f"(COALESCE(uuid, '') < {placeholder} OR "
                        f"(COALESCE(uuid, '') = {placeholder} AND "
                        f"{archive_locator_sql} < {placeholder}))))))"
                    )
                    params.extend(
                        [
                            cursor_value,
                            cursor_value,
                            int(before_id),
                            int(before_id),
                            str(before_uuid),
                            str(before_uuid),
                            int(before_archive_locator),
                        ]
                    )
            query += (  # nosec B608
                f" ORDER BY {cursor_time_sql} DESC, id DESC, "
                f"COALESCE(uuid, '') DESC, {archive_locator_sql} DESC "
                f"LIMIT {placeholder}"
            )
            params.append(int(limit))
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, tuple(params))
                    rows = cur.fetchall() or []
            else:
                rows = conn.execute(query, tuple(params)).fetchall() or []
            return [
                self._normalize_archived_job_row(
                    row,
                    fail_on_decryption_error=fail_on_decryption_error,
                )
                for row in rows
            ]
        finally:
            conn.close()

    def get_job_or_archived(
        self,
        job_id: int,
        domain: str | None = None,
        *,
        job_uuid: str | None = None,
        archive_locator: str | int | None = None,
    ) -> dict[str, Any] | None:
        """Fetch a job from the active table or the archive table.

        Returns a job dict with normalized payload/result and an "archived" flag.
        ``job_uuid`` binds a detail link to its logical Job even if an archived
        numeric ID has since been reused; a mismatch never returns a replacement.
        """

        job = self.get_job(job_id)
        if (
            job
            and archive_locator is None
            and (not domain or job.get("domain") == domain)
            and (job_uuid is None or str(job.get("uuid") or "") == str(job_uuid))
        ):
            job["archived"] = False
            return job

        conn = self._connect()
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if self.backend == "postgres":
                clauses.append("id = %s")
                params.append(int(job_id))
                if domain:
                    clauses.append("domain = %s")
                    params.append(domain)
                if job_uuid is not None:
                    clauses.append("uuid = %s")
                    params.append(str(job_uuid))
                if archive_locator is not None:
                    clauses.append("archive_id = %s")
                    params.append(int(archive_locator))
                with self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT *, archive_id AS _archive_locator "  # nosec B608
                        "FROM jobs_archive WHERE "
                        + " AND ".join(clauses)
                        + " ORDER BY archive_id DESC LIMIT 1",
                        tuple(params),
                    )
                    row = cur.fetchone()
            else:
                clauses.append("id = ?")
                params.append(int(job_id))
                if domain:
                    clauses.append("domain = ?")
                    params.append(domain)
                if job_uuid is not None:
                    clauses.append("uuid = ?")
                    params.append(str(job_uuid))
                if archive_locator is not None:
                    clauses.append("archive_id = ?")
                    params.append(int(archive_locator))
                row = conn.execute(
                    "SELECT *, archive_id AS _archive_locator "  # nosec B608
                    "FROM jobs_archive WHERE "
                    + " AND ".join(clauses)
                    + " ORDER BY archive_id DESC LIMIT 1",
                    tuple(params),
                ).fetchone()
            if not row:
                return None
            return self._normalize_archived_job_row(row)
        finally:
            conn.close()

    def _normalize_active_job_row(self, row: Any) -> dict[str, Any]:
        """Normalize one active row using the same policy as ``get_job``."""

        job_data = dict(row)
        try:
            if self.backend != "postgres":
                if isinstance(job_data.get("payload"), str):
                    job_data["payload"] = (
                        json.loads(job_data["payload"])
                        if job_data["payload"]
                        else {}
                    )
                if isinstance(job_data.get("result"), str):
                    job_data["result"] = (
                        json.loads(job_data["result"])
                        if job_data["result"]
                        else None
                    )
            job_data["payload"] = self._maybe_decrypt_json(
                job_data.get("payload")
            )
            job_data["result"] = self._maybe_decrypt_json(job_data.get("result"))
        except _JOB_NONCRITICAL_EXCEPTIONS:
            pass
        return job_data

    def get_jobs_by_ids(
        self,
        job_ids: list[int],
        *,
        domain: str | None = None,
        owner_user_id: str | None = None,
        include_archived: bool = False,
    ) -> dict[int, dict[str, Any]]:
        """Fetch scoped active and optionally archived jobs by numeric ID."""

        if not isinstance(job_ids, list):
            raise BadRequestError("job_ids must be a list of positive integers")

        unique_ids: list[int] = []
        seen_ids: set[int] = set()
        for job_id in job_ids:
            if type(job_id) is not int or job_id <= 0:
                raise BadRequestError(
                    "job_ids must contain only positive integers"
                )
            if job_id not in seen_ids:
                unique_ids.append(job_id)
                seen_ids.add(job_id)
        if not unique_ids:
            return {}

        placeholder = "%s" if self.backend == "postgres" else "?"
        chunk_size = 1000 if self.backend == "postgres" else 400
        rows_by_id: dict[int, dict[str, Any]] = {}

        def _query_rows(
            conn: Any,
            *,
            table: str,
            ids: list[int],
        ) -> list[Any]:
            id_placeholders = ",".join([placeholder] * len(ids))
            query = f"SELECT * FROM {table} WHERE id IN ({id_placeholders})"  # nosec B608
            params: list[Any] = list(ids)
            if domain is not None:
                query += f" AND domain = {placeholder}"  # nosec B608
                params.append(domain)
            if owner_user_id is not None:
                query += f" AND owner_user_id = {placeholder}"  # nosec B608
                params.append(owner_user_id)
            if table == "jobs_archive":
                query += " ORDER BY archive_id DESC"
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, tuple(params))
                    return list(cur.fetchall() or [])
            return list(conn.execute(query, tuple(params)).fetchall() or [])

        conn = self._connect()
        try:
            for offset in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[offset : offset + chunk_size]
                for row in _query_rows(conn, table="jobs", ids=chunk):
                    job_data = self._normalize_active_job_row(row)
                    job_data["archived"] = False
                    rows_by_id[int(job_data["id"])] = job_data

            if include_archived:
                missing_ids = [
                    job_id for job_id in unique_ids if job_id not in rows_by_id
                ]
                for offset in range(0, len(missing_ids), chunk_size):
                    chunk = missing_ids[offset : offset + chunk_size]
                    for row in _query_rows(
                        conn,
                        table="jobs_archive",
                        ids=chunk,
                    ):
                        job_data = self._normalize_archived_job_row(row)
                        job_id = int(job_data["id"])
                        if job_id not in rows_by_id:
                            rows_by_id[job_id] = job_data
            return rows_by_id
        finally:
            conn.close()

    def has_unkeyed_job_payload(
        self, *, domain: str, job_type: str, owner_user_id: str, payload: dict[str, Any],
    ) -> bool:
        """Find an exact pre-idempotency submission in the owner's live or archived jobs.

        Archive payloads can be compressed, and either store can encrypt payloads.
        Read only the matching producer's unkeyed rows in bounded pages.
        """
        pg = self.backend == "postgres"
        marker = "%s" if pg else "?"
        expected = json.dumps(payload, sort_keys=True)
        conn = self._connect()
        try:
            with self._pg_cursor(conn) if pg else contextlib.closing(conn.cursor()) as cursor:
                for table, locator, compressed in (
                    ("jobs", "id", "NULL"), ("jobs_archive", "archive_id", "payload_compressed"),
                ):
                    last_id = 0
                    query = f"""SELECT {locator} AS locator, payload, {compressed} AS payload_compressed
                        FROM {table} WHERE domain = {marker} AND job_type = {marker}
                          AND owner_user_id = {marker} AND idempotency_key IS NULL AND batch_group IS NULL
                          AND {locator} > {marker}
                        ORDER BY {locator} LIMIT 100"""  # nosec B608 - fixed native Jobs tables, columns and placeholders
                    while True:
                        cursor.execute(query, (domain, job_type, owner_user_id, last_id))
                        rows = cursor.fetchall()
                        for row in rows:
                            stored = self._parse_json_value(row["payload"])
                            if stored is None:
                                stored = self._decode_archive_blob(row["payload_compressed"])
                            stored = self._maybe_decrypt_json(stored, fail_on_error=True, field_name="payload")
                            if isinstance(stored, dict) and json.dumps(stored, sort_keys=True) == expected:
                                return True
                        if len(rows) < 100:
                            break
                        last_id = rows[-1]["locator"]
            return False
        finally:
            conn.close()

    def find_job_by_batch_group(
        self,
        *,
        batch_group: str,
        domain: str,
        owner_user_id: str,
        job_type: str,
        include_archived: bool = False,
    ) -> dict[str, Any] | None:
        """Find the newest job matching one exact scoped batch group."""

        placeholder = "%s" if self.backend == "postgres" else "?"
        predicates = " AND ".join(
            f"{column} = {placeholder}"
            for column in (
                "batch_group",
                "domain",
                "owner_user_id",
                "job_type",
            )
        )
        params = (batch_group, domain, owner_user_id, job_type)
        conn = self._connect()
        try:
            def _sqlite_fetchone_with_batch_group_repair(query: str) -> Any:
                for attempt in range(2):
                    try:
                        return conn.execute(query, params).fetchone()
                    except sqlite3.OperationalError as exc:
                        if (
                            attempt == 0
                            and self._sqlite_missing_column_error(
                                exc, "batch_group"
                            )
                            and self._sqlite_ensure_batch_group(conn)
                        ):
                            continue
                        raise
                return None

            active_query = (
                f"SELECT * FROM jobs WHERE {predicates} "  # nosec B608
                "ORDER BY id DESC LIMIT 1"
            )
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(active_query, params)
                    row = cur.fetchone()
            else:
                row = _sqlite_fetchone_with_batch_group_repair(active_query)
            if row:
                job_data = self._normalize_active_job_row(row)
                job_data["archived"] = False
                return job_data
            if not include_archived:
                return None

            archive_query = (
                f"SELECT * FROM jobs_archive WHERE {predicates} "  # nosec B608
                "ORDER BY archive_id DESC LIMIT 1"
            )
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(archive_query, params)
                    row = cur.fetchone()
            else:
                row = _sqlite_fetchone_with_batch_group_repair(archive_query)
            if not row:
                return None
            return self._normalize_archived_job_row(row)
        finally:
            conn.close()

    def list_jobs(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        status: str | None = None,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        batch_group: str | None = None,
        missing_batch_group: bool = False,
        created_after: datetime | str | None = None,
        created_before: datetime | str | None = None,
        after_id: int | None = None,
        before_id: int | None = None,
        limit: int = 100,
        offset: int = 0,
        sort_by: str = "created_at",
        sort_order: str = "desc",
    ) -> list[dict[str, Any]]:
        """List jobs with optional filters.

        Args:
            domain: Filter by domain.
            queue: Filter by queue.
            status: Filter by status (queued|processing|completed|failed|cancelled).
            owner_user_id: Filter by owner id.
            batch_group: Optional indexed batch grouping key.
            missing_batch_group: Keep only rows with no batch group (jobs created
                before the column was populated).
            limit: Max rows to return (default 100).
            offset: Rows to skip after filtering and ordering, before decoding.
            after_id: Exclusive (created_after, id) cursor when listing oldest first.
            before_id: Exclusive (created_before, id) cursor when listing newest first.
            Dates without a cursor id are inclusive.
        """
        sort_col = sort_by if sort_by in {"created_at", "priority", "status"} else "created_at"
        sort_ord = "DESC" if str(sort_order).lower() == "desc" else "ASC"
        if after_id is not None and (
            created_after is None or sort_col != "created_at" or sort_ord != "ASC"
        ):
            raise BadRequestError("after_id requires created_after with created_at ASC ordering")
        if before_id is not None and (
            created_before is None or sort_col != "created_at" or sort_ord != "DESC"
        ):
            raise BadRequestError("before_id requires created_before with created_at DESC ordering")  # noqa: TRY003
        if offset < 0:
            raise BadRequestError("offset must be non-negative")
        # The reading API accepts arbitrary non-negative Python integers.
        # Both databases require a signed 64-bit SQL offset.
        if offset > 2**63 - 1:
            return []
        conn = self._connect()
        try:
            if self.backend == "postgres":
                query = "SELECT * FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = %s"
                    params.append(domain)
                if queue:
                    query += " AND queue = %s"
                    params.append(queue)
                if status:
                    query += " AND status = %s"
                    params.append(status)
                if owner_user_id:
                    query += " AND owner_user_id = %s"
                    params.append(owner_user_id)
                if job_type:
                    query += " AND job_type = %s"
                    params.append(job_type)
                if batch_group:
                    query += " AND batch_group = %s"
                    params.append(batch_group)
                if missing_batch_group:
                    query += " AND (batch_group IS NULL OR batch_group = '')"
                if after_id is not None:
                    query += " AND (created_at, id) > (%s, %s)"
                    params.extend([created_after, int(after_id)])
                elif created_after:
                    query += " AND created_at >= %s"
                    params.append(created_after)
                if created_before:
                    if before_id is not None:
                        query += " AND (created_at < %s OR (created_at = %s AND id < %s))"
                        params.extend([created_before, created_before, int(before_id)])
                    else:
                        query += " AND created_at <= %s"
                        params.append(created_before)
                # Add deterministic tie-breaker on id
                if sort_col == "created_at":
                    query += f" ORDER BY {sort_col} {sort_ord}, id {'DESC' if sort_ord=='DESC' else 'ASC'} LIMIT %s"
                else:
                    query += f" ORDER BY {sort_col} {sort_ord} LIMIT %s"
                params.append(limit)
                if offset:
                    query += " OFFSET %s"
                    params.append(max(0, int(offset)))
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    rows = cur.fetchall()
                out = [dict(r) for r in rows]
                for d in out:
                    try:
                        d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                        d["result"] = self._maybe_decrypt_json(d.get("result"))
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                return out
            else:
                query = "SELECT * FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = ?"
                    params.append(domain)
                if queue:
                    query += " AND queue = ?"
                    params.append(queue)
                if status:
                    query += " AND status = ?"
                    params.append(status)
                if owner_user_id:
                    query += " AND owner_user_id = ?"
                    params.append(owner_user_id)
                if job_type:
                    query += " AND job_type = ?"
                    params.append(job_type)
                if batch_group:
                    query += " AND batch_group = ?"
                    params.append(batch_group)
                if missing_batch_group:
                    query += " AND (batch_group IS NULL OR batch_group = '')"

                def _sqlite_dt(dt_val: datetime | str, *, cursor: bool = False) -> str:
                    # A keyset cursor is the persisted SQLite sort key. Keep
                    # its exact text, including any historical fractional seconds.
                    if isinstance(dt_val, str):
                        return dt_val
                    if dt_val.tzinfo is not None:
                        dt_val = dt_val.astimezone(_tz.utc).replace(tzinfo=None)
                    return dt_val.isoformat(sep=" ", timespec="auto" if cursor else "seconds")

                if after_id is not None and created_after is not None:
                    query += " AND (created_at, id) > (?, ?)"
                    params.extend([_sqlite_dt(created_after, cursor=True), int(after_id)])
                elif created_after:
                    query += " AND created_at >= ?"
                    params.append(_sqlite_dt(created_after))
                if created_before:
                    if before_id is not None:
                        created_before_str = _sqlite_dt(created_before, cursor=True)
                        query += " AND (created_at < ? OR (created_at = ? AND id < ?))"
                        params.extend([created_before_str, created_before_str, int(before_id)])
                    else:
                        query += " AND created_at <= ?"
                        params.append(_sqlite_dt(created_before))
                if sort_col == "created_at":
                    query += f" ORDER BY {sort_col} {sort_ord}, id {'DESC' if sort_ord=='DESC' else 'ASC'} LIMIT ?"
                else:
                    query += f" ORDER BY {sort_col} {sort_ord} LIMIT ?"
                params.append(limit)
                if offset:
                    query += " OFFSET ?"
                    params.append(max(0, int(offset)))
                try:
                    rows = conn.execute(query, params).fetchall()
                except sqlite3.OperationalError as exc:
                    if (
                        (batch_group or missing_batch_group)
                        and self._sqlite_missing_column_error(exc, "batch_group")
                        and self._sqlite_ensure_batch_group(conn)
                    ):
                        rows = conn.execute(query, params).fetchall()
                    else:
                        raise
                out: list[dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    try:
                        if isinstance(d.get("payload"), str):
                            d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
                        if isinstance(d.get("result"), str):
                            d["result"] = json.loads(d["result"]) if d["result"] else None
                        d["payload"] = self._maybe_decrypt_json(d.get("payload"))
                        d["result"] = self._maybe_decrypt_json(d.get("result"))
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                    out.append(d)
                return out
        finally:
            conn.close()

    def study_anchor_status_jobs(
        self, *, owner: str | None, queue: str, anchor_type: str, anchor_id: int,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Fetch the newest pending and failed refresh summaries in the caller's scope."""
        from .study_anchors import SCOPE, anchor_key, legacy_page

        pg = self.backend == "postgres"
        marker = "%s" if pg else "?"
        with contextlib.closing(self._connect()) as conn:
            def cursor():
                return self._pg_cursor(conn) if pg else contextlib.closing(conn.cursor())

            with cursor() as cur:
                through_id = legacy_page(cur, pg=pg, queue=queue, owner=owner)
            after_id = 0
            while after_id < through_id:
                if not pg:
                    conn.execute("BEGIN IMMEDIATE")
                with cursor() as cur:
                    after_id = legacy_page(cur, pg=pg, queue=queue, owner=owner,
                                           after_id=after_id, through_id=through_id)
                conn.commit()

            owner_clause = f" AND owner_user_id = {marker}" if owner is not None else ""
            params = (queue, owner) if owner is not None else (queue,)
            query = (
                "SELECT id, payload, created_at, updated_at, completed_at, cancelled_at, acquired_at, started_at "  # nosec B608
                f"FROM jobs WHERE {SCOPE} AND queue = {marker}{owner_clause} AND study_anchor_key = {marker} "
                f"AND status = {marker} ORDER BY created_at DESC, id DESC LIMIT 1"
            )  # nosec B608 - fixed predicates and native placeholders
            with cursor() as cur:
                def newest(status: str) -> dict[str, Any] | None:
                    cur.execute(query, (*params, anchor_key(anchor_type, anchor_id), status))
                    row = cur.fetchone()
                    if row is None:
                        return None
                    job = dict(row)
                    job["payload"] = self._maybe_decrypt_json(self._parse_json_value(job["payload"]))
                    return job

                return newest("processing") or newest("queued"), newest("failed")

    def count_jobs(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        status: str | None = None,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        batch_group: str | None = None,
    ) -> int:
        """
        Return the number of jobs matching the provided filters.
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                query = "SELECT COUNT(*) AS c FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = %s"
                    params.append(domain)
                if queue:
                    query += " AND queue = %s"
                    params.append(queue)
                if status:
                    query += " AND status = %s"
                    params.append(status)
                if owner_user_id:
                    query += " AND owner_user_id = %s"
                    params.append(owner_user_id)
                if job_type:
                    query += " AND job_type = %s"
                    params.append(job_type)
                if batch_group:
                    query += " AND batch_group = %s"
                    params.append(batch_group)
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    row = cur.fetchone()
                if not row:
                    return 0
                try:
                    return int(row["c"])
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    return 0
            else:
                query = "SELECT COUNT(*) FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = ?"
                    params.append(domain)
                if queue:
                    query += " AND queue = ?"
                    params.append(queue)
                if status:
                    query += " AND status = ?"
                    params.append(status)
                if owner_user_id:
                    query += " AND owner_user_id = ?"
                    params.append(owner_user_id)
                if job_type:
                    query += " AND job_type = ?"
                    params.append(job_type)
                if batch_group:
                    query += " AND batch_group = ?"
                    params.append(batch_group)
                try:
                    row = conn.execute(query, params).fetchone()
                except sqlite3.OperationalError as exc:
                    if (
                        batch_group
                        and self._sqlite_missing_column_error(exc, "batch_group")
                        and self._sqlite_ensure_batch_group(conn)
                    ):
                        row = conn.execute(query, params).fetchone()
                    else:
                        raise
                if not row:
                    return 0
                try:
                    return int(row[0])
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    return 0
        finally:
            conn.close()

    def list_job_events_after(
        self,
        *,
        after_id: int = 0,
        limit: int = 100,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        job_id: int | None = None,
        owner_user_id: str | None = None,
        event_types: tuple[str, ...] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List raw job events after a cursor id, optionally filtered by event metadata."""

        bounded_limit = max(1, min(1000, int(limit)))
        normalized_after = max(0, int(after_id))
        normalized_types = tuple(str(v).strip() for v in (event_types or ()) if str(v).strip())
        normalized_job_id = int(job_id) if job_id is not None else None

        def _clean_filter(value: str | None) -> str | None:
            if value is None:
                return None
            cleaned = str(value).strip()
            return cleaned or None

        scalar_filters: tuple[tuple[str, Any], ...] = (
            ("domain", _clean_filter(domain)),
            ("queue", _clean_filter(queue)),
            ("job_type", _clean_filter(job_type)),
            ("job_id", normalized_job_id),
            ("owner_user_id", _clean_filter(owner_user_id)),
        )
        selected_columns = (
            "id",
            "event_type",
            "attrs_json",
            "job_id",
            "domain",
            "queue",
            "job_type",
            "owner_user_id",
            "request_id",
            "trace_id",
            "created_at",
        )

        def _row_to_event_dict(row: Any) -> dict[str, Any]:
            if isinstance(row, dict):
                return {column: row.get(column) for column in selected_columns}
            return {column: row[index] for index, column in enumerate(selected_columns)}

        conn = self._connect()
        try:
            if self.backend == "postgres":
                query = (
                    "SELECT id, event_type, attrs_json, job_id, domain, queue, job_type, owner_user_id, "
                    "request_id, trace_id, created_at FROM job_events WHERE id > %s"
                )
                params: list[Any] = [normalized_after]
                for column, value in scalar_filters:
                    if value is None:
                        continue
                    query += " AND " + job_event_filter_fragment(
                        column,
                        backend="postgres",
                    )
                    params.append(value)
                if normalized_types:
                    placeholders = ", ".join(["%s"] * len(normalized_types))
                    query += f" AND event_type IN ({placeholders})"
                    params.extend(normalized_types)
                query += " ORDER BY id ASC LIMIT %s"
                params.append(bounded_limit)
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    rows = cur.fetchall() or []
                return [_row_to_event_dict(row) for row in rows]

            query = (
                "SELECT id, event_type, attrs_json, job_id, domain, queue, job_type, owner_user_id, "
                "request_id, trace_id, created_at FROM job_events WHERE id > ?"
            )
            params = [normalized_after]
            for column, value in scalar_filters:
                if value is None:
                    continue
                query += " AND " + job_event_filter_fragment(
                    column,
                    backend="sqlite",
                )
                params.append(value)
            if normalized_types:
                placeholders = ",".join(["?"] * len(normalized_types))
                query += f" AND event_type IN ({placeholders})"
                params.extend(normalized_types)
            query += " ORDER BY id ASC LIMIT ?"
            params.append(bounded_limit)
            rows = conn.execute(query, tuple(params)).fetchall() or []
            return [_row_to_event_dict(row) for row in rows]
        finally:
            conn.close()

    def summarize_by_status(
        self,
        *,
        domain: str | None = None,
        owner_user_id: str | None = None,
    ) -> dict[str, int]:
        """
        Return a mapping of job status → count for the given filters.
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                query = "SELECT status, COUNT(*) AS c FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = %s"
                    params.append(domain)
                if owner_user_id:
                    query += " AND owner_user_id = %s"
                    params.append(owner_user_id)
                query += " GROUP BY status"
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    rows = cur.fetchall() or []
                out: dict[str, int] = {}
                for r in rows:
                    try:
                        status_val = str(r["status"])
                        count_val = int(r["c"])
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        continue
                    if status_val:
                        out[status_val] = count_val
                return out
            else:
                query = "SELECT status, COUNT(*) FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = ?"
                    params.append(domain)
                if owner_user_id:
                    query += " AND owner_user_id = ?"
                    params.append(owner_user_id)
                query += " GROUP BY status"
                rows = conn.execute(query, params).fetchall() or []
                out: dict[str, int] = {}
                for r in rows:
                    try:
                        status_val = str(r[0])
                        count_val = int(r[1])
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        continue
                    if status_val:
                        out[status_val] = count_val
                return out
        finally:
            conn.close()

    def summarize_by_owner_and_status(
        self,
        *,
        domain: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Summarize jobs grouped by (owner_user_id, status).
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                query = "SELECT owner_user_id, status, COUNT(*) AS c FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = %s"
                    params.append(domain)
                query += " GROUP BY owner_user_id, status"
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    rows = cur.fetchall() or []
                out: list[dict[str, Any]] = []
                for r in rows:
                    try:
                        owner = r["owner_user_id"]
                        status_val = str(r["status"])
                        count_val = int(r["c"])
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        continue
                    out.append(
                        {
                            "owner_user_id": str(owner) if owner is not None else None,
                            "status": status_val,
                            "count": count_val,
                        }
                    )
                return out
            else:
                query = "SELECT owner_user_id, status, COUNT(*) FROM jobs WHERE 1=1"
                params: list[Any] = []
                if domain:
                    query += " AND domain = ?"
                    params.append(domain)
                query += " GROUP BY owner_user_id, status"
                rows = conn.execute(query, params).fetchall() or []
                out: list[dict[str, Any]] = []
                for row in rows:
                    try:
                        owner, status_val, count_val = row
                        out.append(
                            {
                                "owner_user_id": str(owner) if owner is not None else None,
                                "status": str(status_val),
                                "count": int(count_val),
                            }
                        )
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        continue
                return out
        finally:
            conn.close()

    @staticmethod
    def _transition_expired_legacy_job_postgres(
        cur: Any, row: dict[str, Any]
    ) -> tuple[str, dict[str, Any], bool]:
        """Apply one guarded legacy transition in the caller's recovery transaction."""

        retry_count = int(row["effective_retry_count"])
        max_retries = int(row["effective_max_retries"])
        no_attempt = (
            row["effective_expired_lease_policy"] == ExpiredLeasePolicy.REQUEUE_NO_ATTEMPT.value
        )
        requeue = no_attempt or retry_count < max_retries
        if no_attempt:
            cur.execute(
                (
                    "UPDATE jobs SET status='queued', available_at=NULL, "
                    "no_attempt_recovery_fingerprint="
                    "prepared_disposition_fingerprint, "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL, "
                    "completion_token=NULL, acquired_at=NULL, started_at=NULL "
                    "WHERE id=%s AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= NOW()) "
                    "AND expired_lease_policy='requeue_no_attempt'"
                ),
                (int(row["id"]),),
            )
            event_type = "job.deferred"
            attrs = {
                "error_code": _LEASE_EXPIRED_ERROR_CODE,
                "origin": "recovery",
            }
        elif requeue:
            cur.execute(
                (
                    "UPDATE jobs SET status='queued', "
                    "retry_count=COALESCE(retry_count, 0) + 1, "
                    "max_retries=COALESCE(max_retries, %s), available_at=NULL, "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=NULL "
                    "WHERE id=%s AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= NOW()) "
                    "AND COALESCE(retry_count, 0) < COALESCE(max_retries, %s)"
                ),
                (_DEFAULT_MAX_RETRIES, int(row["id"]), _DEFAULT_MAX_RETRIES),
            )
            event_type = "job.retry_scheduled"
            attrs = {
                "backoff_seconds": 0,
                "error_code": _LEASE_EXPIRED_ERROR_CODE,
                "retry_count": retry_count + 1,
            }
        else:
            cur.execute(
                (
                    "UPDATE jobs SET status='failed', "
                    "retry_count=COALESCE(retry_count, 0), "
                    "max_retries=COALESCE(max_retries, %s), "
                    "last_error=%s, error_message=%s, error_code=%s, completed_at=NOW(), "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL "
                    "WHERE id=%s AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= NOW()) "
                    "AND COALESCE(retry_count, 0) >= COALESCE(max_retries, %s)"
                ),
                (
                    _DEFAULT_MAX_RETRIES,
                    _LEASE_EXPIRED_ERROR_CODE,
                    _LEASE_EXPIRED_ERROR_MESSAGE,
                    _LEASE_EXPIRED_ERROR_CODE,
                    int(row["id"]),
                    _DEFAULT_MAX_RETRIES,
                ),
            )
            event_type = "job.failed"
            attrs = {"error_code": _LEASE_EXPIRED_ERROR_CODE}
        return event_type, attrs, requeue

    @staticmethod
    def _transition_expired_legacy_job_sqlite(
        conn: sqlite3.Connection, row: dict[str, Any],
    ) -> tuple[bool, str, dict[str, Any], bool]:
        """Apply one guarded legacy transition within the SQLite recovery transaction."""
        retry_count = int(row["effective_retry_count"])
        max_retries = int(row["effective_max_retries"])
        no_attempt = (
            row["effective_expired_lease_policy"] == ExpiredLeasePolicy.REQUEUE_NO_ATTEMPT.value
        )
        requeue = no_attempt or retry_count < max_retries
        if no_attempt:
            changed = conn.execute(
                (
                    "UPDATE jobs SET status='queued', available_at=NULL, "
                    "no_attempt_recovery_fingerprint="
                    "prepared_disposition_fingerprint, "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL, "
                    "completion_token=NULL, acquired_at=NULL, started_at=NULL "
                    "WHERE id=? AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= "
                    "STRFTIME('%Y-%m-%d %H:%M:%f','now')) "
                    "AND expired_lease_policy='requeue_no_attempt'"
                ),
                (int(row["id"]),),
            )
            event_type = "job.deferred"
            attrs = {
                "error_code": _LEASE_EXPIRED_ERROR_CODE,
                "origin": "recovery",
            }
        elif requeue:
            changed = conn.execute(
                (
                    "UPDATE jobs SET status='queued', "
                    "retry_count=COALESCE(retry_count, 0) + 1, "
                    "max_retries=COALESCE(max_retries, ?), available_at=NULL, "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=NULL "
                    "WHERE id=? AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= "
                    "STRFTIME('%Y-%m-%d %H:%M:%f','now')) "
                    "AND COALESCE(retry_count, 0) < COALESCE(max_retries, ?)"
                ),
                (_DEFAULT_MAX_RETRIES, int(row["id"]), _DEFAULT_MAX_RETRIES),
            )
            event_type = "job.retry_scheduled"
            attrs = {
                "backoff_seconds": 0,
                "error_code": _LEASE_EXPIRED_ERROR_CODE,
                "retry_count": retry_count + 1,
            }
        else:
            changed = conn.execute(
                (
                    "UPDATE jobs SET status='failed', "
                    "retry_count=COALESCE(retry_count, 0), "
                    "max_retries=COALESCE(max_retries, ?), "
                    "last_error=?, error_message=?, error_code=?, completed_at=DATETIME('now'), "
                    "leased_until=NULL, worker_id=NULL, lease_id=NULL "
                    "WHERE id=? AND status='processing' "
                    "AND (leased_until IS NULL OR leased_until <= "
                    "STRFTIME('%Y-%m-%d %H:%M:%f','now')) "
                    "AND COALESCE(retry_count, 0) >= COALESCE(max_retries, ?)"
                ),
                (
                    _DEFAULT_MAX_RETRIES,
                    _LEASE_EXPIRED_ERROR_CODE,
                    _LEASE_EXPIRED_ERROR_MESSAGE,
                    _LEASE_EXPIRED_ERROR_CODE,
                    int(row["id"]),
                    _DEFAULT_MAX_RETRIES,
                ),
            )
            event_type = "job.failed"
            attrs = {"error_code": _LEASE_EXPIRED_ERROR_CODE}
        return changed.rowcount == 1, event_type, attrs, requeue

    def recover_expired_lease(self, job_id: int, lease_id: str) -> bool:
        """Return whether this exact lease was recovered under the job's retry policy."""
        return bool(lease_id and self._recover_expired_processing_jobs(job_id=job_id, lease_id=lease_id))

    @recovery_fence.admission()
    def _recover_expired_processing_jobs(
        self,
        *,
        job_id: int | None = None,
        lease_id: str | None = None,
        domain: str | None = None,
        queue: str | None = None,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        job_types: tuple[str, ...] | None = None,
        conn: Any | None = None,
    ) -> int:
        """Recover expired processing leases with their lifecycle side effects.

        Legacy nullable retry fields use the bounded schema default of three
        retries. The guarded transitions, counters, and optional durable event
        rows commit together so concurrent recovery cannot double-count or
        emit duplicate lifecycle events.
        """

        from .operations.vector_recovery import ordinary_expiry_filter, postgres_expiry_filter

        job_types = normalize_acquire_job_types(job_type, job_types)
        scope = (
            ("id", job_id), ("lease_id", lease_id), ("domain", domain), ("queue", queue),
            ("owner_user_id", owner_user_id), ("job_type", job_type),
        )
        counters_enabled = JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", ""))
        outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
        batch_size = JobManager._expired_recovery_batch_size()
        recovered: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        owns_conn = conn is None
        conn = self._connect() if owns_conn else conn
        try:
            if self.backend == "postgres":
                where = ["status = 'processing'", "(leased_until IS NULL OR leased_until <= NOW())"]
                params: list[Any] = []
                for column, value in scope:
                    if value is not None:
                        where.append(f"{column} = %s")
                        params.append(value)
                if job_types is not None:
                    where.append("job_type = ANY(%s)")
                    params.append(list(job_types))
                from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import (
                    effect_event_type,
                    recover_workflow_expiry_in_transaction,
                    workflow_enrollment_projection,
                )

                with self._pg_transaction(conn):
                    enrollment = workflow_enrollment_projection(conn, backend=self.backend)
                    if enrollment == "workflow_capability_version":
                        where[1] = (
                            "(leased_until IS NULL OR leased_until <= CASE WHEN workflow_capability_version=1 THEN clock_timestamp() ELSE NOW() END)"
                        )
                    with self._resource_pg_cursor(
                        conn, where=" AND ".join(where), params=tuple(params), expired_recovery_limit=batch_size,
                        vector_expiry_filter=postgres_expiry_filter,
                    ) as (cur, mutation):
                        where, params = [mutation.where], list(mutation.params)
                        counter_deltas: dict[tuple[str, str, str], tuple[int, int]] = {}
                        cur.execute(
                            (
                                "SELECT id, uuid, domain, queue, job_type, owner_user_id, request_id, trace_id, "
                                f"{enrollment}, "  # nosec B608
                                "COALESCE(retry_count, 0) AS effective_retry_count, "
                                "COALESCE(max_retries, %s) AS effective_max_retries, "
                                "COALESCE(expired_lease_policy, 'consume_retry') AS effective_expired_lease_policy "
                                f"FROM jobs WHERE {' AND '.join(where)} "  # nosec B608
                                "ORDER BY leased_until ASC NULLS FIRST, id ASC "
                                "LIMIT %s FOR UPDATE SKIP LOCKED"
                            ),
                            (_DEFAULT_MAX_RETRIES, *params, batch_size),
                        )
                        rows = cur.fetchall() or []
                        for raw_row in rows:
                            row = dict(raw_row)
                            if row.get("workflow_capability_version") is not None:
                                from .operations.workflow_bindings import workflow_backend_hooks

                                result = recover_workflow_expiry_in_transaction(
                                    conn,
                                    backend=self.backend,
                                    locked_root=row,
                                    decode_payload=self._maybe_decrypt_json,
                                    hooks=workflow_backend_hooks(self.backend),
                                )
                                if result.receipt is not None:
                                    attrs = {"origin": "recovery"}
                                    if result.receipt.resulting_status == "failed":
                                        attrs["error_code"] = "no_progress_exhausted"
                                    recovered.append((effect_event_type(result.receipt), row, attrs))
                                continue
                            event_type, attrs, requeue = self._transition_expired_legacy_job_postgres(cur, row)
                            if cur.rowcount != 1:
                                continue

                            job = {
                                "id": int(row["id"]),
                                "uuid": row.get("uuid"),
                                "domain": row.get("domain"),
                                "queue": row.get("queue"),
                                "job_type": row.get("job_type"),
                                "owner_user_id": row.get("owner_user_id"),
                                "request_id": row.get("request_id"),
                                "trace_id": row.get("trace_id"),
                            }
                            if counters_enabled:
                                counter_key = (job["domain"], job["queue"], job["job_type"])
                                ready_delta, processing_delta = counter_deltas.get(counter_key, (0, 0))
                                counter_deltas[counter_key] = (
                                    ready_delta + int(requeue),
                                    processing_delta + 1,
                                )
                            if outbox_enabled:
                                cur.execute(
                                    (
                                        "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,owner_user_id,request_id,trace_id,created_at) "
                                        "VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,NOW())"
                                    ),
                                    (
                                        job["id"],
                                        job["domain"],
                                        job["queue"],
                                        job["job_type"],
                                        event_type,
                                        json.dumps(attrs),
                                        job["owner_user_id"],
                                        job["request_id"],
                                        job["trace_id"],
                                    ),
                                )
                            recovered.append((event_type, job, attrs))
                        for counter_key in sorted(counter_deltas):
                            ready_delta, processing_delta = counter_deltas[counter_key]
                            cur.execute(
                                (
                                    "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) "
                                    "VALUES(%s,%s,%s,%s,0,0,0) ON CONFLICT (domain,queue,job_type) DO UPDATE SET "
                                    "ready_count=job_counters.ready_count + EXCLUDED.ready_count, "
                                    "processing_count=GREATEST(job_counters.processing_count - %s, 0), updated_at=NOW()"
                                ),
                                (*counter_key, ready_delta, processing_delta),
                            )
            else:
                vector_filter, vector_params = ordinary_expiry_filter(postgres=False)
                where = [
                    "status = 'processing'",
                    "(leased_until IS NULL OR leased_until <= "
                    "STRFTIME('%Y-%m-%d %H:%M:%f','now'))",
                    vector_filter,
                ]
                params = list(vector_params)
                for column, value in scope:
                    if value is not None:
                        where.append(f"{column} = ?")
                        params.append(value)
                if job_types is not None:
                    where.append(f"job_type IN ({', '.join('?' for _ in job_types)})")
                    params.extend(job_types)
                scoped_where = " AND ".join(where)
                from tldw_Server_API.app.core.DB_Management.jobs_workflow_store import (
                    effect_event_type,
                    recover_workflow_expiry_in_transaction,
                    workflow_enrollment_projection,
                )

                enrollment = workflow_enrollment_projection(conn, backend=self.backend)
                if enrollment == "workflow_capability_version":
                    where[1] = (
                        "(leased_until IS NULL OR (workflow_capability_version=1 AND JULIANDAY(leased_until)<=JULIANDAY('now')) OR (workflow_capability_version IS NULL AND leased_until<=STRFTIME('%Y-%m-%d %H:%M:%f','now')))"
                    )
                    scoped_where = " AND ".join(where)
                # Healthy acquisitions pay only a scoped read; take the write
                # lock only when an expired row may need recovery.
                precheck = conn.execute(
                    f"SELECT 1 FROM jobs WHERE {scoped_where} LIMIT 1",  # nosec B608
                    tuple(params),
                ).fetchone()
                if not precheck:
                    return 0
                with self._resource_sqlite_transaction(
                    conn, where=scoped_where, params=tuple(params), expired_recovery_limit=batch_size
                ) as mutation:
                    scoped_where, params = mutation.where, list(mutation.params)
                    rows = conn.execute(
                        (
                            "SELECT id, uuid, domain, queue, job_type, owner_user_id, request_id, trace_id, "
                            f"{enrollment}, "  # nosec B608
                            "COALESCE(retry_count, 0) AS effective_retry_count, "
                            "COALESCE(max_retries, ?) AS effective_max_retries, "
                            "COALESCE(expired_lease_policy, 'consume_retry') AS effective_expired_lease_policy "
                            f"FROM jobs WHERE {scoped_where} "  # nosec B608
                            "ORDER BY leased_until ASC, id ASC LIMIT ?"
                        ),
                        (_DEFAULT_MAX_RETRIES, *params, batch_size),
                    ).fetchall()
                    for raw_row in rows:
                        row = dict(raw_row)
                        if row.get("workflow_capability_version") is not None:
                            from .operations.workflow_bindings import workflow_backend_hooks

                            result = recover_workflow_expiry_in_transaction(
                                conn,
                                backend=self.backend,
                                locked_root=row,
                                decode_payload=self._maybe_decrypt_json,
                                hooks=workflow_backend_hooks(self.backend),
                            )
                            if result.receipt is not None:
                                attrs = {"origin": "recovery"}
                                if result.receipt.resulting_status == "failed":
                                    attrs["error_code"] = "no_progress_exhausted"
                                recovered.append((effect_event_type(result.receipt), row, attrs))
                            continue
                        changed, event_type, attrs, requeue = self._transition_expired_legacy_job_sqlite(conn, row)
                        if not changed:
                            continue

                        job = {
                            "id": int(row["id"]),
                            "uuid": row.get("uuid"),
                            "domain": row.get("domain"),
                            "queue": row.get("queue"),
                            "job_type": row.get("job_type"),
                            "owner_user_id": row.get("owner_user_id"),
                            "request_id": row.get("request_id"),
                            "trace_id": row.get("trace_id"),
                        }
                        if counters_enabled:
                            if requeue:
                                conn.execute(
                                    (
                                        "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) "
                                        "VALUES(?,?,?,1,0,0,0) ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
                                        "ready_count=ready_count + 1, "
                                        "processing_count=CASE WHEN processing_count>0 THEN processing_count-1 ELSE 0 END, "
                                        "updated_at=DATETIME('now')"
                                    ),
                                    (job["domain"], job["queue"], job["job_type"]),
                                )
                            else:
                                conn.execute(
                                    (
                                        "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) "
                                        "VALUES(?,?,?,0,0,0,0) ON CONFLICT(domain,queue,job_type) DO UPDATE SET "
                                        "processing_count=CASE WHEN processing_count>0 THEN processing_count-1 ELSE 0 END, "
                                        "updated_at=DATETIME('now')"
                                    ),
                                    (job["domain"], job["queue"], job["job_type"]),
                                )
                        if outbox_enabled:
                            conn.execute(
                                (
                                    "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,owner_user_id,request_id,trace_id,created_at) "
                                    "VALUES(?,?,?,?,?,?,?,?,?,DATETIME('now'))"
                                ),
                                (
                                    job["id"],
                                    job["domain"],
                                    job["queue"],
                                    job["job_type"],
                                    event_type,
                                    json.dumps(attrs),
                                    job["owner_user_id"],
                                    job["request_id"],
                                    job["trace_id"],
                                ),
                            )
                        recovered.append((event_type, job, attrs))
        finally:
            if owns_conn:
                _close_connection_nonfatal(conn, operation="expired-job recovery")

        for event_type, job, attrs in recovered:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                if outbox_enabled:
                    submit_job_audit_event(event_type, job=job, attrs=attrs)
                else:
                    emit_job_event(event_type, job=job, attrs=attrs)
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                if event_type == "job.retry_scheduled":
                    increment_retries(job)
                elif event_type == "job.failed":
                    increment_failures(job, reason="terminal")
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                self._update_gauges(
                    domain=job.get("domain"),
                    queue=job.get("queue"),
                    job_type=job.get("job_type"),
                )
        return len(recovered)

    @recovery_fence.claim
    def acquire_next_job(
        self,
        *,
        domain: str,
        queue: str,
        lease_seconds: int,
        worker_id: str,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        job_types: tuple[str, ...] | None = None,
        cooperative: bool = False,
        _vector_deployment_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically acquire the next eligible job and start a lease.

        Selection order (both SQLite and Postgres): priority ASC (lower numeric is higher priority),
        then oldest first by COALESCE(available_at, created_at), then id ASC.

        Before selection, expired processing jobs are atomically requeued or
        terminally failed according to their retry budget. Selection then
        acquires only ready queued jobs.

        When provided, `job_type` restricts acquisition to matching jobs in the
        selected domain and queue. Alternatively, `job_types` selects one job
        from an allowed tuple using the same atomic queue ordering.

        Cooperative workers receive a local monotonic lease deadline sampled
        using database time, and a distinct error for a confirmed PostgreSQL
        claim rollback. Errors outside the claim are not classified.
        """
        if vector.is_vector_queue(queue) and not (
            _vector_deployment_id and domain == vector.DOMAIN and job_type == vector.JOB_TYPE
        ):
            return None
        job_types = normalize_acquire_job_types(job_type, job_types)
        type_filter = {"job_types": job_types} if job_types is not None else {}
        # Honor global acquire gate for graceful shutdown
        _test_mode = _is_test_mode()
        if _test_mode:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                logger.info(
                    f"[JM TEST] acquire_next_job enter backend={self.backend} domain={domain} queue={queue} job_type={job_type} owner={owner_user_id} gate={JobManager._ACQUIRE_GATE_ENABLED} db={(str(self.db_path) if getattr(self, 'db_path', None) else self.db_url)}"
                )
        if JobManager._ACQUIRE_GATE_ENABLED:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                logger.debug("Jobs acquire gate enabled; declining new acquisition")
            return None
        # One shared connection for the whole tick (was 5+ connections on an
        # empty poll: flags, reconcile, quota, recover, reconcile again, acquire).
        tick_conn = self._connect()
        try:
            # Queue-specific pause/drain gate
            flags = self._get_queue_flags(domain, queue, conn=tick_conn)
            if _test_mode:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    logger.info(f"[JM TEST] queue flags paused={flags.get('paused')} drain={flags.get('drain')}")
            if flags.get("paused"):
                return None
            reconciliation_scope = {"domain": domain, "queue": queue}
            if owner_user_id is not None:
                reconciliation_scope["owner_user_id"] = owner_user_id
            self._reconcile_terminal_dependents(**reconciliation_scope, conn=tick_conn)
            # Domain/user inflight limit
            max_inflight = 0
            try:
                max_inflight = self._quota_get("JOBS_QUOTA_MAX_INFLIGHT", domain, owner_user_id)
                if _test_mode:
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        logger.info(f"[JM TEST] inflight quota={max_inflight} owner={owner_user_id}")
                if max_inflight and owner_user_id:
                    if self.backend == "postgres":
                        with self._pg_transaction(tick_conn), self._pg_cursor(tick_conn) as curq:
                            curq.execute(
                                "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND owner_user_id=%s AND status='processing' AND leased_until IS NOT NULL AND leased_until > NOW()",
                                (domain, owner_user_id),
                            )
                            _row = curq.fetchone()
                            if int(_row.get("c") if isinstance(_row, dict) else 0) >= max_inflight:
                                return None
                    else:
                        rowc = tick_conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE domain=? AND owner_user_id=? AND status='processing' AND leased_until IS NOT NULL AND leased_until > DATETIME('now')",
                            (domain, owner_user_id),
                        ).fetchone()
                        if int(rowc[0] or 0) >= max_inflight:
                            return None
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass
            recovered_count = self._recover_expired_processing_jobs(
                domain=domain,
                queue=queue,
                owner_user_id=owner_user_id,
                job_type=job_type,
                conn=tick_conn,
                **type_filter,
            )
            # Re-run dependency reconciliation only when recovery actually
            # requeued/failed something (the first pass already ran above).
            if recovered_count:
                self._reconcile_terminal_dependents(**reconciliation_scope, conn=tick_conn)
        finally:
            _close_connection_nonfatal(tick_conn, operation="acquire tick")
        max_lease = jobs_lease_max_seconds()
        # Adaptive default when seconds <= 0 and enabled
        try:
            req = int(lease_seconds)
        except _JOB_NONCRITICAL_EXCEPTIONS:
            req = 0
        if req <= 0 and JobManager._is_truthy(os.getenv("JOBS_ADAPTIVE_LEASE_ENABLE", "")):
            try:
                req = self._adaptive_lease_seconds(domain, queue, job_type, **type_filter)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                req = 30
        lease_seconds = max(1, min(max_lease, int(req)))
        from tldw_Server_API.app.core.AuthNZ import blocked_owners

        excluded = () if domain in blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS else blocked_owners.blocked_owner_keys()
        if excluded is None:
            logger.debug("Jobs claim waits for the first blocked-owner read")
            return None
        conn = self._connect()
        acquired: dict[str, Any] | None = None
        cooperative_option: dict[str, Any] = {"cooperative": True} if cooperative else {}
        if _vector_deployment_id:
            cooperative_option["vector_deployment_id"] = _vector_deployment_id
        poller = current_poller_claims.get()
        if poller is not None:
            poller.begin()
        try:
            # The gate may have closed during the earlier queue maintenance.
            if JobManager._ACQUIRE_GATE_ENABLED:
                return None
            if self.backend == "postgres":
                result = _postgres_acquire_job(
                    conn,
                    self._pg_cursor,
                    command=AcquireJobCommand(
                        domain=domain,
                        queue=queue,
                        lease_seconds=lease_seconds,
                        worker_id=worker_id,
                        lease_id=str(_uuid.uuid4()),
                        owner_user_id=owner_user_id,
                        job_type=job_type,
                        job_types=job_types,
                        excluded_owner_ids=excluded,
                        max_inflight_quota=max_inflight,
                        priority_direction=self._priority_dir_for(domain, backend="pg"),
                        tie_break=self._tie_break_for(domain, backend="pg"),
                        single_update=JobManager._is_truthy(
                            os.getenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", "")
                        ),
                    ),
                    counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                    now=self._clock.now_utc(),
                    decode_payload=self._maybe_decrypt_json,
                    **cooperative_option,
                )
                if result.outcome is not OperationOutcome.APPLIED or result.row is None:
                    return None
                acquired = result.row
            else:
                result = _sqlite_acquire_job(
                    conn,
                    command=AcquireJobCommand(
                        domain=domain,
                        queue=queue,
                        lease_seconds=lease_seconds,
                        worker_id=worker_id,
                        lease_id=str(_uuid.uuid4()),
                        owner_user_id=owner_user_id,
                        job_type=job_type,
                        job_types=job_types,
                        excluded_owner_ids=excluded,
                        max_inflight_quota=max_inflight,
                        priority_direction=self._priority_dir_for(domain, backend="sqlite"),
                        tie_break=self._tie_break_for(domain, backend="sqlite"),
                        single_update=JobManager._is_truthy(
                            os.getenv("JOBS_SQLITE_SINGLE_UPDATE_ACQUIRE", "")
                        ),
                    ),
                    counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                    now=self._clock.now_utc(),
                    decode_payload=self._maybe_decrypt_json,
                    **cooperative_option,
                )
                if result.outcome is not OperationOutcome.APPLIED or result.row is None:
                    return None
                acquired = result.row
                if _test_mode:
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        logger.info(
                            f"[JM TEST] acquired id={acquired.get('id')} status={acquired.get('status')} leased_until={acquired.get('leased_until')} worker_id={acquired.get('worker_id')} lease_id={acquired.get('lease_id')}"
                        )

            if acquired is None:
                return None

            # Everything below is observational and must run only after commit.
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                self._assert_invariants(acquired)
            with contextlib.suppress(OverflowError, *_JOB_NONCRITICAL_EXCEPTIONS):
                if acquired["claim_count"] == 1:
                    self._observe_initial_queue_wait(acquired)
            if isinstance(acquired.get("payload"), str):
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    acquired["payload"] = json.loads(acquired["payload"]) if acquired["payload"] else {}
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                acquired["payload"] = self._maybe_decrypt_json(acquired.get("payload"))
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                self._update_gauges(domain=domain, queue=queue, job_type=acquired.get("job_type"))
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                with job_span("job.acquire", job=acquired):
                    pass
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                emit_job_event(
                    "job.acquired",
                    job=acquired,
                    attrs={
                        "worker_id": worker_id,
                        "owner_user_id": acquired.get("owner_user_id"),
                        "retry_count": int(acquired.get("retry_count") or 0),
                    },
                )
            if _test_mode:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    JobManager._LAST_ACQUIRED_TEST[(domain, queue)] = dict(acquired)
                if self.backend == "sqlite":
                    try:
                        cq = conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE domain=? AND queue=? AND status='queued'",
                            (domain, queue),
                        ).fetchone()[0]
                        cp = conn.execute(
                            "SELECT COUNT(*) FROM jobs WHERE domain=? AND queue=? AND status='processing'",
                            (domain, queue),
                        ).fetchone()[0]
                        logger.info(f"[JM TEST] post-acquire counts queued={cq} processing={cp}")
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
            return acquired
        except VectorClaimUnavailable:
            return None
        finally:
            if poller is not None:
                poller.finish(self, worker_id, acquired)
            conn.close()

    def renew_job_lease(
        self,
        job_id: int,
        *,
        seconds: int,
        worker_id: str | None = None,
        lease_id: str | None = None,
        progress_percent: float | None = None,
        progress_message: str | None = None,
        enforce: bool | None = None,
    ) -> bool:
        """Extend the lease on a processing job.

        If `enforce` is True (or `JOBS_ENFORCE_LEASE_ACK` env is truthy), the
        current `worker_id`/`lease_id` must match to succeed. If values are not
        provided while enforcement is enabled, the operation will be rejected.
        """
        result = self._renew_job_lease(
            job_id, seconds=seconds, worker_id=worker_id, lease_id=lease_id,
            progress_percent=progress_percent, progress_message=progress_message, enforce=enforce,
        )
        return result.outcome is OperationOutcome.APPLIED

    def renew_owned_job_lease(
        self, job_id: int, *, seconds: int, worker_id: str, lease_id: str
    ) -> float | None:
        """Renew this unexpired lease and return its database-timed monotonic deadline."""
        if not worker_id or not lease_id:
            return None
        result = self._renew_job_lease(
            job_id, seconds=seconds, worker_id=worker_id, lease_id=lease_id,
            enforce=True, require_unexpired=True,
        )
        if result.outcome is OperationOutcome.APPLIED and result.row is not None:
            return float(result.row["lease_deadline_monotonic"])
        return None

    def _renew_job_lease(
        self,
        job_id: int,
        *,
        seconds: int,
        worker_id: str | None,
        lease_id: str | None,
        enforce: bool | None,
        progress_percent: float | None = None,
        progress_message: str | None = None,
        require_unexpired: bool = False,
    ) -> LifecycleResult:
        max_lease = jobs_lease_max_seconds()
        seconds = max(1, min(max_lease, int(seconds)))
        if enforce is None:
            enforce = self._should_enforce_ack()
        command = RenewLeaseCommand(
            job_id=int(job_id),
            seconds=seconds,
            enforce=bool(enforce),
            worker_id=worker_id,
            lease_id=lease_id,
            progress_percent=progress_percent,
            progress_message=progress_message,
        )
        conn = self._connect()
        renewal_option = {"require_unexpired": True} if require_unexpired else {}
        try:
            if self.backend == "postgres":
                result = _postgres_renew_lease(
                    conn, self._pg_cursor, command=command, now=self._clock.now_utc(),
                    **renewal_option,
                )
            else:
                result = _sqlite_renew_lease(
                    conn, command=command, now=self._clock.now_utc(), **renewal_option,
                )
            if result.outcome is OperationOutcome.APPLIED:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    emit_job_event(
                        "job.lease_renewed",
                        job={"id": command.job_id},
                        attrs={"seconds": seconds},
                    )
            return result
        finally:
            conn.close()

    def _live_lease_condition(self, placeholder: str, *, cancel_requested: bool = False) -> str:
        deadline = (
            "leased_until > clock_timestamp()"
            if self.backend == "postgres"
            else "JULIANDAY(leased_until) > JULIANDAY('now')"
        )
        cancel_guard = "IS NOT NULL" if cancel_requested else "IS NULL"
        return (
            f"status = 'processing' AND cancel_requested_at {cancel_guard} "
            f"AND lease_id = {placeholder} AND {deadline}"
        )

    def _locked_worker_lease_is_live(self, cursor: Any, job_id: int, lease_id: str | None) -> bool:
        """Check on database time after the caller has locked the Jobs row."""
        placeholder = "%s" if self.backend == "postgres" else "?"
        cursor.execute(
            f"SELECT 1 FROM jobs WHERE id = {placeholder} AND {self._live_lease_condition(placeholder)}",  # nosec B608
            (job_id, lease_id),
        )
        return cursor.fetchone() is not None

    def renew_live_lease(self, job_id: int, lease_id: str, *, seconds: int) -> bool:
        """Extend only an unexpired, uncancelled delivery, atomically on database time."""
        if not lease_id:
            return False
        seconds = max(1, min(int(seconds), jobs_lease_max_seconds()))
        postgres = self.backend == "postgres"
        p = "%s" if postgres else "?"
        deadline = ("GREATEST(leased_until, clock_timestamp() + %s * INTERVAL '1 second')" if postgres
                    else "MAX(leased_until, STRFTIME('%Y-%m-%d %H:%M:%f', 'now', '+' || ? || ' seconds'))")
        # This token-only API cannot prove vector worker identity.
        query = (
            f"UPDATE jobs SET leased_until = {deadline} WHERE id = {p} AND job_type <> {p} "  # nosec B608
            f"AND {self._live_lease_condition(p)}"
        )
        params = (seconds, int(job_id), vector.JOB_TYPE, lease_id)
        conn = self._connect()
        try:
            if postgres:
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    cur.execute(query, params)
                    return int(cur.rowcount) == 1
            with conn:
                return int(conn.execute(query, params).rowcount) == 1
        finally:
            conn.close()

    @contextlib.contextmanager
    def lock_live_lease(self, job_id: int, lease_id: str, *, cancel_requested: bool = False, cancelled_uuid: str | None = None) -> Iterator[bool]:
        """Order a bounded external commit against cancellation, release, and redelivery.

        No Jobs mutation may run on another connection from inside this scope.
        The database clock decides admission after acquiring the writer lock.
        The context may be entered in a helper thread and closed after an async catalog commit.
        """
        placeholder = "%s" if self.backend == "postgres" else "?"
        condition = self._live_lease_condition(placeholder, cancel_requested=cancel_requested)
        params: tuple[int | str, ...] = (int(job_id), lease_id)
        if cancelled_uuid is not None:
            if not cancel_requested:
                raise ValueError("Terminal cancellation requires a cancellation guard")
            # Explicit Jobs cancellation clears the lease. The exact terminal UUID remains authoritative.
            condition = f"({condition} OR (status = 'cancelled' AND uuid = {placeholder}))"
            params += (cancelled_uuid,)
        with self._locked_job_condition(job_id, condition, params) as matches:
            yield matches

    @contextlib.contextmanager
    def lock_terminal_job(self, job_id: int, job_uuid: str, status: str) -> Iterator[bool]:
        """Order cleanup of a linked business record against operator replay, deletion and archival."""
        if status not in {"failed", "quarantined", "cancelled"}:
            raise ValueError("A terminal job status is required")
        p = "%s" if self.backend == "postgres" else "?"
        with self._locked_job_condition(job_id, f"uuid = {p} AND status = {p}", (int(job_id), job_uuid, status)) as matches:
            yield matches

    @contextlib.contextmanager
    def _locked_job_condition(self, job_id: int, condition: str, params: tuple) -> Iterator[bool]:
        placeholder = "%s" if self.backend == "postgres" else "?"
        query = f"SELECT 1 FROM jobs WHERE id = {placeholder} AND {condition}"  # nosec B608
        conn = self._connect(check_same_thread=False)
        try:
            if self.backend == "postgres":
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    cur.execute("SELECT id FROM jobs WHERE id = %s FOR UPDATE", (int(job_id),))
                    cur.execute(query, params)
                    yield cur.fetchone() is not None
            else:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(query, params).fetchone()
                yield row is not None
        finally:
            conn.close()

    def owns_live_lease(self, job_id: int, lease_id: str) -> bool:
        """Read whether this exact lease can still admit work."""
        if not lease_id:
            return False
        postgres = self.backend == "postgres"
        placeholder = "%s" if postgres else "?"
        where = self._live_lease_condition(placeholder)
        statement = f"SELECT 1 FROM jobs WHERE id = {placeholder} AND {where}"  # nosec B608
        conn = self._connect()
        try:
            if postgres:
                with self._pg_cursor(conn) as cur:
                    cur.execute(statement, (int(job_id), lease_id))
                    return cur.fetchone() is not None
            return conn.execute(statement, (int(job_id), lease_id)).fetchone() is not None
        finally:
            conn.close()

    def update_job_progress(
        self,
        job_id: int,
        *,
        progress_percent: float | None = None,
        progress_message: str | None = None,
        lease_id: str | None = None,
        preserve_progress_at: float | None = None,
        active_only: bool = False,
        delivery_token: str | None = None,
    ) -> bool:
        """Update progress without renewing the lease or rolling back an admitted phase."""
        if lease_id == "" or (progress_percent is None and progress_message is None):
            return False
        if progress_percent is not None:
            progress_percent = max(0.0, min(100.0, float(progress_percent)))
        if progress_message is not None:
            progress_message = str(progress_message)

        postgres = self.backend == "postgres"
        placeholder = "%s" if postgres else "?"
        updated_at = "NOW()" if postgres else "DATETIME('now')"
        preserve = (
            preserve_progress_at is not None
            and (progress_percent is None or progress_percent < preserve_progress_at)
        )
        sets = []
        params: list[Any] = []
        for field, value in (("progress_percent", progress_percent), ("progress_message", progress_message)):
            if value is None:
                continue
            if preserve:
                sets.append(
                    f"{field} = CASE WHEN progress_percent >= {placeholder} THEN {field} ELSE {placeholder} END"
                )
                params.append(preserve_progress_at)
            else:
                sets.append(f"{field} = {placeholder}")
            params.append(value)
        params.append(int(job_id))
        where = f"id = {placeholder}"
        if lease_id is not None:
            where += f" AND {self._live_lease_condition(placeholder)}"
            params.append(lease_id)
        if active_only:
            where += " AND status IN ('queued', 'processing')"
            where += f" AND (completion_token IS NULL OR completion_token = {placeholder})"
            params.append(delivery_token)
            if progress_percent is not None:
                where += f" AND (progress_percent IS NULL OR progress_percent <= {placeholder})"
                params.append(progress_percent)
        statement = f"UPDATE jobs SET {', '.join(sets)}, updated_at = {updated_at} WHERE {where}"  # nosec B608

        conn = self._connect()
        try:
            if postgres:
                with conn, self._pg_cursor(conn) as cur:
                    if lease_id is not None:
                        # Evaluate expiration only after competing row writers release their lock.
                        cur.execute("SELECT id FROM jobs WHERE id = %s AND lease_id = %s FOR UPDATE", (job_id, lease_id))
                    cur.execute(statement, tuple(params))
                    return int(cur.rowcount) > 0
            with conn:
                if lease_id is not None:
                    conn.execute("BEGIN IMMEDIATE")
                return int(conn.execute(statement, tuple(params)).rowcount) > 0
        finally:
            conn.close()

    def update_job_result(
        self,
        job_id: int,
        *,
        result: dict[str, Any],
        merge: bool = True,
        active_only: bool = False,
        delivery_token: str | None = None,
    ) -> bool:
        """Update the result payload on a job without changing status."""
        if result is None:
            return False
        job = self.get_job(int(job_id))
        if not job:
            return False
        existing = job.get("result")
        if merge and isinstance(existing, dict) and isinstance(result, dict):
            res_obj: dict[str, Any] = dict(existing)
            res_obj.update(result)
        else:
            res_obj = result

        max_bytes = int(os.getenv("JOBS_MAX_JSON_BYTES", "1048576") or "1048576")
        truncate = JobManager._is_truthy(os.getenv("JOBS_JSON_TRUNCATE", ""))
        try:
            res_json = json.dumps(res_obj)
        except (TypeError, ValueError) as exc:
            raise ValueError("Result payload must be JSON-serializable") from exc  # noqa: TRY003
        res_bytes = len(res_json.encode("utf-8"))
        if res_bytes > max_bytes:
            if truncate:
                res_obj = {"_truncated": True, "len_bytes": res_bytes}
            else:
                raise ValueError(f"Result too large: {res_bytes} bytes > limit {max_bytes}")  # noqa: TRY003

        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            res_obj = self._maybe_encrypt_json(res_obj, str(job.get("domain")))

        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "UPDATE jobs SET result = %s::jsonb, updated_at = NOW() WHERE id = %s "
                        "AND (NOT %s OR (status IN ('queued', 'processing') AND (completion_token IS NULL OR completion_token = %s)))",
                        (json.dumps(res_obj) if res_obj is not None else None, int(job_id), active_only, delivery_token),
                    )
                    return int(cur.rowcount) > 0
            else:
                with conn:
                    cur = conn.execute(
                        "UPDATE jobs SET result = ?, updated_at = DATETIME('now') WHERE id = ? "
                        "AND (NOT ? OR (status IN ('queued', 'processing') AND (completion_token IS NULL OR completion_token = ?)))",
                        (json.dumps(res_obj) if res_obj is not None else None, int(job_id), active_only, delivery_token),
                    )
                    return (cur.rowcount or 0) > 0
        finally:
            conn.close()

    def terminalize_job_from_worker(
        self,
        *,
        job_id: int,
        job_uuid: str,
        owner_user_id: str,
        domain: str,
        queue: str,
        job_type: str,
        worker_id: str,
        lease_id: str,
        completion_token: str,
        status: str,
        error_code: str,
        error_message: str,
    ) -> str:
        """Apply one exact worker terminal CAS without numeric-ID fallback."""
        if not _is_slides_generation_scope(domain, queue, job_type):
            return "CONFLICT"
        if status not in {"failed", "cancelled"}:
            raise ValueError("terminal status must be failed or cancelled")
        if not isinstance(error_code, str) or re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}", error_code) is None:
            raise ValueError("terminal error_code is invalid")
        if not isinstance(error_message, str) or len(error_message) > 1024:
            raise ValueError("terminal error_message exceeds 1024 characters")
        correlations = (
            job_uuid,
            owner_user_id,
            domain,
            queue,
            job_type,
            worker_id,
            lease_id,
            completion_token,
        )
        if not all(isinstance(value, str) and value for value in correlations):
            raise ValueError("terminal correlation values must be nonblank strings")

        event_type = "job.failed" if status == "failed" else "job.cancelled"
        event_attrs = {"error_code": error_code} if status == "failed" else {"reason": error_message, "terminal": True}
        applied_job: dict[str, Any] | None = None
        row = None
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        UPDATE jobs
                        SET status=%s, error_code=%s, error_message=%s, last_error=NULL,
                            completion_token=%s, completed_at=NOW(), leased_until=NULL,
                            cancelled_at=CASE WHEN %s='cancelled' THEN NOW() ELSE cancelled_at END,
                            cancellation_reason=CASE WHEN %s='cancelled' THEN %s ELSE cancellation_reason END
                        WHERE id=%s AND status='processing' AND uuid=%s
                          AND owner_user_id IS NOT DISTINCT FROM %s
                          AND domain=%s AND queue=%s AND job_type=%s
                          AND worker_id=%s AND lease_id=%s
                          AND leased_until > NOW()
                          AND (completion_token IS NULL OR completion_token=%s)
                        RETURNING *
                        """,
                        (
                            status,
                            error_code,
                            error_message,
                            completion_token,
                            status,
                            status,
                            error_message,
                            int(job_id),
                            job_uuid,
                            owner_user_id,
                            domain,
                            queue,
                            job_type,
                            worker_id,
                            lease_id,
                            completion_token,
                        ),
                    )
                    applied = cur.fetchone()
                    if applied is not None:
                        applied_job = dict(applied)
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            cur.execute(
                                "UPDATE job_counters SET processing_count = "
                                "GREATEST(processing_count - 1, 0), updated_at = NOW() "
                                "WHERE domain=%s AND queue=%s AND job_type=%s",
                                (domain, queue, job_type),
                            )
                        cur.execute(
                            "INSERT INTO job_events("
                            "job_id, domain, queue, job_type, event_type, attrs_json, "
                            "owner_user_id, request_id, trace_id, created_at"
                            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())",
                            (
                                int(job_id),
                                domain,
                                queue,
                                job_type,
                                event_type,
                                json.dumps(event_attrs),
                                owner_user_id,
                                applied_job.get("request_id"),
                                applied_job.get("trace_id"),
                            ),
                        )
                    else:
                        cur.execute("SELECT * FROM jobs WHERE id=%s", (int(job_id),))
                        row = cur.fetchone()
            else:
                now_utc = self._clock.now_utc().astimezone(_tz.utc)
                now_sql = now_utc.strftime("%Y-%m-%d %H:%M:%S")
                with conn:
                    updated = conn.execute(
                        """
                        UPDATE jobs
                        SET status=?, error_code=?, error_message=?, last_error=NULL, completion_token=?,
                            completed_at=?, leased_until=NULL,
                            cancelled_at=CASE WHEN ?='cancelled' THEN ? ELSE cancelled_at END,
                            cancellation_reason=CASE WHEN ?='cancelled' THEN ? ELSE cancellation_reason END
                        WHERE id=? AND status='processing' AND uuid=?
                          AND owner_user_id IS ?
                          AND domain=? AND queue=? AND job_type=?
                          AND worker_id=? AND lease_id=?
                          AND leased_until > ?
                          AND (completion_token IS NULL OR completion_token=?)
                        """,
                        (
                            status,
                            error_code,
                            error_message,
                            completion_token,
                            now_sql,
                            status,
                            now_sql,
                            status,
                            error_message,
                            int(job_id),
                            job_uuid,
                            owner_user_id,
                            domain,
                            queue,
                            job_type,
                            worker_id,
                            lease_id,
                            now_sql,
                            completion_token,
                        ),
                    )
                    if updated.rowcount == 1:
                        applied = conn.execute(
                            "SELECT * FROM jobs WHERE id=?",
                            (int(job_id),),
                        ).fetchone()
                        if applied is None:
                            raise RuntimeError("terminalized job disappeared before bookkeeping")
                        applied_job = dict(applied)
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            conn.execute(
                                "UPDATE job_counters SET processing_count = "
                                "CASE WHEN processing_count>0 THEN processing_count-1 ELSE 0 END, "
                                "updated_at = DATETIME('now') "
                                "WHERE domain=? AND queue=? AND job_type=?",
                                (domain, queue, job_type),
                            )
                        conn.execute(
                            "INSERT INTO job_events("
                            "job_id, domain, queue, job_type, event_type, attrs_json, "
                            "owner_user_id, request_id, trace_id, created_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, DATETIME('now'))",
                            (
                                int(job_id),
                                domain,
                                queue,
                                job_type,
                                event_type,
                                json.dumps(event_attrs),
                                owner_user_id,
                                applied_job.get("request_id"),
                                applied_job.get("trace_id"),
                            ),
                        )
                    else:
                        row = conn.execute(
                            "SELECT * FROM jobs WHERE id=?",
                            (int(job_id),),
                        ).fetchone()
            if applied_job is not None:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    self._update_gauges(domain=domain, queue=queue, job_type=job_type)
                if status == "failed":
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        increment_failures(applied_job, reason="terminal")
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        from .metrics import increment_failures_by_code

                        increment_failures_by_code(applied_job, error_code)
                else:
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        increment_cancelled(applied_job)
                if not JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", "")):
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        emit_job_event(event_type, job=applied_job, attrs=event_attrs)
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    submit_job_audit_event(event_type, job=applied_job, attrs=event_attrs)
                return "APPLIED"
            if row is None:
                return "MISSING"
            stored = dict(row)
            stable_correlation = (
                stored.get("uuid") == job_uuid
                and stored.get("owner_user_id") == owner_user_id
                and stored.get("domain") == domain
                and stored.get("queue") == queue
                and stored.get("job_type") == job_type
            )
            exact_correlation = (
                stable_correlation and stored.get("worker_id") == worker_id and stored.get("lease_id") == lease_id
            )
            identical_terminal = (
                stored.get("status") == status
                and stored.get("completion_token") == completion_token
                and stored.get("error_code") == error_code
                and stored.get("error_message") == error_message
            )
            if exact_correlation and identical_terminal:
                return "IDEMPOTENT"
            terminal_status = stored.get("status")
            worker_terminal_winner = (
                exact_correlation
                and terminal_status in {"failed", "cancelled"}
                and stored.get("completion_token") == stored.get("lease_id")
                and stored.get("last_error") is None
                and stored.get("completed_at") is not None
            )
            if (
                stable_correlation
                and terminal_status in {"failed", "cancelled", "quarantined"}
                and not worker_terminal_winner
            ):
                return "ALREADY_TERMINAL"
            return "CONFLICT"
        finally:
            conn.close()

    def terminalize_slides_generation_job_from_reconciler(
        self,
        *,
        job_uuid: str,
        owner_user_id: str,
        expected_status: str,
        status: str,
        error_code: str,
        error_message: str,
        completion_token: str,
        job_id: int | None = None,
        require_processing_lease_expired: bool = False,
    ) -> str:
        """Apply one UUID-authoritative Slides reconciliation terminal CAS."""
        if expected_status not in {"queued", "processing"}:
            raise ValueError("reconciler expected status must be queued or processing")
        if status not in {"failed", "cancelled"}:
            raise ValueError("terminal status must be failed or cancelled")
        if not isinstance(error_code, str) or re.fullmatch(r"[a-z][a-z0-9_.-]{0,127}", error_code) is None:
            raise ValueError("terminal error_code is invalid")
        if not isinstance(error_message, str) or len(error_message) > 1024:
            raise ValueError("terminal error_message exceeds 1024 characters")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (job_uuid, owner_user_id, completion_token)
        ):
            raise ValueError("terminal correlation values must be nonblank strings")
        if job_id is not None and (
            isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0
        ):
            raise ValueError("job_id hint must be a positive integer")
        if not isinstance(require_processing_lease_expired, bool):
            raise ValueError("require_processing_lease_expired must be a boolean")

        domain = _SLIDES_GENERATION_DOMAIN
        queue = _SLIDES_GENERATION_QUEUE
        job_type = _SLIDES_GENERATION_JOB_TYPE
        event_type = "job.failed" if status == "failed" else "job.cancelled"
        event_attrs = (
            {"error_code": error_code}
            if status == "failed"
            else {"reason": error_message, "terminal": True}
        )
        applied_job: dict[str, Any] | None = None
        row = None
        unsafe_correlation = False
        conn = self._connect()
        try:
            if self.backend == "postgres":
                lease_clause = (
                    " AND (leased_until IS NULL OR leased_until <= NOW())"
                    if expected_status == "processing" and require_processing_lease_expired
                    else ""
                )
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (
                            self._pg_advisory_key(
                                *_SLIDES_GENERATION_CORRELATION_LOCK_PARTS
                            ),
                        ),
                    )
                    if not self._slides_generation_ready_in_connection(
                        conn,
                        cursor=cur,
                    ):
                        raise SlidesGenerationJobsUnavailableError(
                            "presentation.generate Jobs coordination is unavailable"
                        )
                    cur.execute(
                        "SELECT * FROM jobs WHERE uuid=%s "
                        "ORDER BY id LIMIT 2 FOR UPDATE",
                        (job_uuid,),
                    )
                    authority_rows = list(cur.fetchall() or [])
                    if len(authority_rows) > 1:
                        cur.execute(
                            """
                            UPDATE slides_standalone_reconciliation
                            SET diagnostic_code=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_code
                                  ELSE 'ambiguous_generation_legacy_row' END,
                                diagnostic_count=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_count
                                  ELSE GREATEST(diagnostic_count, %s) END,
                                diagnostic_at=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_at ELSE NOW() END
                            WHERE singleton_id=1
                            """,
                            (len(authority_rows),),
                        )
                        unsafe_correlation = True
                    row = authority_rows[0] if authority_rows else None
                    authority_id = (
                        int(row["id"])
                        if row is not None and not unsafe_correlation
                        else None
                    )
                    params: list[Any] = [
                        status,
                        error_code,
                        error_message,
                        completion_token,
                        status,
                        status,
                        error_message,
                        job_uuid,
                        owner_user_id,
                        domain,
                        queue,
                        job_type,
                        expected_status,
                        (
                            job_id
                            if job_id is not None and not unsafe_correlation
                            else authority_id
                        ),
                    ]
                    params.append(completion_token)
                    cur.execute(
                        (
                            "UPDATE jobs SET status=%s, error_code=%s, error_message=%s, "
                            "completion_token=%s, completed_at=NOW(), leased_until=NULL, "
                            "cancelled_at=CASE WHEN %s='cancelled' THEN NOW() ELSE cancelled_at END, "
                            "cancellation_reason=CASE WHEN %s='cancelled' THEN %s ELSE cancellation_reason END "
                            "WHERE uuid=%s AND owner_user_id IS NOT DISTINCT FROM %s "
                            "AND domain=%s AND queue=%s AND job_type=%s AND status=%s "
                            f"AND id=%s{lease_clause} "  # nosec B608
                            "AND (completion_token IS NULL OR completion_token=%s) RETURNING *"
                        ),
                        tuple(params),
                    )
                    applied = cur.fetchone()
                    if applied is not None:
                        applied_job = dict(applied)
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            available_at = _parse_dt(applied_job.get("available_at"))
                            if available_at is not None and available_at.tzinfo is None:
                                available_at = available_at.replace(tzinfo=_tz.utc)
                            scheduled = available_at is not None and available_at > self._clock.now_utc()
                            ready_delta = int(expected_status == "queued" and not scheduled)
                            scheduled_delta = int(expected_status == "queued" and scheduled)
                            processing_delta = int(expected_status == "processing")
                            cur.execute(
                                "UPDATE job_counters SET "
                                "ready_count=GREATEST(ready_count - %s, 0), "
                                "scheduled_count=GREATEST(scheduled_count - %s, 0), "
                                "processing_count=GREATEST(processing_count - %s, 0), "
                                "updated_at=NOW() WHERE domain=%s AND queue=%s AND job_type=%s",
                                (
                                    ready_delta,
                                    scheduled_delta,
                                    processing_delta,
                                    domain,
                                    queue,
                                    job_type,
                                ),
                            )
                        cur.execute(
                            "INSERT INTO job_events("
                            "job_id, domain, queue, job_type, event_type, attrs_json, "
                            "owner_user_id, request_id, trace_id, created_at"
                            ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())",
                            (
                                int(applied_job["id"]),
                                domain,
                                queue,
                                job_type,
                                event_type,
                                json.dumps(event_attrs),
                                owner_user_id,
                                applied_job.get("request_id"),
                                applied_job.get("trace_id"),
                            ),
                        )
            else:
                now_utc = self._clock.now_utc().astimezone(_tz.utc)
                now_sql = now_utc.strftime("%Y-%m-%d %H:%M:%S")
                lease_clause = (
                    " AND (leased_until IS NULL OR DATETIME(leased_until) <= DATETIME(?))"
                    if expected_status == "processing" and require_processing_lease_expired
                    else ""
                )
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if not self._slides_generation_ready_in_connection(conn):
                        raise SlidesGenerationJobsUnavailableError(
                            "presentation.generate Jobs coordination is unavailable"
                        )
                    authority_rows = list(
                        conn.execute(
                            "SELECT * FROM jobs WHERE uuid=? ORDER BY id LIMIT 2",
                            (job_uuid,),
                        ).fetchall()
                    )
                    if len(authority_rows) > 1:
                        conn.execute(
                            """
                            UPDATE slides_standalone_reconciliation
                            SET diagnostic_code=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_code
                                  ELSE 'ambiguous_generation_legacy_row' END,
                                diagnostic_count=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_count
                                  ELSE MAX(diagnostic_count, ?) END,
                                diagnostic_at=CASE
                                  WHEN diagnostic_code='duplicate_archive_uuid'
                                  THEN diagnostic_at ELSE DATETIME('now') END
                            WHERE singleton_id=1
                            """,
                            (len(authority_rows),),
                        )
                        unsafe_correlation = True
                    row = authority_rows[0] if authority_rows else None
                    authority_id = (
                        int(row["id"])
                        if row is not None and not unsafe_correlation
                        else None
                    )
                    params = [
                        status,
                        error_code,
                        error_message,
                        completion_token,
                        now_sql,
                        status,
                        now_sql,
                        status,
                        error_message,
                        job_uuid,
                        owner_user_id,
                        domain,
                        queue,
                        job_type,
                        expected_status,
                        (
                            job_id
                            if job_id is not None and not unsafe_correlation
                            else authority_id
                        ),
                    ]
                    if lease_clause:
                        params.append(now_sql)
                    params.append(completion_token)
                    updated = conn.execute(
                        (
                            "UPDATE jobs SET status=?, error_code=?, error_message=?, "
                            "completion_token=?, completed_at=?, leased_until=NULL, "
                            "cancelled_at=CASE WHEN ?='cancelled' THEN ? ELSE cancelled_at END, "
                            "cancellation_reason=CASE WHEN ?='cancelled' THEN ? ELSE cancellation_reason END "
                            "WHERE uuid=? AND owner_user_id IS ? "
                            "AND domain=? AND queue=? AND job_type=? AND status=? "
                            f"AND id=?{lease_clause} "  # nosec B608
                            "AND (completion_token IS NULL OR completion_token=?)"
                        ),
                        tuple(params),
                    )
                    if updated.rowcount == 1:
                        applied = conn.execute(
                            "SELECT * FROM jobs WHERE uuid=?",
                            (job_uuid,),
                        ).fetchone()
                        if applied is None:
                            raise RuntimeError("terminalized job disappeared before bookkeeping")
                        applied_job = dict(applied)
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            available_at = _parse_dt(applied_job.get("available_at"))
                            if available_at is not None and available_at.tzinfo is None:
                                available_at = available_at.replace(tzinfo=_tz.utc)
                            scheduled = available_at is not None and available_at > now_utc
                            ready_delta = int(expected_status == "queued" and not scheduled)
                            scheduled_delta = int(expected_status == "queued" and scheduled)
                            processing_delta = int(expected_status == "processing")
                            conn.execute(
                                "UPDATE job_counters SET "
                                "ready_count=MAX(ready_count - ?, 0), "
                                "scheduled_count=MAX(scheduled_count - ?, 0), "
                                "processing_count=MAX(processing_count - ?, 0), "
                                "updated_at=DATETIME('now') "
                                "WHERE domain=? AND queue=? AND job_type=?",
                                (
                                    ready_delta,
                                    scheduled_delta,
                                    processing_delta,
                                    domain,
                                    queue,
                                    job_type,
                                ),
                            )
                        conn.execute(
                            "INSERT INTO job_events("
                            "job_id, domain, queue, job_type, event_type, attrs_json, "
                            "owner_user_id, request_id, trace_id, created_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, DATETIME('now'))",
                            (
                                int(applied_job["id"]),
                                domain,
                                queue,
                                job_type,
                                event_type,
                                json.dumps(event_attrs),
                                owner_user_id,
                                applied_job.get("request_id"),
                                applied_job.get("trace_id"),
                            ),
                        )
            if unsafe_correlation:
                raise SlidesGenerationJobsUnavailableError(
                    "presentation.generate correlation is unsafe"
                )
            if applied_job is not None:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    self._update_gauges(domain=domain, queue=queue, job_type=job_type)
                if status == "failed":
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        increment_failures(applied_job, reason="terminal")
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        from .metrics import increment_failures_by_code

                        increment_failures_by_code(applied_job, error_code)
                else:
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        increment_cancelled(applied_job)
                if not JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", "")):
                    with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                        emit_job_event(event_type, job=applied_job, attrs=event_attrs)
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    submit_job_audit_event(event_type, job=applied_job, attrs=event_attrs)
                return "APPLIED"
            if row is None:
                return "MISSING"
            stored = dict(row)
            exact_correlation = (
                stored.get("uuid") == job_uuid
                and stored.get("owner_user_id") == owner_user_id
                and _is_slides_generation_scope(
                    stored.get("domain"),
                    stored.get("queue"),
                    stored.get("job_type"),
                )
                and (job_id is None or stored.get("id") == job_id)
            )
            identical_terminal = (
                stored.get("status") == status
                and stored.get("completion_token") == completion_token
                and stored.get("error_code") == error_code
                and stored.get("error_message") == error_message
                and stored.get("completed_at") is not None
                and stored.get("leased_until") is None
                and (
                    status != "cancelled"
                    or (
                        stored.get("cancelled_at") is not None
                        and stored.get("cancellation_reason") == error_message
                    )
                )
            )
            if exact_correlation and identical_terminal:
                return "IDEMPOTENT"
            return "CONFLICT"
        finally:
            conn.close()

    @recovery_fence.admission()
    def complete_audio_stage(
        self,
        job: dict[str, Any],
        *,
        worker_id: str,
        next_type: str,
        queue: str,
        payload: dict[str, Any],
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Complete a live source and admit its successor, or replay the accepted lease's child."""
        source_uuid = job.get("uuid")
        owner = job.get("owner_user_id")
        lease = job.get("lease_id")
        if not (source_uuid and owner and lease and worker_id):
            return None
        successor = AudioStageSuccessor(queue=queue, job_type=next_type, payload=payload, owner=str(owner))
        applied = self._complete_job(
            int(job["id"]),
            result=result,
            worker_id=worker_id,
            lease_id=str(lease),
            completion_token=str(lease),
            expected_uuid=str(source_uuid),
            enforce=True,
            successor=successor,
        )
        if not applied:
            return None
        if successor.admission is not None:
            self._emit_create_side_effects(
                successor.admission, backend=self.backend, idempotency_key=f"audio-stage:{source_uuid}"
            )
        return successor.row

    def complete_job(
        self,
        job_id: int,
        *,
        result: dict[str, Any] | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        completion_token: str | None = None,
        expected_uuid: str | None = None,
        enforce: bool | None = None,
        require_live_lease: bool = False,
    ) -> bool:
        """Mark a job as completed and clear the lease.

        See `renew_job_lease` for enforcement semantics.
        When supplied, `expected_uuid` must match the locked row's identity.
        """
        return self._complete_job(
            job_id,
            result=result,
            worker_id=worker_id,
            lease_id=lease_id,
            completion_token=completion_token,
            expected_uuid=expected_uuid,
            enforce=enforce,
            require_live_lease=require_live_lease,
        )

    def _complete_job(
        self,
        job_id: int,
        *,
        result: dict[str, Any] | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        completion_token: str | None = None,
        expected_uuid: str | None = None,
        enforce: bool | None = None,
        successor: AudioStageSuccessor | None = None,
        require_live_lease: bool = False,
    ) -> bool:
        # Strong exactly-once finalize (optional): require a completion_token when enabled
        if (
            JobManager._is_truthy(os.getenv("JOBS_REQUIRE_COMPLETION_TOKEN", ""))
            and not completion_token
        ):
            raise ValueError("completion_token required by JOBS_REQUIRE_COMPLETION_TOKEN")  # noqa: TRY003
        if enforce is None:
            enforce = self._should_enforce_ack()
        outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
        res_obj = _bounded_completion_result(result) if successor is None else None
        # For continuations the SQL CAS also checks the database clock, even when
        # a stale worker still possesses the unreclaimed source lease token.
        res_ok = False
        post_commit_side_effects: list[
            tuple[Any, tuple[Any, ...], dict[str, Any]]
        ] = []
        # Optional encryption at rest for result (requires domain; will be resolved per-backend)
        conn = self._connect()
        _test_mode = _is_test_mode()
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(
                        conn, where="id=%s", params=(int(job_id),), expected_uuid=expected_uuid
                    ) as (cur, mutation):
                        if expected_uuid is not None and int(job_id) not in mutation.rows:
                            return False
                        if _test_mode:
                            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                                logger.info(
                                    f"[JM TEST MUT] complete_job enter job_id={job_id} enforce={enforce} backend=pg"
                                )
                        # Lock the authoritative row before classification or mutation.
                        cur.execute(
                            "SELECT id, uuid, status, completion_token, worker_id, lease_id, "
                            "domain, queue, job_type, available_at, started_at, acquired_at, "
                            "trace_id, request_id, owner_user_id, batch_group, created_at FROM jobs WHERE id = %s "
                            f"AND ({mutation.where}) FOR UPDATE",  # nosec B608 - closed resource identity predicate; values bound.
                            (int(job_id), *mutation.params),
                        )
                        base = cur.fetchone()
                        if base is None:
                            return False
                        stored_uuid = base.get("uuid")
                        if (
                            expected_uuid is not None
                            and str(stored_uuid or "") != str(expected_uuid)
                        ):
                            return False
                        if not mutation.completion_allowed(int(job_id), worker_id, lease_id, expected_uuid):
                            return False
                        st = str(base.get("status"))
                        ct = base.get("completion_token")
                        if st in {"completed", "failed", "cancelled", "quarantined"}:
                            # A token only replays the operation that produced its state.
                            replay = bool(
                                st == "completed"
                                and completion_token
                                and ct
                                and str(ct) == str(completion_token)
                            )
                            if replay and successor is not None:
                                successor.resolve(self, conn, cur, dict(base), replay=True)
                            return replay
                        if successor is not None:
                            res_obj = _bounded_completion_result(result)
                        # Apply encryption if configured (domain available from base)
                        try:
                            if base:
                                res_obj = self._maybe_encrypt_json(res_obj, str(base.get("domain")))
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        if require_live_lease and not self._locked_worker_lease_is_live(cur, job_id, lease_id):
                            return False
                        completed_from_processing = False
                        completed_from_queued = False
                        ok = False
                        result_json = json.dumps(res_obj) if res_obj is not None else None
                        if st == "processing" and enforce:
                            cur.execute(
                                (
                                    "UPDATE jobs SET status = 'completed', result = %s::jsonb, completed_at = NOW(), completion_token = %s, "
                                    "leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = %s AND uuid IS NOT DISTINCT FROM %s AND status = 'processing' AND worker_id = %s AND lease_id = %s AND (completion_token IS NULL OR completion_token = %s) "
                                    "AND (NOT %s OR (cancel_requested_at IS NULL AND leased_until > clock_timestamp()))"
                                ),
                                (
                                    result_json,
                                    completion_token,
                                    int(job_id),
                                    stored_uuid,
                                    worker_id,
                                    lease_id,
                                    completion_token,
                                    successor is not None,
                                ),
                            )
                            ok = cur.rowcount > 0
                            completed_from_processing = ok
                        elif st == "processing":
                            cur.execute(
                                "UPDATE jobs SET status = 'completed', result = %s::jsonb, completed_at = NOW(), completion_token = COALESCE(completion_token, %s), leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = %s AND uuid IS NOT DISTINCT FROM %s AND status = 'processing' AND (completion_token IS NULL OR completion_token = %s)",
                                (
                                    result_json,
                                    completion_token,
                                    int(job_id),
                                    stored_uuid,
                                    completion_token,
                                ),
                            )
                            completed_from_processing = cur.rowcount > 0
                            ok = completed_from_processing
                        elif st == "queued" and not enforce:
                            allow = {
                                d.strip().lower()
                                for d in os.getenv(
                                    "JOBS_ADMIN_COMPLETE_QUEUED_ALLOW_DOMAINS",
                                    "chatbooks,embeddings",
                                ).split(",")
                                if d.strip()
                            }
                            if str(base.get("domain") or "").lower() in allow:
                                cur.execute(
                                    "UPDATE jobs SET status = 'completed', result = %s::jsonb, completed_at = NOW(), completion_token = COALESCE(completion_token, %s), leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = %s AND uuid IS NOT DISTINCT FROM %s AND status = 'queued' AND (completion_token IS NULL OR completion_token = %s)",
                                    (
                                        result_json,
                                        completion_token,
                                        int(job_id),
                                        stored_uuid,
                                        completion_token,
                                    ),
                                )
                                completed_from_queued = cur.rowcount > 0
                                ok = completed_from_queued
                        if ok and successor is not None:
                            successor.resolve(self, conn, cur, dict(base), replay=False)
                        if not ok and completion_token:
                            cur.execute(
                                "SELECT completion_token, status FROM jobs "
                                "WHERE id = %s AND uuid IS NOT DISTINCT FROM %s",
                                (int(job_id), stored_uuid),
                            )
                            chk = cur.fetchone()
                            if (
                                chk
                                and chk.get("completion_token")
                                and str(chk["completion_token"]) == str(completion_token)
                                and str(chk.get("status")) == "completed"
                            ):
                                return True
                        if _test_mode:
                            try:
                                cur.execute("SELECT id, status FROM jobs WHERE id = %s", (int(job_id),))
                                _r = cur.fetchone()
                                cur.execute("SELECT COUNT(*) AS c FROM jobs")
                                _total = (cur.fetchone() or {}).get("c", 0)
                                cur.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status")
                                _rows = cur.fetchall() or []
                                _dist = {str(x.get("status")): int(x.get("c") or 0) for x in _rows}
                                logger.info(
                                    f"[JM TEST MUT] complete_job affected ok={bool(ok)} row={(dict(_r) if _r else None)} total={_total} dist={_dist}"
                                )
                            except _JOB_NONCRITICAL_EXCEPTIONS:
                                pass
                        # Truncation metric (PG)
                        try:
                            if base and ok and isinstance(res_obj, dict) and res_obj.get("_truncated"):
                                dtmp = dict(base)
                                post_commit_side_effects.append(
                                    (
                                        increment_json_truncated,
                                        (
                                            {
                                                "domain": dtmp.get("domain"),
                                                "queue": dtmp.get("queue"),
                                                "job_type": dtmp.get("job_type"),
                                            },
                                            "result",
                                        ),
                                        {},
                                    )
                                )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        # Metrics: duration + counters
                        try:
                            if base and ok:
                                d = dict(base)
                                started_at = d.get("started_at") or d.get("acquired_at")
                                if isinstance(started_at, str):
                                    started_at = _parse_dt(started_at)
                                post_commit_side_effects.append(
                                    (
                                        observe_duration,
                                        (
                                            {
                                                "domain": d.get("domain"),
                                                "queue": d.get("queue"),
                                                "job_type": d.get("job_type"),
                                                "trace_id": d.get("trace_id"),
                                                "request_id": d.get("request_id"),
                                            },
                                            started_at,
                                            self._clock.now_utc(),
                                        ),
                                        {},
                                    )
                                )
                                post_commit_side_effects.append(
                                    (
                                        increment_completed,
                                        (
                                            {
                                                "domain": d.get("domain"),
                                                "queue": d.get("queue"),
                                                "job_type": d.get("job_type"),
                                            },
                                        ),
                                        {},
                                    )
                                )
                                post_commit_side_effects.append(
                                    (
                                        self._update_gauges,
                                        (),
                                        {
                                            "domain": d.get("domain"),
                                            "queue": d.get("queue"),
                                            "job_type": d.get("job_type"),
                                        },
                                    )
                                )
                                post_commit_side_effects.append(
                                    (_record_job_span, ("job.complete", d), {})
                                )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        if (
                            base
                            and ok
                            and JobManager._is_truthy(
                                os.getenv("JOBS_COUNTERS_ENABLED", "")
                            )
                        ):
                            d_counter = dict(base)
                            if completed_from_processing:
                                cur.execute(
                                    "UPDATE job_counters SET processing_count = GREATEST(processing_count - 1, 0), updated_at = NOW() WHERE domain=%s AND queue=%s AND job_type=%s",
                                    (
                                        d_counter.get("domain"),
                                        d_counter.get("queue"),
                                        d_counter.get("job_type"),
                                    ),
                                )
                            elif completed_from_queued:
                                is_sched = d_counter.get("available_at") is not None
                                cur.execute(
                                    (
                                        "UPDATE job_counters SET ready_count = GREATEST(ready_count - %s, 0), scheduled_count = GREATEST(scheduled_count - %s, 0), updated_at = NOW() "
                                        "WHERE domain=%s AND queue=%s AND job_type=%s"
                                    ),
                                    (
                                        int(not is_sched),
                                        int(is_sched),
                                        d_counter.get("domain"),
                                        d_counter.get("queue"),
                                        d_counter.get("job_type"),
                                    ),
                                )
                            if cur.rowcount == 0:
                                _reconcile_lifecycle_counter_row(
                                    cur,
                                    backend=self.backend,
                                    domain=d_counter.get("domain"),
                                    queue=d_counter.get("queue"),
                                    job_type=d_counter.get("job_type"),
                                )
                        if base and ok:
                            d_ev = dict(base)
                            self._stage_completion_sla_breach(
                                cur,
                                job_id=int(job_id),
                                job=d_ev,
                                outbox_enabled=outbox_enabled,
                                side_effects=post_commit_side_effects,
                            )
                            ev = {
                                "id": int(job_id),
                                "domain": d_ev.get("domain"),
                                "queue": d_ev.get("queue"),
                                "job_type": d_ev.get("job_type"),
                                "owner_user_id": d_ev.get("owner_user_id"),
                                "request_id": d_ev.get("request_id"),
                                "trace_id": d_ev.get("trace_id"),
                            }
                            if outbox_enabled:
                                _insert_lifecycle_event(
                                    cur,
                                    backend=self.backend,
                                    event_type="job.completed",
                                    job=ev,
                                )
                            _queue_lifecycle_event_observer(
                                post_commit_side_effects,
                                event_type="job.completed",
                                job=ev,
                            )
                            mutation.finish()
                            _commit_postgres_transaction(
                                conn,
                                operation="job completion",
                            )
                            _run_post_commit_side_effects(post_commit_side_effects)
                            post_commit_side_effects.clear()
                        res_ok = ok
                        # fall through to finally and return
            else:
                with self._resource_sqlite_transaction(
                    conn, where="id=?", params=(int(job_id),), expected_uuid=expected_uuid
                ) as mutation:
                    if expected_uuid is not None and int(job_id) not in mutation.rows:
                        return False
                    if _test_mode:
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            logger.info(
                                f"[JM TEST MUT] complete_job enter job_id={job_id} enforce={enforce} backend=sqlite"
                            )
                    # Reserve the writer before loading authoritative completion facts.
                    row = conn.execute(
                        "SELECT id, uuid, status, completion_token, worker_id, lease_id, "
                        "domain, queue, job_type, available_at, started_at, acquired_at, "
                        "trace_id, request_id, owner_user_id, batch_group, created_at FROM jobs WHERE id = ?",
                        (job_id,),
                    ).fetchone()
                    if row is None:
                        return False
                    base = dict(row)
                    stored_uuid = base.get("uuid")
                    if (
                        expected_uuid is not None
                        and str(stored_uuid or "") != str(expected_uuid)
                    ):
                        return False
                    if not mutation.completion_allowed(int(job_id), worker_id, lease_id, expected_uuid):
                        return False
                    st = str(base.get("status"))
                    ct = base.get("completion_token")
                    if st in {"completed", "failed", "cancelled", "quarantined"}:
                        replay = bool(
                            st == "completed"
                            and completion_token
                            and ct
                            and str(ct) == str(completion_token)
                        )
                        if replay and successor is not None:
                            successor.resolve(self, conn, conn, dict(base), replay=True)
                        return replay
                    if successor is not None:
                        res_obj = _bounded_completion_result(result)
                    # Apply encryption if configured
                    try:
                        res_obj = self._maybe_encrypt_json(res_obj, str(base.get("domain")))
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                    if require_live_lease and not self._locked_worker_lease_is_live(conn.cursor(), job_id, lease_id):
                        return False
                    completed_from_processing = False
                    completed_from_queued = False
                    ok = False
                    result_json = json.dumps(res_obj) if res_obj is not None else None
                    if st == "processing" and enforce:
                        conn.execute(
                            (
                                "UPDATE jobs SET status = 'completed', result = ?, completed_at = DATETIME('now'), completion_token = ?, "
                                "leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = ? AND uuid IS ? AND status = 'processing' AND worker_id = ? AND lease_id = ? AND (completion_token IS NULL OR completion_token = ?) "
                                "AND (NOT ? OR (cancel_requested_at IS NULL AND julianday(leased_until) > julianday('now')))"
                            ),
                            (
                                result_json,
                                completion_token,
                                job_id,
                                stored_uuid,
                                worker_id,
                                lease_id,
                                completion_token,
                                successor is not None,
                            ),
                        )
                        cur = conn.execute("SELECT changes()")
                        ok = (cur.fetchone()[0] or 0) > 0
                        completed_from_processing = ok
                    elif st == "processing":
                        conn.execute(
                            (
                                "UPDATE jobs SET status = 'completed', result = ?, completed_at = DATETIME('now'), completion_token = COALESCE(completion_token, ?), leased_until = NULL, worker_id = NULL, lease_id = NULL "
                                "WHERE id = ? AND uuid IS ? AND status = 'processing' AND (completion_token IS NULL OR completion_token = ?)"
                            ),
                            (
                                result_json,
                                completion_token,
                                job_id,
                                stored_uuid,
                                completion_token,
                            ),
                        )
                        cur = conn.execute("SELECT changes()")
                        completed_from_processing = (cur.fetchone()[0] or 0) > 0
                        ok = completed_from_processing
                    elif st == "queued" and not enforce:
                        allow = {
                            d.strip().lower()
                            for d in os.getenv(
                                "JOBS_ADMIN_COMPLETE_QUEUED_ALLOW_DOMAINS",
                                "chatbooks,embeddings",
                            ).split(",")
                            if d.strip()
                        }
                        if str(base.get("domain") or "").lower() in allow:
                            conn.execute(
                                (
                                    "UPDATE jobs SET status = 'completed', result = ?, completed_at = DATETIME('now'), completion_token = COALESCE(completion_token, ?), leased_until = NULL, worker_id = NULL, lease_id = NULL "
                                    "WHERE id = ? AND uuid IS ? AND status = 'queued' AND (completion_token IS NULL OR completion_token = ?)"
                                ),
                                (
                                    result_json,
                                    completion_token,
                                    job_id,
                                    stored_uuid,
                                    completion_token,
                                ),
                            )
                            cur2 = conn.execute("SELECT changes()")
                            completed_from_queued = (cur2.fetchone()[0] or 0) > 0
                            ok = completed_from_queued
                    if ok and successor is not None:
                        successor.resolve(self, conn, conn, dict(base), replay=False)
                    if not ok and completion_token:
                        chk = conn.execute(
                            "SELECT completion_token, status FROM jobs "
                            "WHERE id = ? AND uuid IS ?",
                            (job_id, stored_uuid),
                        ).fetchone()
                        if (
                            chk
                            and chk[0]
                            and str(chk[0]) == str(completion_token)
                            and str(chk[1]) == "completed"
                        ):
                            return True
                    if _test_mode:
                        try:
                            _r = conn.execute("SELECT id, status FROM jobs WHERE id = ?", (int(job_id),)).fetchone()
                            _total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                            _dist = {
                                str(r[0]): int(r[1])
                                for r in conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()
                            }
                            logger.info(
                                f"[JM TEST MUT] complete_job affected ok={bool(ok)} row={(dict(_r) if _r else None)} total={int(_total)} dist={_dist}"
                            )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                    # Truncation metric (SQLite)
                    try:
                        if ok and isinstance(res_obj, dict) and res_obj.get("_truncated"):
                            post_commit_side_effects.append(
                                (
                                    increment_json_truncated,
                                    (
                                        {
                                            "domain": base.get("domain"),
                                            "queue": base.get("queue"),
                                            "job_type": base.get("job_type"),
                                        },
                                        "result",
                                    ),
                                    {},
                                )
                            )
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                    # Metrics: duration + counters
                    try:
                        if ok:
                            d = dict(base)
                            s = _parse_dt(d.get("started_at")) or _parse_dt(d.get("acquired_at"))
                            post_commit_side_effects.append(
                                (
                                    observe_duration,
                                    (
                                        {
                                            "domain": d.get("domain"),
                                            "queue": d.get("queue"),
                                            "job_type": d.get("job_type"),
                                            "trace_id": d.get("trace_id"),
                                            "request_id": d.get("request_id"),
                                        },
                                        s,
                                        datetime.now(_tz.utc).replace(tzinfo=None),
                                    ),
                                    {},
                                )
                            )
                            post_commit_side_effects.append(
                                (
                                    increment_completed,
                                    (
                                        {
                                            "domain": d.get("domain"),
                                            "queue": d.get("queue"),
                                            "job_type": d.get("job_type"),
                                        },
                                    ),
                                    {},
                                )
                            )
                            post_commit_side_effects.append(
                                (
                                    self._update_gauges,
                                    (),
                                    {
                                        "domain": d.get("domain"),
                                        "queue": d.get("queue"),
                                        "job_type": d.get("job_type"),
                                    },
                                )
                            )
                            post_commit_side_effects.append(
                                (_record_job_span, ("job.complete", d), {})
                            )
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
                    if (
                        ok
                        and JobManager._is_truthy(
                            os.getenv("JOBS_COUNTERS_ENABLED", "")
                        )
                    ):
                        d_counter = dict(base)
                        if completed_from_processing:
                            counter_cursor = conn.execute(
                                "UPDATE job_counters SET processing_count = CASE WHEN processing_count>0 THEN processing_count-1 ELSE 0 END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                (
                                    d_counter["domain"],
                                    d_counter["queue"],
                                    d_counter["job_type"],
                                ),
                            )
                        else:
                            is_sched = d_counter["available_at"] is not None
                            counter_cursor = conn.execute(
                                (
                                    "UPDATE job_counters SET ready_count = CASE WHEN ready_count > ? THEN ready_count - ? ELSE 0 END, "
                                    "scheduled_count = CASE WHEN scheduled_count > ? THEN scheduled_count - ? ELSE 0 END, updated_at = DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (
                                    int(not is_sched),
                                    int(not is_sched),
                                    int(is_sched),
                                    int(is_sched),
                                    d_counter["domain"],
                                    d_counter["queue"],
                                    d_counter["job_type"],
                                ),
                            )
                        if (counter_cursor.rowcount or 0) == 0:
                            _reconcile_lifecycle_counter_row(
                                conn,
                                backend=self.backend,
                                domain=d_counter["domain"],
                                queue=d_counter["queue"],
                                job_type=d_counter["job_type"],
                            )
                    if ok:
                        d_sla = dict(base)
                        self._stage_completion_sla_breach(
                            conn,
                            job_id=int(job_id),
                            job=d_sla,
                            outbox_enabled=outbox_enabled,
                            side_effects=post_commit_side_effects,
                        )
                        ev = {
                            "id": int(job_id),
                            "domain": base.get("domain"),
                            "queue": base.get("queue"),
                            "job_type": base.get("job_type"),
                            "owner_user_id": base.get("owner_user_id"),
                            "request_id": base.get("request_id"),
                            "trace_id": base.get("trace_id"),
                        }
                        if outbox_enabled:
                            _insert_lifecycle_event(
                                conn,
                                backend=self.backend,
                                event_type="job.completed",
                                job=ev,
                            )
                        _queue_lifecycle_event_observer(
                            post_commit_side_effects,
                            event_type="job.completed",
                            job=ev,
                        )
                    if ok:
                        mutation.finish()
                        conn.commit()
                        _run_post_commit_side_effects(post_commit_side_effects)
                        post_commit_side_effects.clear()
                    res_ok = ok
        finally:
            _close_connection_nonfatal(conn, operation="job completion")
        return bool(res_ok)

    def _adaptive_lease_seconds(
        self, domain: str, queue: str, job_type: str | None,
        *, job_types: tuple[str, ...] | None = None,
    ) -> int:
        """Compute adaptive lease seconds based on recent P95 durations with headroom.

        Works for both backends; uses percentile_cont on PG and a simple
        approximate percentile for SQLite.
        """
        job_types = normalize_acquire_job_types(job_type, job_types)
        headroom = float(os.getenv("JOBS_ADAPTIVE_LEASE_HEADROOM", "1.3") or "1.3")
        window_h = int(os.getenv("JOBS_ADAPTIVE_LEASE_WINDOW_HOURS", "6") or "6")
        min_s = int(os.getenv("JOBS_ADAPTIVE_LEASE_MIN_SECONDS", "15") or "15")
        max_s = jobs_lease_max_seconds()
        value: float | None = None
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    q = (
                        "SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (completed_at - COALESCE(started_at, acquired_at)))) AS p95 "
                        "FROM jobs WHERE completed_at IS NOT NULL AND created_at >= NOW() - (%s || ' hours')::interval AND domain=%s AND queue=%s"
                    )
                    params: list[Any] = [int(window_h), domain, queue]
                    if job_type:
                        q += " AND job_type=%s"
                        params.append(job_type)
                    elif job_types is not None:
                        q += " AND job_type = ANY(%s)"
                        params.append(list(job_types))
                    cur.execute(q, tuple(params))
                    row = cur.fetchone()
                    if row and (row.get("p95") is not None):
                        value = float(row.get("p95"))
            else:
                query = (
                    "SELECT (julianday(completed_at) - julianday(COALESCE(started_at, acquired_at))) * 86400.0 AS dur "
                    "FROM jobs WHERE completed_at IS NOT NULL AND created_at >= DATETIME('now', ?) AND domain=? AND queue=?"
                )
                params2: list[Any] = [f"-{int(window_h)} hours", domain, queue]
                if job_type:
                    query += " AND job_type=?"
                    params2.append(job_type)
                elif job_types is not None:
                    query += f" AND job_type IN ({', '.join('?' for _ in job_types)})"
                    params2.extend(job_types)
                vals = [float(r[0]) for r in conn.execute(query, tuple(params2)).fetchall() if r and r[0] is not None]
                if vals:
                    vals.sort()
                    idx = max(0, min(len(vals) - 1, int(round(0.95 * (len(vals) - 1)))))
                    value = float(vals[idx])
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()
        if not value or value <= 0:
            return max(min_s, 30)
        return max(min_s, min(max_s, int(value * headroom)))

    def batch_renew_leases(self, items: list[dict[str, Any]], *, enforce: bool | None = None) -> int:
        if enforce is None:
            enforce = self._should_enforce_ack()
        conn = self._connect()
        try:
            command = BatchRenewLeasesCommand(
                items=tuple(
                    BatchRenewLeaseItem(
                        seconds=max(
                            1,
                            min(
                                jobs_lease_max_seconds(),
                                int(item.get("seconds") or 0),
                            ),
                        ),
                        job_id=int(item.get("job_id")),
                        worker_id=item.get("worker_id"),
                        lease_id=item.get("lease_id"),
                    )
                    for item in items
                ),
                enforce=bool(enforce),
            )
            if self.backend == "postgres":
                result = _postgres_renew_leases_batch(
                    conn,
                    self._pg_cursor,
                    command=command,
                    clock=self._clock.now_utc,
                )
            else:
                result = _sqlite_renew_leases_batch(
                    conn,
                    command=command,
                    clock=self._clock.now_utc,
                )
            return int(result.applied_count)
        finally:
            _close_connection_nonfatal(conn, operation="batch lease renewal")

    def batch_complete_jobs(self, items: list[dict[str, Any]], *, enforce: bool | None = None) -> int:
        if enforce is None:
            enforce = self._should_enforce_ack()
        if not items:
            return 0
        ids = tuple(sorted({int(item["job_id"]) for item in items}))
        conn = self._connect()
        done = 0
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(conn, where="id = ANY(%s)", params=(list(ids),), batch=True) as (
                        cur,
                        mutation,
                    ):
                        for it in items:
                            if mutation.vector_phase(int(it["job_id"])) is not None or not mutation.item_allowed(it):
                                continue
                            res_obj = it.get("result")
                            # Optional encryption at rest: prefer provided domain, otherwise fetch
                            try:
                                dom = it.get("domain")
                                if not dom:
                                    cur.execute("SELECT domain FROM jobs WHERE id=%s", (int(it.get("job_id")),))
                                    _r = cur.fetchone()
                                    dom = (_r.get("domain") if isinstance(_r, dict) else None) if _r else None
                                res_obj = self._maybe_encrypt_json(res_obj, dom)
                            except _JOB_NONCRITICAL_EXCEPTIONS:
                                pass
                            ctok = it.get("completion_token")
                            if enforce:
                                cur.execute(
                                    "UPDATE jobs SET status='completed', result=%s::jsonb, completed_at = NOW(), completion_token = %s, leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id=%s AND status='processing' AND worker_id=%s AND lease_id=%s AND (completion_token IS NULL OR completion_token = %s)",
                                    (
                                        json.dumps(res_obj) if res_obj is not None else None,
                                        ctok,
                                        int(it.get("job_id")),
                                        it.get("worker_id"),
                                        it.get("lease_id"),
                                        ctok,
                                    ),
                                )
                            else:
                                cur.execute(
                                    "UPDATE jobs SET status='completed', result=%s::jsonb, completed_at = NOW(), completion_token = COALESCE(completion_token, %s), leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id=%s AND status='processing' AND (completion_token IS NULL OR completion_token = %s)",
                                    (
                                        json.dumps(res_obj) if res_obj is not None else None,
                                        ctok,
                                        int(it.get("job_id")),
                                        ctok,
                                    ),
                                )
                            done += cur.rowcount or 0
            else:
                with self._resource_sqlite_transaction(
                    conn, where="id IN (" + ",".join("?" for _ in ids) + ")", params=ids, batch=True
                ) as mutation:
                    for it in items:
                        if mutation.vector_phase(int(it["job_id"])) is not None or not mutation.item_allowed(it):
                            continue
                        res_obj = it.get("result")
                        # Optional encryption at rest (SQLite): prefer provided domain, otherwise fetch
                        try:
                            dom = it.get("domain")
                            if not dom:
                                rowd = conn.execute(
                                    "SELECT domain FROM jobs WHERE id = ?", (int(it.get("job_id")),)
                                ).fetchone()
                                dom = rowd[0] if rowd else None
                            res_obj = self._maybe_encrypt_json(res_obj, dom)
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        ctok = it.get("completion_token")
                        if enforce:
                            cur = conn.execute(
                                "UPDATE jobs SET status='completed', result=?, completed_at = DATETIME('now'), completion_token = ?, leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = ? AND status='processing' AND worker_id = ? AND lease_id = ? AND (completion_token IS NULL OR completion_token = ?)",
                                (
                                    json.dumps(res_obj) if res_obj is not None else None,
                                    ctok,
                                    int(it.get("job_id")),
                                    it.get("worker_id"),
                                    it.get("lease_id"),
                                    ctok,
                                ),
                            )
                            done += int(cur.rowcount or 0)
                        else:
                            cur = conn.execute(
                                "UPDATE jobs SET status='completed', result=?, completed_at = DATETIME('now'), completion_token = COALESCE(completion_token, ?), leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE id = ? AND status='processing' AND (completion_token IS NULL OR completion_token = ?)",
                                (
                                    json.dumps(res_obj) if res_obj is not None else None,
                                    ctok,
                                    int(it.get("job_id")),
                                    ctok,
                                ),
                            )
                            done += int(cur.rowcount or 0)
            return int(done)
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    def batch_fail_jobs(self, items: list[dict[str, Any]], *, enforce: bool | None = None) -> int:
        if JobManager._is_truthy(os.getenv("JOBS_REQUIRE_COMPLETION_TOKEN", "")):
            for it in items:
                if not it.get("completion_token"):
                    raise ValueError("completion_token required by JOBS_REQUIRE_COMPLETION_TOKEN")  # noqa: TRY003
        if enforce is None:
            enforce = self._should_enforce_ack()
        if not items:
            return 0
        ids = tuple(sorted({int(item["job_id"]) for item in items}))
        conn = self._connect()
        cnt = 0
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(conn, where="id = ANY(%s)", params=(list(ids),), batch=True) as (
                        cur,
                        mutation,
                    ):
                        for it in items:
                            if not mutation.item_allowed(it):
                                continue
                            if enforce:
                                cur.execute(
                                    "UPDATE jobs SET status='failed', last_error=%s, error_message=%s, error_code=%s, completed_at=NOW(), leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=%s WHERE id=%s AND status='processing' AND worker_id=%s AND lease_id=%s AND (completion_token IS NULL OR completion_token=%s)",
                                    (
                                        it.get("error_code") or it.get("error"),
                                        it.get("error"),
                                        it.get("error_code"),
                                        it.get("completion_token"),
                                        int(it.get("job_id")),
                                        it.get("worker_id"),
                                        it.get("lease_id"),
                                        it.get("completion_token"),
                                    ),
                                )
                            else:
                                cur.execute(
                                    "UPDATE jobs SET status='failed', last_error=%s, error_message=%s, error_code=%s, completed_at=NOW(), leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=COALESCE(completion_token,%s) WHERE id=%s AND status='processing' AND (completion_token IS NULL OR completion_token=%s)",
                                    (
                                        it.get("error_code") or it.get("error"),
                                        it.get("error"),
                                        it.get("error_code"),
                                        it.get("completion_token"),
                                        int(it.get("job_id")),
                                        it.get("completion_token"),
                                    ),
                                )
                            cnt += cur.rowcount or 0
            else:
                with self._resource_sqlite_transaction(
                    conn, where="id IN (" + ",".join("?" for _ in ids) + ")", params=ids, batch=True
                ) as mutation:
                    for it in items:
                        if not mutation.item_allowed(it):
                            continue
                        if enforce:
                            cur = conn.execute(
                                "UPDATE jobs SET status='failed', last_error=?, error_message=?, error_code=?, completed_at=DATETIME('now'), leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=? WHERE id=? AND status='processing' AND worker_id=? AND lease_id=? AND (completion_token IS NULL OR completion_token=?)",
                                (
                                    it.get("error_code") or it.get("error"),
                                    it.get("error"),
                                    it.get("error_code"),
                                    it.get("completion_token"),
                                    int(it.get("job_id")),
                                    it.get("worker_id"),
                                    it.get("lease_id"),
                                    it.get("completion_token"),
                                ),
                            )
                            cnt += int(cur.rowcount or 0)
                        else:
                            cur = conn.execute(
                                "UPDATE jobs SET status='failed', last_error=?, error_message=?, error_code=?, completed_at=DATETIME('now'), leased_until=NULL, worker_id=NULL, lease_id=NULL, completion_token=COALESCE(completion_token,?) WHERE id=? AND status='processing' AND (completion_token IS NULL OR completion_token=?)",
                                (
                                    it.get("error_code") or it.get("error"),
                                    it.get("error"),
                                    it.get("error_code"),
                                    it.get("completion_token"),
                                    int(it.get("job_id")),
                                    it.get("completion_token"),
                                ),
                            )
                            cnt += int(cur.rowcount or 0)
            return int(cnt)
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    def retry_quarantine_threshold(self, *, backoff_seconds: int) -> int:
        """Return fail_job's quarantine cutoff, retaining backend test-mode policy.

        This reads the operation-time setting; it does not change a job or lease.
        Invalid configured values propagate as they do in failure finalization.
        """
        raw = os.getenv("JOBS_QUARANTINE_THRESHOLD")
        threshold = int(raw or "2")
        if _is_test_mode() and int(backoff_seconds) <= 0 and (self.backend == "postgres" or raw is None):
            return max(threshold, 10**9)
        return threshold

    def fail_job(
        self,
        job_id: int,
        *,
        error: str,
        retryable: bool = True,
        backoff_seconds: int = 1,
        worker_id: str | None = None,
        lease_id: str | None = None,
        enforce: bool | None = None,
        error_code: str | None = None,
        error_class: str | None = None,
        error_stack: dict[str, Any] | None = None,
        completion_token: str | None = None,
        quarantine: bool = True,
        expected_uuid: str | None = None,
        require_live_lease: bool = False,
    ) -> bool:
        """Mark a job as failed; optionally reschedule with backoff if retryable.

        See `renew_job_lease` for enforcement semantics.

        ``quarantine=False`` exempts this failure from the poison-message quarantine
        (JOBS_QUARANTINE_THRESHOLD identical failures in a row), for failures that are
        expected to repeat, such as a provider rate limit. Retries still stop at
        ``max_retries``, and the job then fails. The failure still advances the failure
        streak, so a later ``fail_job`` with the default ``quarantine=True`` and the same
        ``error_code`` may quarantine the job at once.
        """
        from .failure_lifecycle import FailureHooks, FailureOperation, execute_failure

        # Keep public validation ahead of connection creation.
        if (
            JobManager._is_truthy(os.getenv("JOBS_REQUIRE_COMPLETION_TOKEN", ""))
            and not completion_token
        ):
            raise ValueError("completion_token required by JOBS_REQUIRE_COMPLETION_TOKEN")  # noqa: TRY003
        if enforce is None:
            enforce = self._should_enforce_ack()
        initial_test_mode = False

        def initialize_diagnostics() -> None:
            """Sample the existing diagnostic flag after opening the connection."""
            nonlocal initial_test_mode
            initial_test_mode = _is_test_mode()

        def log_enter(backend: str) -> None:
            """Retain entry diagnostics in the environment-owning facade."""
            if initial_test_mode:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    logger.info(
                        f"[JM TEST MUT] fail_job enter job_id={job_id} retryable={retryable} backoff={backoff_seconds} enforce={enforce} backend={backend}"
                    )

        def retry_parameters(current: int, backend: str) -> tuple[int, int]:
            """Resolve existing jitter, outbox spacing and quarantine policy."""
            import secrets

            exp_backoff = max(1, int(backoff_seconds * (2**current)))
            test_mode = _is_test_mode()
            jitter = 0 if exp_backoff <= 2 or test_mode else secrets.randbelow(max(1, exp_backoff // 4) + 1)
            delay = exp_backoff + jitter
            if backend != "postgres":
                thresh = self.retry_quarantine_threshold(backoff_seconds=backoff_seconds)
            if test_mode:
                _outbox = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
                if not _outbox and exp_backoff <= 1:
                    delay = 0
                try:
                    if _outbox and int(backoff_seconds) <= 0 and delay < 10:
                        delay = 10
                except _JOB_NONCRITICAL_EXCEPTIONS:
                    if _outbox and delay < 3:
                        delay = 3
            if backend == "postgres":
                thresh = self.retry_quarantine_threshold(backoff_seconds=backoff_seconds)
            if not quarantine:
                thresh = 10**9
            return delay, thresh

        def snapshot_retry(conn: Any, rowl: Any) -> None:
            """Retain the SQLite acquisition diagnostic snapshot timing."""
            try:
                if _is_test_mode() and rowl:
                    rnow = conn.execute("SELECT * FROM jobs WHERE id = ?", (int(job_id),)).fetchone()
                    if rnow:
                        JobManager._LAST_ACQUIRED_TEST[(rowl[2], rowl[3])] = dict(rnow)
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass

        def log_retry(executor: Any, backend: str, delay: int) -> None:
            """Observe retry diagnostics without owning the transaction."""
            if backend == "postgres":
                if _is_test_mode():
                    try:
                        # Snapshot after scheduling retry (PG)
                        executor.execute("SELECT failure_timeline FROM jobs WHERE id = %s", (int(job_id),))
                        _tlrow = executor.fetchone()
                        _tl_len = 0
                        try:
                            _tl_len = (
                                len(json.loads(_tlrow.get("failure_timeline"))) if _tlrow and _tlrow.get("failure_timeline") else 0
                            )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            _tl_len = 0
                        executor.execute("SELECT COUNT(*) AS c FROM jobs")
                        _total = (executor.fetchone() or {}).get("c", 0)
                        executor.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status")
                        _rows = executor.fetchall() or []
                        _dist = {str(x.get("status")): int(x.get("c") or 0) for x in _rows}
                        logger.info(
                            f"[JM TEST MUT] fail_job retryable scheduled delay={int(delay)} tl_len={_tl_len} total={_total} dist={_dist}"
                        )
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
            else:
                if _is_test_mode():
                    try:
                        _row = executor.execute("SELECT failure_timeline FROM jobs WHERE id = ?", (int(job_id),)).fetchone()
                        _tl_len = 0
                        try:
                            _tl_len = len(json.loads(_row[0])) if (_row and _row[0]) else 0
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            _tl_len = 0
                        _total = executor.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                        _dist = {
                            str(r[0]): int(r[1])
                            for r in executor.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()
                        }
                        logger.info(
                            f"[JM TEST MUT] fail_job retryable scheduled delay={int(delay)} tl_len={_tl_len} total={int(_total)} dist={_dist}"
                        )
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass

        def log_terminal(executor: Any, backend: str, ok: bool) -> None:
            """Observe terminal diagnostics before the owning commit."""
            if backend == "postgres":
                if _is_test_mode():
                    try:
                        executor.execute("SELECT COUNT(*) AS c FROM jobs")
                        _total = (executor.fetchone() or {}).get("c", 0)
                        executor.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status")
                        _rows = executor.fetchall() or []
                        _dist = {str(x.get("status")): int(x.get("c") or 0) for x in _rows}
                        logger.info(f"[JM TEST MUT] fail_job terminal ok={bool(ok)} total={_total} dist={_dist}")
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass
            else:
                if _is_test_mode():
                    try:
                        _total = executor.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                        _dist = {
                            str(r[0]): int(r[1])
                            for r in executor.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()
                        }
                        logger.info(f"[JM TEST MUT] fail_job terminal ok={bool(ok)} total={int(_total)} dist={_dist}")
                    except _JOB_NONCRITICAL_EXCEPTIONS:
                        pass

        operation = FailureOperation(
            job_id=job_id,
            error=error,
            retryable=retryable,
            backoff_seconds=backoff_seconds,
            worker_id=worker_id,
            lease_id=lease_id,
            enforce=enforce,
            error_code=error_code,
            error_class=error_class,
            error_stack=error_stack,
            completion_token=completion_token,
            quarantine=quarantine,
            expected_uuid=expected_uuid,
            require_live_lease=require_live_lease,
            streak_code=str(error_code or error),
            outbox_enabled=JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", "")),
            hooks=FailureHooks(
                initialize_diagnostics=initialize_diagnostics,
                log_enter=log_enter,
                retry_parameters=retry_parameters,
                snapshot_retry=snapshot_retry,
                log_retry=log_retry,
                log_terminal=log_terminal,
            ),
        )
        return execute_failure(self, operation)

    def cancel_job(
        self,
        job_id: int,
        *,
        reason: str | None = None,
        expected_uuid: str | None = None,
        expected_domain: str | None = None,
        expected_job_type: str | None = None,
        cascade_dependents: bool = True,
        queued_only: bool = False,
        on_queued_cancel: Callable[[], None] | None = None,
        cancel_before_progress: float | None = None,
    ) -> bool:
        """Request cancellation or cancel queued jobs immediately.

        Optional identity guards make lookup-then-cancel callers safe against
        SQLite integer ID reuse and stale references.
        Internal maintenance callers may disable immediate dependent cascading
        so reconciliation remains bounded.

        queued_only also compares queued status under the cancellation row lock.
        on_queued_cancel runs after a committed queued-to-cancelled transition.
        cancel_before_progress rejects an irreversible phase under that same lock.
        Emits gauge updates on successful cancellation for the job's domain/queue/job_type.
        """
        conn = self._connect()
        _test_mode = _is_test_mode()
        outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
        counters_enabled = JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", ""))
        result = False
        cancelled_row: dict[str, Any] | None = None
        event_job: dict[str, Any] | None = None
        event_attrs = {"reason": reason, "terminal": True}
        post_commit_cancel_uuid: str | None = None

        def _identity_guard(placeholder: str) -> tuple[str, list[Any]]:
            clauses = [f"id = {placeholder}"]
            values: list[Any] = [int(job_id)]
            if expected_uuid is not None:
                clauses.append(f"uuid = {placeholder}")
                values.append(str(expected_uuid))
            if expected_domain is not None:
                clauses.append(f"domain = {placeholder}")
                values.append(str(expected_domain))
            if expected_job_type is not None:
                clauses.append(f"job_type = {placeholder}")
                values.append(str(expected_job_type))
            if queued_only:
                clauses.append("status = 'queued'")
            return " AND ".join(clauses), values

        def _check_cancellable_progress(row: dict[str, Any]) -> None:
            if (
                cancel_before_progress is not None
                and float(row.get("progress_percent") or 0) >= cancel_before_progress
            ):
                raise JobCancellationTooLate()

        def _event_job(row: dict[str, Any]) -> dict[str, Any]:
            return {
                "id": int(job_id),
                "domain": row["domain"],
                "queue": row["queue"],
                "job_type": row["job_type"],
                "owner_user_id": row["owner_user_id"],
                "request_id": row["request_id"],
                "trace_id": row["trace_id"],
            }

        def _persist_cancelled_event(executor: Any, job: dict[str, Any]) -> None:
            if not outbox_enabled:
                return
            params = (
                job["id"],
                job["domain"],
                job["queue"],
                job["job_type"],
                json.dumps(event_attrs),
                job["owner_user_id"],
                job["request_id"],
                job["trace_id"],
            )
            if self.backend == "postgres":
                executor.execute(
                    (
                        "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,owner_user_id,request_id,trace_id,created_at) "
                        "VALUES(%s,%s,%s,%s,'job.cancelled',%s::jsonb,%s,%s,%s,NOW())"
                    ),
                    params,
                )
            else:
                executor.execute(
                    (
                        "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,owner_user_id,request_id,trace_id,created_at) "
                        "VALUES(?,?,?,?,'job.cancelled',?,?,?,?,DATETIME('now'))"
                    ),
                    params,
                )

        try:
            if self.backend == "postgres":
                identity_sql, identity_params = _identity_guard("%s")
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(conn, where=identity_sql, params=tuple(identity_params)) as (
                        cur,
                        mutation,
                    ):
                        if mutation.vector_protected(job_id):
                            raise JobCancellationTooLate()
                        identity_sql, identity_params = mutation.where, mutation.params
                        if _test_mode:
                            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                                logger.info(f"[JM TEST MUT] cancel_job enter job_id={job_id} backend=pg")
                        # identity_sql contains only fixed column predicates; all values stay parameterized.
                        cur.execute(
                            "SELECT id, domain, queue, job_type, uuid, owner_user_id, request_id, "  # nosec B608
                            "trace_id, status, progress_percent, available_at FROM jobs WHERE "
                            + identity_sql
                            + " FOR UPDATE",
                            tuple(identity_params),
                        )
                        selected = cur.fetchone()
                        if selected and str(selected.get("status")) in {"queued", "processing"}:
                            row = dict(selected)
                            _check_cancellable_progress(row)
                            previous_status = str(row["status"])
                            cur.execute(
                                "UPDATE jobs SET status = 'cancelled', cancelled_at = NOW(), "  # nosec B608
                                "cancellation_reason = %s, leased_until = NULL, worker_id = NULL, "
                                "lease_id = NULL WHERE "
                                + identity_sql
                                + " AND status = %s",
                                (reason, *identity_params, previous_status),
                            )
                            result = cur.rowcount > 0
                            if result and counters_enabled:
                                if previous_status == "queued":
                                    is_scheduled = row.get("available_at") is not None
                                    add_ready = -1 if not is_scheduled else 0
                                    add_scheduled = -1 if is_scheduled else 0
                                    cur.execute(
                                        (
                                            "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) VALUES(%s,%s,%s,0,0,0,0) "
                                            "ON CONFLICT (domain,queue,job_type) DO UPDATE SET ready_count = GREATEST(job_counters.ready_count + %s, 0), scheduled_count = GREATEST(job_counters.scheduled_count + %s, 0), updated_at = NOW()"
                                        ),
                                        (
                                            row["domain"],
                                            row["queue"],
                                            row["job_type"],
                                            add_ready,
                                            add_scheduled,
                                        ),
                                    )
                                else:
                                    cur.execute(
                                        "UPDATE job_counters SET processing_count = GREATEST(processing_count - 1, 0), updated_at = NOW() WHERE domain=%s AND queue=%s AND job_type=%s",
                                        (row["domain"], row["queue"], row["job_type"]),
                                    )
                            if result:
                                event_job = _event_job(row)
                                _persist_cancelled_event(cur, event_job)
                                cancelled_row = row
                                if cascade_dependents and row.get("uuid"):
                                    post_commit_cancel_uuid = str(row["uuid"])
            else:
                identity_sql, identity_params = _identity_guard("?")
                with self._resource_sqlite_transaction(
                    conn, where=identity_sql, params=tuple(identity_params)
                ) as mutation:
                    if mutation.vector_protected(job_id):
                        raise JobCancellationTooLate()
                    identity_sql, identity_params = mutation.where, mutation.params
                    if _test_mode:
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            logger.info(f"[JM TEST MUT] cancel_job enter job_id={job_id} backend=sqlite")
                    selected = conn.execute(
                        "SELECT id, domain, queue, job_type, uuid, owner_user_id, request_id, "
                        "trace_id, status, progress_percent, available_at FROM jobs WHERE "
                        + identity_sql,  # nosec B608
                        tuple(identity_params),
                    ).fetchone()
                    if selected and str(selected["status"]) in {"queued", "processing"}:
                        row = dict(selected)
                        _check_cancellable_progress(row)
                        previous_status = str(row["status"])
                        cursor = conn.execute(
                            "UPDATE jobs SET status = 'cancelled', "  # nosec B608
                            "cancelled_at = DATETIME('now'), cancellation_reason = ?, "
                            "leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE "
                            + identity_sql
                            + " AND status = ?",
                            (reason, *identity_params, previous_status),
                        )
                        result = cursor.rowcount > 0
                        if result and counters_enabled:
                            if previous_status == "queued":
                                is_scheduled = row.get("available_at") is not None
                                add_ready = -1 if not is_scheduled else 0
                                add_scheduled = -1 if is_scheduled else 0
                                conn.execute(
                                    (
                                        "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) VALUES(?,?,?,0,0,0,0) "
                                        "ON CONFLICT(domain,queue,job_type) DO UPDATE SET ready_count = CASE WHEN (ready_count + ?) < 0 THEN 0 ELSE ready_count + ? END, scheduled_count = CASE WHEN (scheduled_count + ?) < 0 THEN 0 ELSE scheduled_count + ? END, updated_at = DATETIME('now')"
                                    ),
                                    (
                                        row["domain"],
                                        row["queue"],
                                        row["job_type"],
                                        add_ready,
                                        add_ready,
                                        add_scheduled,
                                        add_scheduled,
                                    ),
                                )
                            else:
                                conn.execute(
                                    "UPDATE job_counters SET processing_count = CASE WHEN processing_count>0 THEN processing_count-1 ELSE 0 END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                    (row["domain"], row["queue"], row["job_type"]),
                                )
                        if result:
                            event_job = _event_job(row)
                            _persist_cancelled_event(conn, event_job)
                            cancelled_row = row
                            if cascade_dependents and row.get("uuid"):
                                post_commit_cancel_uuid = str(row["uuid"])
        finally:
            _close_connection_nonfatal(conn, operation="job cancellation")

        if result and cancelled_row and event_job:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                self._update_gauges(
                    domain=cancelled_row["domain"],
                    queue=cancelled_row["queue"],
                    job_type=cancelled_row["job_type"],
                )
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                increment_cancelled(dict(cancelled_row))
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                if outbox_enabled:
                    submit_job_audit_event("job.cancelled", job=event_job, attrs=event_attrs)
                else:
                    emit_job_event("job.cancelled", job=event_job, attrs=event_attrs)
            if post_commit_cancel_uuid:
                with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                    self._cancel_dependent_jobs(
                        post_commit_cancel_uuid,
                        reason=reason or "dependency_cancelled",
                    )
        if cancelled_row and cancelled_row["status"] == "queued" and on_queued_cancel is not None:
            on_queued_cancel()
        return bool(result)

    @recovery_fence.admission()
    def release_job(
        self,
        job_id: int,
        *,
        worker_id: str | None = None,
        lease_id: str | None = None,
        reason: str | None = None,
        enforce: bool | None = None,
        delay_seconds: int = 0,
    ) -> bool:
        """Release without consuming a retry; a delay requires the current live lease."""
        if delay_seconds:
            enforce = True
        if enforce is None:
            enforce = self._should_enforce_ack()
        if enforce and (not worker_id or not lease_id):
            return False
        command = ReleaseJobCommand(
            job_id=int(job_id), enforce=bool(enforce), worker_id=worker_id,
            lease_id=lease_id, reason=reason, delay_seconds=delay_seconds,
        )
        released_job: dict[str, Any] | None = None
        conn = self._connect()
        try:
            if self.backend == "postgres":
                result = _postgres_release_job(
                    conn,
                    self._pg_cursor,
                    command=command,
                    clock=self._clock.now_utc,
                    counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                )
                if result.outcome is OperationOutcome.APPLIED and result.row is not None:
                    released_job = {
                        "id": int(job_id),
                        "domain": result.row["domain"],
                        "queue": result.row["queue"],
                        "job_type": result.row["job_type"],
                    }
            else:
                result = _sqlite_release_job(
                    conn,
                    command=command,
                    clock=self._clock.now_utc,
                    counters_enabled=JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")),
                )
                if result.outcome is OperationOutcome.APPLIED and result.row is not None:
                    released_job = {
                        "id": int(job_id),
                        "domain": result.row["domain"],
                        "queue": result.row["queue"],
                        "job_type": result.row["job_type"],
                    }
        finally:
            conn.close()

        if released_job is None:
            return False
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(
                domain=released_job["domain"],
                queue=released_job["queue"],
                job_type=released_job["job_type"],
            )
        if reason:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                emit_job_event("job.released", job=released_job, attrs={"reason": reason})
        return True

    @staticmethod
    def _validate_receipt_candidate_rows(rows: list[Any]) -> dict[int, str]:
        """Validate receipt-to-active-Job correlations selected for pruning."""

        candidates: dict[int, str] = {}
        for raw_row in rows:
            row = dict(raw_row)
            job_id = int(row["active_id"])
            job_uuid = str(row.get("active_uuid") or "").strip()
            valid = (
                bool(job_uuid)
                and job_id == int(row["receipt_job_id"])
                and job_uuid == row.get("receipt_job_uuid")
                and row.get("active_domain") == row.get("receipt_domain")
                and row.get("active_queue") == row.get("receipt_queue")
                and row.get("active_job_type") == row.get("receipt_job_type")
                and row.get("active_owner_user_id")
                == row.get("receipt_owner_user_id")
                and row.get("active_batch_group")
                == row.get("receipt_operation_scope")
            )
            if not valid:
                raise IdempotentOperationUnavailableError(
                    "receipt and prune candidate correlation do not match"
                )
            observed_uuid = candidates.setdefault(job_id, job_uuid)
            if observed_uuid != job_uuid:
                raise IdempotentOperationUnavailableError(
                    "prune candidate resolves to multiple Job UUIDs"
                )
        return candidates

    def _receipt_backed_prune_candidates(
        self,
        conn: Any,
        *,
        where_clause: str,
        params: tuple[Any, ...],
        cursor: Any | None = None,
    ) -> dict[int, str]:
        """Return validated receipt-backed active Jobs in one prune population."""

        query = f"""
            WITH candidates AS (
              SELECT id, uuid, domain, queue, job_type, owner_user_id, batch_group
              FROM jobs{where_clause}
            )
            SELECT candidates.id AS active_id,
                   candidates.uuid AS active_uuid,
                   candidates.domain AS active_domain,
                   candidates.queue AS active_queue,
                   candidates.job_type AS active_job_type,
                   candidates.owner_user_id AS active_owner_user_id,
                   candidates.batch_group AS active_batch_group,
                   receipts.job_id AS receipt_job_id,
                   receipts.job_uuid AS receipt_job_uuid,
                   receipts.domain AS receipt_domain,
                   receipts.queue AS receipt_queue,
                   receipts.job_type AS receipt_job_type,
                   receipts.owner_user_id AS receipt_owner_user_id,
                   receipts.operation_scope AS receipt_operation_scope
            FROM candidates
            JOIN job_idempotency_receipts AS receipts
              ON receipts.job_uuid = candidates.uuid
              OR receipts.job_id = candidates.id
            ORDER BY candidates.id, receipts.receipt_id
        """  # nosec B608
        if self.backend == "postgres":
            if cursor is None:
                raise RuntimeError("PostgreSQL receipt pruning requires a cursor")
            cursor.execute(query, params)
            rows = list(cursor.fetchall() or [])
        else:
            rows = list(conn.execute(query, params).fetchall() or [])
        return self._validate_receipt_candidate_rows(rows)

    def _canonical_admin_webhook_prune_candidates(
        self,
        conn: Any,
        *,
        candidate_ids: list[int],
        cursor: Any | None = None,
    ) -> dict[int, str]:
        """Validate terminal canonical rows from the locked prune page."""

        if not candidate_ids:
            return {}
        identity = (
            ADMIN_WEBHOOK_DELIVERY_DOMAIN,
            ADMIN_WEBHOOK_DELIVERY_QUEUE,
            ADMIN_WEBHOOK_DELIVERY_JOB_TYPE,
        )
        if self.backend == "postgres":
            if cursor is None:
                raise RuntimeError("PostgreSQL canonical pruning requires a cursor")
            cursor.execute(
                "SELECT * FROM jobs WHERE id = ANY(%s) AND domain=%s AND queue=%s AND job_type=%s "
                "AND status IN ('completed','failed','cancelled','quarantined') ORDER BY id",
                (candidate_ids, *identity),
            )
            rows = list(cursor.fetchall() or [])
        else:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE id IN (SELECT value FROM json_each(?)) "
                "AND domain=? AND queue=? AND job_type=? "
                "AND status IN ('completed','failed','cancelled','quarantined') ORDER BY id",
                (json.dumps(candidate_ids), *identity),
            ).fetchall()

        candidates: dict[int, str] = {}
        for raw_row in rows:
            row = dict(raw_row)
            payload = row.get("payload")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except (TypeError, ValueError):
                    raise IdempotentOperationUnavailableError(
                        "canonical admin webhook prune evidence is invalid"
                    ) from None
            if not isinstance(payload, dict):
                raise IdempotentOperationUnavailableError(
                    "canonical admin webhook prune evidence is invalid"
                )
            row["payload"] = payload
            if not canonical_admin_webhook_row_matches(
                row,
                expected_payload=payload,
            ):
                raise IdempotentOperationUnavailableError(
                    "canonical admin webhook prune evidence is invalid"
                )
            candidates[int(row["id"])] = row["uuid"]
        return candidates

    def _exact_receipt_archive_uuids(
        self,
        conn: Any,
        *,
        where_clause: str,
        params: tuple[Any, ...],
        cursor: Any | None = None,
    ) -> set[str]:
        """Return exact existing archives and reject ambiguous/corrupt copies."""

        projection_fields = ("id", *SLIDES_ARCHIVE_EXACT_FIELDS)
        active_projection = ", ".join(
            f"candidates.{field} AS active__{field}"
            for field in projection_fields
        )
        archive_projection = ", ".join(
            f"archived.{field} AS archived__{field}"
            for field in projection_fields
        )
        query = f"""
            WITH candidates AS (
              SELECT * FROM jobs{where_clause}
            )
            SELECT {active_projection},
                   candidates.payload IS NOT NULL AS active__payload_present,
                   candidates.result IS NOT NULL AS active__result_present,
                   archived.archive_id AS archived__archive_id,
                   {archive_projection},
                   archived.payload_compressed AS archived__payload_compressed,
                   archived.result_compressed AS archived__result_compressed,
                   archived.payload IS NOT NULL AS archived__payload_present,
                   archived.result IS NOT NULL AS archived__result_present
            FROM candidates
            LEFT JOIN jobs_archive AS archived ON archived.uuid = candidates.uuid
            ORDER BY candidates.id, archived.archive_id
        """  # nosec B608
        if self.backend == "postgres":
            if cursor is None:
                raise RuntimeError("PostgreSQL archive validation requires a cursor")
            cursor.execute(query, params)
            rows = list(cursor.fetchall() or [])
        else:
            rows = list(conn.execute(query, params).fetchall() or [])

        grouped: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
        for raw_row in rows:
            row = dict(raw_row)
            active = {
                field: row.get(f"active__{field}") for field in projection_fields
            }
            active[SLIDES_ARCHIVE_PAYLOAD_PRESENT] = row.get(
                "active__payload_present"
            )
            active[SLIDES_ARCHIVE_RESULT_PRESENT] = row.get(
                "active__result_present"
            )
            job_uuid = str(active.get("uuid") or "").strip()
            if not job_uuid:
                raise IdempotentOperationUnavailableError(
                    "receipt-backed prune candidate has no Job UUID"
                )
            _, archived_rows = grouped.setdefault(job_uuid, (active, []))
            if row.get("archived__archive_id") is not None:
                archived_rows.append(
                    {
                        field: row.get(f"archived__{field}")
                        for field in projection_fields
                    }
                    | {
                        "payload_compressed": row.get(
                            "archived__payload_compressed"
                        ),
                        "result_compressed": row.get(
                            "archived__result_compressed"
                        ),
                        SLIDES_ARCHIVE_PAYLOAD_PRESENT: row.get(
                            "archived__payload_present"
                        ),
                        SLIDES_ARCHIVE_RESULT_PRESENT: row.get(
                            "archived__result_present"
                        ),
                    }
                )

        exact_uuids: set[str] = set()
        for job_uuid, (active_raw, archived_rows) in grouped.items():
            if not archived_rows:
                continue
            if len(archived_rows) != 1:
                raise IdempotentOperationUnavailableError(
                    "receipt-backed Job has ambiguous archive authority"
                )
            active = None
            archived = None
            with contextlib.suppress(SlidesArchiveNormalizationError):
                active = normalize_slides_archive_projection(active_raw)
                archived = normalize_slides_archive_projection(archived_rows[0])
            if active is None or archived is None:
                raise IdempotentOperationUnavailableError(
                    "job archive projection is unavailable"
                )
            if any(
                not slides_archive_values_equal(
                    active.get(field),
                    archived.get(field),
                )
                for field in projection_fields
            ):
                raise IdempotentOperationUnavailableError(
                    "receipt-backed Job archive does not match the active row"
                )
            exact_uuids.add(job_uuid)
        return exact_uuids

    def _retain_archive_failure_diagnostics(self, executor: Any, exact_uuids: set[str]) -> None:
        """Fill missing diagnostics on verified archive copies before removing their live rows."""
        ids = sorted(exact_uuids)
        params: tuple[list[str]] | tuple[str, ...]
        if self.backend == "postgres":
            predicate = "live.uuid = ANY(%s)"
            params = (ids,)
        else:
            predicate = "live.uuid IN (" + ",".join("?" for _ in ids) + ")"
            params = tuple(ids)
        executor.execute(
            "UPDATE jobs_archive AS archived SET "  # nosec B608 -- fixed predicate and bound UUIDs
            "error_class = COALESCE(archived.error_class, live.error_class), "
            "error_stack = COALESCE(archived.error_stack, live.error_stack) "
            "FROM jobs AS live WHERE archived.uuid = live.uuid AND "
            "((archived.error_class IS NULL AND live.error_class IS NOT NULL) OR "
            "(archived.error_stack IS NULL AND live.error_stack IS NOT NULL)) AND " + predicate,
            params,
        )

    def _prune_postgres_batch(
        self,
        cur: Any,
        candidate_ids: list[int],
        *,
        archive_enabled: bool,
        test_mode: bool,
    ) -> int:
        """Archive and delete one already-locked PostgreSQL prune batch."""

        if not candidate_ids:
            return 0
        candidate_where_clause = " WHERE id = ANY(%s)"
        candidate_params: tuple[Any, ...] = (candidate_ids,)
        receipt_candidates = self._receipt_backed_prune_candidates(
            None,
            where_clause=candidate_where_clause,
            params=candidate_params,
            cursor=cur,
        )
        cur.execute(
            "SELECT id FROM jobs WHERE id = ANY(%s) AND domain=%s AND queue=%s "
            "AND job_type=%s AND status IN ('completed','failed','cancelled','quarantined')",
            (candidate_ids, "notes", "graph-suggestions", "note_graph_suggestions"),
        )
        notes_graph_candidate_ids = {
            int(row["id"] if isinstance(row, dict) else row[0])
            for row in (cur.fetchall() or [])
        }
        canonical_candidates = self._canonical_admin_webhook_prune_candidates(
            None,
            candidate_ids=candidate_ids,
            cursor=cur,
        )
        archive_candidate_ids = (
            candidate_ids
            if archive_enabled
            else sorted(
                set(receipt_candidates)
                | notes_graph_candidate_ids
                | set(canonical_candidates)
            )
        )
        cur.execute(
            (
                "UPDATE job_dependencies AS dependency_edge SET "
                "depends_on_terminal_status = CASE WHEN terminal_job.status IN "
                "('completed','failed','cancelled','quarantined') "
                "THEN terminal_job.status ELSE 'cancelled' END, "
                "depends_on_cancellation_reason = CASE WHEN terminal_job.status IN "
                "('completed','failed','cancelled','quarantined') "
                "THEN terminal_job.cancellation_reason ELSE 'pruned' END "
                "FROM jobs AS terminal_job WHERE "
                "terminal_job.uuid = dependency_edge.depends_on_job_uuid AND "
                "terminal_job.id = ANY(%s)"
            ),
            candidate_params,
        )
        if archive_candidate_ids:
            archive_candidate_where_clause = " WHERE id = ANY(%s)"
            archive_candidate_params: tuple[Any, ...] = (archive_candidate_ids,)
            archive_projection, archive_select_projection = _job_archive_projections()
            exact_collisions = self._idempotent_slides_archive_collisions(
                None,
                where_clause=archive_candidate_where_clause,
                params=archive_candidate_params,
                cursor=cur,
            )
            if receipt_candidates:
                receipt_ids = sorted(receipt_candidates)
                receipt_where_clause = " WHERE id = ANY(%s)"
                exact_collisions.update(
                    self._exact_receipt_archive_uuids(
                        None,
                        where_clause=receipt_where_clause,
                        params=(receipt_ids,),
                        cursor=cur,
                    )
                )
            archive_where_clause = archive_candidate_where_clause
            archive_params: tuple[Any, ...] = archive_candidate_params
            if exact_collisions:
                self._retain_archive_failure_diagnostics(cur, exact_collisions)
                archive_where_clause += " AND (uuid IS NULL OR NOT (uuid = ANY(%s)))"
                archive_params = (*archive_candidate_params, sorted(exact_collisions))
            prompt_archive_params = (
                *archive_candidate_params,
                "prompt_studio",
                "optimization",
            )
            cur.execute(
                f"SELECT id, queue, payload FROM jobs{archive_candidate_where_clause} "  # nosec B608
                "AND domain = %s AND job_type = %s FOR UPDATE",
                prompt_archive_params,
            )
            for prompt_row in cur.fetchall() or []:
                secured_payload = self._secured_prompt_archive_payload(
                    prompt_row["payload"],
                    queue=str(prompt_row["queue"]),
                )
                if secured_payload is not None:
                    cur.execute(
                        "UPDATE jobs SET payload = %s::jsonb "
                        "WHERE id = %s AND domain = %s AND job_type = %s",
                        (
                            secured_payload,
                            int(prompt_row["id"]),
                            "prompt_studio",
                            "optimization",
                        ),
                    )
            archive_compress = JobManager._is_truthy(
                os.getenv("JOBS_ARCHIVE_COMPRESS", "")
            )
            archive_returning = (
                " RETURNING archive_id, payload, result"
                if archive_compress
                else ""
            )
            archive_insert_sql = (
                f"WITH locked_jobs AS (SELECT * FROM jobs{archive_where_clause} FOR UPDATE) "  # nosec B608
                f"INSERT INTO jobs_archive ({archive_projection}) "
                f"SELECT {archive_select_projection} FROM locked_jobs"
                + archive_returning
            )
            cur.execute(archive_insert_sql, archive_params)
            inserted_archive_rows = (
                cur.fetchall() or [] if archive_compress else []
            )
            try:
                if archive_compress:
                    import gzip

                    drop_json = JobManager._is_truthy(
                        os.getenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", "")
                    )
                    for row in inserted_archive_rows:
                        try:
                            archive_id = (
                                int(row["archive_id"])
                                if isinstance(row, dict)
                                else int(row[0])
                            )
                            payload = row.get("payload") if isinstance(row, dict) else row[1]
                            result = row.get("result") if isinstance(row, dict) else row[2]
                            payload_bytes = (
                                gzip.compress(json.dumps(payload).encode("utf-8"))
                                if payload is not None
                                else None
                            )
                            result_bytes = (
                                gzip.compress(json.dumps(result).encode("utf-8"))
                                if result is not None
                                else None
                            )
                            if drop_json:
                                cur.execute(
                                    "UPDATE jobs_archive SET payload=NULL, result=NULL, "
                                    "payload_compressed=%s, result_compressed=%s "
                                    "WHERE archive_id=%s",
                                    (payload_bytes, result_bytes, archive_id),
                                )
                            else:
                                cur.execute(
                                    "UPDATE jobs_archive SET payload_compressed=%s, "
                                    "result_compressed=%s WHERE archive_id=%s",
                                    (payload_bytes, result_bytes, archive_id),
                                )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            continue
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass
            if receipt_candidates:
                archived_receipt_uuids = self._exact_receipt_archive_uuids(
                    None,
                    where_clause=" WHERE id = ANY(%s)",
                    params=(sorted(receipt_candidates),),
                    cursor=cur,
                )
                if archived_receipt_uuids != set(receipt_candidates.values()):
                    raise IdempotentOperationUnavailableError(
                        "receipt-backed Jobs were not archived exactly once"
                    )
            if canonical_candidates:
                canonical_ids = sorted(canonical_candidates)
                archived_canonical_uuids = self._exact_receipt_archive_uuids(
                    None,
                    where_clause=" WHERE id = ANY(%s)",
                    params=(canonical_ids,),
                    cursor=cur,
                )
                if archived_canonical_uuids != set(canonical_candidates.values()):
                    raise IdempotentOperationUnavailableError(
                        "canonical admin webhook Jobs were not archived exactly once"
                    )

        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
            counter_groups = (
                ("queued", "available_at IS NULL", "ready_count"),
                ("queued", "available_at IS NOT NULL", "scheduled_count"),
                ("processing", "TRUE", "processing_count"),
                ("quarantined", "TRUE", "quarantined_count"),
            )
            for status, predicate, counter_column in counter_groups:
                cur.execute(
                    f"SELECT domain, queue, job_type, COUNT(*) AS c "  # nosec B608
                    f"FROM jobs{candidate_where_clause} AND status=%s "
                    f"AND {predicate} GROUP BY domain, queue, job_type",
                    (*candidate_params, status),
                )
                for row in cur.fetchall() or []:
                    cur.execute(
                        f"UPDATE job_counters SET {counter_column} = "  # nosec B608
                        f"GREATEST({counter_column} - %s, 0), updated_at=NOW() "
                        "WHERE domain=%s AND queue=%s AND job_type=%s",
                        (
                            int(row["c"]),
                            row["domain"],
                            row["queue"],
                            row["job_type"],
                        ),
                    )

        before_count: int | None = None
        if test_mode:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                cur.execute("SELECT COUNT(*) AS c FROM jobs")
                before_count = int((cur.fetchone() or {}).get("c", 0))
        cur.execute(
            f"DELETE FROM jobs{candidate_where_clause}",  # nosec B608
            candidate_params,
        )
        deleted = int(cur.rowcount or 0)
        if test_mode:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                cur.execute("SELECT COUNT(*) AS c FROM jobs")
                after_count = int((cur.fetchone() or {}).get("c", 0))
                logger.info(
                    "[JM TEST MUT] prune_jobs deleted={} before={} after={}",
                    deleted,
                    before_count,
                    after_count,
                )
        return deleted

    # Maintenance
    @contextlib.contextmanager
    def _prune_transaction(self, conn: Any, *, dry_run: bool, slides_archive_fence: bool) -> Iterator[None]:
        """Keep the backend prune fence until unsafe-archive poison commits."""
        with conn:
            if self.backend == "postgres" and slides_archive_fence:
                with self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (self._pg_advisory_key(*_SLIDES_GENERATION_CORRELATION_LOCK_PARTS),),
                    )
            if not dry_run:
                if self.backend != "postgres":
                    conn.execute("BEGIN IMMEDIATE")
                conn.execute("SAVEPOINT jobs_prune")
            try:
                yield
            except SlidesGenerationJobsUnavailableError:
                if not dry_run:
                    # Revert prune/guard writes, retaining the earlier backend fence.
                    conn.execute("ROLLBACK TO SAVEPOINT jobs_prune")
                    conn.execute("RELEASE SAVEPOINT jobs_prune")
                    self._record_slides_generation_diagnostic(
                        conn,
                        code="ambiguous_generation_legacy_row",
                        count=1,
                    )
                raise
            else:
                if not dry_run:
                    conn.execute("RELEASE SAVEPOINT jobs_prune")

    def prune_jobs(
        self,
        *,
        statuses: list[str] | None = None,
        older_than_days: int = 30,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        dry_run: bool = False,
        detail_top_k: int = 0,
    ) -> int:
        """Count matching jobs or prune them in independently committed pages.

        Fix the cutoff and maximum ID once. Revalidate each page under the
        resource locks and commit archive, counters and deletion together.
        A retry after interruption only sees rows still in the live table.
        """

        statuses = statuses or ["completed", "failed", "cancelled"]
        if not statuses:
            return 0
        prune_ref = self._clock.now_utc()
        if prune_ref.tzinfo is None:
            prune_ref = prune_ref.replace(tzinfo=_tz.utc)
        else:
            prune_ref = prune_ref.astimezone(_tz.utc)
        prune_ref_sql = prune_ref.strftime("%Y-%m-%d %H:%M:%S.%f")
        archive_enabled = JobManager._is_truthy(os.getenv("JOBS_ARCHIVE_BEFORE_DELETE", ""))
        slides_archive_fence = (
            archive_enabled
            and not dry_run
            and domain in (None, _SLIDES_GENERATION_DOMAIN)
            and queue in (None, _SLIDES_GENERATION_QUEUE)
            and job_type in (None, _SLIDES_GENERATION_JOB_TYPE)
        )
        archive_projection, archive_select_projection = _job_archive_projections()
        _test_mode = _is_test_mode()
        deleted = 0
        after_id: int | None = None
        last_id: int | None = None
        while True:
            if self.backend == "postgres":
                with (
                    contextlib.closing(self._connect()) as conn,
                    self._prune_transaction(conn, dry_run=dry_run, slides_archive_fence=slides_archive_fence),
                ):
                    with self._pg_cursor(conn) as cur, contextlib.ExitStack() as lifecycle:
                        if last_id is None:
                            cur.execute("SELECT COALESCE(MAX(id), 0) AS last_id, NOW() AS started_at FROM jobs")
                            bounds = cur.fetchone()
                            last_id = int(bounds["last_id"])
                            prune_ref = bounds["started_at"]
                        where_parts: list[str] = []
                        params: list[Any] = []
                        placeholders = ",".join(["%s"] * len(statuses))
                        where_parts.append(f"status IN ({placeholders})")
                        params.extend(statuses)
                        where_parts.append(
                            "COALESCE(completed_at, created_at) <= "
                            "%s::timestamptz - (%s || ' days')::interval"
                        )
                        params.extend([prune_ref, int(older_than_days)])
                        where_parts.append(
                            "(NOT (domain=%s AND queue=%s AND job_type=%s AND status IN "
                            "('completed','failed','cancelled','quarantined')) OR "
                            "COALESCE(completed_at, created_at) <= "
                            "%s::timestamptz - INTERVAL '31 days')"
                        )
                        params.extend(["notes", "graph-suggestions", "note_graph_suggestions", prune_ref])
                        for column, value in (
                            ("domain", domain),
                            ("queue", queue),
                            ("job_type", job_type),
                        ):
                            if value:
                                where_parts.append(f"{column} = %s")
                                params.append(value)
                        where_clause = " WHERE " + " AND ".join(where_parts)
                        if dry_run and detail_top_k > 0:
                            cur.execute(
                                f"SELECT domain, queue, job_type, status, "  # nosec B608
                                f"COUNT(*) AS c FROM jobs{where_clause} "
                                "GROUP BY domain, queue, job_type, status "
                                "ORDER BY c DESC LIMIT %s",
                                tuple(params + [int(detail_top_k)]),
                            )
                        if dry_run:
                            cur.execute(
                                f"SELECT COUNT(*) AS c FROM jobs{where_clause}",  # nosec B608
                                tuple(params),
                            )
                            row = cur.fetchone()
                            count = int(row["c"]) if row is not None else 0
                            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                                emit_job_event(
                                    "jobs.pruned",
                                    job=None,
                                    attrs={
                                        "deleted": count,
                                        "dry_run": True,
                                        "statuses": ",".join(statuses),
                                        "older_than_days": int(older_than_days),
                                        "domain": domain,
                                        "queue": queue,
                                        "job_type": job_type,
                                    },
                                )
                            return count

                        where_parts.append("jobs.id <= %s")
                        params.append(last_id)
                        if after_id is not None:
                            where_parts.append("jobs.id > %s")
                            params.append(after_id)
                        mutation = lifecycle.enter_context(
                            self._resource_mutation(
                                cur,
                                postgres=True,
                                where=" AND ".join(where_parts),
                                params=tuple(params),
                                pruning=True,
                                limit=_PRUNE_BATCH_SIZE,
                            )
                        )
                        where_clause, params = " WHERE " + mutation.where, list(mutation.params)
                        # Use the same revalidated IDs for every write in this page.
                        cur.execute(
                            f"SELECT id FROM jobs{where_clause} "  # nosec B608
                            "ORDER BY id FOR UPDATE",
                            tuple(params),
                        )
                        locked_ids = [
                            int(row["id"] if isinstance(row, dict) else row[0])
                            for row in (cur.fetchall() or [])
                        ]
                        deleted += self._prune_postgres_batch(
                            cur,
                            locked_ids,
                            archive_enabled=archive_enabled,
                            test_mode=_test_mode,
                        )
            else:
                with (
                    contextlib.closing(self._connect()) as conn,
                    self._prune_transaction(conn, dry_run=dry_run, slides_archive_fence=slides_archive_fence),
                    contextlib.ExitStack() as lifecycle,
                ):
                    if _test_mode:
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            logger.info(
                                f"[JM TEST MUT] prune_jobs enter statuses={statuses} older_than_days={older_than_days} domain={domain} queue={queue} job_type={job_type} backend=sqlite"
                            )
                    where_parts: list[str] = []
                    params: list[Any] = []
                    placeholders = ",".join(["?"] * len(statuses))
                    where_parts.append(f"status IN ({placeholders})")
                    params.extend(statuses)
                    # Reuse one cutoff for count, dependency snapshot, archive,
                    # counters, and delete throughout this transaction.
                    where_parts.append(
                        "julianday(COALESCE(completed_at, created_at)) "
                        "<= julianday(?, ?)"
                    )
                    params.extend(
                        [prune_ref_sql, f"-{int(older_than_days)} days"]
                    )
                    where_parts.append(
                        "(NOT (domain=? AND queue=? AND job_type=? AND status IN "
                        "('completed','failed','cancelled','quarantined')) OR "
                        "julianday(COALESCE(completed_at, created_at)) "
                        "<= julianday(?, '-31 days'))"
                    )
                    params.extend(
                        [
                            "notes",
                            "graph-suggestions",
                            "note_graph_suggestions",
                            prune_ref_sql,
                        ]
                    )
                    if domain:
                        where_parts.append("domain = ?")
                        params.append(domain)
                    if queue:
                        where_parts.append("queue = ?")
                        params.append(queue)
                    if job_type:
                        where_parts.append("job_type = ?")
                        params.append(job_type)
                    where_clause = " WHERE " + " AND ".join(where_parts)
                    if not dry_run:
                        if last_id is None:
                            last_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM jobs").fetchone()[0])
                        where_parts.append("jobs.id <= ?")
                        params.append(last_id)
                        if after_id is not None:
                            where_parts.append("jobs.id > ?")
                            params.append(after_id)
                        mutation = lifecycle.enter_context(
                            self._resource_mutation(
                                conn,
                                where=" AND ".join(where_parts),
                                params=tuple(params),
                                pruning=True,
                                limit=_PRUNE_BATCH_SIZE,
                            )
                        )
                        where_clause, params = " WHERE " + mutation.where, list(mutation.params)
                    # Compute match count up front for accurate reporting
                    cur_cnt = conn.execute(f"SELECT COUNT(*) FROM jobs{where_clause}", tuple(params))  # nosec B608
                    row = cur_cnt.fetchone()
                    count = int(row[0]) if row is not None else 0
                    if dry_run:
                        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                            emit_job_event(
                                "jobs.pruned",
                                job=None,
                                attrs={
                                    "deleted": int(count),
                                    "dry_run": True,
                                    "statuses": ",".join(statuses),
                                    "older_than_days": int(older_than_days),
                                    "domain": domain,
                                    "queue": queue,
                                    "job_type": job_type,
                                },
                            )
                        if _test_mode:
                            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                                logger.info(f"[JM TEST MUT] prune_jobs dry_run count={int(count)}")
                        return count
                    receipt_candidates = self._receipt_backed_prune_candidates(
                        conn,
                        where_clause=where_clause,
                        params=tuple(params),
                    )
                    notes_graph_candidates = conn.execute(
                        f"SELECT id FROM jobs{where_clause} AND domain=? AND queue=? "  # nosec B608
                        "AND job_type=?",
                        tuple(
                            params
                            + ["notes", "graph-suggestions", "note_graph_suggestions"]
                        ),
                    ).fetchall()
                    notes_graph_candidate_ids = {
                        int(row["id"] if isinstance(row, dict) else row[0])
                        for row in notes_graph_candidates
                    }
                    canonical_candidates = self._canonical_admin_webhook_prune_candidates(
                        conn, candidate_ids=list(mutation.rows)
                    )
                    conn.execute(
                        (
                            "UPDATE job_dependencies SET "
                            "depends_on_terminal_status = CASE WHEN ("
                            "SELECT terminal_job.status FROM jobs AS terminal_job "
                            "WHERE terminal_job.uuid = job_dependencies.depends_on_job_uuid) IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN (SELECT terminal_job.status FROM jobs AS terminal_job "
                            "WHERE terminal_job.uuid = job_dependencies.depends_on_job_uuid) "
                            "ELSE 'cancelled' END, "
                            "depends_on_cancellation_reason = CASE WHEN ("
                            "SELECT terminal_job.status FROM jobs AS terminal_job "
                            "WHERE terminal_job.uuid = job_dependencies.depends_on_job_uuid) IN "
                            "('completed','failed','cancelled','quarantined') "
                            "THEN (SELECT terminal_job.cancellation_reason FROM jobs AS terminal_job "
                            "WHERE terminal_job.uuid = job_dependencies.depends_on_job_uuid) "
                            "ELSE 'pruned' END "
                            "WHERE depends_on_job_uuid IN ("
                            f"SELECT uuid FROM jobs{where_clause})"  # nosec B608
                        ),
                        tuple(params),
                    )
                    # Receipt-backed jobs always archive before active deletion;
                    # global archive policy still controls all other candidates.
                    if (
                        archive_enabled
                        or receipt_candidates
                        or notes_graph_candidate_ids
                        or canonical_candidates
                    ):
                        receipt_exists_clause = (
                            " EXISTS (SELECT 1 FROM job_idempotency_receipts "
                            "AS receipt WHERE receipt.job_uuid = jobs.uuid "
                            "AND receipt.job_id = jobs.id "
                            "AND receipt.domain = jobs.domain "
                            "AND receipt.queue = jobs.queue "
                            "AND receipt.job_type = jobs.job_type "
                            "AND receipt.owner_user_id = jobs.owner_user_id "
                            "AND receipt.operation_scope = jobs.batch_group)"
                        )
                        receipt_where_clause = (
                            where_clause + " AND" + receipt_exists_clause
                        )
                        if archive_enabled:
                            archive_where_clause = where_clause
                            archive_params = list(params)
                        else:
                            mandatory_ids = sorted(
                                set(receipt_candidates)
                                | notes_graph_candidate_ids
                                | set(canonical_candidates)
                            )
                            mandatory_placeholders = ",".join(
                                "?" for _ in mandatory_ids
                            )
                            archive_where_clause = (
                                f" WHERE id IN ({mandatory_placeholders})"
                            )
                            archive_params = mandatory_ids
                        prompt_archive_params = tuple(
                            archive_params + ["prompt_studio", "optimization"]
                        )
                        prompt_rows = conn.execute(
                            f"SELECT id, queue, payload FROM jobs{archive_where_clause} "  # nosec B608
                            "AND domain = ? AND job_type = ?",
                            prompt_archive_params,
                        ).fetchall()
                        for prompt_row in prompt_rows:
                            secured_payload = self._secured_prompt_archive_payload(
                                prompt_row[2],
                                queue=str(prompt_row[1]),
                            )
                            if secured_payload is not None:
                                conn.execute(
                                    "UPDATE jobs SET payload = ? WHERE id = ? "
                                    "AND domain = ? AND job_type = ?",
                                    (
                                        secured_payload,
                                        int(prompt_row[0]),
                                        "prompt_studio",
                                        "optimization",
                                    ),
                                )
                        exact_collisions = self._idempotent_slides_archive_collisions(
                            conn,
                            where_clause=archive_where_clause,
                            params=tuple(archive_params),
                        )
                        if receipt_candidates:
                            exact_collisions.update(
                                self._exact_receipt_archive_uuids(
                                    conn,
                                    where_clause=receipt_where_clause,
                                    params=tuple(params),
                                )
                            )
                        if exact_collisions:
                            self._retain_archive_failure_diagnostics(conn, exact_collisions)
                            collision_placeholders = ",".join(
                                ["?"] * len(exact_collisions)
                            )
                            archive_where_clause += (
                                " AND (uuid IS NULL OR "
                                f"uuid NOT IN ({collision_placeholders}))"  # nosec B608
                            )
                            archive_params.extend(sorted(exact_collisions))
                        archive_compress = JobManager._is_truthy(
                            os.getenv("JOBS_ARCHIVE_COMPRESS", "")
                        )
                        archive_returning = (
                            " RETURNING rowid, uuid, domain, queue, job_type, "
                            "payload, result"
                            if archive_compress
                            else ""
                        )
                        archive_insert_sql = (
                            f"INSERT INTO jobs_archive ({archive_projection}) "  # nosec B608
                            f"SELECT {archive_select_projection} FROM jobs{archive_where_clause}"  # nosec B608
                            + archive_returning
                        )
                        archive_insert_cursor = conn.execute(
                            archive_insert_sql,
                            tuple(archive_params),
                        )
                        inserted_archive_rows = (
                            archive_insert_cursor.fetchall() or []
                            if archive_compress
                            else []
                        )
                        # Optional compression for archived payload/result (SQLite: base64-gz prefix)
                        try:
                            if archive_compress:
                                import base64
                                import gzip

                                drop_json = JobManager._is_truthy(os.getenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", ""))
                                for (
                                    archive_rowid,
                                    job_uuid,
                                    row_domain,
                                    row_queue,
                                    row_type,
                                    pl,
                                    rs,
                                ) in inserted_archive_rows:
                                    try:
                                        if not job_uuid and _is_slides_generation_scope(
                                            row_domain,
                                            row_queue,
                                            row_type,
                                        ):
                                            conn.execute("""
                                                    UPDATE slides_standalone_reconciliation
                                                    SET diagnostic_code=CASE
                                                          WHEN diagnostic_code='duplicate_archive_uuid'
                                                          THEN diagnostic_code
                                                          ELSE 'ambiguous_generation_legacy_row' END,
                                                        diagnostic_count=CASE
                                                          WHEN diagnostic_code='duplicate_archive_uuid'
                                                          THEN diagnostic_count
                                                          ELSE MAX(diagnostic_count, 1) END,
                                                        diagnostic_at=CASE
                                                          WHEN diagnostic_code='duplicate_archive_uuid'
                                                          THEN diagnostic_at
                                                          ELSE DATETIME('now') END
                                                    WHERE singleton_id=1
                                                    """)
                                            continue
                                        p64 = None
                                        r64 = None
                                        if isinstance(pl, str) and pl:
                                            p64 = "gzip64:" + base64.b64encode(
                                                gzip.compress(pl.encode("utf-8"))
                                            ).decode("ascii")
                                        if isinstance(rs, str) and rs:
                                            r64 = "gzip64:" + base64.b64encode(
                                                gzip.compress(rs.encode("utf-8"))
                                            ).decode("ascii")
                                        if drop_json:
                                            conn.execute(
                                                "UPDATE jobs_archive SET payload=NULL, result=NULL, payload_compressed=?, result_compressed=? WHERE rowid=?",
                                                (p64, r64, int(archive_rowid)),
                                            )
                                        else:
                                            conn.execute(
                                                "UPDATE jobs_archive SET payload_compressed=?, result_compressed=? WHERE rowid=?",
                                                (p64, r64, int(archive_rowid)),
                                            )
                                    except _JOB_NONCRITICAL_EXCEPTIONS:
                                        continue
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
                        if receipt_candidates:
                            archived_receipt_uuids = (
                                self._exact_receipt_archive_uuids(
                                    conn,
                                    where_clause=receipt_where_clause,
                                    params=tuple(params),
                                )
                            )
                            if archived_receipt_uuids != set(
                                receipt_candidates.values()
                            ):
                                raise IdempotentOperationUnavailableError(
                                    "receipt-backed Jobs were not archived exactly once"
                                )
                        if canonical_candidates:
                            canonical_ids = sorted(canonical_candidates)
                            canonical_placeholders = ",".join(
                                "?" for _ in canonical_ids
                            )
                            archived_canonical_uuids = (
                                self._exact_receipt_archive_uuids(
                                    conn,
                                    where_clause=(
                                        f" WHERE id IN ({canonical_placeholders})"
                                    ),
                                    params=tuple(canonical_ids),
                                )
                            )
                            if archived_canonical_uuids != set(
                                canonical_candidates.values()
                            ):
                                raise IdempotentOperationUnavailableError(
                                    "canonical admin webhook Jobs were not archived exactly once"
                                )
                    # Counters: subtract queued/processing/quarantined rows if they are part of prune set
                    if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                        for r in (
                            conn.execute(
                                f"SELECT domain, queue, job_type, COUNT(*) FROM jobs{where_clause} AND status='queued' AND available_at IS NULL GROUP BY domain,queue,job_type",  # nosec B608
                                tuple(params),
                            ).fetchall()
                            or []
                        ):
                            conn.execute(
                                "UPDATE job_counters SET ready_count = CASE WHEN (ready_count - ?) < 0 THEN 0 ELSE ready_count - ? END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                (int(r[3]), int(r[3]), r[0], r[1], r[2]),
                            )
                        for r in (
                            conn.execute(
                                f"SELECT domain, queue, job_type, COUNT(*) FROM jobs{where_clause} AND status='queued' AND available_at IS NOT NULL GROUP BY domain,queue,job_type",  # nosec B608
                                tuple(params),
                            ).fetchall()
                            or []
                        ):
                            conn.execute(
                                "UPDATE job_counters SET scheduled_count = CASE WHEN (scheduled_count - ?) < 0 THEN 0 ELSE scheduled_count - ? END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                (int(r[3]), int(r[3]), r[0], r[1], r[2]),
                            )
                        for r in (
                            conn.execute(
                                f"SELECT domain, queue, job_type, COUNT(*) FROM jobs{where_clause} AND status='processing' GROUP BY domain,queue,job_type",  # nosec B608
                                tuple(params),
                            ).fetchall()
                            or []
                        ):
                            conn.execute(
                                "UPDATE job_counters SET processing_count = CASE WHEN (processing_count - ?) < 0 THEN 0 ELSE processing_count - ? END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                (int(r[3]), int(r[3]), r[0], r[1], r[2]),
                            )
                        for r in (
                            conn.execute(
                                f"SELECT domain, queue, job_type, COUNT(*) FROM jobs{where_clause} AND status='quarantined' GROUP BY domain,queue,job_type",  # nosec B608
                                tuple(params),
                            ).fetchall()
                            or []
                        ):
                            conn.execute(
                                "UPDATE job_counters SET quarantined_count = CASE WHEN (quarantined_count - ?) < 0 THEN 0 ELSE quarantined_count - ? END, updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?",
                                (int(r[3]), int(r[3]), r[0], r[1], r[2]),
                            )
                    if _test_mode:
                        try:
                            _before2 = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            _before2 = None
                    conn.execute(f"DELETE FROM jobs{where_clause}", tuple(params))  # nosec B608
                    deleted += int(count)
                    if _test_mode:
                        try:
                            _after2 = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                            logger.info(
                                f"[JM TEST MUT] prune_jobs deleted={int(deleted)} before={_before2} after={_after2}"
                            )
                        except _JOB_NONCRITICAL_EXCEPTIONS:
                            pass
            # A page may contain only retained or concurrently changed jobs.
            # Advance by the last discovered ID even when nothing was deleted.
            after_id = mutation.next_after_id
            if after_id is None or after_id == last_id:
                break

        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            emit_job_event(
                "jobs.pruned",
                job=None,
                attrs={
                    "deleted": int(deleted),
                    "dry_run": False,
                    "statuses": ",".join(statuses),
                    "older_than_days": int(older_than_days),
                    "domain": domain,
                    "queue": queue,
                    "job_type": job_type,
                },
            )
        return int(deleted)

    def prune_idempotency_receipts(
        self,
        *,
        now: datetime | None = None,
        limit: int = 1000,
    ) -> int:
        """Delete expired receipts only after one exact terminal archive exists."""

        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("limit must be an integer between 1 and 10000")
        reference_time = _require_aware_utc(now, field_name="now")
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with conn, self._pg_cursor(conn) as cur:
                    cur.execute(
                        """
                        WITH candidates AS (
                          SELECT receipt.receipt_id
                          FROM job_idempotency_receipts AS receipt
                          WHERE receipt.expires_at <= %s
                            AND NOT EXISTS (
                              SELECT 1 FROM jobs AS active
                              WHERE active.uuid = receipt.job_uuid
                                 OR active.id = receipt.job_id
                            )
                            AND 1 = (
                              SELECT COUNT(*) FROM jobs_archive AS archived
                              WHERE archived.uuid = receipt.job_uuid
                            )
                            AND EXISTS (
                              SELECT 1 FROM jobs_archive AS archived
                              WHERE archived.uuid = receipt.job_uuid
                                AND archived.id = receipt.job_id
                                AND archived.domain = receipt.domain
                                AND archived.queue = receipt.queue
                                AND archived.job_type = receipt.job_type
                                AND archived.owner_user_id = receipt.owner_user_id
                                AND archived.batch_group = receipt.operation_scope
                                AND archived.status IN (
                                  'completed','failed','cancelled','quarantined'
                                )
                            )
                          ORDER BY receipt.expires_at, receipt.receipt_id
                          FOR UPDATE OF receipt SKIP LOCKED
                          LIMIT %s
                        )
                        DELETE FROM job_idempotency_receipts AS receipt
                        USING candidates
                        WHERE receipt.receipt_id = candidates.receipt_id
                        RETURNING receipt.receipt_id
                        """,
                        (reference_time, limit),
                    )
                    return len(cur.fetchall() or [])

            reference_sql = _sqlite_utc(reference_time)
            conn.execute("BEGIN IMMEDIATE")
            with conn:
                rows = conn.execute(
                    """
                    SELECT receipt.receipt_id
                    FROM job_idempotency_receipts AS receipt
                    WHERE julianday(receipt.expires_at) <= julianday(?)
                      AND NOT EXISTS (
                        SELECT 1 FROM jobs AS active
                        WHERE active.uuid = receipt.job_uuid
                           OR active.id = receipt.job_id
                      )
                      AND 1 = (
                        SELECT COUNT(*) FROM jobs_archive AS archived
                        WHERE archived.uuid = receipt.job_uuid
                      )
                      AND EXISTS (
                        SELECT 1 FROM jobs_archive AS archived
                        WHERE archived.uuid = receipt.job_uuid
                          AND archived.id = receipt.job_id
                          AND archived.domain = receipt.domain
                          AND archived.queue = receipt.queue
                          AND archived.job_type = receipt.job_type
                          AND archived.owner_user_id = receipt.owner_user_id
                          AND archived.batch_group = receipt.operation_scope
                          AND archived.status IN (
                            'completed','failed','cancelled','quarantined'
                          )
                      )
                    ORDER BY receipt.expires_at, receipt.receipt_id
                    LIMIT ?
                    """,
                    (reference_sql, limit),
                ).fetchall()
                receipt_ids = [int(row[0]) for row in rows]
                if not receipt_ids:
                    return 0
                placeholders = ",".join("?" for _ in receipt_ids)
                deleted = conn.execute(
                    "DELETE FROM job_idempotency_receipts "
                    f"WHERE receipt_id IN ({placeholders})",  # nosec B608
                    tuple(receipt_ids),
                )
                return int(deleted.rowcount or 0)
        finally:
            conn.close()

    def apply_ttl_policies(
        self,
        *,
        age_seconds: int | None = None,
        runtime_seconds: int | None = None,
        action: str = "cancel",
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        reference_time: datetime | None = None,
    ) -> int:
        """Atomically terminalize jobs selected by age or runtime TTL policies.

        PostgreSQL aggregates changed rows inside the UPDATE statement. SQLite
        snapshots grouped counts under a write lock before running the guarded
        UPDATE. Counters remain in the same transaction, while metrics and the
        sweep event run only after commit.
        """

        if action not in {"cancel", "fail"}:
            raise ValueError("action must be 'cancel' or 'fail'")  # noqa: TRY003
        age_seconds = int(age_seconds) if age_seconds is not None else None
        runtime_seconds = int(runtime_seconds) if runtime_seconds is not None else None
        if age_seconds is None and runtime_seconds is None:
            return 0

        ref_dt = reference_time or self._clock.now_utc()
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=_tz.utc)
        else:
            ref_dt = ref_dt.astimezone(_tz.utc)

        counters_enabled = JobManager._is_truthy(
            os.getenv("JOBS_COUNTERS_ENABLED", "")
        )
        affected_age = 0
        affected_runtime = 0
        metric_facts: list[tuple[str, tuple[str, str, str], int]] = []

        resource_where_sql, resource_params = _ttl_resource_filter(
            postgres=self.backend == "postgres", reference_time=ref_dt,
            age_seconds=age_seconds, runtime_seconds=runtime_seconds,
            domain=domain, queue=queue, job_type=job_type,
        )
        conn = self._connect()
        try:
            counter_deltas: dict[tuple[str, str, str], list[int]] = {}
            if self.backend == "postgres":
                with (
                    conn,
                    self._resource_pg_cursor(conn, where=resource_where_sql, params=tuple(resource_params)) as (
                        cur,
                        mutation,
                    ),
                ):
                    if age_seconds is not None:
                        where = [
                            "status='queued'",
                            "created_at <= (%s - (%s || ' seconds')::interval)",
                        ]
                        where_params: list[Any] = [ref_dt, age_seconds]
                        for column, value in (
                            ("domain", domain),
                            ("queue", queue),
                            ("job_type", job_type),
                        ):
                            if value is not None:
                                where.append(f"{column} = %s")
                                where_params.append(value)
                        where.append(mutation.where)
                        where_params.extend(mutation.params)
                        terminal_set = (
                            "status='cancelled', cancelled_at=%s, "
                            "cancellation_reason='ttl_age'"
                            if action == "cancel"
                            else "status='failed', completed_at=%s, "
                            "error_message='ttl_age'"
                        )
                        cur.execute(
                            (
                                f"WITH changed AS (UPDATE jobs SET {terminal_set}, "  # nosec B608
                                "leased_until=NULL, "
                                "worker_id=NULL, lease_id=NULL "
                                f"WHERE {' AND '.join(where)} "  # nosec B608
                                "RETURNING domain, queue, job_type, available_at) "
                                "SELECT domain, queue, job_type, "
                                "COUNT(*) AS total_count, "
                                "COUNT(*) FILTER (WHERE available_at IS NULL) "
                                "AS ready_count, "
                                "COUNT(*) FILTER (WHERE available_at IS NOT NULL) "
                                "AS scheduled_count FROM changed "
                                "GROUP BY domain, queue, job_type"
                            ),
                            (ref_dt, *where_params),
                        )
                        affected_age = _record_ttl_group_counts(
                            list(cur.fetchall() or []),
                            reason="ttl_age",
                            counter_deltas=counter_deltas,
                            queued=True,
                            metric_facts=metric_facts,
                        )

                    if runtime_seconds is not None:
                        where = [
                            "status='processing'",
                            "COALESCE(started_at, acquired_at) "
                            "<= (%s - (%s || ' seconds')::interval)",
                        ]
                        where_params = [ref_dt, runtime_seconds]
                        for column, value in (
                            ("domain", domain),
                            ("queue", queue),
                            ("job_type", job_type),
                        ):
                            if value is not None:
                                where.append(f"{column} = %s")
                                where_params.append(value)
                        where.append(mutation.where)
                        where_params.extend(mutation.params)
                        terminal_set = (
                            "status='cancelled', cancelled_at=%s, "
                            "cancellation_reason='ttl_runtime'"
                            if action == "cancel"
                            else "status='failed', completed_at=%s, "
                            "error_message='ttl_runtime'"
                        )
                        cur.execute(
                            (
                                f"WITH changed AS (UPDATE jobs SET {terminal_set}, "  # nosec B608
                                "leased_until=NULL, "
                                "worker_id=NULL, lease_id=NULL "
                                f"WHERE {' AND '.join(where)} "  # nosec B608
                                "RETURNING domain, queue, job_type, available_at) "
                                "SELECT domain, queue, job_type, "
                                "COUNT(*) AS total_count, "
                                "COUNT(*) FILTER (WHERE available_at IS NULL) "
                                "AS ready_count, "
                                "COUNT(*) FILTER (WHERE available_at IS NOT NULL) "
                                "AS scheduled_count FROM changed "
                                "GROUP BY domain, queue, job_type"
                            ),
                            (ref_dt, *where_params),
                        )
                        affected_runtime = _record_ttl_group_counts(
                            list(cur.fetchall() or []),
                            reason="ttl_runtime",
                            counter_deltas=counter_deltas,
                            queued=False,
                            metric_facts=metric_facts,
                        )

                    if counters_enabled:
                        for key, deltas in sorted(counter_deltas.items()):
                            ready, scheduled, processing = deltas
                            cur.execute(
                                (
                                    "UPDATE job_counters SET "
                                    "ready_count=GREATEST(ready_count-%s, 0), "
                                    "scheduled_count=GREATEST(scheduled_count-%s, 0), "
                                    "processing_count=GREATEST(processing_count-%s, 0), "
                                    "updated_at=NOW() "
                                    "WHERE domain=%s AND queue=%s AND job_type=%s"
                                ),
                                (ready, scheduled, processing, *key),
                            )
            else:
                now_str = ref_dt.strftime("%Y-%m-%d %H:%M:%S.%f")
                with self._resource_sqlite_transaction(
                    conn, where=resource_where_sql, params=tuple(resource_params)
                ) as mutation:
                    if age_seconds is not None:
                        where = [
                            "status='queued'",
                            "created_at <= DATETIME(?, ?)",
                        ]
                        where_params = [now_str, f"-{age_seconds} seconds"]
                        for column, value in (
                            ("domain", domain),
                            ("queue", queue),
                            ("job_type", job_type),
                        ):
                            if value is not None:
                                where.append(f"{column} = ?")
                                where_params.append(value)
                        where.append(mutation.where)
                        where_params.extend(mutation.params)
                        terminal_set = (
                            "status='cancelled', cancelled_at=?, "
                            "cancellation_reason='ttl_age'"
                            if action == "cancel"
                            else "status='failed', completed_at=?, "
                            "error_message='ttl_age'"
                        )
                        age_rows = list(
                            conn.execute(
                                (
                                    "SELECT domain, queue, job_type, "
                                    "COUNT(*) AS total_count, "
                                    "SUM(CASE WHEN available_at IS NULL THEN 1 ELSE 0 END) "
                                    "AS ready_count, "
                                    "SUM(CASE WHEN available_at IS NOT NULL THEN 1 ELSE 0 END) "
                                    "AS scheduled_count FROM jobs "
                                    f"WHERE {' AND '.join(where)} "  # nosec B608
                                    "GROUP BY domain, queue, job_type"
                                ),
                                tuple(where_params),
                            ).fetchall()
                            or []
                        )
                        affected_age = _record_ttl_group_counts(
                            age_rows,
                            reason="ttl_age",
                            counter_deltas=counter_deltas,
                            queued=True,
                            metric_facts=metric_facts,
                        )
                        cursor = conn.execute(
                            (
                                f"UPDATE jobs SET {terminal_set}, leased_until=NULL, "  # nosec B608
                                "worker_id=NULL, lease_id=NULL "
                                f"WHERE {' AND '.join(where)}"  # nosec B608
                            ),
                            (now_str, *where_params),
                        )
                        if int(cursor.rowcount or 0) != affected_age:
                            raise RuntimeError(
                                "SQLite age TTL selection changed under write lock"
                            )

                    if runtime_seconds is not None:
                        where = [
                            "status='processing'",
                            "COALESCE(started_at, acquired_at) <= DATETIME(?, ?)",
                        ]
                        where_params = [now_str, f"-{runtime_seconds} seconds"]
                        for column, value in (
                            ("domain", domain),
                            ("queue", queue),
                            ("job_type", job_type),
                        ):
                            if value is not None:
                                where.append(f"{column} = ?")
                                where_params.append(value)
                        where.append(mutation.where)
                        where_params.extend(mutation.params)
                        terminal_set = (
                            "status='cancelled', cancelled_at=?, "
                            "cancellation_reason='ttl_runtime'"
                            if action == "cancel"
                            else "status='failed', completed_at=?, "
                            "error_message='ttl_runtime'"
                        )
                        runtime_rows = list(
                            conn.execute(
                                (
                                    "SELECT domain, queue, job_type, "
                                    "COUNT(*) AS total_count, "
                                    "SUM(CASE WHEN available_at IS NULL THEN 1 ELSE 0 END) "
                                    "AS ready_count, "
                                    "SUM(CASE WHEN available_at IS NOT NULL THEN 1 ELSE 0 END) "
                                    "AS scheduled_count FROM jobs "
                                    f"WHERE {' AND '.join(where)} "  # nosec B608
                                    "GROUP BY domain, queue, job_type"
                                ),
                                tuple(where_params),
                            ).fetchall()
                            or []
                        )
                        affected_runtime = _record_ttl_group_counts(
                            runtime_rows,
                            reason="ttl_runtime",
                            counter_deltas=counter_deltas,
                            queued=False,
                            metric_facts=metric_facts,
                        )
                        cursor = conn.execute(
                            (
                                f"UPDATE jobs SET {terminal_set}, leased_until=NULL, "  # nosec B608
                                "worker_id=NULL, lease_id=NULL "
                                f"WHERE {' AND '.join(where)}"  # nosec B608
                            ),
                            (now_str, *where_params),
                        )
                        if int(cursor.rowcount or 0) != affected_runtime:
                            raise RuntimeError(
                                "SQLite runtime TTL selection changed under write lock"
                            )

                    if counters_enabled:
                        for key, deltas in sorted(counter_deltas.items()):
                            ready, scheduled, processing = deltas
                            conn.execute(
                                (
                                    "UPDATE job_counters SET "
                                    "ready_count=MAX(ready_count-?, 0), "
                                    "scheduled_count=MAX(scheduled_count-?, 0), "
                                    "processing_count=MAX(processing_count-?, 0), "
                                    "updated_at=DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (ready, scheduled, processing, *key),
                            )

            try:
                from tldw_Server_API.app.core.Metrics.metrics_manager import (
                    get_metrics_registry,
                )

                registry = get_metrics_registry()
                if registry:
                    for reason, key, count in metric_facts:
                        labels = {
                            "domain": key[0],
                            "queue": key[1],
                            "job_type": key[2],
                        }
                        if action == "cancel":
                            registry.increment(
                                "jobs.cancelled_total",
                                float(count),
                                labels,
                            )
                        else:
                            registry.increment(
                                "jobs.failures_total",
                                float(count),
                                {**labels, "reason": reason},
                            )
            except _JOB_NONCRITICAL_EXCEPTIONS:
                pass

            affected = affected_age + affected_runtime
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                emit_job_event(
                    "jobs.ttl_sweep",
                    job=None,
                    attrs={
                        "affected": affected,
                        "affected_age": affected_age,
                        "affected_runtime": affected_runtime,
                        "action": action,
                        "age_seconds": int(age_seconds or 0),
                        "runtime_seconds": int(runtime_seconds or 0),
                        "domain": domain,
                        "queue": queue,
                        "job_type": job_type,
                    },
                )
            return affected
        finally:
            conn.close()

    def acquire_next_jobs(
        self,
        *,
        domain: str,
        queue: str,
        lease_seconds: int,
        worker_id: str,
        owner_user_id: str | None = None,
        job_type: str | None = None,
        limit: int = 1,
    ) -> list[dict[str, Any]]:
        """Acquire up to `limit` jobs. Simple loop over acquire_next_job for now."""
        limit = max(1, int(limit))
        out: list[dict[str, Any]] = []
        for _ in range(limit):
            j = self.acquire_next_job(
                domain=domain,
                queue=queue,
                lease_seconds=lease_seconds,
                worker_id=worker_id,
                owner_user_id=owner_user_id,
                job_type=job_type,
            )
            if not j:
                break
            out.append(j)
        return out

    # --- Admin reschedule / retry-now helpers ---
    @recovery_fence.admission()
    def reschedule_jobs(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        status: str | None = None,
        set_now: bool = True,
        delta_seconds: int | None = None,
        dry_run: bool = False,
    ) -> int:
        """Reschedule jobs by adjusting available_at.

        If set_now is True, clears available_at so matched jobs are ready now.
        Otherwise, adds delta_seconds to current available_at (or sets from now if NULL).
        """
        if status and status not in {"queued", "failed", "processing", "completed", "cancelled", "quarantined"}:
            raise ValueError("Unsupported status filter")  # noqa: TRY003
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur, contextlib.ExitStack() as lifecycle:
                    wh, params = _reschedule_filter(
                        marker="%s", domain=domain, queue=queue, job_type=job_type,
                        status=status, set_now=set_now,
                    )
                    if dry_run:
                        dry_run_where = f"{wh} AND available_at IS NOT NULL" if set_now else wh
                        cur.execute(
                            f"SELECT COUNT(*) AS c FROM jobs WHERE {dry_run_where}",  # nosec B608
                            tuple(params),
                        )
                        count_row = cur.fetchone()
                        return int(count_row.get("c") if isinstance(count_row, dict) else 0)
                    mutation = lifecycle.enter_context(
                        self._resource_mutation(
                            cur,
                            postgres=True,
                            where=wh,
                            params=tuple(params),
                            read_only=True,
                        )
                    )
                    wh, params = mutation.where, list(mutation.params)
                    if set_now:
                        with conn:
                            cur.execute(
                                (
                                    "WITH candidates AS ("  # nosec B608
                                    f"SELECT id FROM jobs WHERE {wh} "
                                    "AND available_at IS NOT NULL FOR UPDATE"
                                    "), updated AS ("
                                    "UPDATE jobs AS target SET available_at=NULL FROM candidates "
                                    "WHERE target.id=candidates.id AND target.available_at IS NOT NULL "
                                    "RETURNING target.domain,target.queue,target.job_type,target.status"
                                    ") SELECT domain,queue,job_type,status,COUNT(*) AS c FROM updated "
                                    "GROUP BY domain,queue,job_type,status"
                                ),
                                tuple(params),
                            )
                            grouped_rows = [dict(row) for row in (cur.fetchall() or [])]
                            count = sum(int(row.get("c") or 0) for row in grouped_rows)
                            if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                                for grouped_row in sorted(
                                    grouped_rows,
                                    key=lambda row: (
                                        str(row.get("domain")),
                                        str(row.get("queue")),
                                        str(row.get("job_type")),
                                    ),
                                ):
                                    if grouped_row.get("status") != "queued":
                                        continue
                                    moved = int(grouped_row.get("c") or 0)
                                    cur.execute(
                                        (
                                            "UPDATE job_counters SET "
                                            "scheduled_count=GREATEST(scheduled_count - %s, 0), "
                                            "ready_count=ready_count + %s, updated_at=NOW() "
                                            "WHERE domain=%s AND queue=%s AND job_type=%s"
                                        ),
                                        (
                                            moved,
                                            moved,
                                            grouped_row.get("domain"),
                                            grouped_row.get("queue"),
                                            grouped_row.get("job_type"),
                                        ),
                                    )
                                    if cur.rowcount == 0:
                                        _reconcile_lifecycle_counter_row(
                                            cur,
                                            backend=self.backend,
                                            domain=grouped_row.get("domain"),
                                            queue=grouped_row.get("queue"),
                                            job_type=grouped_row.get("job_type"),
                                        )
                            return count
                    else:
                        if delta_seconds is None:
                            raise ValueError("delta_seconds required when set_now=false")  # noqa: TRY003
                        with conn:
                            cur.execute(
                                (
                                    "WITH candidates AS ("  # nosec B608
                                    "SELECT id,available_at IS NOT NULL AS was_scheduled,"
                                    "COALESCE(available_at,NOW()) + (%s || ' seconds')::interval AS shifted_at "
                                    f"FROM jobs WHERE {wh} FOR UPDATE"
                                    "), updated AS ("
                                    "UPDATE jobs AS target SET available_at=CASE "
                                    "WHEN target.status='queued' AND candidates.shifted_at <= NOW() THEN NULL "
                                    "ELSE candidates.shifted_at END FROM candidates "
                                    "WHERE target.id=candidates.id "
                                    "RETURNING target.domain,target.queue,target.job_type,target.status,"
                                    "candidates.was_scheduled,target.available_at IS NOT NULL AS is_scheduled"
                                    ") SELECT domain,queue,job_type,COUNT(*) AS total_count,"
                                    "COUNT(*) FILTER (WHERE status='queued' AND was_scheduled AND NOT is_scheduled) AS to_ready,"
                                    "COUNT(*) FILTER (WHERE status='queued' AND NOT was_scheduled AND is_scheduled) AS to_scheduled "
                                    "FROM updated GROUP BY domain,queue,job_type"
                                ),
                                (int(delta_seconds), *params),
                            )
                            grouped_rows = [dict(row) for row in (cur.fetchall() or [])]
                            count = sum(int(row.get("total_count") or 0) for row in grouped_rows)
                            if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                                for grouped_row in sorted(
                                    grouped_rows,
                                    key=lambda row: (
                                        str(row.get("domain")),
                                        str(row.get("queue")),
                                        str(row.get("job_type")),
                                    ),
                                ):
                                    to_ready = int(grouped_row["to_ready"])
                                    to_scheduled = int(grouped_row["to_scheduled"])
                                    if not (to_ready or to_scheduled):
                                        continue
                                    scheduled_delta = to_scheduled - to_ready
                                    cur.execute(
                                        (
                                            "UPDATE job_counters SET "
                                            "ready_count=GREATEST(ready_count - %s, 0), "
                                            "scheduled_count=GREATEST(scheduled_count + %s, 0), updated_at=NOW() "
                                            "WHERE domain=%s AND queue=%s AND job_type=%s"
                                        ),
                                        (
                                            scheduled_delta,
                                            scheduled_delta,
                                            grouped_row.get("domain"),
                                            grouped_row.get("queue"),
                                            grouped_row.get("job_type"),
                                        ),
                                    )
                                    if cur.rowcount == 0:
                                        _reconcile_lifecycle_counter_row(
                                            cur,
                                            backend=self.backend,
                                            domain=grouped_row.get("domain"),
                                            queue=grouped_row.get("queue"),
                                            job_type=grouped_row.get("job_type"),
                                        )
                            return count
            else:
                wh, params = _reschedule_filter(
                    marker="?", domain=domain, queue=queue, job_type=job_type,
                    status=status, set_now=set_now,
                )
                if dry_run:
                    dry_run_where = f"{wh} AND available_at IS NOT NULL" if set_now else wh
                    row = conn.execute(
                        f"SELECT COUNT(*) FROM jobs WHERE {dry_run_where}",  # nosec B608
                        tuple(params),
                    ).fetchone()
                    return int(row[0]) if row else 0
                with conn, contextlib.ExitStack() as lifecycle:
                    if set_now:
                        conn.execute("BEGIN IMMEDIATE")
                        mutation = lifecycle.enter_context(
                            self._resource_mutation(
                                conn,
                                where=wh,
                                params=tuple(params),
                                read_only=True,
                            )
                        )
                        wh, params = mutation.where, list(mutation.params)
                        counter_groups = []
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            counter_groups = list(
                                conn.execute(
                                    (
                                        f"SELECT domain,queue,job_type,COUNT(*) AS moved_count FROM jobs WHERE {wh} "  # nosec B608
                                        "AND status='queued' AND available_at IS NOT NULL "
                                        "GROUP BY domain,queue,job_type"
                                    ),
                                    tuple(params),
                                ).fetchall()
                                or []
                            )
                        changed = conn.execute(
                            f"UPDATE jobs SET available_at=NULL WHERE {wh} AND available_at IS NOT NULL",  # nosec B608
                            tuple(params),
                        )
                        count = int(changed.rowcount)
                        for counter_group in counter_groups:
                            moved = int(counter_group[3] or 0)
                            counter_cursor = conn.execute(
                                (
                                    "UPDATE job_counters SET "
                                    "scheduled_count=MAX(scheduled_count - ?, 0), "
                                    "ready_count=ready_count + ?, updated_at=DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (
                                    moved,
                                    moved,
                                    counter_group[0],
                                    counter_group[1],
                                    counter_group[2],
                                ),
                            )
                            if (counter_cursor.rowcount or 0) == 0:
                                _reconcile_lifecycle_counter_row(
                                    conn,
                                    backend=self.backend,
                                    domain=counter_group[0],
                                    queue=counter_group[1],
                                    job_type=counter_group[2],
                                )
                        return count
                    else:
                        if delta_seconds is None:
                            raise ValueError("delta_seconds required when set_now=false")  # noqa: TRY003
                        conn.execute("BEGIN IMMEDIATE")
                        mutation = lifecycle.enter_context(
                            self._resource_mutation(
                                conn,
                                where=wh,
                                params=tuple(params),
                                read_only=True,
                            )
                        )
                        wh, params = mutation.where, list(mutation.params)
                        # Both statements must classify the shift against the same database instant.
                        now = conn.execute("SELECT DATETIME('now')").fetchone()[0]
                        shift_params = (now, f"{int(delta_seconds):+d} seconds", *params)
                        shifted_at = "DATETIME(COALESCE(available_at, ?1), ?2)"
                        counter_groups = []
                        if JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
                            counter_groups = list(
                                conn.execute(
                                    (
                                        "WITH changes AS ("  # nosec B608
                                        "SELECT domain,queue,job_type,"
                                        f"COALESCE({shifted_at} > ?1, 0) - (available_at IS NOT NULL) AS delta "
                                        f"FROM jobs WHERE {wh} AND status='queued') "
                                        "SELECT domain,queue,job_type,SUM(delta) FROM changes WHERE delta <> 0 "
                                        "GROUP BY domain,queue,job_type"
                                    ),
                                    shift_params,
                                ).fetchall()
                                or []
                            )
                        changed = conn.execute(
                            f"UPDATE jobs SET available_at=CASE WHEN status='queued' AND {shifted_at} <= ?1 "  # nosec B608
                            f"THEN NULL ELSE {shifted_at} END WHERE {wh}",
                            shift_params,
                        )
                        count = int(changed.rowcount)
                        for counter_group in counter_groups:
                            scheduled_delta = int(counter_group[3])
                            counter_cursor = conn.execute(
                                (
                                    "UPDATE job_counters SET "
                                    "ready_count=MAX(ready_count - ?, 0), "
                                    "scheduled_count=MAX(scheduled_count + ?, 0), updated_at=DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (
                                    scheduled_delta,
                                    scheduled_delta,
                                    counter_group[0],
                                    counter_group[1],
                                    counter_group[2],
                                )
                            )
                            if (counter_cursor.rowcount or 0) == 0:
                                _reconcile_lifecycle_counter_row(
                                    conn,
                                    backend=self.backend,
                                    domain=counter_group[0],
                                    queue=counter_group[1],
                                    job_type=counter_group[2],
                                )
                return count
        finally:
            conn.close()

    @recovery_fence.admission()
    def retry_now_jobs(
        self,
        *,
        job_id: int | None = None,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        only_failed: bool = True,
        dry_run: bool = False,
    ) -> int:
        """Force immediate retry by moving eligible jobs to queued with available_at=NULL.

        By default targets failed jobs with retries remaining. If only_failed is False,
        also adjusts queued scheduled jobs by clearing available_at.
        """
        eligibility = "(status='failed' AND retry_count < max_retries)"
        count_only = dry_run and domain and domain not in ("claims", vector.DOMAIN)
        if not only_failed:
            eligibility += " OR (status='queued' AND available_at IS NOT NULL)"
        conn = self._connect()
        try:
            if self.backend == "postgres":
                where = ["1=1"]
                params: list[Any] = []
                if domain:
                    where.append("domain=%s")
                    params.append(domain)
                if queue:
                    where.append("queue=%s")
                    params.append(queue)
                if job_type:
                    where.append("job_type=%s")
                    params.append(job_type)
                if job_id is not None:
                    where.append("id=%s")
                    params.append(int(job_id))
                wh = " AND ".join(where)
                if count_only:
                    with self._pg_cursor(conn) as cur:
                        cur.execute(
                            f"SELECT COUNT(*) AS c FROM jobs WHERE ({wh}) AND ({eligibility})",  # nosec B608
                            tuple(params),
                        )
                        return int(cur.fetchone()["c"])
                if dry_run:
                    return self._preview_resource_mutation(
                        conn, where=f"({wh}) AND ({eligibility})", params=tuple(params), reactivating=True,
                    )
                count = 0
                counters_enabled = JobManager._is_truthy(
                    os.getenv("JOBS_COUNTERS_ENABLED", "")
                )
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(
                        conn, where=f"({wh}) AND ({eligibility})", params=tuple(params),
                        reactivating=True,
                    ) as (cur, mutation):
                        wh, params = mutation.where, list(mutation.params)
                        cur.execute(
                            (
                                "WITH changed AS (UPDATE jobs SET status='queued', "
                                "available_at=NULL, result=NULL, completed_at=NULL, "
                                "started_at=NULL, acquired_at=NULL, last_error=NULL, "
                                "error_message=NULL, error_code=NULL, error_class=NULL, "
                                "error_stack=NULL, completion_token=NULL "
                                f"WHERE {wh} AND status='failed' "  # nosec B608
                                "AND retry_count < max_retries "
                                "RETURNING domain,queue,job_type) "
                                "SELECT domain,queue,job_type,COUNT(*) AS c FROM changed "
                                "GROUP BY domain,queue,job_type"
                            ),
                            tuple(params),
                        )
                        failed_groups = list(cur.fetchall() or [])
                        count += sum(int(row.get("c") or 0) for row in failed_groups)
                        if counters_enabled:
                            for row in failed_groups:
                                cur.execute(
                                    (
                                        "UPDATE job_counters SET ready_count=ready_count + %s, "
                                        "updated_at=NOW() "
                                        "WHERE domain=%s AND queue=%s AND job_type=%s"
                                    ),
                                    (
                                        int(row["c"]),
                                        row["domain"],
                                        row["queue"],
                                        row["job_type"],
                                    ),
                                )
                                if cur.rowcount == 0:
                                    _reconcile_lifecycle_counter_row(
                                        cur,
                                        backend=self.backend,
                                        domain=row["domain"],
                                        queue=row["queue"],
                                        job_type=row["job_type"],
                                    )

                        if not only_failed:
                            cur.execute(
                                (
                                    "WITH changed AS (UPDATE jobs SET available_at=NULL, "
                                    "completion_token=NULL "
                                    f"WHERE {wh} AND status='queued' "  # nosec B608
                                    "AND available_at IS NOT NULL "
                                    "RETURNING domain,queue,job_type) "
                                    "SELECT domain,queue,job_type,COUNT(*) AS c FROM changed "
                                    "GROUP BY domain,queue,job_type"
                                ),
                                tuple(params),
                            )
                            scheduled_groups = list(cur.fetchall() or [])
                            count += sum(
                                int(row.get("c") or 0)
                                for row in scheduled_groups
                            )
                            if counters_enabled:
                                for row in scheduled_groups:
                                    moved = int(row["c"])
                                    cur.execute(
                                        (
                                            "UPDATE job_counters SET "
                                            "scheduled_count=GREATEST(scheduled_count - %s, 0), "
                                            "ready_count=ready_count + %s, updated_at=NOW() "
                                            "WHERE domain=%s AND queue=%s AND job_type=%s"
                                        ),
                                        (
                                            moved,
                                            moved,
                                            row["domain"],
                                            row["queue"],
                                            row["job_type"],
                                        ),
                                    )
                                    if cur.rowcount == 0:
                                        _reconcile_lifecycle_counter_row(
                                            cur,
                                            backend=self.backend,
                                            domain=row["domain"],
                                            queue=row["queue"],
                                            job_type=row["job_type"],
                                        )
                return count
            else:
                where = ["1=1"]
                params: list[Any] = []
                if domain:
                    where.append("domain=?")
                    params.append(domain)
                if queue:
                    where.append("queue=?")
                    params.append(queue)
                if job_type:
                    where.append("job_type=?")
                    params.append(job_type)
                if job_id is not None:
                    where.append("id=?")
                    params.append(int(job_id))
                wh = " AND ".join(where)
                if count_only:
                    row = conn.execute(
                        f"SELECT COUNT(*) FROM jobs WHERE ({wh}) AND ({eligibility})",  # nosec B608
                        tuple(params),
                    ).fetchone()
                    return int(row[0])
                if dry_run:
                    return self._preview_resource_mutation(
                        conn, where=f"({wh}) AND ({eligibility})", params=tuple(params), reactivating=True,
                    )
                count = 0
                counters_enabled = JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", ""))
                with self._resource_sqlite_transaction(
                    conn, where=f"({wh}) AND ({eligibility})", params=tuple(params),
                    reactivating=True,
                ) as mutation:
                    wh, params = mutation.where, list(mutation.params)
                    failed_groups = []
                    if counters_enabled:
                        failed_groups = list(
                            conn.execute(
                                (
                                    f"SELECT domain,queue,job_type,COUNT(*) FROM jobs WHERE {wh} "  # nosec B608
                                    "AND status='failed' AND retry_count < max_retries "
                                    "GROUP BY domain,queue,job_type"
                                ),
                                tuple(params),
                            ).fetchall()
                            or []
                        )
                    changed = conn.execute(
                        (
                            "UPDATE jobs SET status='queued', available_at=NULL, "
                            "result=NULL, completed_at=NULL, started_at=NULL, "
                            "acquired_at=NULL, last_error=NULL, error_message=NULL, "
                            "error_code=NULL, error_class=NULL, error_stack=NULL, "
                            f"completion_token=NULL WHERE {wh} AND status='failed' "  # nosec B608
                            "AND retry_count < max_retries"
                        ),
                        tuple(params),
                    )
                    count += int(changed.rowcount or 0)
                    if counters_enabled:
                        for row in failed_groups:
                            counter_cursor = conn.execute(
                                (
                                    "UPDATE job_counters SET ready_count=ready_count + ?, "
                                    "updated_at=DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (int(row[3]), row[0], row[1], row[2]),
                            )
                            if (counter_cursor.rowcount or 0) == 0:
                                _reconcile_lifecycle_counter_row(
                                    conn,
                                    backend=self.backend,
                                    domain=row[0],
                                    queue=row[1],
                                    job_type=row[2],
                                )
                    if not only_failed:
                        scheduled_groups = []
                        if counters_enabled:
                            scheduled_groups = list(
                                conn.execute(
                                    (
                                        f"SELECT domain,queue,job_type,COUNT(*) FROM jobs WHERE {wh} "  # nosec B608
                                        "AND status='queued' AND available_at IS NOT NULL "
                                        "GROUP BY domain,queue,job_type"
                                    ),
                                    tuple(params),
                                ).fetchall()
                                or []
                            )
                        changed = conn.execute(
                            f"UPDATE jobs SET available_at=NULL, completion_token=NULL WHERE {wh} AND status='queued' AND available_at IS NOT NULL",  # nosec B608
                            tuple(params),
                        )
                        count += int(changed.rowcount or 0)
                        if counters_enabled:
                            for row in scheduled_groups:
                                moved = int(row[3])
                                counter_cursor = conn.execute(
                                    (
                                        "UPDATE job_counters SET "
                                        "scheduled_count=MAX(scheduled_count - ?, 0), "
                                        "ready_count=ready_count + ?, updated_at=DATETIME('now') "
                                        "WHERE domain=? AND queue=? AND job_type=?"
                                    ),
                                    (moved, moved, row[0], row[1], row[2]),
                                )
                                if (counter_cursor.rowcount or 0) == 0:
                                    _reconcile_lifecycle_counter_row(
                                        conn,
                                        backend=self.backend,
                                        domain=row[0],
                                        queue=row[1],
                                        job_type=row[2],
                                    )
                return count
        finally:
            conn.close()

    def get_queue_stats(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return counts grouped by domain/queue/job_type.

        Provides queued (ready), scheduled, and processing counts per group.
        """
        conn = self._connect()
        try:
            if self.backend == "postgres":
                where = ["1=1"]
                params: list[Any] = []
                if domain:
                    where.append("domain = %s")
                    params.append(domain)
                if queue:
                    where.append("queue = %s")
                    params.append(queue)
                if job_type:
                    where.append("job_type = %s")
                    params.append(job_type)
                sql = (
                    "SELECT domain, queue, job_type, "  # nosec B608
                    "SUM(CASE WHEN status='queued' AND available_at IS NULL THEN 1 ELSE 0 END) AS queued, "
                    "SUM(CASE WHEN status='queued' AND available_at IS NOT NULL THEN 1 ELSE 0 END) AS scheduled, "
                    "SUM(CASE WHEN status='processing' THEN 1 ELSE 0 END) AS processing, "
                    "SUM(CASE WHEN status='quarantined' THEN 1 ELSE 0 END) AS quarantined "
                    f"FROM jobs WHERE {' AND '.join(where)} GROUP BY domain, queue, job_type ORDER BY domain, queue, job_type"
                )
                with self._pg_cursor(conn) as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
                return [
                    {
                        "domain": r["domain"],
                        "queue": r["queue"],
                        "job_type": r["job_type"],
                        "queued": int((r.get("queued") if isinstance(r, dict) else 0) or 0),
                        "scheduled": int((r.get("scheduled") if isinstance(r, dict) else 0) or 0),
                        "processing": int((r.get("processing") if isinstance(r, dict) else 0) or 0),
                        "quarantined": int((r.get("quarantined") if isinstance(r, dict) else 0) or 0),
                    }
                    for r in rows
                ]
            else:
                where = ["1=1"]
                params2: list[Any] = []
                if domain:
                    where.append("domain = ?")
                    params2.append(domain)
                if queue:
                    where.append("queue = ?")
                    params2.append(queue)
                if job_type:
                    where.append("job_type = ?")
                    params2.append(job_type)
                sql = (
                    "SELECT domain, queue, job_type, "  # nosec B608
                    "SUM(CASE WHEN status='queued' AND available_at IS NULL THEN 1 ELSE 0 END) AS queued, "
                    "SUM(CASE WHEN status='queued' AND available_at IS NOT NULL THEN 1 ELSE 0 END) AS scheduled, "
                    "SUM(CASE WHEN status='processing' THEN 1 ELSE 0 END) AS processing, "
                    "SUM(CASE WHEN status='quarantined' THEN 1 ELSE 0 END) AS quarantined "
                    f"FROM jobs WHERE {' AND '.join(where)} GROUP BY domain, queue, job_type ORDER BY domain, queue, job_type"
                )
                rows = conn.execute(sql, params2).fetchall()
                return [
                    {
                        "domain": r[0],
                        "queue": r[1],
                        "job_type": r[2],
                        "queued": int(r[3] or 0),
                        "scheduled": int(r[4] or 0),
                        "processing": int(r[5] or 0),
                        "quarantined": int(r[6] or 0),
                    }
                    for r in rows
                ]

        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    def count_active_processing(self, *, domain: str | None = None, queue: str | None = None) -> int:
        """Count jobs currently in processing state (optionally filtered)."""
        conn = self._connect()
        try:
            if self.backend == "postgres":
                where = ["status='processing'"]
                params: list[Any] = []
                if domain:
                    where.append("domain = %s")
                    params.append(domain)
                if queue:
                    where.append("queue = %s")
                    params.append(queue)
                with self._pg_cursor(conn) as cur:
                    cur.execute(f"SELECT COUNT(*) AS c FROM jobs WHERE {' AND '.join(where)}", tuple(params))  # nosec B608
                    row = cur.fetchone()
                    return int(row["c"]) if row is not None else 0
            else:
                where = ["status='processing'"]
                params2: list[Any] = []
                if domain:
                    where.append("domain = ?")
                    params2.append(domain)
                if queue:
                    where.append("queue = ?")
                    params2.append(queue)
                row = conn.execute(f"SELECT COUNT(*) FROM jobs WHERE {' AND '.join(where)}", tuple(params2)).fetchone()  # nosec B608
                return int(row[0]) if row else 0
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()

    def add_job_attachment(
        self, job_id: int, *, kind: str, content_text: str | None = None,
        url: str | None = None, job_uuid: str | None = None,
    ) -> int:
        """Bind a new attachment to an active job, or a specific archived identity."""
        kind = str(kind or "").strip().lower()
        if kind not in {"log", "artifact", "tag"}:
            raise ValueError("kind must be one of: log, artifact, tag")  # noqa: TRY003
        if not content_text and not url:
            raise ValueError("content_text or url is required")  # noqa: TRY003
        bind = "%s" if self.backend == "postgres" else "?"
        parents = f"SELECT id, uuid FROM jobs WHERE id = {bind} AND uuid IS NOT NULL"  # nosec B608
        args: list[Any] = [kind, content_text, url, int(job_id)]
        if job_uuid is not None:
            parents += (
                f" AND uuid = {bind} UNION ALL "
                f"SELECT id, uuid FROM jobs_archive WHERE id = {bind} AND uuid = {bind}"  # nosec B608
            )
            args.extend([job_uuid, int(job_id), job_uuid])
        query = (
            "INSERT INTO job_attachments(job_id,job_uuid,kind,content_text,url) "
            f"SELECT id, uuid, {bind}, {bind}, {bind} FROM ({parents}) AS parent LIMIT 1 RETURNING id"  # nosec B608
        )
        with contextlib.closing(self._connect()) as conn:
            if self.backend == "postgres":
                with self._pg_transaction(conn), self._pg_cursor(conn) as cur:
                    cur.execute(query, tuple(args))
                    row = cur.fetchone()
            else:
                with conn:
                    row = conn.execute(query, tuple(args)).fetchone()
        return int(row["id"]) if row else 0

    def count_processing_for_owner(self, *, domain: str, owner_user_id: str) -> int:
        """Count processing jobs with active leases for a specific owner."""
        if not owner_user_id:
            return 0
        conn = self._connect()
        try:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(
                        "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND owner_user_id=%s AND status='processing' AND leased_until IS NOT NULL AND leased_until > NOW()",
                        (domain, owner_user_id),
                    )
                    row = cur.fetchone()
                    return int((row.get("c") if isinstance(row, dict) else 0) or 0)
            row = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE domain=? AND owner_user_id=? AND status='processing' AND leased_until IS NOT NULL AND leased_until > DATETIME('now')",
                (domain, owner_user_id),
            ).fetchone()
            return int(row[0] or 0)
        except _JOB_NONCRITICAL_EXCEPTIONS:
            return 0
        finally:
            conn.close()

    def list_job_attachments(
        self, job_id: int, *, limit: int = 100, job_uuid: str | None = None, attachment_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read attachments, scoped to the job UUID for authorized operator requests."""
        limit = max(1, min(1000, int(limit)))
        bind = "%s" if self.backend == "postgres" else "?"
        query = f"SELECT id, kind, content_text, url, created_at FROM job_attachments WHERE job_id = {bind}"  # nosec B608
        args: list[Any] = [int(job_id)]
        if job_uuid is not None:
            query += f" AND job_uuid = {bind}"
            args.append(job_uuid)
        if attachment_id is not None:
            query += f" AND id = {bind}"
            args.append(attachment_id)
        query += f" ORDER BY id ASC LIMIT {bind}"
        args.append(limit)
        with contextlib.closing(self._connect()) as conn:
            if self.backend == "postgres":
                with self._pg_cursor(conn) as cur:
                    cur.execute(query, tuple(args))
                    rows = cur.fetchall()
            else:
                rows = conn.execute(query, tuple(args)).fetchall()
        return [dict(row) for row in rows or []]

    def rotate_encryption_keys(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        old_key_b64: str,
        new_key_b64: str,
        fields: list[str],
        limit: int = 1000,
        dry_run: bool = False,
    ) -> int:
        """Return the affected row count for a single bounded maintenance operation."""
        affected, _ = self.rotate_encryption_keys_page(
            domain=domain, queue=queue, job_type=job_type, old_key_b64=old_key_b64,
            new_key_b64=new_key_b64, fields=fields, limit=limit, dry_run=dry_run,
        )
        return affected

    def rotate_encryption_keys_page(
        self,
        *,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
        old_key_b64: str,
        new_key_b64: str,
        fields: list[str],
        limit: int = 1000,
        dry_run: bool = False,
        after_id: int | None = None,
    ) -> tuple[int, int | None]:
        """Rotate one ID-ordered page of live Jobs and return its count and continuation.

        The explicit keys are independent of the configured read keys. A full
        page returns its last scanned ID, even when every field was ineligible.
        """
        if not 1 <= limit <= 100_000:
            raise ValueError("limit must be between 1 and 100000")
        if after_id is not None and not -(2**63) <= after_id < 2**63:
            raise ValueError("after_id must be a signed 64-bit integer")
        fields = list(dict.fromkeys(field for field in (fields or []) if field in {"payload", "result"}))
        if not fields:
            raise ValueError("fields must include at least one of: payload, result")
        if not rotation_changes_key(old_key_b64, new_key_b64):
            return 0, None
        postgres = self.backend == "postgres"
        p = "%s" if postgres else "?"
        where = ["1=1"]
        params: list[Any] = []
        for column, value in (("domain", domain), ("queue", queue), ("job_type", job_type)):
            if value:
                where.append(f"{column}={p}")
                params.append(value)
        if after_id is not None:
            where.append(f"id>{p}")
            params.append(after_id)
        where_sql = " AND ".join(where)

        def rotate_rows(executor: Any, rows: list[dict[str, Any]]) -> int:
            """Rotate already-locked rows, validating resource plaintext before writes."""
            affected = 0
            for row in rows:
                updates = {}
                for field in fields:
                    value = self._parse_json_value(row.get(field))
                    if not isinstance(value, dict):
                        continue
                    envelope = value if value.get("_enc") == "aesgcm:v1" else value.get("_encrypted")
                    if not isinstance(envelope, dict):
                        continue
                    plaintext = decrypt_json_blob_with_key(envelope, old_key_b64)
                    if plaintext is None:
                        continue
                    replacement = encrypt_json_blob_with_key(plaintext, new_key_b64)
                    if not replacement:
                        raise ValueError("Could not encrypt a Jobs field with the supplied new key")
                    if field == "payload":
                        decoded = {**row, "payload": plaintext}
                        self._validate_resource_payload_replacement(
                            decoded,
                            decrypt_json_blob_with_key(replacement, new_key_b64),
                        )
                    updates[field] = json.dumps({"_encrypted": replacement})
                if not updates:
                    continue
                affected += 1
                if dry_run:
                    continue
                assignments = ",".join(f"{field}={p}" + ("::jsonb" if postgres else "") for field in updates)
                executor.execute(
                    f"UPDATE jobs SET {assignments} WHERE id={p}",  # nosec B608 - closed field names/backend syntax; values bound.
                    (*updates.values(), row["id"]),
                )
            return affected

        conn = self._connect()
        try:
            with conn, (self._pg_cursor(conn) if postgres else contextlib.nullcontext(conn)) as executor:
                if dry_run:
                    rows = executor.execute(
                        f"SELECT * FROM jobs WHERE {where_sql} ORDER BY id LIMIT {p}",  # nosec B608 - closed predicates and bound values
                        (*params, limit),
                    ).fetchall()
                    next_after_id = rows[-1]["id"] if len(rows) == limit else None
                    return rotate_rows(executor, [dict(row) for row in rows]), next_after_id

                if not postgres:
                    conn.execute("BEGIN IMMEDIATE")
                with self._resource_mutation(
                    executor, postgres=postgres, where=where_sql, params=tuple(params), limit=limit, read_only=True
                ) as mutation:
                    return rotate_rows(executor, list(mutation.rows.values())), mutation.next_after_id
        finally:
            conn.close()

    def finalize_cancelled(
        self,
        job_id: int,
        *,
        expected_uuid: str,
        reason: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        allow_queued: bool = False,
    ) -> bool:
        """Terminally cancel only the exact job incarnation owned by the caller.

        Processing jobs require the acquired UUID, worker ID, and lease ID. A
        queued job may be finalized only when ``allow_queued`` is explicit and
        its UUID matches. These guards prevent a stale worker from cancelling a
        reassigned job or a new job whose numeric ID was reused.
        """
        expected_uuid = str(expected_uuid or "").strip()
        worker_id = str(worker_id or "").strip() or None
        lease_id = str(lease_id or "").strip() or None
        if not expected_uuid:
            return False
        conn = self._connect()
        outbox_enabled = JobManager._is_truthy(os.getenv("JOBS_EVENTS_OUTBOX", ""))
        counters_enabled = JobManager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", ""))
        event_job: dict[str, Any] | None = None
        event_attrs = {"reason": reason, "terminal": True}
        try:
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._resource_pg_cursor(
                        conn, where="id=%s", params=(int(job_id),), expected_uuid=expected_uuid
                    ) as (cur, mutation):
                        if expected_uuid is not None and int(job_id) not in mutation.rows:
                            return False
                        cur.execute(
                            "SELECT status, domain, queue, job_type, available_at, uuid, "
                            "owner_user_id, request_id, trace_id, worker_id, lease_id "
                            f"FROM jobs WHERE {mutation.where} FOR UPDATE",  # nosec B608 - closed resource identity predicate; values bound.
                            mutation.params,
                        )
                        row = cur.fetchone()
                        if not row:
                            return False
                        if str(row.get("uuid") or "") != expected_uuid:
                            return False
                        if not mutation.worker_allowed(int(job_id), worker_id, lease_id, expected_uuid):
                            return False
                        state = str(row.get("status") or "")
                        if state == "cancelled":
                            return True
                        if state in {"completed", "failed", "quarantined"}:
                            return False
                        if state not in {"queued", "processing"}:
                            return False
                        if state == "queued":
                            if not allow_queued:
                                return False
                            update_where = "id = %s AND uuid = %s AND status = 'queued'"
                            update_params: tuple[Any, ...] = (
                                reason,
                                int(job_id),
                                expected_uuid,
                            )
                        else:
                            if not worker_id or not lease_id:
                                return False
                            if (
                                str(row.get("worker_id") or "") != worker_id
                                or str(row.get("lease_id") or "") != lease_id
                            ):
                                return False
                            update_where = (
                                "id = %s AND uuid = %s AND status = 'processing' "
                                "AND worker_id = %s AND lease_id = %s"
                            )
                            update_params = (
                                reason,
                                int(job_id),
                                expected_uuid,
                                worker_id,
                                lease_id,
                            )
                        # update_where contains only fixed predicates; values remain bound.
                        cur.execute(
                            (
                                "UPDATE jobs SET status = 'cancelled', cancelled_at = NOW(), cancellation_reason = %s, "
                                "leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE "
                                + update_where  # nosec B608
                            ),
                            update_params,
                        )
                        changed = cur.rowcount > 0
                        if not changed:
                            cur.execute(
                                "SELECT status FROM jobs WHERE id = %s AND uuid = %s",
                                (int(job_id), expected_uuid),
                            )
                            row_chk = cur.fetchone()
                            return bool(row_chk and str(row_chk.get("status") or "") == "cancelled")
                        if counters_enabled:
                            if state == "processing":
                                cur.execute(
                                    (
                                        "UPDATE job_counters SET processing_count = GREATEST(processing_count - 1, 0), "
                                        "updated_at = NOW() WHERE domain=%s AND queue=%s AND job_type=%s"
                                    ),
                                    (row.get("domain"), row.get("queue"), row.get("job_type")),
                                )
                            else:
                                is_sched = row.get("available_at") is not None
                                add_ready = -1 if not is_sched else 0
                                add_sched = -1 if is_sched else 0
                                cur.execute(
                                    (
                                        "UPDATE job_counters SET "
                                        "ready_count = GREATEST(ready_count + %s, 0), "
                                        "scheduled_count = GREATEST(scheduled_count + %s, 0), "
                                        "updated_at = NOW() WHERE domain=%s AND queue=%s AND job_type=%s"
                                    ),
                                    (
                                        int(add_ready),
                                        int(add_sched),
                                        row.get("domain"),
                                        row.get("queue"),
                                        row.get("job_type"),
                                    ),
                                )
                        event_job = {
                            "id": int(job_id),
                            "uuid": row.get("uuid"),
                            "domain": row.get("domain"),
                            "queue": row.get("queue"),
                            "job_type": row.get("job_type"),
                            "owner_user_id": row.get("owner_user_id"),
                            "request_id": row.get("request_id"),
                            "trace_id": row.get("trace_id"),
                        }
                        if outbox_enabled:
                            cur.execute(
                                (
                                    "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,"
                                    "owner_user_id,request_id,trace_id,created_at) "
                                    "VALUES(%s,%s,%s,%s,'job.cancelled',%s::jsonb,%s,%s,%s,NOW())"
                                ),
                                (
                                    event_job["id"],
                                    event_job["domain"],
                                    event_job["queue"],
                                    event_job["job_type"],
                                    json.dumps(event_attrs),
                                    event_job["owner_user_id"],
                                    event_job["request_id"],
                                    event_job["trace_id"],
                                ),
                            )
            else:
                with self._resource_sqlite_transaction(
                    conn, where="id=?", params=(int(job_id),), expected_uuid=expected_uuid
                ) as mutation:
                    if expected_uuid is not None and int(job_id) not in mutation.rows:
                        return False
                    row = conn.execute(
                        "SELECT status, domain, queue, job_type, available_at, uuid, "
                        "owner_user_id, request_id, trace_id, worker_id, lease_id "
                        "FROM jobs WHERE id = ?",
                        (job_id,),
                    ).fetchone()
                    if not row:
                        return False
                    if str(row["uuid"] or "") != expected_uuid:
                        return False
                    if not mutation.worker_allowed(int(job_id), worker_id, lease_id, expected_uuid):
                        return False
                    state = str(row["status"] or "")
                    if state == "cancelled":
                        return True
                    if state in {"completed", "failed", "quarantined"}:
                        return False
                    if state not in {"queued", "processing"}:
                        return False
                    if state == "queued":
                        if not allow_queued:
                            return False
                        update_where = "id = ? AND uuid = ? AND status = 'queued'"
                        update_params = (reason, job_id, expected_uuid)
                    else:
                        if not worker_id or not lease_id:
                            return False
                        if (
                            str(row["worker_id"] or "") != worker_id
                            or str(row["lease_id"] or "") != lease_id
                        ):
                            return False
                        update_where = (
                            "id = ? AND uuid = ? AND status = 'processing' "
                            "AND worker_id = ? AND lease_id = ?"
                        )
                        update_params = (
                            reason,
                            job_id,
                            expected_uuid,
                            worker_id,
                            lease_id,
                        )
                    # update_where contains only fixed predicates; values remain bound.
                    cur = conn.execute(
                        (
                            "UPDATE jobs SET status = 'cancelled', cancelled_at = DATETIME('now'), cancellation_reason = ?, "
                            "leased_until = NULL, worker_id = NULL, lease_id = NULL WHERE "
                            + update_where  # nosec B608
                        ),
                        update_params,
                    )
                    changed = (cur.rowcount or 0) > 0
                    if not changed:
                        row_chk = conn.execute(
                            "SELECT status FROM jobs WHERE id = ? AND uuid = ?",
                            (job_id, expected_uuid),
                        ).fetchone()
                        return bool(row_chk and str(row_chk["status"] or "") == "cancelled")
                    if counters_enabled:
                        if state == "processing":
                            conn.execute(
                                (
                                    "UPDATE job_counters SET processing_count = CASE WHEN processing_count>0 "
                                    "THEN processing_count-1 ELSE 0 END, updated_at = DATETIME('now') "
                                    "WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (row["domain"], row["queue"], row["job_type"]),
                            )
                        else:
                            is_sched = row["available_at"] is not None
                            add_ready = -1 if not is_sched else 0
                            add_sched = -1 if is_sched else 0
                            conn.execute(
                                (
                                    "UPDATE job_counters SET "
                                    "ready_count = CASE WHEN (ready_count + ?) < 0 THEN 0 ELSE ready_count + ? END, "
                                    "scheduled_count = CASE WHEN (scheduled_count + ?) < 0 THEN 0 ELSE scheduled_count + ? END, "
                                    "updated_at = DATETIME('now') WHERE domain=? AND queue=? AND job_type=?"
                                ),
                                (
                                    int(add_ready),
                                    int(add_ready),
                                    int(add_sched),
                                    int(add_sched),
                                    row["domain"],
                                    row["queue"],
                                    row["job_type"],
                                ),
                            )
                    event_job = {
                        "id": int(job_id),
                        "uuid": row["uuid"],
                        "domain": row["domain"],
                        "queue": row["queue"],
                        "job_type": row["job_type"],
                        "owner_user_id": row["owner_user_id"],
                        "request_id": row["request_id"],
                        "trace_id": row["trace_id"],
                    }
                    if outbox_enabled:
                        conn.execute(
                            (
                                "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,"
                                "owner_user_id,request_id,trace_id,created_at) "
                                "VALUES(?,?,?,?,'job.cancelled',?,?,?,?,DATETIME('now'))"
                            ),
                            (
                                event_job["id"],
                                event_job["domain"],
                                event_job["queue"],
                                event_job["job_type"],
                                json.dumps(event_attrs),
                                event_job["owner_user_id"],
                                event_job["request_id"],
                                event_job["trace_id"],
                            ),
                        )

        finally:
            _close_connection_nonfatal(conn, operation="cancel finalization")

        if event_job is None:
            return False
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            increment_cancelled(event_job)
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            self._update_gauges(
                domain=event_job["domain"],
                queue=event_job["queue"],
                job_type=event_job["job_type"],
            )
        with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
            if outbox_enabled:
                submit_job_audit_event("job.cancelled", job=event_job, attrs=event_attrs)
            else:
                emit_job_event("job.cancelled", job=event_job, attrs=event_attrs)
        return True

    def integrity_sweep(
        self,
        *,
        fix: bool = False,
        domain: str | None = None,
        queue: str | None = None,
        job_type: str | None = None,
    ) -> dict[str, int]:
        """Validate and optionally repair impossible states.

        - non_processing_with_lease: status != processing but lease_id/worker_id/leased_until set
        - processing_expired: processing with missing/expired lease
        If fix=True, clears stale lease fields on non-processing, requeues expired
        processing jobs with retry budget, and terminally fails exhausted jobs.
        """
        conn = self._connect()
        try:
            res = {
                "non_processing_with_lease": 0,
                "processing_expired": 0,
                "fixed": 0,
            }
            if self.backend == "postgres":
                with conn:  # noqa: SIM117
                    with self._pg_cursor(conn) as cur, contextlib.ExitStack() as lifecycle:
                        where_np = [
                            "status <> 'processing'",
                            "(lease_id IS NOT NULL OR worker_id IS NOT NULL OR leased_until IS NOT NULL)",
                        ]
                        where_pr = ["status = 'processing'", "(leased_until IS NULL OR leased_until <= NOW())"]
                        params_np: list[Any] = []
                        params_pr: list[Any] = []
                        if domain:
                            where_np.append("domain = %s")
                            params_np.append(domain)
                            where_pr.append("domain = %s")
                            params_pr.append(domain)
                        if queue:
                            where_np.append("queue = %s")
                            params_np.append(queue)
                            where_pr.append("queue = %s")
                            params_pr.append(queue)
                        if job_type:
                            where_np.append("job_type = %s")
                            params_np.append(job_type)
                            where_pr.append("job_type = %s")
                            params_pr.append(job_type)
                        cur.execute(f"SELECT COUNT(*) AS c FROM jobs WHERE {' AND '.join(where_np)}", tuple(params_np))  # nosec B608
                        _np = cur.fetchone()
                        res["non_processing_with_lease"] = int(_np.get("c") if isinstance(_np, dict) else 0)
                        cur.execute(f"SELECT COUNT(*) AS c FROM jobs WHERE {' AND '.join(where_pr)}", tuple(params_pr))  # nosec B608
                        _pr = cur.fetchone()
                        res["processing_expired"] = int(_pr.get("c") if isinstance(_pr, dict) else 0)

                        if fix:
                            mutation = lifecycle.enter_context(
                                self._resource_mutation(
                                    cur,
                                    postgres=True,
                                    where=" AND ".join(where_np),
                                    params=tuple(params_np),
                                    read_only=True,
                                )
                            )
                            where_np, params_np = [mutation.where], list(mutation.params)
                            # Clear leases for non-processing
                            cur.execute(
                                f"UPDATE jobs SET lease_id = NULL, leased_until = NULL, worker_id = NULL WHERE {' AND '.join(where_np)}",  # nosec B608
                                tuple(params_np),
                            )
                            res["fixed"] += cur.rowcount or 0
            else:
                where_np = [
                    "status <> 'processing'",
                    "(lease_id IS NOT NULL OR worker_id IS NOT NULL OR leased_until IS NOT NULL)",
                ]
                where_pr = [
                    "status = 'processing'",
                    "(leased_until IS NULL OR leased_until <= "
                    "STRFTIME('%Y-%m-%d %H:%M:%f','now'))",
                ]
                params_np: list[Any] = []
                params_pr: list[Any] = []
                if domain:
                    where_np.append("domain = ?")
                    params_np.append(domain)
                    where_pr.append("domain = ?")
                    params_pr.append(domain)
                if queue:
                    where_np.append("queue = ?")
                    params_np.append(queue)
                    where_pr.append("queue = ?")
                    params_pr.append(queue)
                if job_type:
                    where_np.append("job_type = ?")
                    params_np.append(job_type)
                    where_pr.append("job_type = ?")
                    params_pr.append(job_type)
                cur = conn.execute(f"SELECT COUNT(*) FROM jobs WHERE {' AND '.join(where_np)}", tuple(params_np))  # nosec B608
                res["non_processing_with_lease"] = int(cur.fetchone()[0])
                cur2 = conn.execute(f"SELECT COUNT(*) FROM jobs WHERE {' AND '.join(where_pr)}", tuple(params_pr))  # nosec B608
                res["processing_expired"] = int(cur2.fetchone()[0])
                if fix:
                    with self._resource_sqlite_transaction(
                        conn, where=" AND ".join(where_np), params=tuple(params_np), read_only=True
                    ) as mutation:
                        where_np, params_np = [mutation.where], list(mutation.params)
                        cur_fix_1 = conn.execute(
                            f"UPDATE jobs SET lease_id = NULL, leased_until = NULL, worker_id = NULL WHERE {' AND '.join(where_np)}",  # nosec B608
                            tuple(params_np),
                        )
                        res["fixed"] += int(cur_fix_1.rowcount or 0)
            if fix:
                while True:
                    reconciled = self._reconcile_terminal_dependents(
                        domain=domain,
                        queue=queue,
                        job_type=job_type,
                    )
                    res["fixed"] += reconciled
                    if reconciled == 0:
                        break
                batch_size = JobManager._expired_recovery_batch_size()
                while True:
                    recovered = self._recover_expired_processing_jobs(
                        domain=domain,
                        queue=queue,
                        job_type=job_type,
                    )
                    res["fixed"] += recovered
                    if recovered < batch_size:
                        break
                while True:
                    reconciled = self._reconcile_terminal_dependents(
                        domain=domain,
                        queue=queue,
                        job_type=job_type,
                    )
                    res["fixed"] += reconciled
                    if reconciled == 0:
                        break
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                emit_job_event(
                    "jobs.integrity_sweep",
                    job=None,
                    attrs={
                        "fixed": int(res.get("fixed", 0)),
                        "non_processing_with_lease": int(res.get("non_processing_with_lease", 0)),
                        "processing_expired": int(res.get("processing_expired", 0)),
                        "domain": domain,
                        "queue": queue,
                        "job_type": job_type,
                        "fix": bool(fix),
                    },
                )
            return res
        finally:
            with contextlib.suppress(_JOB_NONCRITICAL_EXCEPTIONS):
                conn.close()
