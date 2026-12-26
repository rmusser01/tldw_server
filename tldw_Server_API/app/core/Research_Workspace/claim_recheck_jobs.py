"""Receipt-backed verification of saved Studio tables. No generation or client reports."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from ..Claims_Extraction import artifact_verification as verifier
from ..DB_Management.chacha.operation_scope import chacha_operation
from ..DB_Management.chacha.workspace_claim_rechecks import RecheckStore, Reservation
from ..Jobs.operations.contracts import CreateJobCommand, IdempotentOperationCommand, IdempotentOperationConflict
from ..RAG.rag_service.types import VerificationStatus
from ..testing import env_flag_enabled
from . import claim_evidence
from .claim_ledger import (
    CheckedRun,
    Finding,
    Head,
    InvalidReview,
    Passage,
    ReviewConflict,
    ReviewUnavailable,
    canonical,
    digest,
)
from .output_jobs import RESEARCH_WORKSPACE_OUTPUT_JOB_DOMAIN as DOMAIN
from .output_jobs import research_workspace_output_jobs_queue

JOB_TYPE = "research_workspace.claim_recheck"
UNAVAILABLE = "claim_recheck_unavailable"
SWITCH = "RESEARCH_WORKSPACE_CLAIM_LEDGER_ENABLED"
RECOVERED = ("completed",)


class QuotaExceeded(Exception):
    """Owner submission budget exhausted."""


class JobsUnavailable(Exception):
    """A recheck could not be safely admitted."""


def enabled() -> bool:
    """On unless an operator turns it off. Off also means nothing runs or installs, and saved reviews are kept."""
    return env_flag_enabled(SWITCH, default=True)


def require_enabled() -> None:
    """Answer like a server without a ledger."""
    if not enabled():
        raise ReviewUnavailable


def opaque_command(
    job_type: str, key: tuple[str, ...], op: Any, payload: dict, queue: str
) -> IdempotentOperationCommand:
    """Only opaque private references travel through generic Jobs surfaces. The key starts with the owner."""
    identity = digest(canonical(key))
    scope = f"{job_type.rpartition('.')[2].replace('_', '-')}:{identity}"
    return IdempotentOperationCommand(
        job=CreateJobCommand(
            domain=DOMAIN,
            queue=queue,
            job_type=job_type,
            owner_user_id=key[0],
            priority=5,
            max_retries=0,
            batch_group=scope,
            payload=payload,
        ),
        key_digest=identity,
        request_fingerprint=op.fingerprint,
        operation_scope=scope,
        # Jobs requires at least 30 days of replay protection. Installation still ends after 24 hours.
        receipt_expires_at=op.expires + timedelta(days=30),
        require_exact_payload=True,
    )


def owned_job(jobs: Any, command: IdempotentOperationCommand, job_uuid: str | None) -> dict:
    """Load the exact job that a recorded request admitted."""
    asked = command.job
    if not job_uuid:
        raise ReviewConflict
    job: dict | None = jobs.get_job_or_archived_by_uuid(job_uuid, domain=DOMAIN, owner_user_id=asked.owner_user_id)
    if (
        not job
        or job["uuid"] != job_uuid
        or job["domain"] != DOMAIN
        or job["job_type"] != asked.job_type
        or str(job["owner_user_id"]) != asked.owner_user_id
        or job["payload"] != asked.payload
    ):
        raise ReviewConflict
    return job


def bound_job(job: dict, jobs: Any, command: IdempotentOperationCommand, op: Any, bind: Any) -> tuple[Any, dict]:
    """Match a worker's job with its request. The worker may win the race with the request's own binding."""
    if not op.job_uuid:
        admission = jobs.replay_idempotent_operation(command)
        if not admission or admission.job["uuid"] != job["uuid"]:
            raise ReviewConflict
        bind(op, job["uuid"])
        op = replace(op, job_uuid=job["uuid"])
    actual = owned_job(jobs, command, op.job_uuid)
    if actual["id"] != job["id"] or actual["uuid"] != job["uuid"]:
        raise ReviewConflict
    return op, actual


def admit(jobs: Any, command: IdempotentOperationCommand, *, current: bool) -> str:
    """Admit or recover one job. Only a current request may start new work."""
    try:
        admission = jobs.admit_idempotent_operation(command) if current else jobs.replay_idempotent_operation(command)
    except IdempotentOperationConflict as exc:
        raise ReviewConflict from exc
    except ValueError as exc:
        if any(
            key in str(exc).lower()
            for key in ("quota", "maximum concurrent job limit", "jobs_owner_scope_admission_limit_exceeded")
        ):
            raise QuotaExceeded from exc
        raise JobsUnavailable from exc
    except (OSError, RuntimeError) as exc:
        raise JobsUnavailable from exc
    if not admission:
        raise ReviewConflict
    return str(admission.job["uuid"])


def _command(op: Reservation) -> IdempotentOperationCommand:
    payload = {"ledger_id": op.base.ledger_id, "operation_id": op.operation_id}
    return opaque_command(JOB_TYPE, op.key, op, payload, op.queue)


def _job(jobs: Any, op: Reservation) -> dict:
    return owned_job(jobs, _command(op), op.job_uuid)


def _bound(job: dict, jobs: Any, store: RecheckStore) -> tuple[Reservation, dict]:
    if (
        job.get("job_type") != JOB_TYPE
        or job.get("domain") != DOMAIN
        or str(job.get("owner_user_id")) != store.db.owner_user_id
    ):
        raise ReviewUnavailable
    payload = job["payload"]
    op = store.lookup(payload["ledger_id"], payload["operation_id"])
    if not op or op.expires <= datetime.now(timezone.utc):
        raise ReviewUnavailable
    return bound_job(job, jobs, _command(op), op, store.bind)


def status(op: Reservation, jobs: Any) -> dict:
    """Return domain installation separately from Jobs completion."""
    if op.outcome:
        state = "installed"
    elif op.failure:
        state = op.failure
    elif op.expires <= datetime.now(timezone.utc):
        state = "expired"
    elif not op.job_uuid:
        state = "awaiting_admission"
    else:
        job = _job(jobs, op)
        state = "awaiting_installation" if job["status"] == "completed" else job["status"]
    return {"state": state, "operation_id": op.operation_id, "job_uuid": op.job_uuid, "run_id": op.outcome}


def submit(base: Head, operation: str, targets: tuple[str, ...], jobs: Any, db: Any, media: Any) -> dict:
    """Recover an identical admission or submit one new reservation. Never enqueue on a read."""
    store = RecheckStore(db)
    evidence = claim_evidence.resolve(db, media, base)
    claim_evidence.saved_units(db, base)
    op = store.reserve(base, operation, targets, research_workspace_output_jobs_queue(), evidence.inputs)
    if op.outcome or op.failure:
        return status(op, jobs)
    if not op.job_uuid:
        op.require_live(evidence.inputs)
        if not jobs.should_enforce_leases():
            raise JobsUnavailable
        # A lost binding can be recovered, but a stale reservation cannot start new work.
        job_uuid = admit(jobs, _command(op), current=store.head(base.workspace_id, base.artifact_id) == base)
        store.bind(op, job_uuid)
        op = replace(op, job_uuid=job_uuid)
    actual = _job(jobs, op)
    if actual["status"] == "completed":
        reconcile(actual, jobs, db, media)
        op = store.lookup(base.ledger_id, operation, expected=base)
        if not op:
            raise ReviewConflict
    return status(op, jobs)


def _retained(row: dict) -> Finding:
    return Finding(
        row["unit_key"],
        row["unit_ordinal"],
        row["claim_id"],
        row["assertion_digest"],
        row["context_digest"],
        row["machine_status"],
        tuple(Passage(**p) for p in json.loads(row["evidence_json"])),
        tuple(json.loads(row["issues_json"])),
    )


async def execute(job: dict, jobs: Any, db: Any, media: Any) -> dict:
    """Run the existing verifier without holding database transactions across model work."""
    require_enabled()
    store = RecheckStore(db)
    op, actual = _bound(job, jobs, store)
    lease = job.get("lease_id")
    if not op.job_uuid or not lease or actual.get("lease_id") != lease or not jobs.should_enforce_leases():
        raise ReviewConflict
    base = op.base
    if store.head(base.workspace_id, base.artifact_id) != base:
        raise ReviewConflict
    evidence = claim_evidence.resolve(db, media, base)
    op.require_live(evidence.inputs)
    units = claim_evidence.saved_units(db, base)
    retained = {}
    if op.targets:
        prior = store.occurrences(base, current=evidence.inputs)
        retained = {r["unit_key"]: _retained(r) for r in prior if r["occurrence_id"] not in op.targets}
    selected = [u for u in units if u.unit_id not in retained]
    if not selected or (op.targets and len(selected) != len(op.targets)):
        raise ReviewConflict
    with jobs.lock_live_lease(job["id"], lease) as valid:
        if not valid:
            raise ReviewConflict
    # A checkout held by the worker must not span the provider call.
    db.close_connection()
    if hasattr(media, "release_context_connection"):
        media.release_context_connection()
    fresh = await claim_evidence.check(selected, evidence)
    combined = {**retained, **{r.unit_key: r for r in fresh}}
    findings = tuple(combined[u.unit_id] for u in units)
    verdict = verifier._status_verdict([VerificationStatus(f.status) for f in findings])
    run = CheckedRun(
        base,
        op.operation_id,
        op.job_uuid,
        str(uuid4()),
        digest(lease),
        evidence.inputs,
        claim_evidence.PARSER,
        verdict,
        len(units),
        findings,
    )
    with jobs.lock_live_lease(job["id"], lease) as valid:
        if not valid:
            raise ReviewConflict
    # Giving the checkout back ended the worker's own operation (ADR-080).
    with chacha_operation(independent=True):
        staged: dict = store.stage(op, run)
    return staged


def reconcile(job: dict, jobs: Any, db: Any, media: Any) -> str | None:
    """Re-read the successful attempt from Jobs. Never trust callback result data."""
    require_enabled()
    store = RecheckStore(db)
    try:
        op, actual = _bound(job, jobs, store)
        if op.outcome:
            return op.outcome
        token = actual.get("completion_token")
        if actual["status"] != "completed" or not token or not isinstance(actual.get("result"), dict):
            return None
    except (ReviewConflict, ReviewUnavailable):
        return None
    if op.failure:
        return None
    try:
        if store.head(op.base.workspace_id, op.base.artifact_id) != op.base:
            raise ReviewConflict
        current = claim_evidence.resolve(db, media, op.base).inputs
        outcome: str = store.publish(op, actual["result"], digest(token), current)
        return outcome
    except (InvalidReview, ReviewConflict, ReviewUnavailable):
        store.supersede(op)
        return None
