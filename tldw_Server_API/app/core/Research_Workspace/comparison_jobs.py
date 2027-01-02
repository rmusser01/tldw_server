"""Private comparison runs (ADR-360). Jobs holds only opaque IDs, digests and counts, never a question or a source."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ..DB_Management.chacha.operation_scope import chacha_operation
from ..Jobs.operations.contracts import IdempotentOperationCommand
from ..testing import env_flag_enabled
from .claim_ledger import InvalidReview, ReviewConflict, ReviewUnavailable, digest
from .claim_recheck_jobs import JobsUnavailable, QuotaExceeded, admit, bound_job, opaque_command, owned_job
from .comparison_evidence import extract_positions, resolve_selection
from .output_jobs import RESEARCH_WORKSPACE_OUTPUT_JOB_DOMAIN as DOMAIN
from .output_jobs import research_workspace_output_jobs_queue
from .structured_drafts import Attempt, Completion, Extraction, Request, Reservation, Version

JOB_TYPE = "research_workspace.comparison"
UNAVAILABLE = "comparison_unavailable"
SWITCH = "RESEARCH_WORKSPACE_COMPARISONS_ENABLED"
_ENDED = {"failed": "failed", "quarantined": "failed", "cancelled": "canceled"}
_STATES = {**_ENDED, "processing": "running", "completed": "awaiting_installation"}
RECOVERED = ("completed", *_ENDED)
LEASE_CHECK_SECONDS = 5


def enabled() -> bool:
    """The whole service stays off until its release checks pass. Off also means nothing runs or installs."""
    return env_flag_enabled(SWITCH)


def require_enabled() -> None:
    """Answer like a server without comparisons."""
    if not enabled():
        raise ReviewUnavailable


def _command(op: Reservation, owner: str) -> IdempotentOperationCommand:
    payload = {"comparison_id": op.comparison_id, "operation_id": op.operation_id}
    key = (owner, op.comparison_id, op.operation_id)
    return opaque_command(JOB_TYPE, key, op, payload, research_workspace_output_jobs_queue())


def _bound(job: dict, jobs: Any, db: Any) -> tuple[Reservation, dict]:
    """Match a worker's job with the owner's request. Neither ID is trusted alone."""
    payload = job.get("payload")
    if str(job.get("owner_user_id")) != db.owner_user_id or not isinstance(payload, dict):
        raise ReviewUnavailable
    store = db.workspace_store.comparisons
    op = store.locate(str(payload.get("comparison_id")), str(payload.get("operation_id")))
    if not op:
        raise ReviewUnavailable
    return bound_job(job, jobs, _command(op, db.owner_user_id), op, store.bind)


def status(op: Reservation, jobs: Any, db: Any) -> dict:
    """Report installation apart from execution. A finished job alone shows nothing to the owner."""
    if op.outcome:
        state = "installed"
    elif op.failure:
        state = op.failure
    elif op.expires <= datetime.now(timezone.utc):
        state = "expired"
    elif not op.job_uuid:
        state = "awaiting_admission"
    else:
        found = owned_job(jobs, _command(op, db.owner_user_id), op.job_uuid)["status"]
        state = _STATES.get(found, found)
    return {
        "comparison_id": op.comparison_id,
        "operation_id": op.operation_id,
        "job_uuid": op.job_uuid,
        "state": state,
    }


def _another_is_active(jobs: Any, command: IdempotentOperationCommand) -> bool:
    """Comparisons run one after another for everyone, so an account may have only one waiting or running.

    ponytail: two requests in the same instant can both pass. Use a Jobs admission limit if that matters.
    """
    mine = {"domain": DOMAIN, "job_type": JOB_TYPE, "owner_user_id": command.job.owner_user_id}
    active = (job for status in ("queued", "processing") for job in jobs.list_jobs(**mine, status=status, limit=2))
    return any(job["batch_group"] != command.job.batch_group for job in active)


def submit(
    workspace_id: str,
    question: str,
    scope: Any,
    source_ids: tuple[str, ...],
    confirmed: str,
    operation_id: str,
    target: Version | None,
    jobs: Any,
    db: Any,
    media: Any,
) -> dict:
    """Start one run of exactly the selection the owner confirmed, or recover the same request."""
    store = db.workspace_store.comparisons
    selection = resolve_selection(db, media, workspace_id, source_ids)
    if selection.manifest.fingerprint != confirmed:
        raise ReviewConflict
    if not selection.can_run:
        raise InvalidReview
    request = Request(question, scope, selection.manifest)
    op = store.reserve(workspace_id, request, operation_id=operation_id, target=target)
    if op.outcome or op.failure:
        return status(op, jobs, db)
    command = _command(op, db.owner_user_id)
    if not op.job_uuid:
        if not jobs.should_enforce_leases():
            raise JobsUnavailable
        # A lost binding can be recovered, but an outdated request cannot start new work.
        current = (
            store.asked(workspace_id, op.comparison_id).revision == op.revision
            and datetime.now(timezone.utc) < op.expires
        )
        if current and _another_is_active(jobs, command):
            raise QuotaExceeded
        op = store.bind(op, admit(jobs, command, current=current))
    actual = owned_job(jobs, command, op.job_uuid)
    if actual["status"] in RECOVERED:
        reconcile(actual, jobs, db, media)
        op = store.lookup(workspace_id, operation_id)
    return status(op, jobs, db)


def stop(job_uuids: tuple[str, ...], jobs: Any, db: Any) -> None:
    """Stop runs whose request already ended. An exact retry stops them again if Jobs was away."""
    for job_uuid in job_uuids:
        job = jobs.get_job_or_archived_by_uuid(job_uuid, domain=DOMAIN, owner_user_id=db.owner_user_id)
        if job:
            jobs.cancel_job(job["id"], expected_uuid=job_uuid, expected_domain=DOMAIN, expected_job_type=JOB_TYPE)


def cancel(op: Reservation, jobs: Any, db: Any) -> dict:
    """End the request first, so even a run that finishes now cannot be installed."""
    store = db.workspace_store.comparisons
    store.retire(op, "canceled")
    op = store.lookup(op.workspace_id, op.operation_id)
    if op.failure and op.job_uuid:
        stop((op.job_uuid,), jobs, db)
    return status(op, jobs, db)


def _require_lease(job: dict, lease: str, jobs: Any) -> None:
    with jobs.lock_live_lease(job["id"], lease) as valid:
        if not valid:
            raise ReviewConflict


async def _while_leased(work: Coroutine[Any, Any, Extraction], job: dict, lease: str, jobs: Any) -> Extraction:
    """Stop paying for a run soon after it is canceled or its lease is lost."""
    task = asyncio.create_task(work)
    try:
        while not (await asyncio.wait({task}, timeout=LEASE_CHECK_SECONDS))[0]:
            await asyncio.to_thread(_require_lease, job, lease, jobs)
        return task.result()
    finally:
        # Wait for the call in progress, so it is still recorded as usage.
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def execute(job: dict, jobs: Any, db: Any, media: Any) -> dict:
    """Check the request again, read the sources, then keep the result private until Jobs confirms the attempt."""
    require_enabled()
    store = db.workspace_store.comparisons
    op, actual = _bound(job, jobs, db)
    lease = job.get("lease_id")
    if not op.job_uuid or not lease or actual.get("lease_id") != lease or not jobs.should_enforce_leases():
        raise ReviewConflict
    attempt = Attempt(op.job_uuid, str(uuid4()), digest(lease))
    asked = op.request
    selection = resolve_selection(db, media, op.workspace_id, asked.source_ids)
    store.confirm(op, attempt, selection.manifest)
    _require_lease(job, lease, jobs)
    # A checkout held by the worker must not span the provider calls.
    db.close_connection()
    if hasattr(media, "release_context_connection"):
        media.release_context_connection()
    extraction = await _while_leased(extract_positions(selection, asked.question, asked.scope), job, lease, jobs)
    _require_lease(job, lease, jobs)
    # Giving the checkout back ended the worker's own operation (ADR-080).
    with chacha_operation(independent=True):
        current = resolve_selection(db, media, op.workspace_id, asked.source_ids).manifest
        done = store.stage(op, attempt, extraction, current)
    return {
        "attempt_id": done.attempt_id,
        "candidate_digest": done.candidate_digest,
        "positions": len(extraction.positions),
        "sources": len(extraction.searches),
    }


def reconcile(job: dict, jobs: Any, db: Any, media: Any) -> str | None:
    """Install or retire a finished run. Read the attempt from Jobs again and never trust callback data."""
    require_enabled()
    store = db.workspace_store.comparisons
    try:
        op, actual = _bound(job, jobs, db)
    except (ReviewConflict, ReviewUnavailable):
        return None
    if op.outcome:
        return op.outcome
    if op.failure or actual["status"] in _ENDED or op.expires <= datetime.now(timezone.utc):
        # A request that already ended keeps its reason. This removes a result saved in the same moment.
        store.retire(op, _ENDED.get(actual["status"], "expired"))
        return None
    result, token = actual.get("result"), actual.get("completion_token")
    if actual["status"] != "completed" or not token or not isinstance(result, dict):
        return None
    done = Completion(
        str(op.job_uuid), str(result.get("attempt_id")), digest(token), str(result.get("candidate_digest"))
    )
    for _ in range(2):
        # A source reordered between these two steps changes only its link, so look once more.
        try:
            current = resolve_selection(db, media, op.workspace_id, op.request.source_ids).manifest
            event: str = store.install(op, done, current).event_id
            return event
        except (InvalidReview, ReviewConflict, ReviewUnavailable):
            continue
    store.retire(op, "superseded")
    return None
