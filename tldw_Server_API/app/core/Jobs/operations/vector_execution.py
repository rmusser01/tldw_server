"""Jobs-local gates for reserved vector claims, dispatch and publication."""

from __future__ import annotations

import contextlib
import json
import os
from typing import TYPE_CHECKING, Any, Literal

from ... import workspace_vector_contract as vector
from ..resource_contracts import ResourceAttempt, canonical_settings_json
from .resource import ResourceAdmissionStore

if TYPE_CHECKING:
    from ..manager import JobManager


class VectorClaimUnavailable(Exception):
    """Roll back the entire claim, including lease, counters and dispatch authority."""


def vector_candidate_filter(*, postgres: bool) -> str:
    """Skip incompatible reservations before ORDER BY/LIMIT, then recheck on claim."""
    # Keep the JSON expression on the indexed pointer lookup, not unrelated Jobs payloads.
    if postgres:
        return (
            " AND EXISTS (SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid "
            "AND v.owner_user_id=jobs.owner_user_id AND v.removed_at IS NULL AND v.queue=jobs.queue "
            "AND v.status='queued' AND v.phase='reserved' AND v.settings_json::jsonb->>'deployment_id'=%s)"
        )
    return (
        " AND EXISTS (SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid "
        "AND v.owner_user_id=jobs.owner_user_id AND v.removed_at IS NULL AND v.queue=jobs.queue "
        "AND v.status='queued' AND v.phase='reserved' AND json_extract(v.settings_json,'$.deployment_id')=?)"
    )


def validate_vector_claim(
    executor: Any, row: dict[str, Any], deployment_id: str | None, *, postgres: bool
) -> None:
    """Reject even a direct backend claim without matching live capability and pointer."""
    if not vector.is_vector_queue(row.get("queue", "")) and row.get("job_type") != vector.JOB_TYPE:
        return
    from .vector_capabilities import vector_worker_available

    store = ResourceAdmissionStore(executor, postgres=postgres)
    if not (
        deployment_id
        and row.get("worker_id")
        and row.get("domain") == vector.DOMAIN
        and row.get("job_type") == vector.JOB_TYPE
        and row.get("resource") == vector.RESOURCE
        and vector.is_vector_queue(row["queue"])
        and json.loads(row["resource_settings_json"])["deployment_id"] == deployment_id
        and vector_worker_available(
            store, queue=row["queue"], deployment_id=deployment_id, worker_id=row["worker_id"]
        )
    ):
        raise VectorClaimUnavailable
    p = store.marker
    now = "clock_timestamp()" if postgres else "DATETIME('now')"
    updated = store.execute(
        f"UPDATE workspace_vector_attempts SET status='processing',updated_at={now} "  # nosec B608 - fixed clock and placeholders only.
        f"WHERE owner_user_id={p} AND job_uuid={p} AND authority_uuid={p} AND resource_generation={p} "
        f"AND queue={p} AND settings_json={p} AND phase='reserved' AND status='queued' AND removed_at IS NULL",
        (
            row["owner_user_id"], row["uuid"], row["resource_authority_uuid"],
            row["resource_generation"], row["queue"], row["resource_settings_json"],
        ),
    )
    if updated.rowcount != 1:
        raise VectorClaimUnavailable


def read_vector_execution(
    manager: JobManager, attempt: ResourceAttempt, *, phase: Literal["reserved", "dispatched", "reconciling"],
) -> tuple[dict[str, Any], float] | None:
    """Read the exact reservation and elapsed budget under the live Jobs locks.

    A recovery lease never confers dispatch permission. Removed sources can
    still need proof settlement, but cannot authorize more provider traffic.
    """
    from .vector_capabilities import vector_worker_available
    from .workspace_vector import _job_payload

    if attempt.binding.scope.resource != vector.RESOURCE:
        return None
    with manager._vector_store() as store, manager._resource_mutation(
        store.executor, postgres=store.postgres, read_only=True,
        where="id=%s AND uuid=%s" if store.postgres else "id=? AND uuid=?",
        params=(attempt.job_id, attempt.job_uuid),
    ) as mutation:
        if (
            not manager._resource_attempt_matches(mutation, attempt)
            or mutation.vector_phase(attempt.job_id) != phase
            or mutation.heads[attempt.binding.scope]["generation"] != attempt.binding.generation
        ):
            return None
        row = mutation.rows[attempt.job_id]
        payload = _job_payload(row)
        if row["job_type"] != vector.JOB_TYPE or row["domain"] != vector.DOMAIN:
            return None
        if phase != "reconciling" and not vector_worker_available(
            store, queue=row["queue"], deployment_id=payload["deployment_id"], worker_id=attempt.worker_id,
        ):
            # Lost presence is not a failed job. Lease recovery owns redelivery
            # before dispatch and proof-only reconciliation thereafter.
            return None

        if store.postgres:
            query = (
                "SELECT EXTRACT(EPOCH FROM clock_timestamp()-j.started_at) AS elapsed, v.removed_at "
                "FROM jobs j JOIN workspace_vector_attempts v ON v.job_uuid=j.uuid "
                "WHERE j.uuid=%s AND v.media_generation=%s AND j.leased_until>clock_timestamp()"
            )
        else:
            query = (
                "SELECT (JULIANDAY('now')-JULIANDAY(j.started_at))*86400 AS elapsed, v.removed_at "
                "FROM jobs j JOIN workspace_vector_attempts v ON v.job_uuid=j.uuid "
                "WHERE j.uuid=? AND v.media_generation=? AND JULIANDAY(j.leased_until)>JULIANDAY('now')"
            )
        current = store.execute(query, (attempt.job_uuid, payload["media_generation"])).fetchone()
        if current is None:
            return None
        if phase == "reconciling":
            return payload, 0.0
        if current["removed_at"] is not None or current["elapsed"] is None:
            raise ValueError("vector_source_unavailable")
        return payload, max(0.0, float(current["elapsed"]))


def advance_vector_attempt(
    manager: JobManager, attempt: ResourceAttempt, target: Literal["dispatched", "publishing", "completed", "failed"]
) -> bool:
    """Compare the head, exact lease and pointer in the cancellation transaction order."""
    if not isinstance(attempt, ResourceAttempt) or attempt.binding.scope.resource != vector.RESOURCE:
        return False
    settle = target in ("completed", "failed")
    if not settle and not manager._is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        return False
    with manager._vector_store() as store, manager._resource_mutation(
        store.executor,
        postgres=store.postgres,
        where="id=%s AND uuid=%s" if store.postgres else "id=? AND uuid=?",
        params=(attempt.job_id, attempt.job_uuid),
        vector_settlement=settle,
        batch=settle,
    ) as mutation:
        if not manager._resource_attempt_matches(mutation, attempt):
            return False
        if mutation.heads[attempt.binding.scope]["generation"] != attempt.binding.generation:
            return False
        row = mutation.rows[attempt.job_id]
        payload = vector.validate_vector_payload(manager._normalize_active_job_row(row)["payload"])
        if canonical_settings_json(vector.canonical_vector_settings(payload)) != row["resource_settings_json"]:
            return False
        if target == "dispatched":
            from .vector_capabilities import vector_worker_available

            if not vector_worker_available(
                store, queue=row["queue"], deployment_id=payload["deployment_id"], worker_id=attempt.worker_id
            ):
                return False

        p = store.marker
        now = "clock_timestamp()" if store.postgres else "DATETIME('now')"
        live = "leased_until>clock_timestamp()" if store.postgres else "JULIANDAY(leased_until)>JULIANDAY('now')"
        identity = (attempt.job_id, attempt.job_uuid, attempt.worker_id, attempt.lease_id)
        if settle:
            # ResourceMutation.finish mirrors the terminal state, counter and event before commit.
            # Both protected phases follow dispatch; missing proof cannot rule out a charge.
            error_code = "workspace_vector_dispatch_uncertain" if target == "failed" else None
            changed = store.execute(
                f"UPDATE jobs SET status={p},error_code={p},completed_at={now},"  # nosec B608 - fixed backend syntax only.
                "leased_until=NULL,worker_id=NULL,lease_id=NULL "
                f"WHERE id={p} AND uuid={p} AND worker_id={p} AND lease_id={p} AND status='processing' AND {live} "
                "AND EXISTS (SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid "
                f"AND v.media_generation={p} AND v.phase IN ('publishing','reconciling'))",
                (target, error_code, *identity, payload["media_generation"]),
            )
            return bool(changed.rowcount == 1)

        prior = "reserved" if target == "dispatched" else "dispatched"
        if mutation.vector_phase(attempt.job_id) != prior:
            return False
        changed = store.execute(
            f"UPDATE workspace_vector_attempts SET phase={p},updated_at={now} "  # nosec B608 - fixed backend syntax only.
            f"WHERE job_uuid={p} AND phase={p} AND media_generation={p} AND removed_at IS NULL "
            f"AND EXISTS (SELECT 1 FROM jobs WHERE id={p} AND uuid={p} AND worker_id={p} AND lease_id={p} "
            f"AND status='processing' AND {live})",
            (target, attempt.job_uuid, prior, payload["media_generation"], *identity),
        )
        return bool(changed.rowcount == 1)


def release_expired_vector_attempt(
    manager: JobManager, *, job_id: int, domain: str, queue: str | None = None, job_type: str | None = None,
    dry_run: bool = False, admin_user_id: int | str | None = None,
) -> int:
    """Let an operator end an attempt that no worker can recover, and free its owner.

    Nothing calls this by itself. It needs an expired lease and an attempt past
    dispatch, reports a possible charge and claims no publication. A worker that
    still holds the old lease can no longer settle the Job.
    """
    from ..event_stream import observe_job_event

    code = "workspace_vector_dispatch_uncertain"
    postgres = manager.backend == "postgres"
    p = "%s" if postgres else "?"
    now = "clock_timestamp()" if postgres else "DATETIME('now')"
    filters = {
        "id": job_id, "domain": domain, "resource": vector.RESOURCE, "status": "processing",
        **({"queue": queue} if queue else {}), **({"job_type": job_type} if job_type else {}),
    }
    target: dict[str, Any] = {
        "where": " AND ".join([
            *(f"{column}={p}" for column in filters),
            "leased_until<=clock_timestamp()" if postgres else "JULIANDAY(leased_until)<=JULIANDAY('now')",
            "EXISTS (SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid AND v.phase<>'reserved')",
        ]),
        "params": tuple(filters.values()),
        "vector_settlement": True,
    }
    if dry_run:
        with contextlib.closing(manager._connect()) as conn:
            return manager._preview_resource_mutation(conn, **target)
    with manager._vector_store() as store, manager._resource_mutation(
        store.executor, postgres=postgres, batch=True, **target
    ) as mutation:
        row = mutation.rows.get(job_id)
        if row is None:
            return 0
        store.execute(
            f"UPDATE jobs SET status='failed',error_code={p},error_message='admin_force_release',"  # nosec B608 - fixed backend syntax and guard only.
            f"completed_at={now},leased_until=NULL,worker_id=NULL,lease_id=NULL WHERE {mutation.where}",
            (code, *mutation.params),
        )
    # ResourceMutation.finish already wrote the counter and any durable event with the change.
    observe_job_event(
        "job.failed", job=row,
        attrs={"reason": "admin_force_release", "terminal": True, "error_code": code, "admin_user_id": admin_user_id},
    )
    return 1
