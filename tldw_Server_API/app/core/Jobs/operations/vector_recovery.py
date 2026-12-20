"""Expiry policy and reconciliation-only leases for workspace source indexing."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core import recovery_fence
from tldw_Server_API.app.core import workspace_vector_contract as vector

from ..resource_contracts import canonical_settings_json
from .resource import ResourceMutation

if TYPE_CHECKING:
    from ..manager import JobManager


# Both discovery and the locked re-read must apply these predicates before LIMIT.
_POINTER = (
    "SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid "
    "AND v.owner_user_id=jobs.owner_user_id AND v.queue=jobs.queue "
    "AND v.authority_uuid=jobs.resource_authority_uuid AND v.resource_generation=jobs.resource_generation "
    "AND v.settings_json=jobs.resource_settings_json AND v.settings_fingerprint=jobs.resource_settings_fingerprint "
    "AND v.status='processing'"
)


def ordinary_expiry_filter(*, postgres: bool) -> tuple[str, tuple[str, ...]]:
    """Only a positively identified pre-dispatch lease can consume the single retry."""
    p = "%s" if postgres else "?"
    return (
        f"(job_type<>{p} OR (max_retries=1 AND COALESCE(expired_lease_policy,'consume_retry')='consume_retry' "
        f"AND EXISTS ({_POINTER} AND v.phase='reserved')))",
        (vector.JOB_TYPE,),
    )


@recovery_fence.claim
def acquire_vector_reconciliation(
    manager: JobManager, *, worker_id: str, queue: str, deployment_id: str, lease_seconds: int = 60,
) -> dict[str, Any] | None:
    """Replace one expired lease under Jobs authority without reopening execution."""
    if not worker_id or not vector.is_vector_queue(queue) or not manager._is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        return None
    if type(lease_seconds) is not int or lease_seconds <= 0:
        raise ValueError("lease_seconds must be positive")
    seconds = max(1, min(lease_seconds, int(os.getenv("JOBS_LEASE_MAX_SECONDS") or "3600")))
    postgres = manager.backend == "postgres"
    p = "%s" if postgres else "?"
    expired = "leased_until<=clock_timestamp()" if postgres else "JULIANDAY(leased_until)<=JULIANDAY('now')"
    deployment = (
        "resource_settings_json::jsonb->>'deployment_id'" if postgres
        else "json_extract(resource_settings_json,'$.deployment_id')"
    )
    where = (
        f"domain={p} AND queue={p} AND job_type={p} AND resource={p} AND status='processing' "
        f"AND {expired} AND {deployment}={p} "
        f"AND EXISTS ({_POINTER} AND v.phase IN ('dispatched','publishing','reconciling'))"
    )
    params = (vector.DOMAIN, queue, vector.JOB_TYPE, vector.RESOURCE, deployment_id)
    with manager._vector_store() as store, manager._resource_mutation(
        store.executor, postgres=postgres, where=where, params=params, expired_recovery_limit=1,
    ) as mutation:
        return _claim(manager, mutation, worker_id, deployment_id, seconds)


def _claim(
    manager: JobManager, mutation: ResourceMutation, worker_id: str, deployment_id: str, seconds: int,
) -> dict[str, Any] | None:
    """Validate the reservation and worker after locking; both writes commit together."""
    from .vector_capabilities import vector_worker_available

    if not mutation.rows:
        return None
    store = mutation.store
    (row,) = mutation.rows.values()
    scope = mutation.bound[row["id"]]
    if mutation.heads[scope]["generation"] != row["resource_generation"]:
        return None
    job = manager._normalize_active_job_row(row)
    payload = job["payload"]
    settings = vector.canonical_vector_settings(payload)
    if (
        settings["owner_user_id"] != row["owner_user_id"]
        or canonical_settings_json(settings) != row["resource_settings_json"]
    ):
        return None
    if not vector_worker_available(store, queue=row["queue"], deployment_id=deployment_id, worker_id=worker_id):
        return None

    p = store.marker
    now = "clock_timestamp()" if store.postgres else "STRFTIME('%Y-%m-%d %H:%M:%f','now')"
    # ResourceMutation already locked and validated the pointer. The reservation
    # is the one payload field excluded from the canonical request settings.
    changed = store.execute(
        f"UPDATE workspace_vector_attempts SET phase='reconciling',updated_at={now} "  # nosec B608 - fixed SQL syntax
        f"WHERE job_uuid={p} AND owner_user_id={p} AND media_generation={p} AND phase={p}",
        (row["uuid"], row["owner_user_id"], payload["media_generation"], mutation.vector_phase(row["id"])),
    )
    if changed.rowcount != 1:
        return None
    deadline = (
        "clock_timestamp() + %s * INTERVAL '1 second'" if store.postgres
        else "STRFTIME('%Y-%m-%d %H:%M:%f','now','+' || ? || ' seconds')"
    )
    leased = store.execute(
        f"UPDATE jobs SET worker_id={p},lease_id={p},leased_until={deadline},acquired_at={now}, "  # nosec B608
        f"completion_token=NULL WHERE {mutation.where} "
        "RETURNING worker_id,lease_id,leased_until,acquired_at,completion_token,updated_at",
        (worker_id, str(uuid4()), seconds, *mutation.params),
    ).fetchone()
    if leased is None:
        raise RuntimeError("vector reconciliation lost the locked job")
    return {**job, **dict(leased), "vector_phase": "reconciling"}
