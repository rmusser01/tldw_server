"""Expiry policy and reconciliation-only leases for workspace source indexing."""

from __future__ import annotations

import os
from contextlib import ExitStack
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core import recovery_fence
from tldw_Server_API.app.core import workspace_vector_contract as vector

from .resource import ResourceMutation
from .vector_capabilities import vector_worker_available

if TYPE_CHECKING:
    from ..manager import JobManager


_DISCOVERY_LIMIT = 32

# Both discovery and the locked re-read must apply these predicates before LIMIT.
_POINTER = (
    "SELECT 1 FROM workspace_vector_attempts v WHERE v.job_uuid=jobs.uuid "
    "AND v.owner_user_id=jobs.owner_user_id AND v.queue=jobs.queue "
    "AND v.authority_uuid=jobs.resource_authority_uuid AND v.resource_generation=jobs.resource_generation "
    "AND v.settings_json=jobs.resource_settings_json AND v.settings_fingerprint=jobs.resource_settings_fingerprint "
    "AND v.status='processing'"
)


def postgres_expiry_filter(
    cursor: Any, *, domain: str | None, queue: str | None, job_type: str | None, job_types: tuple[str, ...] | None,
) -> tuple[str, tuple[str, ...]]:
    """Keep restricted sweeps independent of the ledger, never assume a reservation."""
    # PostgreSQL checks referenced tables before evaluating OR or scope predicates.
    non_vector = ("job_type<>%s", (vector.JOB_TYPE,))
    if (
        domain not in (None, vector.DOMAIN)
        or (queue is not None and not vector.is_vector_queue(queue))
        or job_type not in (None, vector.JOB_TYPE)
        or (job_types is not None and vector.JOB_TYPE not in job_types)
    ):
        return non_vector

    # Use the executing role after Jobs has applied its RLS context. Recovery
    # needs both pointer reads and writes; a missing table also fails closed.
    cursor.execute(
        "SELECT has_table_privilege(ledger, 'SELECT') AND has_table_privilege(ledger, 'UPDATE') AS allowed "
        "FROM (SELECT to_regclass('workspace_vector_attempts') AS ledger) AS permissions"
    )
    if not cursor.fetchone()["allowed"]:
        return non_vector
    return ordinary_expiry_filter(postgres=True)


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
    from .workspace_vector import _job_payload

    if (
        not worker_id
        or not vector.is_vector_queue(queue)
        or not manager._is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED"))
    ):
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
        f"AND {expired} AND substr({deployment},1,{vector.RECOVERY_TAG_HEX})={p} "
        f"AND EXISTS ({_POINTER} AND v.phase IN ('dispatched','publishing','reconciling'))"
    )
    params = (vector.DOMAIN, queue, vector.JOB_TYPE, vector.RESOURCE, vector.recovery_scope(deployment_id))
    with manager._vector_store() as store:
        # Discovery grants no authority. Lock and recheck each delivery separately
        # so a broken head or reservation cannot invalidate the whole page.
        # A full page of rejected candidates must not pin every poll. This
        # process-local hint can be lost or raced without changing authority.
        route = (queue, deployment_id)
        after = manager._vector_recovery_after
        page = ""
        bounds: tuple[datetime | str, int] | tuple[()] = ()
        if after and after[0] == route:
            page = f" AND (leased_until,id)>({p},{p})"
            bounds = after[1:]
            manager._vector_recovery_after = None
        candidates = store.execute(
            f"SELECT id,uuid,lease_id,leased_until FROM jobs WHERE {where}{page} "  # nosec B608 - fixed predicates
            f"ORDER BY leased_until,id LIMIT {p}",
            (*params, *bounds, _DISCOVERY_LIMIT),
        ).fetchall()
        for candidate in candidates:
            with ExitStack() as stack:
                try:
                    mutation = stack.enter_context(
                        manager._resource_mutation(
                            store.executor, postgres=postgres, expired_recovery_limit=1,
                            where=f"{where} AND id={p} AND uuid={p} AND lease_id={p}",
                            params=(*params, candidate["id"], candidate["uuid"], candidate["lease_id"]),
                        )
                    )
                    row = mutation.rows.get(candidate["id"])
                    if row is None:
                        continue  # Locked by a peer, renewed, or no longer eligible.
                    scope = mutation.bound[row["id"]]
                    if mutation.heads[scope]["generation"] != row["resource_generation"]:
                        raise ValueError("stale vector resource generation")
                    job = manager._normalize_active_job_row(row)
                    job["payload"] = _job_payload(job)
                except (KeyError, ValueError, RuntimeError, TypeError):
                    logger.warning("Skipping inconsistent vector reconciliation candidate job_id={}", candidate["id"])
                    continue

                # Never catch write or finalization errors: roll back both changes.
                if not vector_worker_available(store, queue=queue, deployment_id=deployment_id, worker_id=worker_id):
                    return None
                leased = _claim(job, mutation, worker_id, seconds)
                if leased is not None:
                    return leased
                logger.warning("Skipping inconsistent vector reservation job_id={}", candidate["id"])
        if len(candidates) == _DISCOVERY_LIMIT:
            last = candidates[-1]
            manager._vector_recovery_after = (route, last["leased_until"], last["id"])
    return None


def _claim(job: dict[str, Any], mutation: ResourceMutation, worker_id: str, seconds: int) -> dict[str, Any] | None:
    """Check the locked reservation and rotate its lease in the same transaction."""
    store = mutation.store

    p = store.marker
    now = "clock_timestamp()" if store.postgres else "STRFTIME('%Y-%m-%d %H:%M:%f','now')"
    # ResourceMutation already locked and validated the pointer. The reservation
    # is the one payload field excluded from the canonical request settings.
    changed = store.execute(
        f"UPDATE workspace_vector_attempts SET phase='reconciling',updated_at={now} "  # nosec B608 - fixed SQL syntax
        f"WHERE job_uuid={p} AND owner_user_id={p} AND media_generation={p} AND phase={p}",
        (job["uuid"], job["owner_user_id"], job["payload"]["media_generation"], mutation.vector_phase(job["id"])),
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
