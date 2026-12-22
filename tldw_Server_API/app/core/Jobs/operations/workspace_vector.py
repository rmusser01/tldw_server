"""Workspace indexing admission inside the caller's Jobs resource transaction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime
from itertools import islice
from typing import Any
from uuid import UUID

from ... import workspace_vector_contract as vector
from ...Security.crypto import decrypt_json_blob
from .. import resource_contracts as contracts
from ..resource_contracts import ResourceAdmission, ResourceAdmissionRequest
from .contracts import AdmissionRejectionReason, AdmissionResult, CreateJobCommand
from .resource import ResourceAdmissionStore, _validate_target


def _job_payload(job: dict[str, Any]) -> dict[str, Any]:
    """Read the winning reservation, including encrypted and normalized archive rows."""
    payload = job["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict) and "_encrypted" in payload:
        payload = decrypt_json_blob(payload["_encrypted"])
    payload = vector.validate_vector_payload(payload)
    settings = vector.canonical_vector_settings(payload)
    if (
        job["owner_user_id"] != payload["owner_user_id"]
        or job["resource_settings_json"] != contracts.canonical_settings_json(settings)
        or job["resource_settings_fingerprint"] != contracts.settings_fingerprint(settings)
        or job["idempotency_key"] is not None
        or job["queue"] != vector.vector_queue(job["queue"].removeprefix(vector.QUEUE_PREFIX))
    ):
        raise RuntimeError("workspace vector Job does not match its settings")
    return payload


def attach_vector_attempt(
    store: ResourceAdmissionStore, request: ResourceAdmissionRequest, job: dict[str, Any], now: datetime
) -> None:
    """Install only the exact successor authorized while holding this owner's head."""
    payload = _job_payload(job)
    if job["resource_settings_json"] != contracts.canonical_settings_json(request.canonical_settings):
        raise RuntimeError("workspace vector command changed during preparation")
    values = (
        payload["owner_user_id"], payload["workspace_id"], payload["source_id"], payload["media_uuid"],
        payload["binding_revision"], job["resource_settings_json"], job["resource_settings_fingerprint"],
        job["uuid"], job["queue"], job["resource_authority_uuid"], job["resource_generation"],
        payload["media_generation"], job["status"], store.timestamp(now),
    )
    p = store.marker
    if payload["predecessor_uuid"] is None:
        witness = store.execute(
            f"INSERT INTO workspace_vector_epochs (owner_user_id,workspace_id,source_id) "  # nosec B608
            f"VALUES ({p},{p},{p}) ON CONFLICT(owner_user_id,workspace_id,source_id) DO NOTHING",
            values[:3],
        )
        if witness.rowcount != 1:
            raise RuntimeError("workspace vector source already admitted")
    result = store.execute(
        "INSERT INTO workspace_vector_attempts "  # nosec B608 - bound values only.
        "(owner_user_id,workspace_id,source_id,media_uuid,binding_revision,settings_json,settings_fingerprint,"
        "job_uuid,queue,authority_uuid,resource_generation,media_generation,status,updated_at,phase,removed_at) "
        f"VALUES ({','.join([p] * len(values))},'reserved',NULL) "
        "ON CONFLICT(owner_user_id,workspace_id,source_id) DO UPDATE SET "
        "media_uuid=excluded.media_uuid,binding_revision=excluded.binding_revision,"
        "settings_json=excluded.settings_json,settings_fingerprint=excluded.settings_fingerprint,"
        "job_uuid=excluded.job_uuid,queue=excluded.queue,authority_uuid=excluded.authority_uuid,"
        "resource_generation=excluded.resource_generation,media_generation=excluded.media_generation,"
        "status=excluded.status,phase=excluded.phase,updated_at=excluded.updated_at "
        f"WHERE workspace_vector_attempts.job_uuid={p} AND workspace_vector_attempts.phase='settled' "
        "AND workspace_vector_attempts.removed_at IS NULL",
        (*values, payload["predecessor_uuid"]),
    )
    if result.rowcount != 1:
        raise RuntimeError("workspace vector attempt changed during admission")


def _current_target(
    store: ResourceAdmissionStore, head: dict[str, Any], command: CreateJobCommand,
    request: ResourceAdmissionRequest, discovered: dict[str, Any],
) -> dict[str, Any]:
    """Lock Job before pointer. A claim can change both statuses during discovery."""
    p = store.marker
    job_uuid = discovered["job_uuid"]
    job = None
    if discovered["status"] in ("queued", "processing") or store.execute(
        f"SELECT 1 FROM jobs WHERE uuid={p} UNION ALL SELECT 1 FROM jobs_archive WHERE uuid={p} LIMIT 1",  # nosec B608
        (job_uuid, job_uuid),
    ).fetchone():
        job = store.resolve_job(request.scope, job_uuid)

    row = discovered
    if store.postgres:
        locked = store.execute(
            "SELECT * FROM workspace_vector_attempts WHERE owner_user_id=%s "
            "AND workspace_id=%s AND source_id=%s AND job_uuid=%s FOR UPDATE",
            (request.scope.owner_user_id, discovered["workspace_id"], discovered["source_id"], job_uuid),
        ).fetchone()
        if not locked:
            raise RuntimeError("workspace vector pointer changed during admission")
        row = dict(locked)
    payload = vector.validate_vector_payload(
        {**json.loads(row["settings_json"]), "media_generation": row["media_generation"]}
    )
    target = {
        "domain": vector.DOMAIN, "resource": vector.RESOURCE, "job_type": vector.JOB_TYPE,
        "uuid": row["job_uuid"], "queue": row["queue"], "owner_user_id": row["owner_user_id"],
        "resource_authority_uuid": row["authority_uuid"], "resource_generation": row["resource_generation"],
        "resource_settings_json": row["settings_json"], "resource_settings_fingerprint": row["settings_fingerprint"],
        "status": row["status"], "payload": payload, "idempotency_key": None, "archived": True,
    }
    _validate_target(target, head, command, request)
    _job_payload(target)
    active = row["status"] in ("queued", "processing")
    if (
        str(UUID(row["job_uuid"])) != row["job_uuid"]
        or any(row[key] != payload[key] for key in ("workspace_id", "source_id", "media_uuid", "binding_revision"))
        or active != (head["active_job_uuid"] == row["job_uuid"])
        or (active and row["resource_generation"] != head["generation"])
        or (active and row["phase"] not in ("reserved", "dispatched", "publishing", "reconciling"))
        or (not active and row["phase"] != "settled")
        or row["status"] not in ("queued", "processing", "failed", "cancelled", "completed", "quarantined")
    ):
        raise RuntimeError("workspace vector attempt authority is invalid")

    # Generic prune can remove a settled Job after receipt expiry. Never fall back
    # to a numeric ID, and never turn a duplicate UUID into a missing target.
    if job is None and active:
        raise RuntimeError("active workspace vector Job is missing")
    if job is not None:
        if (
            any(job[key] != value for key, value in target.items() if key not in ("payload", "archived"))
            or _job_payload(job) != payload
            or (active and job["archived"])
        ):
            raise RuntimeError("workspace vector attempt does not match its Job")
        target = job
    return {**target, "removed_at": row["removed_at"], "media_generation": row["media_generation"]}


def _authorized_successor(current: dict[str, Any] | None, payload: dict[str, Any]) -> bool:
    """Check the exact preceding epoch, independently of transient queue and reservation."""
    predecessor = payload["predecessor_uuid"]
    action = payload["action"]
    if current is None:
        return action == "initial" and predecessor is None
    if current["uuid"] != predecessor or current["removed_at"] is not None:
        return False
    old = json.loads(current["resource_settings_json"])
    same = all(old[key] == payload[key] for key in ("media_uuid", "binding_revision"))
    if action == "initial":
        # The policy found no usable proof for this publication or a newer head
        # (e.g. an intentional deletion), without a change of source binding.
        return not same or (
            current["status"] == "completed" and payload["generation"] is not None
            and current["media_generation"] <= payload["generation"] < payload["media_generation"]
        )
    if not same:
        return False
    if action == "retry":
        return current["status"] in ("failed", "cancelled")
    return bool(current["status"] == "completed" and payload["generation"] == current["media_generation"])


def _creation_gate(store: ResourceAdmissionStore, queue: str, deployment_id: str) -> ResourceAdmission | None:
    """Check route controls only for an otherwise eligible new attempt."""
    from .vector_capabilities import vector_worker_available

    try:
        configured = vector.resolve_vector_queue()
    except ValueError:
        configured = None
    if configured != queue:
        return ResourceAdmission(
            "rejected", None, AdmissionResult.rejected(
                AdmissionRejectionReason.POLICY_REJECTED, message="Workspace vector indexing disabled or route invalid"
            )
        )
    p = store.marker
    flags = store.execute(
        f"SELECT paused,drain FROM job_queue_controls WHERE domain={p} AND queue={p}",  # nosec B608
        (vector.DOMAIN, queue),
    ).fetchone()
    if flags and flags["drain"]:
        reason = AdmissionRejectionReason.QUEUE_DRAINING
        message = "Workspace vector queue draining"
    elif flags and flags["paused"]:
        reason = AdmissionRejectionReason.QUEUE_PAUSED
        message = "Workspace vector queue paused"
    elif not vector_worker_available(store, queue=queue, deployment_id=deployment_id):
        reason = AdmissionRejectionReason.DEPENDENCY_BLOCKED
        message = "Compatible workspace vector worker unavailable"
    else:
        return None
    return ResourceAdmission("rejected", None, AdmissionResult.rejected(reason, message=message))


def lookup_vector_admission(
    store: ResourceAdmissionStore,
    *,
    head: dict[str, Any],
    command: CreateJobCommand,
    request: ResourceAdmissionRequest,
    now: datetime,
    replay_only: bool = False,
) -> ResourceAdmission | None:
    """Resolve immutable replays before allowing generic owner arbitration or creation."""
    payload = vector.validate_vector_payload(command.payload)
    encoded = contracts.canonical_settings_json(vector.canonical_vector_settings(payload))
    key = vector.vector_request_key(payload)
    if request.request_key != key or contracts.canonical_settings_json(request.canonical_settings) != encoded:
        raise ValueError("workspace vector request does not match command")
    source = (request.scope.owner_user_id, payload["workspace_id"], payload["source_id"])
    p = store.marker
    where = f"owner_user_id={p} AND workspace_id={p} AND source_id={p}"
    row = store.execute(
        f"SELECT * FROM workspace_vector_attempts WHERE {where}", source  # nosec B608 - fixed predicate.
    ).fetchone()
    receipt = store.receipt(request.scope, hashlib.sha256(key.encode("ascii")).hexdigest(), now)
    if row is None:
        if receipt is not None or store.execute(
            f"SELECT 1 FROM workspace_vector_epochs WHERE {where}", source  # nosec B608 - fixed predicate.
        ).fetchone():
            return ResourceAdmission("request_conflict", None, None)

    # Resolve older aliases without holding the current pointer. The owner head
    # serializes successors and pruning; terminal historical Jobs cannot be claimed.
    historical = None
    if receipt is not None:
        if receipt["settings_json"] != encoded or receipt["settings_fingerprint"] != key:
            raise RuntimeError("workspace vector receipt settings are invalid")
        if receipt["job_uuid"] != row["job_uuid"]:
            historical = store.resolve_job(request.scope, receipt["job_uuid"])
            _validate_target(historical, head, command, request)
            _job_payload(historical)
            if (
                historical["resource_settings_json"] != encoded
                or historical["status"] in ("queued", "processing")
            ):
                raise RuntimeError("workspace vector receipt target is invalid")
        elif row["settings_json"] != encoded:
            raise RuntimeError("workspace vector receipt does not match current attempt")
    if receipt is None and head["active_job_uuid"] and (row is None or row["settings_json"] != encoded):
        # Generic arbitration must also acquire Job locks without a pointer lock.
        return None
    current = _current_target(store, head, command, request, dict(row)) if row else None
    if historical is not None:
        if current is None or historical["resource_generation"] >= current["resource_generation"]:
            raise RuntimeError("workspace vector receipt generation is invalid")
        return ResourceAdmission("request_replayed", historical, None)
    if current and current["resource_settings_json"] == encoded:
        return ResourceAdmission("request_replayed", current, None)
    if replay_only:
        return None
    if not _authorized_successor(current, payload):
        return ResourceAdmission("request_conflict", None, None)
    return _creation_gate(store, command.queue, payload["deployment_id"])


def find_vector_replay(
    store: ResourceAdmissionStore, *, owner_user_id: str, workspace_id: str, source_id: str,
    offer_revision: str, now: datetime,
) -> dict[str, Any] | None:
    """Recover the private canonical settings behind a public revision, never creating work."""
    scope = contracts.ResourceScope(vector.DOMAIN, owner_user_id, vector.RESOURCE)
    lock = " FOR UPDATE" if store.postgres else ""
    head = store.execute(
        f"SELECT * FROM job_resource_heads WHERE {store.scope_where}{lock}",  # nosec B608
        store.scope_values(scope),
    ).fetchone()
    if head is None:
        return None
    current = read_vector_attempts(
        store, owner_user_id=owner_user_id, workspace_id=workspace_id, source_ids=[source_id],
    ).get(source_id)
    if current is None:
        return None
    settings = json.loads(current["settings_json"])
    if settings["offer_revision"] != offer_revision:
        # The wire command intentionally omits the route and predecessor epoch
        # needed to derive the private request key. Search only retained aliases
        # for this owner/resource, then verify the full key and target below.
        p = store.marker
        revision = (
            "settings_json::jsonb->>'offer_revision'" if store.postgres
            else "json_extract(settings_json,'$.offer_revision')"
        )
        rows = store.execute(
            f"SELECT settings_json FROM job_resource_request_receipts WHERE {store.scope_where} "  # nosec B608
            f"AND expires_at>{p} AND {revision}={p} LIMIT 2",
            (*store.scope_values(scope), store.timestamp(now), offer_revision),
        ).fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise RuntimeError("ambiguous workspace vector receipt")
        settings = json.loads(rows[0]["settings_json"])
    if (settings["owner_user_id"], settings["workspace_id"], settings["source_id"]) != (
        owner_user_id, workspace_id, source_id,
    ):
        return None
    # Reservation and queue do not participate in consent. The lookup validates
    # the actual winning payload (including its reservation) against Jobs.
    payload = {**settings, "media_generation": current["media_generation"]}
    command = CreateJobCommand(vector.DOMAIN, current["queue"], vector.JOB_TYPE, payload, owner_user_id)
    request = ResourceAdmissionRequest(scope, settings, vector.vector_request_key(payload))
    result = lookup_vector_admission(
        store, head=dict(head), command=command, request=request, now=now, replay_only=True,
    )
    if result is None or result.kind != "request_replayed" or not result.job:
        raise RuntimeError("unverifiable workspace vector receipt")
    return {"uuid": result.job["uuid"], "status": result.job["status"], "settings": settings}


def read_vector_attempts(
    store: ResourceAdmissionStore, *, owner_user_id: str, workspace_id: str, source_ids: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Read owner-local status in bounded indexed pages, without scanning Jobs."""
    sources = iter(source_ids)
    p = store.marker
    attempts: dict[str, dict[str, Any]] = {}
    while page := tuple(islice(sources, 128)):
        rows = store.execute(
            "SELECT v.*, j.id AS job_id, j.status AS live_status, j.error_code, j.progress_percent "  # nosec B608 - bound values only.
            "FROM workspace_vector_attempts v LEFT JOIN jobs j ON j.uuid=v.job_uuid "
            "AND j.owner_user_id=v.owner_user_id AND j.resource_authority_uuid=v.authority_uuid "
            "AND j.resource_generation=v.resource_generation AND j.resource_settings_fingerprint=v.settings_fingerprint "
            f"AND j.domain={p} AND j.job_type={p} WHERE v.owner_user_id={p} "
            f"AND v.workspace_id={p} AND v.source_id IN ({','.join([p] * len(page))}) AND v.removed_at IS NULL",
            (vector.DOMAIN, vector.JOB_TYPE, owner_user_id, workspace_id, *page),
        ).fetchall()
        attempts.update((row["source_id"], dict(row)) for row in rows)
    return attempts


def mark_vector_removed(
    store: ResourceAdmissionStore, *, owner_user_id: str, workspace_id: str, source_id: str, job_uuid: str
) -> bool:
    """Fence removal to the observed UUID; repeated notifications cannot extend retention."""
    p = store.marker
    clock = "clock_timestamp()" if store.postgres else "CURRENT_TIMESTAMP"
    result = store.execute(
        f"UPDATE workspace_vector_attempts SET removed_at={clock} "  # nosec B608 - fixed SQL and placeholders.
        f"WHERE owner_user_id={p} AND workspace_id={p} AND source_id={p} AND job_uuid={p} AND removed_at IS NULL",
        (owner_user_id, workspace_id, source_id, job_uuid),
    )
    return bool(result.rowcount == 1)


def prune_vector_attempts(store: ResourceAdmissionStore) -> int:
    """Keep 24 hours after both removal and settlement, according to database time."""
    cutoff = "clock_timestamp() - interval '24 hours'" if store.postgres else "datetime('now','-24 hours')"
    removed = store.execute(
        "DELETE FROM workspace_vector_attempts WHERE phase='settled' "  # nosec B608 - fixed database clock.
        "AND status IN ('completed','failed','cancelled','quarantined') "
        f"AND removed_at<={cutoff} AND updated_at<={cutoff} "
        "RETURNING owner_user_id,workspace_id,source_id"
    ).fetchall()
    p = store.marker
    for row in removed:
        store.execute(
            f"DELETE FROM workspace_vector_epochs WHERE owner_user_id={p} AND workspace_id={p} AND source_id={p}",  # nosec B608
            (row["owner_user_id"], row["workspace_id"], row["source_id"]),
        )
    return len(removed)
