"""Join workspace sources, lease-owned attempts and Media receipts without indexing on read."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from loguru import logger

from .. import workspace_vector_contract as contract
from ..AuthNZ.principal_model import AuthPrincipal
from ..DB_Management.media_db.api import VectorSnapshot, read_vector_snapshot
from ..DB_Management.media_db.errors import InputError
from ..DB_Management.media_vector_proof import VectorProof, VectorSpace
from ..DB_Management.scope_context import scoped_context
from ..Jobs.manager import JobManager
from ..testing import is_truthy
from . import vector_policy as policy
from .status_projection import _is_active_job, _summarize_sources
from .vector_limits import plan_batches, snapshot_refusal
from .vector_provider import ApprovedRoute
from .vector_recheck import read_vector_state, read_vector_status_state

# A tag or digest is a name. An address, a key or "user:password@" is not, wherever it stands.
# The confirmation in the UI applies the same rule.
_PRIVATE_LABEL = re.compile(r"//|(^|[^a-z0-9])(sk-|bearer )|:[^@]*@", re.IGNORECASE)


@dataclass(frozen=True)
class _Access:
    principal: AuthPrincipal
    writable: bool
    route: ApprovedRoute | None
    deployment: str | None
    blocked: str | None
    # A read that may not offer paid work withholds it. Nothing about the source blocks it.
    offers: bool = True


def _worker_ready(manager: JobManager, queue: str, deployment: str) -> str | None:
    """Presence is advisory. Jobs repeats these checks under the admission lock."""
    flags = manager.get_queue_flags(contract.DOMAIN, queue)
    if flags["paused"] or flags["drain"]:
        return "vector_queue_paused"
    if not manager.vector_worker_available(queue=queue, deployment_id=deployment):
        return "vector_worker_unavailable"
    return None


async def _access(
    principal: AuthPrincipal, workspace: dict[str, Any], manager: JobManager | None, allow_paid: bool,
) -> _Access:
    """Resolve policy once per response, never per row or by probing a provider."""
    writable = not (workspace.get("archived") or workspace.get("native_chat_admission_closed"))
    try:
        live = await policy.authorized_vector_owner(principal)
    except (PermissionError, RuntimeError):
        writable = False
        live = principal
    if not allow_paid:
        return _Access(live, writable, None, None, None, offers=False)
    try:
        route = await policy.resolve_approved_route(live, refresh=False)
    except (RuntimeError, ValueError, PermissionError):
        return _Access(live, writable, None, None, "vector_route_unavailable")
    if not writable or manager is None:
        return _Access(live, writable, route, None, "vector_permission_denied" if not writable else "jobs_unavailable")
    try:
        deployment = await asyncio.to_thread(policy.vector_deployment_id)
        queue = contract.resolve_vector_queue()
        blocked = await asyncio.to_thread(_worker_ready, manager, queue, deployment)
    except Exception:  # noqa: BLE001 - no backend diagnostic or credential in the response
        return _Access(live, writable, route, None, "vector_worker_unavailable")
    return _Access(live, writable, route, deployment, blocked)


def _attempt_status(
    row: dict[str, Any], attempt: dict[str, Any], access: _Access, index: dict[str, Any],
) -> None:
    """Expose only the exact source's sanitized pointer, never raw Job settings or error text."""
    status = attempt["status"]
    active = attempt["phase"] != "settled"
    if active:
        if attempt.get("live_status") != status:
            index.update(activity="unknown", reason="jobs_unavailable")
            return
        index["activity"] = (
            "verifying" if attempt["phase"] in {"publishing", "reconciling"}
            else "queued" if status == "queued" else "processing"
        )
        index["reason"] = "vector_" + index["activity"]
        if access.blocked in {"vector_worker_unavailable", "vector_queue_paused", "vector_route_unavailable"}:
            index["reason"] = access.blocked
        elif access.deployment and json.loads(attempt["settings_json"])["deployment_id"] != access.deployment:
            index["reason"] = "vector_worker_unavailable"
    elif status in {"failed", "cancelled", "quarantined"}:
        index["activity"] = "cancelled" if status == "cancelled" else "failed"
        index["reason"] = "vector_index_" + index["activity"]
        if attempt.get("error_code") == "workspace_vector_dispatch_uncertain" or (
            status == "failed" and not attempt.get("live_status")
        ):
            index["reason"] = "vector_dispatch_uncertain"
    ingest = row.get("job")
    if not active and ingest and _is_active_job(ingest):
        return
    if active or status != "completed":
        row["job"] = {"uuid": attempt["job_uuid"], "status": status, "job_type": contract.JOB_TYPE}
        progress = attempt.get("progress_percent")
        if active:
            row["job"]["id"] = attempt["job_id"]
            if isinstance(progress, (int, float)) and 0 <= progress <= 100:
                row["job"]["progress_percent"] = progress


def _usable_proof(proof: VectorProof, route: ApprovedRoute | None) -> bool:
    """Free command responses also need query compatibility, never a paid route lookup."""
    space = VectorSpace.from_proof(proof)
    if route:
        return space == route.space
    from ..Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config
    from ..RAG.rag_service.vector_search_space import resolve_vector_space

    try:
        return resolve_vector_space(get_embedding_config(), space.provider, space.model, space.dimensions) == space
    except (RuntimeError, ValueError, OSError):
        return False


def _project_row(
    row: dict[str, Any], added_at: str, snapshot: VectorSnapshot, access: _Access,
    attempts: dict[str, dict[str, Any]] | None, proof: VectorProof | None, generation: int | None,
    *, storage_verified: bool,
) -> None:
    """Project one bounded snapshot. Its chunk text must not survive the read."""
    owner = str(access.principal.user_id)
    workspace_id, source_id = row["workspace_id"], row["id"]
    index = row["vector_index"] = {
        "availability": "needs_indexing", "activity": "idle", "reason": "vector_needs_indexing",
    }
    current = attempts.get(source_id) if attempts is not None else None
    if current and (
        current["owner_user_id"] != owner or current["workspace_id"] != workspace_id
        or current["source_id"] != source_id or current["removed_at"] is not None
    ):
        raise ValueError("vector_pointer_mismatch")
    # Unfinished work holds the owner's only slot, so show it even after the source changed.
    if current and (current["phase"] != "settled" or (
        current["media_uuid"] == snapshot.media_uuid and policy.matches_source_binding(
            current["binding_revision"], owner, workspace_id, source_id, snapshot, added_at,
        )
    )):
        _attempt_status(row, current, access, index)
    if attempts is None:
        index.update(activity="unknown", reason="jobs_unavailable")
    uncertain_charge = index["reason"] == "vector_dispatch_uncertain"
    _project_availability(
        row, added_at, snapshot, access, current, proof, generation,
        storage_verified=storage_verified, attempts_known=attempts is not None,
    )
    # A queue, route or repair blocker may withhold an action, but it cannot
    # establish that the preceding attempt was free.
    if uncertain_charge:
        if not index.get("action") and index["reason"] not in {
            "vector_ready", "vector_dispatch_uncertain", "vector_repair_required",
        }:
            index["blocked_reason"] = index["reason"]
        index["reason"] = "vector_dispatch_uncertain"


def _project_availability(
    row: dict[str, Any], added_at: str, snapshot: VectorSnapshot, access: _Access,
    current: dict[str, Any] | None, proof: VectorProof | None, generation: int | None,
    *, storage_verified: bool, attempts_known: bool,
) -> None:
    """Resolve storage coverage and allowed actions separately from prior attempt costs."""
    owner = str(access.principal.user_id)
    workspace_id, source_id = row["workspace_id"], row["id"]
    index = row["vector_index"]
    active = bool(current and current["phase"] != "settled")

    if proof and (
        proof.media_id != snapshot.media_id or proof.media_uuid != snapshot.media_uuid
        or proof.input_revision != snapshot.input_revision or proof.generation != generation
        or proof.chunks != len(snapshot.chunks)
    ):
        proof = None
    if not storage_verified:
        index.update(availability="unknown", reason="vector_storage_unavailable")
        if proof and access.writable and not active:
            index.update(
                action="recheck", generation=proof.generation,
                offer_revision=policy.recheck_revision(owner, workspace_id, source_id, snapshot, added_at, proof),
            )
        return
    route = access.route
    if proof:
        space = VectorSpace(proof.provider, proof.model, proof.dimensions, proof.space_fingerprint)
        if route and space != route.space:
            proof = None
    if proof and proof.valid:
        if _usable_proof(proof, route):
            index.update(availability="ready", verified_at=proof.verified_at)
            row["readiness"]["vector_ready"] = True
            if row["state"] == "partially_queryable" and row["readiness"]["fts_ready"]:
                row.update(state="queryable", status_reason="ready", progress_message=None, next_action=None)
            if not active and attempts_known:
                index["reason"] = "vector_ready"
        else:
            index.update(availability="unknown", reason=access.blocked or "vector_refresh_required")
        if access.writable and not active:
            index.update(
                action="recheck", generation=proof.generation,
                offer_revision=policy.recheck_revision(owner, workspace_id, source_id, snapshot, added_at, proof),
            )
        return
    if proof and proof.valid is False:
        index["availability"] = "repair_required"
        if not active:
            index["reason"] = "vector_repair_required"
    if active or not attempts_known or not access.offers:
        return
    if access.blocked or not route or not access.deployment:
        index["reason"] = access.blocked or "vector_route_unavailable"
        if not route and not proof:
            index["availability"] = "unknown" if generation else "not_configured"
        return
    try:
        plan_batches(snapshot, route)
        offer = policy.build_vector_offer(
            access.principal, workspace_id, source_id, snapshot, added_at, access.deployment,
            route, proof, current, generation,
        )
    except ValueError as exc:
        if str(exc) == "vector_chunk_too_long":
            index.update(availability="unsupported", reason="vector_chunk_too_long")
        elif str(exc) in {"vector_limit", "vector_input_limit"}:
            index.update(availability="unsupported", reason="vector_limit")
        else:
            index.update(availability="unknown", reason="vector_proof_uncertain")
        return
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ /:@-]{0,127}", label)
        or _PRIVATE_LABEL.search(label)
        for label in (route.space.provider, route.space.model)
    ):
        index.update(reason="vector_route_unavailable")
        return
    index.update(
        action=offer.action, offer_revision=offer.offer_revision, provider=route.space.provider,
        model=route.space.model, destination=route.destination,
    )
    if offer.action in {"retry", "rebuild"}:
        index["predecessor_uuid"] = offer.predecessor_uuid
    if offer.action == "rebuild":
        index["generation"] = offer.generation


def _project(
    access: _Access, workspace_id: str, sources: list[dict[str, Any]], projection: dict[str, Any],
    media_db: Any, jm: JobManager | None,
) -> dict[str, Any]:
    """One bounded Jobs lookup and one journal snapshot; materialize at most one source at a time."""
    owner = str(access.principal.user_id)
    rows = projection["sources"]
    epochs = {source["id"]: str(source["added_at"]) for source in sources}
    attempts = None
    if jm is not None:
        try:
            with jm.scoped_rls_context(is_admin=False, domain_allowlist=contract.DOMAIN, owner_user_id=owner):
                attempts = jm.read_vector_attempts(owner_user_id=owner, workspace_id=workspace_id, source_ids=list(epochs))
        except Exception:  # noqa: BLE001 - an incomplete read must not authorize retries
            logger.warning("Workspace vector attempt snapshot unavailable")
    media_ids = [row["media_id"] for row in rows if row.get("media_id")]
    storage_verified = True
    try:
        heads, evidence, uncertain = read_vector_status_state(owner, media_ids)
    except RuntimeError:
        # A retained journal can authorize readback, never readiness or billable work.
        storage_verified = False
        uncertain = set()
        try:
            heads, evidence = read_vector_state(owner, media_ids, verify_collection=False)
        except RuntimeError:
            heads, evidence = {}, {}
    selected_spaces: set[VectorSpace] = set()
    for row in rows:
        media_id = row.get("media_id")
        if not media_id or row["state"] == "missing_media" or media_db is None:
            row["vector_index"] = {"availability": "unsupported", "activity": "idle", "reason": "vector_source_unavailable"}
            continue
        try:
            snapshot = read_vector_snapshot(media_db, media_id)
            _project_row(
                row, epochs[row["id"]], snapshot, access, attempts, evidence.get(media_id),
                heads[media_id][0] if media_id in heads else None,
                storage_verified=storage_verified and media_id not in uncertain,
            )
            if row["selected"] and row["vector_index"]["availability"] == "ready":
                selected_spaces.add(VectorSpace.from_proof(evidence[media_id]))
        except InputError as exc:
            row["vector_index"] = {
                "availability": "unsupported", "activity": "idle", "reason": snapshot_refusal(exc),
            }
            current = attempts.get(row["id"]) if attempts else None
            if current and current["phase"] != "settled":
                _attempt_status(row, current, access, row["vector_index"])
        except Exception:  # noqa: BLE001 - isolate a single unreadable row from siblings and text search
            logger.warning("Workspace vector status unavailable for one source")
            row["vector_index"] = {"availability": "unknown", "activity": "unknown", "reason": "vector_status_unavailable"}
        if row["vector_index"]["activity"] in {"queued", "processing", "verifying"}:
            projection["active_jobs"].append(row["job"])
    projection["summary"] = _summarize_sources(rows, compatible=len(selected_spaces) <= 1)
    return projection


async def enrich_vector_status(
    principal: AuthPrincipal | None, workspace_id: str, sources: list[dict[str, Any]], projection: dict[str, Any],
    *, media_db: Any, jm: JobManager | None, workspace: dict[str, Any], allow_paid: bool = True,
) -> dict[str, Any]:
    """Common read path for context, source status and command responses."""
    if not sources or not is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        return projection
    if not principal or type(principal.user_id) is not int or principal.user_id <= 0:
        return projection
    with scoped_context(user_id=principal.user_id, is_admin=False):
        access = await _access(principal, workspace, jm, allow_paid)
        return await asyncio.to_thread(_project, access, workspace_id, sources, projection, media_db, jm)
