"""Owner-confirmed workspace vector indexing and provider-free proof checks."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, Literal

import asyncpg

from .. import workspace_vector_contract as contract
from ..AuthNZ.principal_model import AuthPrincipal
from ..DB_Management.backends.base import DatabaseError
from ..DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from ..DB_Management.jobs_exception_policy import _JOB_NONCRITICAL_EXCEPTIONS
from ..DB_Management.media_db.api import VectorSnapshot
from ..DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from ..DB_Management.media_vector_publication import reserve_media_generation
from ..DB_Management.scope_context import scoped_context
from ..exceptions import raise_detached_error
from ..Jobs.manager import JobManager
from ..Jobs.operations.contracts import AdmissionRejectionReason, CreateJobCommand
from ..Jobs.resource_contracts import ResourceAdmissionRequest, ResourceScope
from ..testing import is_truthy
from . import vector_policy as policy
from . import vector_publication

_COMMAND_FAILURES = (
    *_JOB_NONCRITICAL_EXCEPTIONS,
    DatabaseError,
    MediaDatabaseError,
    CharactersRAGDBError,
    asyncpg.PostgresError,
)


@dataclass(frozen=True, slots=True)
class VectorCommandResult:
    """Historical command outcome; the response projects current readiness separately."""

    outcome: Literal["accepted", "replayed", "checked"]
    job_uuid: str | None
    active: bool


class VectorCommandError(Exception):
    """Only stable, non-sensitive failure codes may cross the API boundary."""

    def __init__(self, status_code: int, code: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code


def _confirm(command: dict[str, Any], settings: dict[str, Any]) -> None:
    """Initial's implicit epoch and proof generation are never public command fields."""
    action = settings["action"]
    expected = {"action": action, "offer_revision": settings["offer_revision"]}
    if action in ("retry", "rebuild"):
        expected["predecessor_uuid"] = settings["predecessor_uuid"]
    if action in ("rebuild", "recheck"):
        expected["generation"] = settings["generation"]
    if expected != command or ("generation" in command and type(command["generation"]) is not int):
        raise VectorCommandError(409, "vector_refresh_required")


def _replay(
    manager: JobManager,
    owner: str,
    workspace_id: str,
    source_id: str,
    command: dict[str, Any],
    snapshot: VectorSnapshot,
    added_at: str,
) -> VectorCommandResult | None:
    """Check current authority's input against the actual retained command, not today's route."""
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=contract.DOMAIN, owner_user_id=owner):
        receipt = manager.find_vector_replay(
            owner_user_id=owner,
            workspace_id=workspace_id,
            source_id=source_id,
            offer_revision=command["offer_revision"],
        )
    if receipt is None:
        return None
    settings = receipt["settings"]
    _confirm(command, settings)
    if settings["media_uuid"] != snapshot.media_uuid or not policy.matches_source_binding(
        settings["binding_revision"],
        owner,
        workspace_id,
        source_id,
        snapshot,
        added_at,
    ):
        raise VectorCommandError(409, "vector_refresh_required")
    return VectorCommandResult("replayed", receipt["uuid"], receipt["status"] in ("queued", "processing"))


def _reserve_generation(owner: str) -> int:
    """Reserve on the same persistent owner journal used for publication."""
    return reserve_media_generation(owner, vector_publication._storage())


def _admit(manager: JobManager, offer: policy.VectorOffer) -> VectorCommandResult:
    """Only a freshly approved command may enter Jobs' serialized admission path."""
    owner = offer.owner_user_id
    queue = contract.resolve_vector_queue()
    payload = offer.payload(_reserve_generation(owner))
    command = CreateJobCommand(
        contract.DOMAIN,
        queue,
        contract.JOB_TYPE,
        payload,
        owner,
        priority=5,
        max_retries=1,
    )
    request = ResourceAdmissionRequest(
        ResourceScope(contract.DOMAIN, owner, contract.RESOURCE),
        contract.canonical_vector_settings(payload),
        contract.vector_request_key(payload),
    )
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=contract.DOMAIN, owner_user_id=owner):
        result = manager.admit_resource_job(command, request=request)
    if result.kind == "active_conflict":
        raise VectorCommandError(409, "vector_busy")
    if result.kind == "request_conflict":
        raise VectorCommandError(409, "vector_refresh_required")
    if result.rejection:
        reason = result.rejection.admission_rejection_reason
        if reason in (AdmissionRejectionReason.QUOTA_EXCEEDED, AdmissionRejectionReason.FAIR_SHARE_LIMIT):
            raise VectorCommandError(429, "vector_quota_exceeded")
        raise VectorCommandError(503, "vector_worker_unavailable")
    if not result.job or result.kind not in ("created", "request_replayed", "active_reused"):
        raise VectorCommandError(503, "vector_unavailable")
    outcome: Literal["accepted", "replayed"] = "accepted" if result.kind == "created" else "replayed"
    return VectorCommandResult(outcome, result.job["uuid"], result.job["status"] in ("queued", "processing"))


def _recheck(
    owner: str,
    workspace_id: str,
    source_id: str,
    command: dict[str, Any],
    snapshot: VectorSnapshot,
    added_at: str,
) -> VectorCommandResult:
    """Match current journal evidence before attempting a bounded, provider-free readback."""
    from .vector_recheck import read_recheck_candidate, recheck_vectors

    proof, observed_root = read_recheck_candidate(owner, snapshot.media_id)
    if proof is None or proof.generation != command["generation"]:
        raise VectorCommandError(409, "vector_refresh_required")
    revision = policy.recheck_revision(owner, workspace_id, source_id, snapshot, added_at, proof)
    _confirm(command, {"action": "recheck", "offer_revision": revision, "generation": proof.generation})
    checked = recheck_vectors(owner, snapshot, proof, observed_root=observed_root)
    if checked.generation != proof.generation or checked.media_id != snapshot.media_id:
        raise VectorCommandError(409, "vector_refresh_required")
    return VectorCommandResult("checked", None, False)


async def _submit(
    principal: AuthPrincipal,
    workspace_id: str,
    source_id: str,
    command: dict[str, Any],
) -> VectorCommandResult:
    """Authorize before disclosing a receipt, even if its original provider is now unavailable."""
    source = await policy.authorized_vector_source(principal, workspace_id, source_id)
    owner = str(principal.user_id)
    with scoped_context(user_id=principal.user_id, is_admin=False):
        if command["action"] == "recheck":
            return await asyncio.to_thread(_recheck, owner, workspace_id, source_id, command, *source)
        manager = await asyncio.to_thread(JobManager)
        args = (manager, owner, workspace_id, source_id, command)
        replay = await asyncio.to_thread(_replay, *args, *source)
        if replay:
            return replay
        try:
            offer = await policy.resolve_vector_offer(principal, workspace_id, source_id)
            _confirm(
                command,
                {
                    "action": offer.action,
                    "offer_revision": offer.offer_revision,
                    "predecessor_uuid": offer.predecessor_uuid,
                    "generation": offer.generation,
                },
            )
        except (ValueError, RuntimeError, VectorCommandError):
            # A concurrent winner can change the policy precondition during preflight.
            source = await policy.authorized_vector_source(principal, workspace_id, source_id)
            replay = await asyncio.to_thread(_replay, *args, *source)
            if replay:
                return replay
            raise
        return await asyncio.to_thread(_admit, manager, offer)


async def submit_vector_command(
    principal: AuthPrincipal,
    workspace_id: str,
    source_id: str,
    command: dict[str, Any],
) -> VectorCommandResult:
    """Execute a schema-validated command without disclosing provider or database failures."""
    if not is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        raise VectorCommandError(503, "vector_disabled")
    try:
        return await _submit(principal, workspace_id, source_id, dict(command))
    except VectorCommandError:
        raise
    except _COMMAND_FAILURES as exc:
        code = str(exc)
        if code == "vector_permission_denied":
            raise_detached_error(VectorCommandError(403, code))
        if code == "vector_source_unavailable":
            raise_detached_error(VectorCommandError(404, code))
        if code == "vector_chunk_too_long":
            raise_detached_error(VectorCommandError(413, code))
        if code in ("vector_limit", "vector_input_limit", "media_vector_input_invalid"):
            raise_detached_error(VectorCommandError(413, "vector_limit"))
        if code == "vector_quota_exceeded":
            raise_detached_error(VectorCommandError(429, code))
        if code in ("vector_busy", "vector_refresh_required", "vector_proof_uncertain", "vector_already_indexed"):
            raise_detached_error(VectorCommandError(409, code))
        if code in ("media_vector_route_changed", "vector_route_changed"):
            raise_detached_error(VectorCommandError(409, "vector_refresh_required"))
        raise_detached_error(VectorCommandError(503, "vector_unavailable"))
