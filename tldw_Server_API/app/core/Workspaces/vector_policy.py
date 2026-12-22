"""Live owner authority and consent for workspace source indexing (ADR-351)."""

from __future__ import annotations

import asyncio
import hmac
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

import asyncpg

from .. import workspace_vector_contract as contract
from ..AuthNZ.account_lock import is_security_locked
from ..AuthNZ.crypto_utils import derive_hmac_key
from ..AuthNZ.db_config import get_auth_db_config, get_configured_user_database
from ..AuthNZ.exceptions import UserRegistrationException
from ..AuthNZ.org_rbac import resolve_scoped_permissions
from ..AuthNZ.orgs_teams import list_active_scope_memberships_for_user
from ..AuthNZ.permissions import WORKSPACES_SOURCES_INDEX
from ..AuthNZ.principal_model import AuthPrincipal
from ..AuthNZ.settings import get_settings
from ..Character_Chat import chacha_db_provider
from ..DB_Management.backends.base import DatabaseError
from ..DB_Management.ChaChaNotes_DB import CharactersRAGDB
from ..DB_Management.media_db.api import VectorSnapshot, read_vector_snapshot
from ..DB_Management.media_db.errors import InputError
from ..DB_Management.media_db.runtime.validation import require_media_database_like
from ..DB_Management.media_vector_proof import VectorProof, VectorSpace
from ..DB_Management.scope_context import get_scope, scoped_context
from ..Jobs.manager import JobManager
from ..Jobs.resource_contracts import ResourceAttempt, ResourceScope, settings_fingerprint
from ..Provider_Credentials import llm_provider_overrides as overrides
from ..testing import is_truthy
from .vector_limits import plan_batches
from .vector_provider import ApprovedRoute, embedding_deployment_revision, resolve_approved_route
from .vector_publication import preflight_vectors, vector_storage_id


@dataclass(frozen=True, slots=True)
class VectorOffer:
    """A server-computed paid command, excluding the not-yet-reserved Media generation."""

    owner_user_id: str
    workspace_id: str
    source_id: str
    snapshot: VectorSnapshot = field(repr=False)
    route: ApprovedRoute = field(repr=False)
    deployment_id: str
    binding_revision: str
    offer_revision: str
    action: str
    predecessor_uuid: str | None
    generation: int | None

    def payload(self, media_generation: int) -> dict[str, Any]:
        """Keep all content, operational settings and provider material out of Jobs."""
        return contract.validate_vector_payload({
            "version": 1,
            "owner_user_id": self.owner_user_id,
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "media_uuid": self.snapshot.media_uuid,
            "binding_revision": self.binding_revision,
            "offer_revision": self.offer_revision,
            "deployment_id": self.deployment_id,
            "action": self.action,
            "predecessor_uuid": self.predecessor_uuid,
            "generation": self.generation,
            "media_generation": media_generation,
        })


def vector_deployment_id() -> str:
    """Require compatible persistent storage, AuthNZ authority and a usable policy snapshot."""
    settings = get_settings()
    if not is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        raise RuntimeError("vector_disabled")
    if overrides.llm_provider_overrides_status() != "healthy":
        raise RuntimeError("vector_policy_unavailable")
    identity: dict[str, object] = {"version": 1, "auth_mode": settings.AUTH_MODE}
    if settings.AUTH_MODE == "single_user":
        if settings.SINGLE_USER_FIXED_ID <= 0 or WORKSPACES_SOURCES_INDEX not in settings.SINGLE_USER_DEFAULT_PERMISSIONS:
            raise PermissionError("vector_permission_denied")
        identity["owner"] = settings.SINGLE_USER_FIXED_ID
    elif settings.AUTH_MODE == "multi_user":
        config = get_auth_db_config().get_config()
        if config.sqlite_path and ":memory:" not in config.sqlite_path:
            identity["auth_db"] = config.sqlite_path
        else:
            url = urlsplit(config.connection_string or "")
            if not url.hostname or not url.path.strip("/"):
                raise RuntimeError("vector_policy_unavailable")
            identity["auth_db"] = [url.hostname, url.port or 5432, url.path]
    else:
        raise RuntimeError("vector_policy_unavailable")
    storage = vector_storage_id()
    if not isinstance(storage, str) or not storage.strip():
        raise RuntimeError("vector_storage_unavailable")
    # A key rotation must not strand an already-published attempt. Keep the
    # journal authority stable while requiring both tags for every paid claim.
    digest = settings_fingerprint({**identity, "storage": storage})
    key = derive_hmac_key()
    storage_tag = hmac.digest(key, b"workspace-vector-journal-v1:" + digest.encode(), "sha256").hex()
    revision = embedding_deployment_revision()
    paid_tag = hmac.digest(key, b"workspace-vector-paid-v1:" + revision.encode(), "sha256").hex()
    return storage_tag[:contract.RECOVERY_TAG_HEX] + paid_tag[contract.RECOVERY_TAG_HEX:]


def _account(owner: int) -> tuple[list[str], list[str]]:
    """Use the same configured role and direct override tables as request authentication."""
    db = get_configured_user_database(client_id="workspace_vector_policy")
    user = db.get_user(user_id=owner)
    if (
        not user or user.get("id") != owner or user.get("is_active") is not True
        or user.get("deleted") or user.get("deleted_at") or is_security_locked(user)
        or db.is_account_locked(owner)
    ):
        raise PermissionError("vector_permission_denied")
    permissions = db.get_user_permissions(owner)
    # A direct denial also vetoes scoped grants, which are merged after this read.
    if db.get_active_permission_overrides(owner).get(WORKSPACES_SOURCES_INDEX) is False:
        raise PermissionError("vector_permission_denied")
    return user["roles"], permissions


async def _live_owner(owner: int) -> AuthPrincipal:
    """Reconstruct only a reproducible user scope; never reuse request/admin claims."""
    settings = get_settings()
    if settings.AUTH_MODE == "single_user" and owner == settings.SINGLE_USER_FIXED_ID:
        principal = AuthPrincipal(
            kind="user", user_id=owner, subject="single_user",
            permissions=settings.SINGLE_USER_DEFAULT_PERMISSIONS,
        )
    elif settings.AUTH_MODE == "multi_user":
        try:
            roles, permissions = await asyncio.to_thread(_account, owner)
            memberships = await list_active_scope_memberships_for_user(owner)
            orgs = sorted({int(m["org_id"]) for m in memberships if m.get("org_id") is not None})
            teams = sorted({int(m["team_id"]) for m in memberships if m.get("team_id") is not None})
            scoped = await resolve_scoped_permissions(
                user_id=owner, org_ids=orgs, team_ids=teams,
                active_org_id=orgs[0] if len(orgs) == 1 else None,
                active_team_id=teams[0] if len(teams) == 1 else None,
            )
        except PermissionError:
            raise PermissionError("vector_permission_denied") from None
        except (
            DatabaseError, UserRegistrationException, sqlite3.Error, asyncpg.PostgresError,
            OSError, RuntimeError, ValueError, TypeError, KeyError,
        ):
            raise RuntimeError("vector_policy_unavailable") from None
        principal = AuthPrincipal(
            kind="user", user_id=owner, org_ids=orgs, team_ids=teams,
            active_org_id=scoped.active_org_id, active_team_id=scoped.active_team_id,
            roles=sorted(set(roles) - {"admin"}), permissions=sorted(set(permissions) | set(scoped.permissions)),
        )
    else:
        raise PermissionError("vector_permission_denied")
    if WORKSPACES_SOURCES_INDEX not in principal.permissions:
        raise PermissionError("vector_permission_denied")
    return principal


def _read_source(
    db: CharactersRAGDB, owner: int, workspace_id: str, source_id: str,
) -> tuple[VectorSnapshot, str]:
    """Fence the association read against source edits; Media verifies visibility and ownership."""
    from ...api.v1.API_Deps.DB_Deps import managed_media_db_for_owner

    if db.owner_user_id != str(owner):
        raise LookupError("vector_source_unavailable")
    with db.transaction() as conn:
        store = db.workspace_store
        workspace = store.get_workspace(workspace_id, conn=conn, for_update=True)
        if not workspace or workspace.get("archived") or workspace.get("native_chat_admission_closed"):
            raise LookupError("vector_source_unavailable")
        store.lock_workspace_for_content_write(conn, workspace_id)
        source = store.get_workspace_source(workspace_id, source_id)
        if not source or source["workspace_id"] != workspace_id or source["id"] != source_id:
            raise LookupError("vector_source_unavailable")
    try:
        with managed_media_db_for_owner(owner) as media:
            media_db = require_media_database_like(media, error_message="vector_source_unavailable")
            snapshot = read_vector_snapshot(media_db, source["media_id"])
    except InputError as exc:
        if "exceeds" in str(exc):
            raise ValueError("vector_limit") from None
        raise LookupError("vector_source_unavailable") from None
    return snapshot, str(source["added_at"])


async def _source(owner: int, workspace_id: str, source_id: str) -> tuple[VectorSnapshot, str]:
    """Run blocking database reads under a non-admin owner-only scope."""
    with scoped_context(user_id=owner, is_admin=False):
        db = await chacha_db_provider.get_chacha_db_for_owner(owner)
        return await asyncio.to_thread(_read_source, db, owner, workspace_id, source_id)


def _worker_owner(payload: dict[str, Any]) -> int:
    """Require an independently installed non-admin execution scope."""
    owner = int(contract.validate_vector_payload(payload)["owner_user_id"])
    scope = get_scope()
    if scope is None or scope.user_id != owner or scope.is_admin:
        raise PermissionError("vector_permission_denied")
    return owner


async def load_vector_snapshot(payload: dict[str, Any]) -> VectorSnapshot:
    """Load the current complete input, never text or a numeric Media ID from Jobs."""
    owner = _worker_owner(payload)
    await _live_owner(owner)
    snapshot, _ = await _source(owner, payload["workspace_id"], payload["source_id"])
    if snapshot.media_uuid != payload["media_uuid"]:
        raise ValueError("vector_refresh_required")
    return snapshot


def _precondition(
    current: dict[str, Any] | None, binding: str, proof: VectorProof | None, observed: int | None,
) -> tuple[str, str | None, int | None]:
    """Authorize a successor against the exact source pointer, not recent job history."""
    if current is None:
        return "initial", None, proof.generation if proof else None
    if current["phase"] != "settled":
        raise ValueError("vector_busy")
    previous = current["job_uuid"]
    if current["binding_revision"] != binding:
        return "initial", previous, proof.generation if proof else None
    if current["status"] in {"failed", "cancelled"}:
        return "retry", previous, None
    if (
        current["status"] == "completed" and proof is not None and proof.valid is False
        and proof.job_uuid == previous and proof.generation == current["media_generation"]
        and proof.resource_authority == current["resource_generation"]
    ):
        return "rebuild", previous, proof.generation
    if current["status"] == "completed" and observed is not None and (
        observed > current["media_generation"] or (observed == current["media_generation"] and proof is None)
    ):
        # The index was replaced, deleted or reset, or describes other text. An older
        # head means the journal was rewound, which proves nothing.
        return "initial", previous, observed
    raise ValueError("vector_proof_uncertain")


def _current_attempt(owner: str, workspace_id: str, source_id: str) -> dict[str, Any] | None:
    """Require an authoritative Jobs read; exceptions must not masquerade as an empty history."""
    return JobManager().read_vector_attempts(
        owner_user_id=owner, workspace_id=workspace_id, source_ids=[source_id],
    ).get(source_id)


def _chunk_revision(snapshot: VectorSnapshot) -> str:
    """Keep the Jobs binding stable across publication's Media version increment."""
    return settings_fingerprint({"chunks": [settings_fingerprint(asdict(chunk)) for chunk in snapshot.chunks]})


async def _resolve(
    principal: AuthPrincipal, workspace_id: str, source_id: str,
    *, admitted: dict[str, Any] | None = None, expected: VectorSnapshot | None = None,
    prepared: ResourceAttempt | None = None,
) -> VectorOffer:
    """Recompute mutable facts for both admission and the final pre-publication check."""
    owner = str(principal.user_id)
    snapshot, added_at = await _source(int(owner), workspace_id, source_id)
    if expected is not None and snapshot != expected:
        raise ValueError("vector_refresh_required")
    deployment = await asyncio.to_thread(vector_deployment_id)
    route = await resolve_approved_route(principal)
    await asyncio.to_thread(plan_batches, snapshot, route)
    if prepared is None:
        proof = await asyncio.to_thread(preflight_vectors, owner, snapshot, route.space)
    else:
        if admitted is None:
            raise ValueError("vector_refresh_required")
        proof = await asyncio.to_thread(preflight_vectors, owner, snapshot, route.space, prepared=(prepared, admitted))
    # Preflight may wait for another writer. Do not return a route for a removed
    # source or a grant that disappeared while we waited.
    if await _live_owner(int(owner)) != principal:
        raise PermissionError("vector_permission_denied")
    if await _source(int(owner), workspace_id, source_id) != (snapshot, added_at):
        raise ValueError("vector_refresh_required")
    if proof is not None:
        if (
            proof.media_id != snapshot.media_id or proof.media_uuid != snapshot.media_uuid
            or proof.input_revision != snapshot.input_revision or proof.chunks != len(snapshot.chunks)
            or VectorSpace(proof.provider, proof.model, proof.dimensions, proof.space_fingerprint) != route.space
        ):
            raise ValueError("vector_proof_uncertain")
        if proof.valid is not False:
            raise ValueError("vector_already_indexed")

    current = None if admitted is not None else await asyncio.to_thread(_current_attempt, owner, workspace_id, source_id)
    observed = proof.generation if proof else await asyncio.to_thread(_published_generation, owner, snapshot.media_id)
    return await asyncio.to_thread(
        build_vector_offer, principal, workspace_id, source_id, snapshot, added_at, deployment, route,
        proof, current, observed, admitted=admitted,
    )


def _published_generation(owner: str, media_id: int) -> int | None:
    """Even an empty replacement fences previously offered work."""
    from .vector_recheck import read_vector_heads

    head = read_vector_heads(owner, [media_id]).get(media_id)
    return head[0] if head else None


def source_binding(owner: str, workspace_id: str, source_id: str, snapshot: VectorSnapshot, added_at: str) -> str:
    """Source epoch tag independently verifiable even after provider rotation or publication."""
    return settings_fingerprint({
        "owner": owner, "workspace": workspace_id, "source": source_id, "added_at": added_at,
        "media_uuid": snapshot.media_uuid, "chunks": _chunk_revision(snapshot),
    })[:32]


def matches_source_binding(
    binding: str, owner: str, workspace_id: str, source_id: str, snapshot: VectorSnapshot, added_at: str,
) -> bool:
    """Only use this partial match for read-only history, never for admission or dispatch."""
    return len(binding) == 64 and binding[:32] == source_binding(owner, workspace_id, source_id, snapshot, added_at)


def recheck_revision(
    owner: str, workspace_id: str, source_id: str, snapshot: VectorSnapshot, added_at: str, proof: VectorProof,
) -> str:
    """Bind a free verification to one owner's exact publication, independent of paid availability."""
    return settings_fingerprint({
        "check": source_binding(owner, workspace_id, source_id, snapshot, added_at),
        "input": snapshot.input_revision, "proof": asdict(proof),
    })


def build_vector_offer(
    principal: AuthPrincipal, workspace_id: str, source_id: str, snapshot: VectorSnapshot, added_at: str,
    deployment: str, route: ApprovedRoute, proof: VectorProof | None, current: dict[str, Any] | None,
    observed_generation: int | None, *, admitted: dict[str, Any] | None = None,
) -> VectorOffer:
    """Share canonical consent calculation between batched status and authoritative preflight."""
    owner = str(principal.user_id)
    policy_revision = settings_fingerprint({
        "orgs": principal.org_ids, "teams": principal.team_ids,
        "active_org": principal.active_org_id, "active_team": principal.active_team_id,
        "deployment": deployment, "space": asdict(route.space), "route": route.revision,
    })
    binding = source_binding(owner, workspace_id, source_id, snapshot, added_at) + policy_revision[32:]
    generation: int | None
    if admitted is None:
        action, previous, generation = _precondition(current, binding, proof, observed_generation)
        if action == "initial":
            generation = observed_generation or generation
    else:
        # Jobs checked and replaced the predecessor under its head lock. Its current
        # pointer is now this attempt, never a new precondition for the same consent.
        action, previous, generation = admitted["action"], admitted["predecessor_uuid"], admitted["generation"]
        if action == "rebuild" and (
            not proof or proof.job_uuid != previous or proof.generation != generation
        ):
            raise ValueError("vector_refresh_required")
    revision = settings_fingerprint({
        "observed": observed_generation,
        "input": snapshot.input_revision,
        "binding": binding, "action": action, "previous": previous, "generation": generation,
        "proof": asdict(proof) if proof else None,
    })
    return VectorOffer(
        owner, workspace_id, source_id, snapshot, route, deployment, binding, revision, action, previous, generation,
    )


async def authorized_vector_owner(principal: AuthPrincipal) -> AuthPrincipal:
    """Require authenticated and live grants and a scope the worker can reproduce."""
    if (
        not isinstance(principal, AuthPrincipal) or principal.kind != "user"
        or principal.impersonation or principal.api_key_id is not None
        or type(principal.user_id) is not int or principal.user_id <= 0
        or WORKSPACES_SOURCES_INDEX not in principal.permissions
    ):
        raise PermissionError("vector_permission_denied")
    scope = get_scope()
    if scope is not None and scope.user_id != principal.user_id:
        raise PermissionError("vector_permission_denied")
    with scoped_context(user_id=principal.user_id, is_admin=False):
        live = await _live_owner(principal.user_id)
        if (
            sorted(principal.org_ids) != live.org_ids or sorted(principal.team_ids) != live.team_ids
            or principal.active_org_id != live.active_org_id or principal.active_team_id != live.active_team_id
        ):
            raise PermissionError("vector_permission_denied")
        return live


async def authorized_vector_source(
    principal: AuthPrincipal, workspace_id: str, source_id: str,
) -> tuple[VectorSnapshot, str]:
    """Require current membership before a free check or replay, independent of provider settings."""
    live = await authorized_vector_owner(principal)
    if live.user_id is None:
        raise PermissionError("vector_permission_denied")
    return await _source(live.user_id, workspace_id, source_id)


async def resolve_vector_offer(principal: AuthPrincipal, workspace_id: str, source_id: str) -> VectorOffer:
    """Validate a paid offer against the current owner and native storage before admission."""
    live = await authorized_vector_owner(principal)
    with scoped_context(user_id=live.user_id, is_admin=False):
        return await _resolve(live, workspace_id, source_id)


async def validate_vector_attempt(
    attempt: ResourceAttempt, snapshot: VectorSnapshot, *, payload: dict[str, Any], prepared: bool = False,
) -> ApprovedRoute:
    """Return only the freshly resolved route matching the exact admitted consent."""
    owner = _worker_owner(payload)
    if (
        attempt.binding.scope != ResourceScope(contract.DOMAIN, str(owner), contract.RESOURCE)
        or attempt.job_uuid == payload["predecessor_uuid"]
    ):
        raise PermissionError("vector_permission_denied")
    principal = await _live_owner(owner)
    offer = await _resolve(
        principal, payload["workspace_id"], payload["source_id"], admitted=payload, expected=snapshot,
        prepared=attempt if prepared else None,
    )
    if offer.payload(payload["media_generation"]) != payload:
        raise ValueError("vector_refresh_required")
    return offer.route
