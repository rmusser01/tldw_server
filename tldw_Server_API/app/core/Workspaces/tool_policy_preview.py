"""Unexposed, read-only policy posture for an owned native Workspace conversation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from copy import deepcopy
from dataclasses import dataclass
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING, Any, TypeVar

from anyio import fail_after
from anyio.lowlevel import checkpoint
from anyio.to_thread import run_sync as run_revision_in_worker

from tldw_Server_API.app.core import feature_flags
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.chacha.context import committed_revision_worker
from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.MCP_unified.adapters.tldw_policy import read_workspace_hub_preview_policy
from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import Action, Resource
from tldw_Server_API.app.core.MCP_unified.modules.registry import WORKSPACE_PREVIEW_TOOLS
from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext
from tldw_Server_API.app.core.MCP_unified.tool_execution.security import ToolExecutionSecurity
from tldw_Server_API.app.core.Persona.policy_evaluator import (
    WorkspaceToolDisposition,
    evaluate_workspace_tool_constraints,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

_TOOL_MODULES = {name: module for module, name in WORKSPACE_PREVIEW_TOOLS}
_ReadPermission = Callable[[str | None, Resource, Action, str | None], Awaitable[bool]]
_T = TypeVar("_T")
_WORKSPACE_REVISION_WAIT_SECONDS = 3.0
_WORKSPACE_REVISION_READ_SLOTS = BoundedSemaphore(8)


class WorkspacePreviewReadUnavailable(Exception):
    """The preview could not schedule or wait for a committed read."""


@dataclass(frozen=True, slots=True)
class WorkspaceToolPreviewEntry:
    """Only a visible name and its posture; not an approval or an execution grant."""

    name: str
    disposition: WorkspaceToolDisposition
    max_calls_per_turn: int | None
    requires_confirmation: bool


def _valid_id(value: object) -> bool:
    return type(value) is int and 1 <= value <= 2**31 - 1


def _preview_metadata(
    principal: AuthPrincipal, scope: ConversationScopeRevision, persona_id: str | None,
) -> dict[str, Any] | None:
    if (
        type(principal) is not AuthPrincipal
        or principal.kind != "user"
        or principal.impersonation is not False
        or principal.api_key_id is not None
        or principal.token_type not in (None, "access")
        or not _valid_id(principal.user_id)
        or str(principal.user_id) != scope.owner_id
        or not isinstance(principal.permissions, list)
        or any(type(item) is not str or not item or item != item.strip() for item in principal.permissions)
    ):
        return None
    metadata: dict[str, Any] = {
        "workspace_id": scope.workspace_id,
        "conversation_id": scope.conversation_id,
        "permissions": list(principal.permissions),
    }
    for name, ids, active in (
        ("org", principal.org_ids, principal.active_org_id),
        ("team", principal.team_ids, principal.active_team_id),
    ):
        if not isinstance(ids, list) or not all(map(_valid_id, ids)):
            return None
        if active is not None:
            if not _valid_id(active) or active not in ids:
                return None
            metadata[f"{name}_id"] = active
        metadata[f"{name}_ids"] = list(ids)
    if persona_id is not None:
        metadata["persona_id"] = persona_id
    return metadata


def _available_ceiling(policy: object) -> bool:
    return (
        isinstance(policy, dict)
        and type(policy.get("enabled")) is bool
        and not any(policy.get(key) for key in (
            "resolution_error", "unresolved_capabilities", "unsupported_environment_requirements",
        ))
        and all(
            (key in policy or not policy["enabled"])
            and isinstance(policy.get(key, []), list)
            and all(type(value) is str and value and value == value.strip() for value in policy.get(key, []))
            and (policy["enabled"] or not policy.get(key))
            for key in ("allowed_tools", "denied_tools")
        )
    )


async def read_workspace_preview_revision(
    db: CharactersRAGDB, read: Callable[[], _T | None], *, can_read: Callable[[], bool] | None = None,
) -> _T | None:
    """Offload bounded committed reads without hiding the caller's own transaction."""
    backend = db.ctx.idle_revision_backend(for_worker=True)
    if backend is None:
        return None

    abandoned = Event()
    slots = _WORKSPACE_REVISION_READ_SLOTS

    def read_if_current() -> _T | None:
        if abandoned.is_set():
            return None
        if not slots.acquire(blocking=False):
            raise WorkspacePreviewReadUnavailable()
        try:
            if (can_read is not None and not can_read()) or abandoned.is_set():
                return None
            with committed_revision_worker(db.ctx, backend):
                return read()
        finally:
            # A timed-out caller cannot release the slot of a still-blocked read.
            slots.release()

    try:
        with fail_after(_WORKSPACE_REVISION_WAIT_SECONDS):
            observed = await run_revision_in_worker(read_if_current, abandon_on_cancel=True)
    except TimeoutError:
        await checkpoint()
        raise WorkspacePreviewReadUnavailable() from None
    except Exception:
        # Do not translate a cancelled request into a storage-unavailable result.
        await checkpoint()
        raise
    finally:
        abandoned.set()
    await checkpoint()
    return observed if db.ctx.idle_revision_backend(for_worker=True) is backend else None


async def resolve_workspace_tool_preview(
    *,
    db: CharactersRAGDB,
    hub_repo: McpHubRepo,
    protocol: MCPProtocol,
    principal: AuthPrincipal,
    conversation_scope: ConversationScopeRevision,
    permission_snapshot: Callable[[], AbstractAsyncContextManager[_ReadPermission]],
    candidate_profile_id: int | None = None,
    can_read: Callable[[], bool] | None = None,
) -> tuple[WorkspaceToolPreviewEntry, ...] | None:
    """Compose verified personal scope and live policy; unavailable inputs yield no preview.

    This internal caller supplies an authenticated user, native admission's scope
    evidence, initialized stores, and a fresh read-only permission scope per pass. A candidate is
    a hypothetical restriction, not a binding. Separate reads detect observed
    drift, but neither form a transaction nor authorize a later invocation.
    """
    if (
        type(conversation_scope) is not ConversationScopeRevision
        or not conversation_scope._is_well_formed()
        or conversation_scope.scope_type != "workspace"
        or conversation_scope.workspace_id is None
        or not callable(permission_snapshot)
        or (candidate_profile_id is not None and not _valid_id(candidate_profile_id))
        or _preview_metadata(principal, conversation_scope, None) is None
    ):
        return None
    owner_id = conversation_scope.owner_id
    conversation_id = conversation_scope.conversation_id
    workspace_id = conversation_scope.workspace_id
    # Copy verified claims before any awaited permission or policy reads.
    user_id = int(owner_id)

    def read_state():
        conversation = db.conversation_store.get_workspace_preview_conversation(conversation_id, owner_id=owner_id)
        if conversation is None or conversation.scope != conversation_scope:
            return None
        workspace = db.workspace_store.get_tool_binding_revision(workspace_id, owner_id=owner_id)
        if workspace is None:
            return None
        persona = None
        if conversation.assistant_kind == "persona":
            if conversation.assistant_id is None or not feature_flags.is_persona_enabled():
                return None
            persona = db.persona_state_store.get_workspace_persona_policy_snapshot(
                persona_id=conversation.assistant_id, owner_id=owner_id,
            )
            if persona is None:
                return None
        return conversation, workspace, persona

    try:
        observed = await read_workspace_preview_revision(db, read_state, can_read=can_read)
        if observed is None:
            return None
        conversation, _, persona = observed
        persona_id = conversation.assistant_id if conversation.assistant_kind == "persona" else None
        metadata = _preview_metadata(principal, conversation_scope, persona_id)
        if metadata is None:
            return None

        async def read_hub():
            return await read_workspace_hub_preview_policy(
                hub_repo, owner_user_id=user_id, metadata=deepcopy(metadata), candidate_profile_id=candidate_profile_id,
            )

        hub = deepcopy(await read_hub())
        if hub is None or not _available_ceiling(hub.effective_policy):
            return None
        candidate = hub.candidate
        if (candidate is None) != (candidate_profile_id is None) or (
            candidate is not None and (
                candidate.revision.profile_id != candidate_profile_id or candidate.revision.owner_user_id != user_id
            )
        ):
            return None
        effective_policy = hub.effective_policy

        async def discover():
            async with permission_snapshot() as rbac_check:
                return await protocol.discover_workspace_tool_revisions_read_only(
                    RequestContext(request_id="workspace-tool-preview", user_id=owner_id, metadata=deepcopy(metadata)),
                    principal_kind="user", effective_policy=deepcopy(effective_policy), rbac_check=rbac_check,
                    require_stable=True,
                )

        visible = await discover()
        if visible is None or await discover() != visible or await read_hub() != hub:
            return None
        if await read_workspace_preview_revision(db, read_state, can_read=can_read) != observed:
            return None
        # The final database read yields to other tasks; verify publication again afterward.
        snapshot = getattr(protocol.module_registry, "snapshot_workspace_tool_definition_revisions", None)
        if not callable(snapshot):
            return None
        definitions = await snapshot()
        if any(name not in _TOOL_MODULES or definitions.get((_TOOL_MODULES[name], name)) != revision
               for name, revision in visible.items()):
            return None
        if _preview_metadata(principal, conversation_scope, persona_id) != metadata:
            return None
        result = []
        for name in sorted(visible):
            decision = evaluate_workspace_tool_constraints(
                tool_names=ToolExecutionSecurity.tool_authorization_names(name),
                baseline="conditional",  # Arguments and remaining live allowance are not preview inputs.
                baseline_requires_confirmation=hub.requires_confirmation,
                profile_policy=candidate.policy_document if candidate is not None else {},
                persona_policy_rules=persona.rules if persona is not None else (),
            )
            result.append(WorkspaceToolPreviewEntry(
                name, decision.disposition, decision.max_calls_per_turn, decision.requires_confirmation,
            ))
        return tuple(result)
    except (CharactersRAGDBError, OSError, RuntimeError, TypeError, ValueError):
        return None
