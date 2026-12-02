"""Unmounted request boundary for the read-only native Workspace preview."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from starlette.requests import Request

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Workspaces.tool_policy_preview import (
    WorkspaceToolPreviewEntry,
    read_workspace_preview_revision,
    resolve_workspace_tool_preview,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

_PERSONAL_ACCESS_KIND = "access"


def _request_principal(request: Request) -> AuthPrincipal | None:
    auth = getattr(request.state, "auth", None)
    verified = getattr(request.state, "_verified_unscoped_access_principal", None)
    scope = get_scope()
    if type(auth) is not AuthContext or type(verified) is not AuthPrincipal or scope is None:
        return None
    principal = auth.principal
    if (
        type(principal) is not AuthPrincipal
        or principal != verified
        or principal.kind != "user"
        or principal.token_type != _PERSONAL_ACCESS_KIND
        or principal.impersonation is not False
        or principal.impersonated_by is not None
        or principal.api_key_id is not None
        or type(principal.user_id) is not int
        or not 1 <= principal.user_id <= 2**31 - 1
        or type(scope.user_id) is not int
        or scope.user_id != principal.user_id
        or scope.org_ids != principal.org_ids
        or scope.team_ids != principal.team_ids
        or scope.active_org_id != principal.active_org_id
        or scope.active_team_id != principal.active_team_id
        or scope.is_admin is not principal.is_admin
        or scope.session_role is not None
    ):
        return None
    return principal


async def preview_workspace_tools(
    request: Request,
    *,
    db: CharactersRAGDB,
    hub_repo: McpHubRepo,
    protocol: MCPProtocol,
    conversation_id: str,
    candidate_profile_id: int | None = None,
) -> tuple[WorkspaceToolPreviewEntry, ...] | None:
    """Use AuthNZ's already-verified request and initialized stores, not claimed input scope."""
    principal = _request_principal(request)
    if principal is None or db.owner_user_id != str(principal.user_id):
        return None
    snapshot = principal.model_copy(deep=True)
    owner_id = str(principal.user_id)
    try:
        conversation = await read_workspace_preview_revision(
            db, partial(db.conversation_store.get_scope_revision, conversation_id, owner_id=owner_id),
        )
        if conversation is None or conversation.scope_type != "workspace":
            return None
        if _request_principal(request) is not principal or principal != snapshot:
            return None

        from tldw_Server_API.app.core.MCP_unified.auth.workspace_preview_rbac import read_workspace_preview_permissions

        result = await resolve_workspace_tool_preview(
            db=db, hub_repo=hub_repo, protocol=protocol, principal=snapshot, conversation_scope=conversation,
            permission_snapshot=partial(read_workspace_preview_permissions, hub_repo, owner_id=owner_id),
            candidate_profile_id=candidate_profile_id,
        )
        return result if _request_principal(request) is principal and principal == snapshot else None
    except (CharactersRAGDBError, OSError, RuntimeError, TypeError, ValueError):
        return None
