"""Chat admission shared by REST and mounted MCP RPG rules answers."""

from fastapi import Request
from fastapi.security import HTTPAuthorizationCredentials

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
import tldw_Server_API.app.core.AuthNZ.database as _database
import tldw_Server_API.app.core.Usage.llm_budget_guard as _llm_budget_guard
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequirePermission, TokenScopeGuard
from tldw_Server_API.app.core.AuthNZ.auth_principal_resolver import bearer_credential
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

CHAT_COMPLETIONS = "chat.completions"
CHAT_CREATE_RATE_LIMIT = "chat.create"

_answer_mode_permission_guard = RequirePermission(CHAT_COMPLETIONS)
_answer_mode_scope_guard = TokenScopeGuard(
    "any",
    require_if_present=True,
    endpoint_id=CHAT_COMPLETIONS,
    count_as="call",
)


async def enforce_answer_mode_generation_controls(
    request: Request,
    principal: AuthPrincipal,
    *,
    reuse_request_admission: bool = True,
) -> None:
    """Apply chat permission, token-scope, budget, and rate controls for answer mode."""

    await _answer_mode_permission_guard(principal)
    await _answer_mode_scope_guard(request, credentials=_bearer_credentials_from_request(request))
    await _llm_budget_guard.enforce_llm_call_budget(request, reuse_request_admission=reuse_request_admission)
    await _auth_deps.enforce_rbac_rate_limit(request, CHAT_CREATE_RATE_LIMIT, await _database.get_db_pool())


def _bearer_credentials_from_request(request: Request) -> HTTPAuthorizationCredentials | None:
    """Extract bearer credentials from a FastAPI request if present."""

    token = bearer_credential(request.headers.get("Authorization"))
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token) if token else None
