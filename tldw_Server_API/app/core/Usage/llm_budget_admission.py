"""Share middleware admission with a matching route guard on this ASGI request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from starlette.requests import Request

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal

_API_KEY: Final = "api_key"
_ADMISSION = "_tldw_llm_budget_admission"


@dataclass(frozen=True)
class _Admission:
    scope_id: int
    method: str
    path: str
    key_id: int
    user_id: int
    principal_id: str


def _ids(raw: object) -> list[int]:
    if isinstance(raw, (list, tuple)):
        try:
            return [int(item) for item in raw if item is not None]
        except (TypeError, ValueError):
            return []
    return []


def budget_principal(request: Request, key_id: int) -> AuthPrincipal:
    """Prefer canonical authentication, falling back to the resolved key owner."""
    context = getattr(request.state, "auth", None)
    if isinstance(context, AuthContext):
        return context.principal
    try:
        user_id = int(request.state.user_id)
    except (AttributeError, TypeError, ValueError):
        user_id = None
    return AuthPrincipal(
        kind=_API_KEY,
        user_id=user_id,
        api_key_id=key_id,
        token_type=_API_KEY,
        org_ids=_ids(getattr(request.state, "org_ids", None)),
        team_ids=_ids(getattr(request.state, "team_ids", None)),
    )


def _binding(request: Request, principal: AuthPrincipal, key_id: int) -> _Admission | None:
    """A budget is per key. Never reuse it across owner, credential or route changes."""
    if (
        principal.kind != _API_KEY
        or principal.api_key_id != key_id
        or principal.user_id is None
        or getattr(request.state, "api_key_id", None) != key_id
        or getattr(request.state, "user_id", None) != principal.user_id
    ):
        return None
    return _Admission(
        id(request.scope),
        request.method,
        request.scope["path"],
        key_id,
        principal.user_id,
        principal.principal_id,
    )


def record_budget_admission(request: Request, principal: AuthPrincipal, key_id: int) -> None:
    """Record only an admission, without credentials, request bodies or mutable limits."""
    admission = _binding(request, principal, key_id)
    if admission is not None:
        request.scope[_ADMISSION] = admission


def budget_already_admitted(request: Request, principal: AuthPrincipal, key_id: int) -> bool:
    """A standalone dependency, or a different binding, requires its own check."""
    admission = request.scope.get(_ADMISSION)
    return isinstance(admission, _Admission) and admission == _binding(request, principal, key_id)
