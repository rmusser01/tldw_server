"""No route opens the request transaction before it authenticates (TASK-15682, A8)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

# The dependencies that authenticate, by name: auth_deps' get_auth_principal, get_request_user, get_current_user and
# get_current_active_user (the legacy dict shims), evaluations_auth.verify_api_key, and MCP's get_mcp_auth_context
# (its _get_optional_auth_principal calls get_auth_principal directly; routes depend only on get_mcp_auth_context).
# The second group calls get_auth_principal or get_request_user in its body, which the walk does not see through.
# require_token_scope's _checker is left out: its API-key path validates with record_usage=False, so it writes nothing.
_AUTH_CALLS = {
    "get_auth_principal",
    "get_request_user",
    "get_current_user",
    "get_current_active_user",
    "verify_api_key",
    "get_mcp_auth_context",
    "select_content_org",
    "get_prompt_studio_user",
    "get_chat_workflows_user",
    "require_expected_user_if_present",
    "_require_admin_for_remote",
    "_get_optional_tts_catalog_principal",
    "_get_admin_principal_if_needed",
    "get_meetings_db_for_websocket",
}
# A route that takes both, auth first; the walk must see it, or it is checking nothing.
_KNOWN_ORDERED_ROUTE = "tldw_Server_API.app.api.v1.endpoints.connectors.get_org_policy"


def _call_order(dependant: Any) -> list[Any]:
    """The dependencies in the order FastAPI calls them: sub-dependencies first, first occurrence only."""
    calls: list[Any] = []

    def walk(dep: Any) -> None:
        for sub in dep.dependencies:
            walk(sub)
            if sub.call not in calls:
                calls.append(sub.call)

    walk(dependant)
    return calls


def test_no_route_opens_the_request_transaction_before_it_authenticates() -> None:
    """Where a route takes both ``get_db_transaction`` and an auth call, the auth call comes first.

    Authentication writes the API key's use, and in single-user mode a cookie session's last activity
    (``validate_session``); under a request transaction opened before it, on SQLite that write waits out the busy
    timeout on its own lock. Under pytest the main app omits the audio router
    (``router_groups/content.py:150``), workflows, chat-workflows and scheduler (``:274-287``), persona (``:772``)
    and connectors, so a future offender there is not seen; the connectors and audio routers, the two 2b changes,
    are walked on an app of their own. A full-app walk outside pytest (2227 paths) gave the same 13 offenders as
    this test on 2026-12-07, before the fix.
    """
    from tldw_Server_API.app.api.v1.endpoints import connectors, email
    from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
    from tldw_Server_API.app.main import app

    changed = FastAPI()
    changed.include_router(connectors.router, prefix="/api/v1")
    changed.include_router(audio_router, prefix="/api/v1/audio")
    changed.include_router(email.router, prefix="/api/v1/email")

    offenders: set[str] = set()
    ordered: set[str] = set()
    for routes in (app.routes, changed.routes):
        for route in iter_served_routes(routes):
            if route.dependant is None or route.endpoint is None:
                continue
            calls = _call_order(route.dependant)
            db_at = next((i for i, f in enumerate(calls) if f is auth_deps.get_db_transaction), None)
            auth_indices = [i for i, f in enumerate(calls) if getattr(f, "__name__", "") in _AUTH_CALLS]
            if db_at is None or not auth_indices:
                continue
            name = f"{route.endpoint.__module__}.{route.endpoint.__qualname__}"
            (offenders if db_at < max(auth_indices) else ordered).add(name)
    assert offenders == set()
    assert _KNOWN_ORDERED_ROUTE in ordered
