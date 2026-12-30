"""Unmounted request boundary for the read-only native Workspace preview."""

from __future__ import annotations

import builtins
import json
from asyncio import current_task, timeout
from collections.abc import Awaitable, Callable
from functools import partial
from hashlib import sha256
from hmac import compare_digest
from threading import Event
from typing import TYPE_CHECKING, Literal, NamedTuple

from anyio import CancelScope, create_task_group
from anyio.abc import TaskStatus
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import enforce_maintenance_for_principal
from tldw_Server_API.app.api.v1.schemas.workspace_tool_preview_schemas import (
    WorkspaceToolPreviewItem,
    WorkspaceToolPreviewRequest,
    WorkspaceToolPreviewResponse,
)
from tldw_Server_API.app.core.AuthNZ.account_lock_errors import ACCOUNT_LOCKED_CODE
from tldw_Server_API.app.core.AuthNZ.bearer_only_ingress import bearer_only_ingress_path, select_bearer_jwt
from tldw_Server_API.app.core.AuthNZ.exceptions import ConfigurationError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import verify_jwt_and_fetch_user
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLConnectionPool
from tldw_Server_API.app.core.DB_Management.chacha.preview_pin import prepare_workspace_preview_pin
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.content_backend import is_published_content_backend
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.exceptions import InactiveUserError
from tldw_Server_API.app.core.Utils.app_services import AppServices
from tldw_Server_API.app.core.Workspaces.tool_policy_preview import (
    WorkspacePreviewReadUnavailable,
    WorkspaceToolPreviewEntry,
    read_workspace_preview_revision,
    resolve_workspace_tool_preview,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

_PERSONAL_ACCESS_KIND = "access"
_MAX_PREVIEW_BODY_BYTES = 4096
_PREPARED_PREVIEW_SECONDS = 10.0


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
    can_read: Callable[[], bool] | None = None,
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
            can_read=can_read,
        )
        if conversation is None or conversation.scope_type != "workspace":
            return None
        if _request_principal(request) is not principal or principal != snapshot:
            return None

        from tldw_Server_API.app.core.MCP_unified.auth.workspace_preview_rbac import read_workspace_preview_permissions

        result = await resolve_workspace_tool_preview(
            db=db, hub_repo=hub_repo, protocol=protocol, principal=snapshot, conversation_scope=conversation,
            permission_snapshot=partial(read_workspace_preview_permissions, hub_repo, owner_id=owner_id),
            candidate_profile_id=candidate_profile_id, can_read=can_read,
        )
        return result if _request_principal(request) is principal and principal == snapshot else None
    except (CharactersRAGDBError, OSError, RuntimeError, TypeError, ValueError):
        return None


class _PreviewResources(NamedTuple):
    pool: DatabasePool
    db: CharactersRAGDB
    protocol: MCPProtocol


def _published_resources(request: Request, owner_id: str) -> _PreviewResources | None:
    # Only snapshots of published handles; ordinary getters can create or repair stores.
    services = getattr(getattr(request.scope.get("app"), "state", None), "services", None)
    if type(services) is not AppServices or services.db_pool is None:
        return None
    runtime, server = services.chacha_runtime, services.mcp_server
    if runtime is None or runtime.shutting_down or server is None or not server.initialized:
        return None
    protocol = server.protocol
    if server.shutdown_event.is_set() or not getattr(protocol.module_registry, "workspace_publication_available", False):
        return None
    owned = [db for db in runtime.cached_instances() if db.owner_user_id == owner_id]
    if len(owned) != 1:
        return None
    return _PreviewResources(services.db_pool, owned[0], protocol)


def _error(status: int, code: str, *, auth_signal: bool = False) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    elif status == 405:
        headers["Allow"] = "POST"
    body = {"detail": {"code": code}} if auth_signal else {"error": code}
    return JSONResponse(body, status_code=status, headers=headers)


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


async def _parse_preview_body(request: Request) -> WorkspaceToolPreviewRequest | JSONResponse:
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1 or content_types[0].partition(";")[0].strip().lower() != "application/json":
        return _error(415, "preview_requires_json")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_PREVIEW_BODY_BYTES:
            return _error(413, "preview_body_too_large")
        body.extend(chunk)
    try:
        return WorkspaceToolPreviewRequest.model_validate(json.loads(body.decode("utf-8"), object_pairs_hook=_unique_json_fields))
    except (ValueError, RecursionError):
        return _error(422, "invalid_preview_request")


async def serve_workspace_tool_preview_ingress(request: Request) -> JSONResponse:
    """Run canonical bearer authentication after the normal ingress middleware, unmounted."""
    ingress_path = bearer_only_ingress_path(request)
    if ingress_path is None:
        return _error(503, "preview_service_unavailable")
    if request.method != "POST":
        return _error(405, "preview_method_not_allowed")
    bearer = select_bearer_jwt(request)
    if bearer is None:
        return _error(401, "preview_authentication_required")
    with scoped_context(user_id=None):
        try:
            if get_settings().AUTH_MODE != "multi_user":
                return _error(401, "preview_authentication_required")
            await verify_jwt_and_fetch_user(request, token=bearer)
        except HTTPException as exc:
            detail: object = exc.detail
            code = detail.get("code") if isinstance(detail, dict) else None
            if isinstance(code, str) and (exc.status_code, code) in ((401, "session_replaced"), (423, ACCOUNT_LOCKED_CODE)):
                return _error(exc.status_code, code, auth_signal=True)
            if exc.status_code == 401:
                return _error(401, "preview_authentication_required")
            if exc.status_code in (403, 423):
                return _error(exc.status_code, "preview_forbidden")
            return _error(503, "preview_service_unavailable")
        except InactiveUserError:
            return _error(400, "preview_forbidden")
        except (ConfigurationError, OSError, RuntimeError, ValueError):
            return _error(503, "preview_service_unavailable")
        try:
            async with timeout(_PREPARED_PREVIEW_SECONDS):
                return await _serve_verified_preview(request, ingress_path=ingress_path)
        except TimeoutError:
            return _error(503, "preview_service_unavailable")


async def serve_workspace_tool_preview(request: Request) -> JSONResponse:
    """Adapt an already verified bearer request, without mounting a route or warming stores."""
    return await _serve_verified_preview(request)


async def _run_preview_while_connected(
    request: Request, read: Callable[[Callable[[], bool], Event], Awaitable[JSONResponse]],
) -> JSONResponse:
    """Watch the exhausted request stream without taking ownership of any database worker."""
    stopped: Literal["disconnect", "unavailable"] | None = None
    stop_requested = Event()
    response: JSONResponse | None = None
    owner = current_task()
    initial_cancellations = owner.cancelling() if owner is not None else 0
    # The watcher must not cancel the task that owns the outer request deadline.
    read_scope, watch_scope = CancelScope(), CancelScope()

    def can_continue() -> bool:
        # A ready checkout can resume before cancellation reaches the child.
        return not stop_requested.is_set() and (owner is None or owner.cancelling() == initial_cancellations)

    async def watch_disconnect(*, task_status: TaskStatus[None]) -> None:
        nonlocal stopped
        with watch_scope:
            task_status.started()
            try:
                message = await request.receive()
            except ClientDisconnect:
                stopped = "disconnect"
            except (OSError, RuntimeError):
                stopped = "unavailable"
            except builtins.ExceptionGroup as exc:
                # Starlette can wrap errors from the receive in a task group.
                _, unexpected = exc.split((ClientDisconnect, OSError, RuntimeError))
                if unexpected is not None:
                    raise
                stopped = "unavailable" if exc.subgroup((OSError, RuntimeError)) else "disconnect"
            else:
                stopped = "disconnect" if message.get("type") == "http.disconnect" else "unavailable"
            stop_requested.set()
            read_scope.cancel()

    async def run_read() -> None:
        nonlocal response
        try:
            with read_scope:
                if can_continue():
                    response = await read(can_continue, stop_requested)
        finally:
            watch_scope.cancel()

    async with create_task_group() as group:
        await group.start(watch_disconnect)
        if can_continue():
            group.start_soon(run_read)
    if stopped == "disconnect":
        raise ClientDisconnect()
    if stopped is not None or response is None:
        return _error(503, "preview_service_unavailable")
    return response


async def _serve_verified_preview(request: Request, *, ingress_path: str | None = None) -> JSONResponse:
    if request.method != "POST":
        return _error(405, "preview_method_not_allowed")
    bearer = select_bearer_jwt(request)
    digest = sha256(bearer.encode()).digest() if bearer is not None else None

    def same_bearer() -> bool:
        verified = getattr(request.state, "_verified_unscoped_access_bearer_digest", None)
        return digest is not None and type(verified) is bytes and compare_digest(digest, verified)

    if not same_bearer():
        return _error(401, "preview_authentication_required")
    principal = _request_principal(request)
    if principal is None:
        return _error(403, "preview_forbidden")
    authority = principal.model_copy(deep=True)

    def still_authorized() -> bool:
        return (
            same_bearer() and _request_principal(request) is principal and principal == authority
            and (ingress_path is None or bearer_only_ingress_path(request) == ingress_path)
        )

    try:
        await run_in_threadpool(enforce_maintenance_for_principal, authority, fail_closed=True)
    except HTTPException:
        return _error(503, "preview_service_unavailable")
    if not still_authorized():
        return _error(403, "preview_forbidden")
    selection = await _parse_preview_body(request)
    if isinstance(selection, JSONResponse):
        return selection
    read = partial(_read_verified_preview, request, selection, str(authority.user_id), still_authorized)
    return await read() if ingress_path is None else await _run_preview_while_connected(request, read)


async def _read_verified_preview(
    request: Request, selection: WorkspaceToolPreviewRequest, owner_id: str,
    still_authorized: Callable[[], bool], can_continue: Callable[[], bool] | None = None,
    stop_requested: Event | None = None,
) -> JSONResponse:
    if not still_authorized():
        return _error(403, "preview_forbidden")

    try:
        resources = _published_resources(request, owner_id)
        if resources is None:
            return _error(503, "preview_service_unavailable")

        def still_published() -> bool:
            return _published_resources(request, owner_id) == resources

        prepared_pool = None
        backend = resources.db.ctx.idle_revision_backend(for_worker=True)
        if backend is None and can_continue is not None:
            prepared_pool = await prepare_workspace_preview_pin(
                resources.db, owner_id=owner_id,
                can_attach=lambda: can_continue() and still_authorized() and still_published(),
            )
            if not still_authorized():
                return _error(403, "preview_forbidden")
            if prepared_pool is not None and still_published():
                backend = resources.db.ctx.idle_revision_backend(for_worker=True)
        if backend is None:
            return _error(503, "preview_service_unavailable")
        pool = backend.initialized_pool
        if pool is None or (prepared_pool is not None and pool is not prepared_pool):
            return _error(503, "preview_service_unavailable")

        def still_published_pool() -> bool:
            return (
                still_published() and backend.initialized_pool is pool
                and not (isinstance(pool, PostgreSQLConnectionPool) and pool.closed)
                and (prepared_pool is None or is_published_content_backend(backend))
                and (stop_requested is None or not stop_requested.is_set())
            )

        def still_ready() -> bool:
            return (
                (can_continue is None or can_continue()) and still_published_pool()
                and resources.db.ctx.idle_revision_backend(for_worker=True) is backend
            )

        if not still_ready():
            return _error(503, "preview_service_unavailable")
        hub = McpHubRepo(resources.pool)
        if not await hub.workspace_preview_storage_ready(require_candidate=selection.candidate_profile_id is not None):
            return _error(503, "preview_service_unavailable")
        if not still_authorized():
            return _error(403, "preview_forbidden")
        if not still_ready():
            return _error(503, "preview_service_unavailable")
        if not await read_workspace_preview_revision(
            resources.db, partial(resources.db.workspace_store.preview_storage_ready, owner_id=owner_id),
            can_read=still_published_pool,
        ) or not still_ready():
            return _error(503, "preview_service_unavailable")
        if not still_authorized():
            return _error(403, "preview_forbidden")
        entries = await preview_workspace_tools(
            request, db=resources.db, hub_repo=hub, protocol=resources.protocol,
            conversation_id=selection.conversation_id, candidate_profile_id=selection.candidate_profile_id,
            can_read=still_published_pool,
        )
        if not still_authorized():
            return _error(403, "preview_forbidden")
        if not still_ready():
            return _error(503, "preview_service_unavailable")
        if entries is None:
            return _error(404, "preview_unavailable")
        response = WorkspaceToolPreviewResponse(tools=[
            WorkspaceToolPreviewItem.model_validate({
                "name": entry.name,
                "disposition": entry.disposition,
                "max_calls_per_turn": entry.max_calls_per_turn,
                "requires_confirmation": entry.requires_confirmation,
            }) for entry in entries
        ])
    except (CharactersRAGDBError, OSError, RuntimeError, TypeError, ValueError, WorkspacePreviewReadUnavailable):
        return _error(503, "preview_service_unavailable")
    return JSONResponse(response.model_dump(mode="json"), headers={"Cache-Control": "no-store"})
