"""Authenticated image research routes over the application-owned dispatcher."""

from __future__ import annotations

import uuid
from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute

from tldw_Server_API.app.api.v1.API_Deps.mcp_deps import get_mcp_server_dep
from tldw_Server_API.app.api.v1.endpoints.mcp_unified_endpoint import (
    McpAuthContext,
    _attach_api_key_metadata,
    _get_derived_user_id,
    _principal_to_token_data,
    get_mcp_auth_context,
)
from tldw_Server_API.app.api.v1.schemas.image_search_schemas import ImageSearchRequest, ImageSearchResult
from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, managed_image_url_prefixes
from tldw_Server_API.app.core.MCP_unified import MCPServer
from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext
from tldw_Server_API.app.core.MCP_unified.security.request_guards import (
    _enforce_ip_allowlist,
    enforce_client_certificate,
)
from tldw_Server_API.app.core.MCP_unified.tool_execution.security import ToolExecutionSecurity

REST_WIRE_LIMIT = 4_210_688


class _ImageRoute(APIRoute):
    """Apply the existing bounded transport before parsing; omit native error input."""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handle(request: Request):
            if self.path != "/image-staging/{token}":
                await _enforce_ip_allowlist(request)
                enforce_client_certificate(request)
            if request.method == "POST":
                declared = request.headers.get("content-length")
                if declared is not None:
                    try:
                        size = int(declared)
                    except ValueError:
                        raise HTTPException(400, "Invalid content length") from None
                    if size < 0:
                        raise HTTPException(400, "Invalid content length")
                    if size > REST_WIRE_LIMIT:
                        raise HTTPException(413, "Payload too large")
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > REST_WIRE_LIMIT:
                        raise HTTPException(413, "Payload too large")
                    body.extend(chunk)
                request._body = bytes(body)
            try:
                return await original(request)
            except RequestValidationError:
                safe = RequestValidationError(
                    [{"loc": ("body",), "type": "value_error", "msg": "Invalid image search arguments"}]
                )
                return await request_validation_exception_handler(request, safe)

        return handle


router = APIRouter(route_class=_ImageRoute, tags=["image-search"])
_STATUS = {
    "invalid_arguments": 422,
    "unsupported_image": 422,
    "unsupported_capability": 422,
    "unsupported_option": 422,
    "image_limit_exceeded": 422,
    "image_not_found": 404,
    "backend_not_found": 404,
    "staging_not_found": 404,
    "permission_denied": 403,
    "permission_required": 403,
    "outbound_policy_denied": 403,
    "private_submission_denied": 403,
    "rate_limited": 429,
    "staging_quota_exceeded": 429,
    "backend_not_configured": 503,
    "backend_unavailable": 503,
    "staging_unavailable": 503,
    "storage_unavailable": 503,
    "image_fetch_failed": 502,
    "provider_failed": 502,
    "provider_response_invalid": 502,
    "deadline_exceeded": 504,
}


def _error(error: ImageSearchError, operation: str) -> JSONResponse:
    return JSONResponse(
        status_code=_STATUS.get(error.reason_code, 503),
        content={
            "ok": False,
            "operation": operation,
            "reason_code": error.reason_code,
            "message": error.message,
            **({"retry_after_seconds": error.retry_after_seconds} if error.retry_after_seconds is not None else {}),
        },
        headers={"Cache-Control": "no-store"},
    )


def _service(request: Request):
    service = getattr(request.app.state, "image_search_service", None)
    if service is None:
        raise HTTPException(503, "Image search is unavailable")
    return service


async def _context(request: Request, auth: McpAuthContext, server: MCPServer) -> tuple[RequestContext, ToolExecutionSecurity]:
    user = auth.user or (_principal_to_token_data(auth.principal) if auth.principal else None)
    user_id = _get_derived_user_id(user)
    if user is None or not user_id:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    metadata = await _attach_api_key_metadata(auth, request)
    metadata["roles"] = list(user.roles)
    metadata["permissions"] = list(user.permissions)
    security = server.protocol._tool_execution_security
    metadata["mcp_policy_context_enabled"] = server._policy_context_enabled()
    prefixes = server._image_search_managed_url_prefixes()
    staging = getattr(request.app.state, "image_search_staging", None)
    if staging is not None:
        prefixes += managed_image_url_prefixes(staging.base_url)
    context = RequestContext(
        request_id=str(uuid.uuid4()),
        user_id=user_id,
        metadata=metadata,
        server_auth_scope=auth.execution_scope,
        server_managed_url_prefixes=prefixes,
        server_url_permission=security.make_url_permission_check(
            user_id=user_id,
            session_id=None,
            server_auth_scope=auth.execution_scope,
            policy_enabled=server._policy_context_enabled(),
            policy_targets=metadata,
        ),
    )
    return context, security


async def _search(operation, body, request, auth, server):
    context, security = await _context(request, auth, server)
    tool = f"web.image_{operation}"

    async def preflight(actual_operation, validated):
        await security.image_search_preflight(
            context, f"web.image_{actual_operation}", validated.model_dump(exclude_unset=True)
        )

    try:
        trusted = replace(ImageSearchModule.search_context(context, tool), preflight=preflight)
        return await _service(request).search(operation, body, trusted)
    except ImageSearchError as error:
        return _error(error, operation)


@router.post("/image-sources", response_model=ImageSearchResult)
async def image_sources(
    body: ImageSearchRequest,
    request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    return await _search("sources", body, request, auth, server)


@router.post("/image-similar", response_model=ImageSearchResult)
async def image_similar(
    body: ImageSearchRequest,
    request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    return await _search("similar", body, request, auth, server)


@router.post("/image-identify", response_model=ImageSearchResult)
async def image_identify(
    body: ImageSearchRequest,
    request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    return await _search("identify", body, request, auth, server)


@router.get("/image-backends")
async def image_backends(
    request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    try:
        context, security = await _context(request, auth, server)
        # Reuse the image-only inventory permission intersection without registering a transport.
        from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig

        module = ImageSearchModule(
            ModuleConfig(name="image_search"),
            service=_service(request),
            authorize_context=security.image_context_allowed,
        )
        return await module._inventory(context)
    except ImageSearchError as exc:
        return _error(exc, "backends")


@router.get("/image-staging/{token}")
async def image_staging(token: str, request: Request):
    """The scoped unguessable URL is the only bearer authority for provider reads."""
    staging = getattr(request.app.state, "image_search_staging", None)
    if staging is None:
        return JSONResponse(
            status_code=404, content={"detail": "Image not found"}, headers={"Cache-Control": "no-store"}
        )
    try:
        data, mime = await staging.read(token)
        return Response(data, media_type=mime, headers={"Cache-Control": "no-store"})
    except ImageSearchError:
        return JSONResponse(
            status_code=404, content={"detail": "Image not found"}, headers={"Cache-Control": "no-store"}
        )
