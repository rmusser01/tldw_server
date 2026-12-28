"""
Unified MCP API Endpoints

Production-ready endpoints for the unified MCP module with enhanced security and monitoring.

Environment:
    - ``MCP_SINGLE_USER_COMPAT_SHIM``: When set to ``0``/``false``/``off``, disables
      the single-user API key compatibility shim so that all API keys are validated
      via the multi-user API key manager path regardless of AUTH_MODE/PROFILE.
"""

import contextlib
import ipaddress
import os
import secrets
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, Security, WebSocket, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, Field

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
import tldw_Server_API.app.core.AuthNZ.api_key_manager as _api_key_manager
import tldw_Server_API.app.core.AuthNZ.ip_allowlist as _ip_allowlist
import tldw_Server_API.app.core.AuthNZ.orgs_teams as _orgs_teams
import tldw_Server_API.app.core.AuthNZ.settings as _settings
import tldw_Server_API.app.core.AuthNZ.websocket_session_auth as _websocket_session_auth
import tldw_Server_API.app.core.MCP_unified as _MCP_unified
import tldw_Server_API.app.core.MCP_unified.auth.jwt_manager as _jwt_manager
import tldw_Server_API.app.core.MCP_unified.server as _server
import tldw_Server_API.app.core.Security.url_validation as _url_validation
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    get_db_transaction,
)
from tldw_Server_API.app.api.v1.API_Deps.mcp_deps import get_mcp_server_dep
from tldw_Server_API.app.api.v1.API_Deps.rpg_answer import enforce_answer_mode_generation_controls
from tldw_Server_API.app.api.v1.schemas.admin_schemas import ToolCatalogResponse
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE, SYSTEM_LOGS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import (
    get_settings,
)
from tldw_Server_API.app.core.AuthNZ.websocket_session_auth import (
    cookie_websocket_rejection_code,
)
from tldw_Server_API.app.core.feature_flags import is_mcp_hub_policy_enforcement_enabled
from tldw_Server_API.app.core.MCP_unified import MCPRequest, MCPResponse, MCPServer, get_mcp_server
from tldw_Server_API.app.core.MCP_unified.auth import UserRole
from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData
from tldw_Server_API.app.core.MCP_unified.auth_scope import project_authenticated_execution_scope
from tldw_Server_API.app.core.MCP_unified.execution_outcomes import ModuleAdmissionDenied
from tldw_Server_API.app.core.MCP_unified.jsonrpc_transport import (
    invalid_request_response,
    mcp_response_to_json,
    mcp_responses_to_json,
    parse_jsonrpc_body,
    prepare_jsonrpc_batch,
    prepare_jsonrpc_request,
    restore_explicit_null_jsonrpc_ids,
)
from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import get_metrics_collector
from tldw_Server_API.app.core.MCP_unified.protocol import _trusted_compat_claims_metadata
from tldw_Server_API.app.core.MCP_unified.protocol_types import AuthenticatedExecutionScope
from tldw_Server_API.app.core.MCP_unified.security.request_guards import enforce_http_security
from tldw_Server_API.app.core.MCP_unified.transport.rpg_answer import rpg_answer_guard
from tldw_Server_API.app.core.Security.standalone_html_request_guard import (
    match_standalone_request_route,
    standalone_request_validation_response,
)
from tldw_Server_API.app.core.Slides.standalone_html_validation_pool import (
    STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY,
    get_app_standalone_html_validation_pool,
)
from tldw_Server_API.app.services import admin_tool_catalog_service

_MCP_UNIFIED_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    ipaddress.AddressValueError,
    ipaddress.NetmaskValueError,
)
_ACCESS_TOKEN_TYPE = "access"  # nosec B105


class _MCPRoute(APIRoute):
    """Redact body-validation details on standalone-aware MCP transports."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        original = super().get_route_handler()

        async def route_handler(request: Request) -> Response:
            try:
                return await original(request)
            except RequestValidationError as exc:
                route = match_standalone_request_route(request.method, request.url.path)
                if route is None or route.mode != "generic_mcp":
                    raise
                return standalone_request_validation_response(request, exc)

        return route_handler


# Create router
router = APIRouter(prefix="/mcp", tags=["mcp-unified"], route_class=_MCPRoute)

# Security
security = HTTPBearer(auto_error=False)


def _normalize_optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _parse_safe_config_query(config: str | None) -> dict[str, Any]:
    """Parse base64url-encoded JSON safe config from a query parameter."""
    if not config:
        return {}
    try:
        import base64
        import binascii
        import json as _json

        raw = config.strip()
        padded = raw + ("=" * (-len(raw) % 4))
        decoded = base64.b64decode(
            padded.encode("ascii"),
            altchars=b"-_",
            validate=True,
        ).decode("utf-8")
        parsed = _json.loads(decoded)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("safe config must decode to a JSON object")
    except (binascii.Error, UnicodeError, ValueError, TypeError):
        logger.debug("Failed to parse safe config")
        raise HTTPException(
            status_code=400,
            detail={
                "code": "invalid_safe_config",
                "reason_code": "invalid_params",
                "message": "The config query parameter must be base64url-encoded JSON.",
                "next_action": "Remove the config parameter or send a valid encoded JSON object.",
            },
        ) from None


# Request/Response models
class ServerStatusResponse(BaseModel):
    """Server status response"""

    status: str
    version: str
    uptime_seconds: float
    connections: dict[str, int]
    modules: dict[str, int]
    surface: dict[str, Any] | None = None
    problem_modules: list[dict[str, str]] | None = None
    config_warnings: list[dict[str, str]] | None = None


class ServerMetricsResponse(BaseModel):
    """Server metrics response"""

    connections: dict[str, Any]
    modules: dict[str, dict[str, Any]]


class ToolExecutionRequest(BaseModel):
    """Tool execution request"""

    tool_name: str = Field(..., min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionResponse(BaseModel):
    """Tool execution response"""

    result: Any
    execution_time_ms: float
    module: str


class ModuleHealthResponse(BaseModel):
    """Module health response"""

    module_id: str
    status: str
    message: str
    checks: dict[str, bool]
    metrics: Optional[dict[str, Any]] = None


class AuthTokenRequest(BaseModel):
    """Authentication token request"""

    username: str
    password: Optional[str] = None
    api_key: Optional[str] = None


class AuthTokenResponse(BaseModel):
    """Authentication token response"""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: Optional[str] = None


class AuthRefreshRequest(BaseModel):
    """Refresh authentication request payload."""

    refresh_token: str = Field(..., description="Refresh token value. Must be sent in the JSON body.")
    token_id: Optional[str] = Field(
        default=None,
        description="Optional refresh token identifier when known by the client.",
    )


def _get_derived_user_id(user: Optional[TokenData]) -> Optional[str]:
    """Return user.sub when available, otherwise None."""
    return user.sub if user else None


def _extract_api_key_permissions(info: Optional[dict[str, Any]]) -> list[str]:
    """Normalize API key scopes into MCP permissions."""
    if not info:
        return []
    try:
        from tldw_Server_API.app.core.AuthNZ.api_key_manager import normalize_scope
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        return []

    raw_scopes = info.get("scopes")
    if raw_scopes is None:
        raw_scopes = info.get("scope")

    try:
        scopes = normalize_scope(raw_scopes)
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        scopes = set()

    return sorted(scopes) if scopes else []


def _should_use_single_user_api_key_compat() -> bool:
    """
    Decide whether to use the single-user API key compatibility shim.

    Behaviour:
    - When MCP_SINGLE_USER_COMPAT_SHIM is explicitly disabled (\"0\"/\"false\"/\"off\"),
      the shim is turned off regardless of AUTH_MODE/PROFILE and API keys are
      always validated via the multi-user API key manager path.
    - Otherwise (default), the shim is enabled only when the runtime profile
      indicates a single-user-style deployment, mirroring the existing behaviour.
    """
    flag = os.getenv("MCP_SINGLE_USER_COMPAT_SHIM", "").strip().lower()
    if flag in {"0", "false", "off"}:
        return False
    try:
        return bool(_settings.is_single_user_profile_mode())
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP unified: single-user profile detection failed; defaulting compat shim to False",
            extra={"auth_method": "single_user_compat_shim"},
            exc_info=True,
        )
        return False


def _require_demo_auth_enabled(request: Request) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Require the direct MCP demo-auth surface to be explicitly enabled."""
    if not _testing.env_flag_enabled("MCP_ENABLE_DEMO_AUTH"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Direct MCP auth is disabled. Use AuthNZ bearer tokens.",
        )

    cfg = _MCP_unified.get_config()
    test_mode = _testing.is_test_mode()
    if not cfg.debug_mode and not test_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo auth is restricted to debug/test environments.",
        )

    demo_secret = os.getenv("MCP_DEMO_AUTH_SECRET", "")
    if len(demo_secret) < 16:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Demo auth secret not configured; set MCP_DEMO_AUTH_SECRET to enable.",
        )

    client_host = getattr(request.client, "host", None)
    if client_host == "testclient" and test_mode:
        client_host = "127.0.0.1"
    try:
        peer_ip = ipaddress.ip_address(client_host) if client_host else None
    except ValueError:
        peer_ip = None
    if not peer_ip or (not peer_ip.is_loopback and not peer_ip.is_private):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo auth is only available from loopback/private addresses.",
        )
    return peer_ip


def _get_client_ip(request: Optional[Request]) -> Optional[str]:
    """Extract client IP from the incoming request."""
    if request is None:
        return None
    try:
        return _ip_allowlist.resolve_client_ip(request, get_settings())
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug("Failed to extract client IP")
    return None


def _authenticated_execution_scope(
    *,
    principal: AuthPrincipal | None,
    user: TokenData | None,
    api_key_info: dict[str, Any] | None,
) -> AuthenticatedExecutionScope | None:
    """Resolve active scope only from server-authenticated credential data."""

    try:
        return project_authenticated_execution_scope(
            authenticated_user_id=getattr(user, "sub", None),
            principal_user_id=getattr(principal, "user_id", None),
            principal_active_org_id=getattr(principal, "active_org_id", None),
            principal_active_team_id=getattr(principal, "active_team_id", None),
            api_key_info=api_key_info,
        )
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Invalid authenticated scope") from exc


@dataclass
class McpAuthContext:
    """Resolved authentication context for MCP HTTP endpoints."""

    user: Optional[TokenData]
    principal: Optional[AuthPrincipal]
    api_key_info: Optional[dict[str, Any]]
    raw_api_key: Optional[str]
    execution_scope: AuthenticatedExecutionScope | None = field(init=False)

    def __post_init__(self) -> None:
        if self.api_key_info is not None:
            if not isinstance(self.api_key_info, dict):
                raise HTTPException(status_code=403, detail="Invalid authenticated scope")
            self.api_key_info = dict(self.api_key_info)
        self.execution_scope = _authenticated_execution_scope(
            principal=self.principal,
            user=self.user,
            api_key_info=self.api_key_info,
        )


@contextlib.contextmanager
def _rpg_answer_controls(request: Request, auth: McpAuthContext) -> Iterator[None]:
    """Bind the authenticated HTTP principal for each executed RPG answer."""
    principal = auth.principal

    async def authorize(user_id: str | None) -> None:
        if principal is None or principal.user_id is None or str(principal.user_id) != user_id:
            raise ModuleAdmissionDenied("RPG answers require an authenticated principal")
        try:
            await enforce_answer_mode_generation_controls(request, principal, reuse_request_admission=False)
        except HTTPException as exc:
            if 400 <= exc.status_code < 500:
                raise ModuleAdmissionDenied("RPG answer generation denied") from exc
            raise PermissionError("RPG answer generation denied") from exc

    token = rpg_answer_guard.set(authorize)
    try:
        yield
    finally:
        rpg_answer_guard.reset(token)


def _principal_to_token_data(principal: AuthPrincipal) -> Optional[TokenData]:
    """Best-effort conversion from claim-first principal to MCP TokenData."""
    sub: str = ""
    if principal.user_id is not None:
        sub = str(principal.user_id)
    elif principal.subject:
        sub = str(principal.subject)
    elif principal.api_key_id is not None:
        sub = f"api_key:{principal.api_key_id}"
    if not sub:
        return None
    return TokenData(
        sub=sub,
        username=principal.username,
        roles=list(principal.roles or []),
        permissions=list(principal.permissions or []),
        token_type=str(principal.token_type or "access"),
    )


# Dependency functions


async def _resolve_token_data_compat(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Security(security),
    x_api_key: Optional[str] = Header(None, alias="X-API-KEY"),
) -> Optional[TokenData]:
    """Compatibility resolver for TokenData (AuthNZ JWT, MCP JWT, or API key).

    The resolution order deliberately mirrors the main AuthNZ stack:
    1) AuthNZ access JWT (multi-user).
    2) MCP JWT (for tools integrations).
    3) API key:
       - Single-user mode: treat SINGLE_USER_API_KEY as an admin-style principal.
       - Multi-user: validate via APIKeyManager and map to a user id.

    When the multi-user API key path succeeds, this helper also attaches the
    resolved API key metadata to ``request.state.mcp_api_key_info`` so that
    downstream handlers (for example, :func:`get_mcp_auth_context` and
    ``_attach_api_key_metadata``) can reuse the information without re-validating
    the same key or double-counting usage/audit events.
    """
    # Try AuthNZ JWT first (multi-user)
    authnz_token_failed = False
    token = credentials.credentials if credentials and credentials.credentials else None
    try:
        if token:
            if request is None:
                from starlette.requests import Request as _Request

                request = _Request({"type": "http", "headers": []})
            user = await _auth_deps.verify_jwt_and_fetch_user(request, token)
            uid = str(getattr(user, "id", None))
            if uid:
                return TokenData(
                    sub=uid,
                    username=getattr(user, "username", None),
                    roles=list(getattr(user, "roles", []) or []),
                    permissions=list(getattr(user, "permissions", []) or []),
                    token_type=_ACCESS_TOKEN_TYPE,
                )
    except HTTPException:
        logger.debug(
            "AuthNZ JWT verification rejected the token",
            extra={"auth_method": "authnz_jwt"},
            exc_info=True,
        )
        if token and _server._is_authnz_access_token(token):
            logger.debug(
                "AuthNZ JWT rejected; not falling back to MCP JWT",
                extra={"auth_method": "authnz_jwt"},
                exc_info=True,
            )
            authnz_token_failed = True
            if not x_api_key:
                return None
        logger.debug(
            "AuthNZ JWT check failed; falling back to MCP JWT / API key",
            extra={"auth_method": "authnz_jwt"},
            exc_info=True,
        )
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "AuthNZ JWT verification raised an exception",
            extra={"auth_method": "authnz_jwt"},
            exc_info=True,
        )
        if token and _server._is_authnz_access_token(token):
            logger.debug(
                "AuthNZ JWT rejected; not falling back to MCP JWT",
                extra={"auth_method": "authnz_jwt"},
                exc_info=True,
            )
            authnz_token_failed = True
            if not x_api_key:
                return None
        logger.debug(
            "AuthNZ JWT check failed; falling back to MCP JWT / API key",
            extra={"auth_method": "authnz_jwt"},
            exc_info=True,
        )

    # MCP JWT fallback
    try:
        if not authnz_token_failed and credentials and credentials.credentials:
            jwt_manager = _jwt_manager.get_jwt_manager()
            return jwt_manager.verify_token(credentials.credentials)
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP token verification failed; falling back to API key",
            extra={"auth_method": "mcp_jwt"},
            exc_info=True,
        )

    # API key fallback
    try:
        if x_api_key:
            # Single-user mode: accept the configured SINGLE_USER_API_KEY directly,
            # mirroring the semantics in get_request_user/get_auth_principal.
            try:
                if _should_use_single_user_api_key_compat():
                    settings = get_settings()
                    allowed: set[str] = set()
                    if settings.SINGLE_USER_API_KEY:
                        allowed.add(settings.SINGLE_USER_API_KEY)
                    if x_api_key in {a for a in allowed if a}:
                        client_ip = _get_client_ip(request)
                        if not _ip_allowlist.is_single_user_ip_allowed(client_ip, settings):
                            return None
                        auth_via = "single_user_api_key"
                        if request is not None:
                            request.state.mcp_compat_auth_metadata = _trusted_compat_claims_metadata(
                                auth_via=auth_via,
                                compat_claims_source="mounted_http",
                            )
                        roles = [UserRole.ADMIN.value]
                        perms = []
                        return TokenData(
                            sub=str(settings.SINGLE_USER_FIXED_ID),
                            username="single_user",
                            roles=roles,
                            permissions=perms,
                            token_type=_ACCESS_TOKEN_TYPE,
                        )
            except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                # Fall through to multi-user API key validation
                logger.debug(
                    "Single-user API key check failed, falling through to multi-user validation",
                    extra={"auth_method": "single_user_api_key"},
                    exc_info=True,
                )
            api_mgr = await _api_key_manager.get_api_key_manager()
            client_ip = _get_client_ip(request)
            info = await api_mgr.validate_api_key(x_api_key, ip_address=client_ip)
            if info and info.get("user_id"):
                # Attach API key metadata to the request state so downstream
                # handlers can reuse it without re-validating (avoids double
                # usage/audit updates when the compatibility resolver is used as a
                # dependency alongside per-endpoint validate_api_key calls).
                try:
                    if request is not None:
                        request.state.mcp_api_key_info = info
                except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                    logger.debug(
                        "MCP unified: failed to attach API key info to request state",
                        extra={"auth_method": "api_key"},
                        exc_info=True,
                    )
                return TokenData(
                    sub=str(info["user_id"]),
                    username=None,
                    roles=["api_client"],
                    permissions=_extract_api_key_permissions(info),
                    token_type=_ACCESS_TOKEN_TYPE,
                )
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "API key check failed in MCP unified compatibility token resolver",
            extra={"auth_method": "api_key"},
            exc_info=True,
        )

    return None


async def _get_optional_auth_principal(request: Request) -> Optional[AuthPrincipal]:
    """Best-effort principal resolver for optional MCP auth context."""
    try:
        current = getattr(request.state, "auth", None)
        if isinstance(current, AuthPrincipal):
            return current
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP unified: failed to read request.state.auth for optional principal",
            exc_info=True,
        )

    try:
        return await _auth_deps.get_auth_principal(request)
    except HTTPException:
        return None
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP unified: optional principal resolution failed",
            exc_info=True,
        )
        return None


async def _get_optional_token_data(
    request: Request,
    principal: Optional[AuthPrincipal] = Depends(_get_optional_auth_principal),
    credentials: HTTPAuthorizationCredentials = Security(security),
    x_api_key: Optional[str] = Header(None, alias="X-API-KEY"),
) -> Optional[TokenData]:
    """Claim-first TokenData resolver with compatibility fallback."""
    if principal is not None:
        token_data = _principal_to_token_data(principal)
        if token_data is not None:
            return token_data
    return await _resolve_token_data_compat(
        request=request,
        credentials=credentials,
        x_api_key=x_api_key,
    )


async def get_mcp_auth_context(
    request: Request,
    user: Optional[TokenData] = Depends(_get_optional_token_data),
    principal: Optional[AuthPrincipal] = Depends(_get_optional_auth_principal),
    x_api_key: Optional[str] = Header(None, alias="X-API-KEY"),
) -> McpAuthContext:
    """Resolve MCP auth context (user + API key metadata) for HTTP endpoints.

    Prefers the claim-first principal for user claims and falls back to
    :func:`_resolve_token_data_compat` only when needed for compatibility. Surfaces any
    API key metadata attached to ``request.state.mcp_api_key_info`` by the
    multi-user API key path. HTTP handlers should rely on the resulting
    :class:`McpAuthContext` (and helper functions like ``_attach_api_key_metadata``)
    rather than re-validating API keys themselves.
    """
    api_key_info: Optional[dict[str, Any]] = None
    try:
        if request is not None:
            api_key_info = getattr(request.state, "mcp_api_key_info", None)
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP unified: failed to read API key info from request state",
            exc_info=True,
        )
        api_key_info = None
    return McpAuthContext(
        user=user,
        principal=principal,
        api_key_info=api_key_info,
        raw_api_key=x_api_key,
    )


async def _attach_api_key_metadata(
    auth: McpAuthContext,
    http_request: Optional[Request],
    *,
    log_on_error: bool = False,
    log_prefix: str = "HTTP",
) -> dict[str, Any]:
    """Attach authentication scope and configured policy context for MCP HTTP endpoints.

    Prefers any API key info already attached to the auth context and falls back
    to validating the raw API key when needed.

    Re-validation can trigger usage and audit side effects via the API key
    manager (for example, incrementing usage counters or emitting audit logs),
    so this helper intentionally avoids re-validating when cached API key info
    is already available on the auth context.
    """
    metadata: dict[str, Any] = {}
    api_key_info: Optional[dict[str, Any]] = None

    if auth.api_key_info is not None:
        api_key_info = auth.api_key_info

    if auth.raw_api_key and api_key_info is None:
        try:
            api_mgr = await _api_key_manager.get_api_key_manager()
            client_ip = _get_client_ip(http_request)
            api_key_info = await api_mgr.validate_api_key(auth.raw_api_key, ip_address=client_ip)
        except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
            if log_on_error:
                logger.debug(
                    "MCP unified {} API key metadata attach failed",
                    log_prefix,
                    exc_info=True,
                )
            api_key_info = None

    if api_key_info is not None and auth.api_key_info is None:
        if not isinstance(api_key_info, dict):
            raise HTTPException(status_code=403, detail="Invalid authenticated scope")
        api_key_info = dict(api_key_info)
        auth.execution_scope = _authenticated_execution_scope(
            principal=auth.principal,
            user=auth.user,
            api_key_info=api_key_info,
        )
        auth.api_key_info = api_key_info

    if api_key_info:
        if api_key_info.get("org_id") is not None:
            metadata["org_id"] = api_key_info.get("org_id")
        if api_key_info.get("team_id") is not None:
            metadata["team_id"] = api_key_info.get("team_id")
        try:
            from tldw_Server_API.app.core.AuthNZ.api_key_manager import normalize_scope

            raw_scopes = api_key_info.get("scopes")
            if raw_scopes is None:
                raw_scopes = api_key_info.get("scope")
            scopes = normalize_scope(raw_scopes)
            if scopes:
                metadata["api_key_scopes"] = sorted(scopes)
                metadata["auth_via"] = "api_key"
        except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
            logger.debug(
                "MCP unified {} API key scope normalization failed",
                log_prefix,
                exc_info=True,
            )

    if http_request is not None:
        try:
            trusted_metadata = getattr(http_request.state, "mcp_compat_auth_metadata", None)
        except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
            trusted_metadata = None
        if isinstance(trusted_metadata, dict):
            metadata.update(trusted_metadata)

    _attach_rg_ingress_metadata(metadata, http_request)
    _attach_workspace_ingress_metadata(metadata, http_request)
    metadata["mcp_policy_context_enabled"] = is_mcp_hub_policy_enforcement_enabled()
    if http_request is not None:
        app = http_request.scope.get("app")
        if app is not None:
            metadata[STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY] = await get_app_standalone_html_validation_pool(app)
    return metadata


def _attach_rg_ingress_metadata(metadata: dict[str, Any], http_request: Optional[Request]) -> None:
    """Attach RG ingress metadata when policy has been enforced upstream."""
    if not http_request:
        return
    try:
        policy_id = getattr(http_request.state, "rg_policy_id", None)
        if policy_id:
            metadata["rg_ingress_enforced"] = True
            metadata["rg_policy_id"] = str(policy_id)
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Failed to read rg_policy_id from request state",
            error=str(exc),
            exc_info=True,
        )


def _attach_workspace_ingress_metadata(
    metadata: dict[str, Any],
    http_request: Optional[Request],
) -> None:
    """Attach trusted direct-ingress workspace metadata for MCP path scoping."""
    if not http_request:
        return
    try:
        workspace_id = str(http_request.headers.get("x-tldw-workspace-id") or "").strip()
        if workspace_id:
            metadata["workspace_id"] = workspace_id
        cwd = str(http_request.headers.get("x-tldw-cwd") or "").strip()
        if cwd:
            metadata["cwd"] = cwd
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Failed to read direct MCP workspace headers",
            error=str(exc),
            exc_info=True,
        )


def _resolve_auth_principal_from_request(request: Optional[Request]) -> Optional[AuthPrincipal]:
    """Best-effort resolver for AuthPrincipal already attached to request state."""
    if request is None:
        return None
    try:
        principal = getattr(request.state, "auth", None)
        if isinstance(principal, AuthPrincipal):
            return principal
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug(
            "MCP unified: failed to resolve request.state.auth principal",
            exc_info=True,
        )
    return None


def _principal_has_admin_claims(principal: Optional[AuthPrincipal]) -> bool:
    """Return True when principal carries admin-style claims."""
    if principal is None:
        return False
    try:
        roles = {str(role).strip().lower() for role in (getattr(principal, "roles", []) or []) if str(role).strip()}
        permissions = {
            str(perm).strip().lower() for perm in (getattr(principal, "permissions", []) or []) if str(perm).strip()
        }
        if "admin" in roles:
            return True
        if "*" in permissions:
            return True
        if SYSTEM_CONFIGURE in permissions:
            return True
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        return False
    return False


def _is_catalog_admin_context(
    request: Optional[Request],
    user: Optional[TokenData],
    principal: Optional[AuthPrincipal] = None,
) -> bool:
    """Claim-first admin check for MCP tool catalogs visibility."""
    if principal is not None:
        return _principal_has_admin_claims(principal)

    principal = _resolve_auth_principal_from_request(request)
    if principal is not None:
        return _principal_has_admin_claims(principal)

    # Compatibility fallback when no principal is attached to request.state.
    try:
        roles = list(getattr(user, "roles", []) or [])
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        return False
    return any(str(role).lower() == "admin" for role in roles)


def _jsonrpc_error_response(response: MCPResponse) -> JSONResponse:
    """Return an explicit JSON-RPC error response with normalized shape."""
    return JSONResponse(mcp_response_to_json(response))


def _mcp_recovery_headers(reason_code: str, next_action: str) -> dict[str, str]:
    """Return additive recovery headers for string-body HTTP errors."""
    return {
        "X-MCP-Reason-Code": reason_code,
        "X-MCP-Next-Action": next_action,
    }


def _mcp_permission_detail(
    response: MCPResponse,
    *,
    hint: str,
    reason_code: str = "permission_denied",
    next_action: str = "Use a token or API key with the required MCP permission.",
) -> dict[str, str] | None:
    """Return an HTTP-friendly permission detail for MCP authorization errors."""
    if response.error is None or response.error.code != -32001:
        return None
    error_data = response.error.data if isinstance(response.error.data, dict) else {}
    return {
        "message": response.error.message or "Insufficient permissions",
        "hint": str(error_data.get("hint") or hint),
        "reason_code": str(error_data.get("reason_code") or reason_code),
        "next_action": str(error_data.get("next_action") or next_action),
    }


def _is_anonymous_mcp_request(http_request: Request, auth: McpAuthContext) -> bool:
    """Return True when no MCP HTTP authentication material was provided."""
    if auth.user is not None or auth.principal is not None or auth.raw_api_key:
        return False
    try:
        return not bool(http_request.headers.get("authorization"))
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug("Failed to inspect MCP HTTP authorization header")
    return False


# WebSocket endpoint


@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    client_id: Optional[str] = Query(None, description="Client identifier"),
    token: Optional[str] = Query(
        None,
        description=(
            "Legacy query authentication token; disabled by default unless "
            "MCP_WS_ALLOW_QUERY_AUTH=true. Prefer headers or WebSocket subprotocol auth."
        ),
    ),
    api_key: Optional[str] = Query(
        None,
        description=(
            "Legacy query API key; disabled by default unless MCP_WS_ALLOW_QUERY_AUTH=true. "
            "Prefer headers or WebSocket subprotocol auth."
        ),
    ),
    mcp_session_id: Optional[str] = Query(None, description="Stable MCP session identifier"),
    workspace_id: Optional[str] = Query(None, description="Trusted workspace identifier"),
    cwd: Optional[str] = Query(None, description="Current working directory within the workspace"),
):
    """
    WebSocket endpoint for MCP protocol.

    Supports:
    - Full MCP protocol over WebSocket
    - Header or WebSocket subprotocol authentication
    - Legacy query auth only when explicitly enabled
    - Real-time bidirectional communication
    - Automatic reconnection support

    Example:
    ```javascript
    const ws = new WebSocket(
        'ws://localhost:8000/api/v1/mcp/ws?client_id=my-client',
        ['bearer', jwtToken]
    );

    ws.onopen = () => {
        ws.send(JSON.stringify({
            jsonrpc: "2.0",
            method: "initialize",
            params: {
                clientInfo: {
                    name: "My Client",
                    version: "1.0.0"
                }
            },
            id: 1
        }));
    };
    ```
    """
    await _websocket_session_auth.resolve_single_user_cookie_websocket(websocket)
    cookie_close_code = cookie_websocket_rejection_code(websocket)
    if cookie_close_code is not None:
        await websocket.close(code=cookie_close_code)
        return

    server = get_mcp_server()

    # Ensure server is initialized
    if not server.initialized:
        await server.initialize()

    # Handle WebSocket connection
    validation_pool = await get_app_standalone_html_validation_pool(websocket.app)
    await server.handle_websocket(
        websocket,
        client_id=_normalize_optional_text(client_id),
        auth_token=_normalize_optional_text(token),
        api_key=_normalize_optional_text(api_key),
        mcp_session_id=_normalize_optional_text(mcp_session_id),
        workspace_id=_normalize_optional_text(workspace_id),
        cwd=_normalize_optional_text(cwd),
        runtime_metadata={
            STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY: validation_pool,
        },
    )


# HTTP endpoints


@router.post(
    "/request",
    responses={
        status.HTTP_200_OK: {
            "description": "JSON-RPC response object.",
        },
        status.HTTP_204_NO_CONTENT: {
            "description": "MCP request acknowledged with no response body.",
        },
    },
)
async def mcp_request(
    http_request: Request,
    response: Response,
    client_id: Optional[str] = Query(None, description="Client identifier"),
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    mcp_session_id: Optional[str] = Header(None, alias="mcp-session-id"),
    config: Optional[str] = Query(None, description="Base64-encoded JSON safe config for this request"),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Process an MCP request via HTTP.

    This endpoint provides a simpler alternative to WebSocket for clients
    that don't need real-time bidirectional communication.
    """
    raw_body = await http_request.body()
    payload = parse_jsonrpc_body(raw_body)
    if isinstance(payload, MCPResponse):
        return _jsonrpc_error_response(payload)

    request_plan = prepare_jsonrpc_request(payload)
    if request_plan.error is not None or request_plan.request is None:
        return _jsonrpc_error_response(
            request_plan.error or invalid_request_response("Invalid request", request_id=None)
        )

    # Ensure server is initialized
    if not server.initialized:
        await server.initialize()

    # Process request
    # Attach org/team metadata when auth via API key. Prefer any metadata attached
    # by the compatibility resolver to avoid re-validating the same key and
    # double-counting usage/audit; fall back to a direct lookup when needed.
    metadata = await _attach_api_key_metadata(auth, http_request)

    # Derive user id from the authenticated token user when present.
    derived_user_id = _get_derived_user_id(auth.user)

    # Parse optional safe config (base64url-encoded JSON)
    safe_config = _parse_safe_config_query(config)

    # Session lifecycle: if initialize and no session id provided, generate one and return header
    try:
        if isinstance(payload, dict) and payload.get("method") == "initialize" and not mcp_session_id:
            import uuid as _uuid

            mcp_session_id = _uuid.uuid4().hex
            response.headers["mcp-session-id"] = mcp_session_id
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug("Failed to generate session ID for initialize request")

    if auth.user:
        if auth.user.roles:
            metadata.setdefault("roles", auth.user.roles)
        if auth.user.permissions:
            metadata.setdefault("permissions", auth.user.permissions)

    if mcp_session_id:
        metadata["session_id"] = mcp_session_id
    if safe_config:
        metadata["safe_config"] = safe_config

    with _rpg_answer_controls(http_request, auth):
        resp_obj = await server.handle_http_request(
            request_plan.request,
            client_id=client_id,
            user_id=derived_user_id,
            metadata=metadata or None,
            server_auth_scope=auth.execution_scope,
        )
    if request_plan.is_notification:
        return Response(status_code=204)
    if resp_obj is None:
        return Response(status_code=204)
    if request_plan.explicit_null_id:
        restore_explicit_null_jsonrpc_ids(resp_obj, {request_plan.null_id_sentinel})
    if request_plan.request.method == "tools/list" and _is_anonymous_mcp_request(http_request, auth):
        permission_detail = _mcp_permission_detail(
            resp_obj,
            hint="Permission denied for listing tools. Contact an admin.",
            next_action="Use a token or API key with tools discovery permission.",
        )
        if permission_detail is not None:
            raise HTTPException(status_code=403, detail=permission_detail)
    headers = dict(response.headers)
    return JSONResponse(mcp_response_to_json(resp_obj), headers=headers)


@router.post(
    "/request/batch",
    responses={
        status.HTTP_200_OK: {
            "description": "JSON-RPC response object or response batch.",
        },
        status.HTTP_204_NO_CONTENT: {
            "description": "JSON-RPC notification batch acknowledged with no response body.",
        },
    },
)
async def mcp_request_batch(
    http_request: Request,
    response: Response,
    client_id: Optional[str] = Query(None, description="Client identifier"),
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    mcp_session_id: Optional[str] = Header(None, alias="mcp-session-id"),
    config: Optional[str] = Query(None, description="Base64-encoded JSON safe config for this request"),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Process a batch of MCP requests via HTTP.
    Accepts a JSON array of JSON-RPC 2.0 requests and returns an array
    of responses. Notifications (no id) are dropped per spec.
    """
    raw_body = await http_request.body()
    payload = parse_jsonrpc_body(raw_body)
    if isinstance(payload, MCPResponse):
        return _jsonrpc_error_response(payload)
    if not isinstance(payload, list):
        return _jsonrpc_error_response(invalid_request_response("Invalid request: batch payload must be an array"))
    if not payload:
        return _jsonrpc_error_response(invalid_request_response("Invalid request: empty batch"))

    batch_plan = prepare_jsonrpc_batch(payload)

    if not server.initialized:
        await server.initialize()

    # Attach org/team metadata when auth via API key. Prefer any metadata attached
    # by the compatibility resolver to avoid re-validating the same key and
    # double-counting usage/audit; fall back to a direct lookup when needed.
    metadata = await _attach_api_key_metadata(
        auth,
        http_request,
        log_on_error=True,
        log_prefix="batch",
    )

    # Derive user id from the authenticated token user when present.
    derived_user_id = _get_derived_user_id(auth.user)

    # Optional safe config
    safe_config = _parse_safe_config_query(config)

    # If any initialize request is present and no session id was provided, generate one.
    try:
        if not mcp_session_id and any(
            isinstance(item, dict) and item.get("method") == "initialize" for item in payload
        ):
            import uuid as _uuid

            mcp_session_id = _uuid.uuid4().hex
            response.headers["mcp-session-id"] = mcp_session_id
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        logger.debug("Failed to generate session ID for batch initialize")

    # Build metadata for batch processing
    if auth.user:
        if auth.user.roles:
            metadata.setdefault("roles", auth.user.roles)
        if auth.user.permissions:
            metadata.setdefault("permissions", auth.user.permissions)
    if mcp_session_id:
        metadata["session_id"] = mcp_session_id
    if safe_config:
        metadata["safe_config"] = safe_config

    server_responses: list[MCPResponse] = []
    if batch_plan.requests:
        with _rpg_answer_controls(http_request, auth):
            handled_responses = await server.handle_http_batch(
                batch_plan.requests,
                client_id=client_id,
                user_id=derived_user_id,
                metadata=metadata or None,
                server_auth_scope=auth.execution_scope,
            )
        if handled_responses:
            server_responses.extend(item for item in handled_responses if item.id is not None)

    resp: list[MCPResponse] = []
    server_response_index = 0
    for entry_type, entry in batch_plan.entries:
        if entry_type == "error":
            if isinstance(entry, MCPResponse):
                resp.append(entry)
            continue
        if server_response_index < len(server_responses):
            resp.append(server_responses[server_response_index])
            server_response_index += 1

    if not resp:
        return Response(status_code=204)

    restore_explicit_null_jsonrpc_ids(resp, batch_plan.explicit_null_id_sentinels)
    headers = dict(response.headers)
    return JSONResponse(mcp_responses_to_json(resp), headers=headers)


@router.get("/status", response_model=ServerStatusResponse)
async def get_server_status(
    _guard: None = Depends(enforce_http_security),
    _auth: McpAuthContext = Depends(get_mcp_auth_context),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Get MCP server status.

    Returns:
    - Server health status
    - Uptime
    - Connection statistics
    - Module health summary
    """

    # Ensure server is initialized
    if not server.initialized:
        await server.initialize()

    server_status = await server.get_status()
    return ServerStatusResponse(**server_status)


@router.get("/metrics", response_model=ServerMetricsResponse)
async def get_server_metrics(
    _principal: AuthPrincipal = Depends(RequirePermission(SYSTEM_LOGS)),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Get detailed server metrics (requires `system.logs` permission or admin).

    Returns:
    - Connection metrics
    - Module performance metrics
    - Error rates
    - Latency statistics
    """

    if not server.initialized:
        await server.initialize()

    metrics = await server.get_metrics()
    return ServerMetricsResponse(**metrics)


@router.get(
    "/metrics/prometheus",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Prometheus text-format MCP metrics",
            "content": {"text/plain; version=0.0.4; charset=utf-8": {}},
        },
    },
)
async def get_prometheus_metrics(
    _principal: AuthPrincipal = Depends(RequirePermission(SYSTEM_LOGS)),
    _guard: None = Depends(enforce_http_security),
):
    """
    Prometheus scrape endpoint for MCP metrics.

    Security: Requires an authenticated principal with the `system.logs`
    permission (or admin-style claims via the standard permission dependency). External
    ingress or Prometheus-side configuration should be used to handle any
    additional network-level access controls.
    """
    collector = get_metrics_collector()
    content = collector.get_prometheus_metrics()
    # Use standard Prometheus content type regardless of availability
    return Response(content=content, media_type="text/plain; version=0.0.4; charset=utf-8")


@router.get(
    "/tools",
    summary="List MCP tools",
    description=(
        "List available MCP tools. Tools are filtered by RBAC; catalog filters shape discovery only.\n\n"
        "Parameters:\n"
        "- `module`: Filter by module id (repeat or comma-separate for multiple modules).\n"
        "- `catalog`: Filter by tool catalog name. The server resolves the name with precedence\n"
        "  `team > org > global` based on the authenticated context (API key or JWT). When both\n"
        "  `catalog` and `catalog_id` are provided, `catalog_id` takes precedence.\n"
        "- `catalog_id`: Filter by tool catalog id directly.\n\n"
        "- `catalog_strict`: Backward-compatible alias for fail-closed catalog resolution;\n"
        "  when combined with `catalog_fail_open`, strict fail-closed behavior wins.\n"
        "- `catalog_fail_open`: When true, unresolved catalogs fall back to the RBAC-filtered\n"
        "  discovery set and return `_meta.catalog.status=fail_open`, unless `catalog_strict=true`.\n\n"
        "Behavior:\n"
        "- If the catalog name/id cannot be resolved, the server returns an empty tool list and\n"
        "  `_meta.catalog.status=unresolved` by default.\n"
        "- `canExecute` reflects the caller's permissions. Catalog membership does not grant\n"
        "  execution rights; it only affects discovery."
    ),
)
async def list_tools(
    http_request: Request,
    module: Optional[list[str]] = Query(None, description="Filter by module(s)"),
    catalog: Optional[str] = Query(None, description="Filter by tool catalog name"),
    catalog_id: Optional[int] = Query(None, description="Filter by tool catalog id"),
    catalog_strict: Optional[bool] = Query(None, description="Fail closed on unresolved catalogs"),
    catalog_fail_open: Optional[bool] = Query(None, description="Fail open unless catalog_strict=true"),
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    List available MCP tools.

    Returns tools with their descriptions and required parameters.
    Tools are filtered based on user permissions if authenticated.
    """
    params: dict[str, Any] = {}
    if module:
        module_values: list[str] = []
        for item in module:
            if not isinstance(item, str):
                continue
            for part in item.split(","):
                part = part.strip()
                if part:
                    module_values.append(part)
        if module_values:
            params["module"] = module_values
    if catalog is not None:
        params["catalog"] = catalog
    if catalog_id is not None:
        params["catalog_id"] = catalog_id
    if catalog_strict is not None:
        params["catalog_strict"] = catalog_strict
    if catalog_fail_open is not None:
        params["catalog_fail_open"] = catalog_fail_open
    request = MCPRequest(method="tools/list", params=params, id="http-tools-list")

    if not server.initialized:
        await server.initialize()

    # Derive user id from the authenticated token user when present.
    user = auth.user
    derived_user_id = _get_derived_user_id(user)

    metadata = await _attach_api_key_metadata(auth, http_request)
    if user:
        if user.roles:
            metadata["roles"] = user.roles
        if user.permissions:
            metadata["permissions"] = user.permissions

    response = await server.handle_http_request(
        request,
        user_id=derived_user_id,
        metadata=metadata or None,
        server_auth_scope=auth.execution_scope,
    )

    if response.error:
        if response.error.code == -32001:
            raise HTTPException(
                status_code=403,
                detail=_mcp_permission_detail(
                    response,
                    hint="Permission denied for listing tools. Contact an admin.",
                    next_action="Use a token or API key with tools discovery permission.",
                ),
            )
        raise HTTPException(
            status_code=500,
            detail="Failed to list MCP tools",
            headers=_mcp_recovery_headers(
                "mcp_tool_list_failed",
                "Check /api/v1/mcp/status for problem_modules and config_warnings.",
            ),
        )

    return response.result


@router.get(
    "/tool_catalogs",
    response_model=list[ToolCatalogResponse],
    summary="List MCP tool catalogs visible to the current user",
    description=(
        "Return MCP tool catalogs scoped to the current user context.\n\n"
        "Scopes:\n"
        "- global: org_id and team_id are NULL\n"
        "- org: org_id matches any org the user belongs to\n"
        "- team: team_id matches any team the user belongs to\n\n"
        "Admins can see all catalogs.\n"
    ),
)
async def list_tool_catalogs(
    http_request: Request,
    scope: str = Query("all", description="Filter by scope: all|global|org|team"),
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    db=Depends(get_db_transaction),
) -> list[ToolCatalogResponse]:
    user = auth.user
    principal = auth.principal
    metadata = await _attach_api_key_metadata(auth, http_request)

    if user is None and principal is None and not metadata:
        raise HTTPException(status_code=403, detail="Authentication required")

    admin_all = _is_catalog_admin_context(http_request, user, principal)

    org_ids: set[int] = set()
    team_ids: set[int] = set()
    if metadata.get("org_id") is not None:
        with contextlib.suppress(_MCP_UNIFIED_NONCRITICAL_EXCEPTIONS):
            org_ids.add(int(metadata["org_id"]))
    if metadata.get("team_id") is not None:
        with contextlib.suppress(_MCP_UNIFIED_NONCRITICAL_EXCEPTIONS):
            team_ids.add(int(metadata["team_id"]))

    if principal is not None and not admin_all:
        for principal_org_id in list(getattr(principal, "org_ids", []) or []):
            with contextlib.suppress(_MCP_UNIFIED_NONCRITICAL_EXCEPTIONS):
                org_ids.add(int(principal_org_id))
        for principal_team_id in list(getattr(principal, "team_ids", []) or []):
            with contextlib.suppress(_MCP_UNIFIED_NONCRITICAL_EXCEPTIONS):
                team_ids.add(int(principal_team_id))

    if user and not admin_all:
        try:
            uid = int(user.sub)
        except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
            uid = None
        if uid is not None:
            try:
                memberships = await _orgs_teams.list_org_memberships_for_user(uid)
                for m in memberships:
                    try:
                        org_id = int(m.get("org_id"))
                        org_ids.add(org_id)
                    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                        continue
            except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                logger.debug("MCP tool catalogs: org membership lookup failed")

            try:
                memberships = await _orgs_teams.list_active_team_memberships_for_user(uid)
                for membership in memberships:
                    try:
                        team_id_val = membership.get("team_id") if isinstance(membership, dict) else None
                        if team_id_val is not None:
                            team_ids.add(int(team_id_val))
                    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                        continue
            except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
                logger.debug("MCP tool catalogs: team membership lookup failed")

    scope_norm = scope.strip().lower()
    if scope_norm not in {"all", "global", "org", "team"}:
        raise HTTPException(status_code=422, detail="Invalid scope value")

    result_rows = await admin_tool_catalog_service.list_visible_tool_catalogs(
        db,
        scope_norm=scope_norm,
        admin_all=admin_all,
        org_ids=org_ids,
        team_ids=team_ids,
    )

    unique: dict[int, ToolCatalogResponse] = {}
    for row in result_rows:
        try:
            entry = ToolCatalogResponse(**row)
            unique[entry.id] = entry
        except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
            continue
    return list(unique.values())


@router.post("/tools/execute", response_model=ToolExecutionResponse)
async def execute_tool(
    request: ToolExecutionRequest,
    http_request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Execute a specific tool (requires authentication).

    Tools are executed with user context for permission checking.
    """
    import time

    start_time = time.time()

    mcp_request = MCPRequest(
        method="tools/call",
        params={"name": request.tool_name, "arguments": request.arguments},
        id=f"http-tools-execute:{request.tool_name}",
    )

    if not server.initialized:
        await server.initialize()

    if not auth.user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={
                "WWW-Authenticate": "Bearer",
                **_mcp_recovery_headers(
                    "authentication_required",
                    "Send Authorization: Bearer <token> or X-API-KEY with the request.",
                ),
            },
        )

    user = auth.user
    metadata = await _attach_api_key_metadata(auth, http_request, log_on_error=True, log_prefix="tools_execute")
    if user.roles:
        metadata["roles"] = user.roles
    if user.permissions:
        metadata["permissions"] = user.permissions

    derived_user_id = _get_derived_user_id(user)

    with _rpg_answer_controls(http_request, auth):
        response = await server.handle_http_request(
            mcp_request,
            user_id=derived_user_id,
            metadata=metadata or None,
            server_auth_scope=auth.execution_scope,
        )

    if response is None:
        logger.error("MCP server returned no response for tools/call", tool=request.tool_name)
        raise HTTPException(
            status_code=502,
            detail="MCP tool execution returned no response",
            headers=_mcp_recovery_headers(
                "upstream_no_response",
                "Check /api/v1/mcp/status for problem_modules, then retry the tool call.",
            ),
        )

    if response.error:
        # Map authorization failures to 403 with a helpful hint
        if response.error.code == -32001:  # AUTHORIZATION_ERROR
            detail = _mcp_permission_detail(
                response,
                hint=(
                    f"Permission denied. Ask an admin to grant tools.execute:{request.tool_name} "
                    f"or tools.execute:* to your role (Admin → Access Control)."
                ),
                next_action=f"Ask an admin to grant tools.execute:{request.tool_name} or tools.execute:*.",
            )
            raise HTTPException(status_code=403, detail=detail)
        # Invalid params
        if response.error.code == -32602:
            raise HTTPException(
                status_code=400,
                detail=response.error.message,
                headers=_mcp_recovery_headers(
                    "invalid_params",
                    "Check the tool input schema from /api/v1/mcp/tools and retry.",
                ),
            )
        # Other errors
        raise HTTPException(
            status_code=500,
            detail="MCP tool execution failed",
            headers=_mcp_recovery_headers(
                "mcp_tool_execution_failed",
                "Check /api/v1/mcp/status for problem_modules and retry with valid tool arguments.",
            ),
        )

    execution_time = (time.time() - start_time) * 1000

    result_payload = response.result
    # Back-compat: unwrap plain text content to raw string when possible
    display_result = result_payload
    try:
        if isinstance(result_payload, dict):
            content = result_payload.get("content")
            if isinstance(content, list) and content:
                first = content[0]
                if isinstance(first, dict) and first.get("type") == "text" and isinstance(first.get("text"), str):
                    display_result = first.get("text")
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        display_result = result_payload

    served_by = None
    try:
        if isinstance(result_payload, dict):
            served_by = result_payload.get("module")
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        served_by = None

    return ToolExecutionResponse(result=display_result, execution_time_ms=execution_time, module=served_by or "unknown")


@router.get("/modules")
async def list_modules(
    http_request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    List registered MCP modules.

    Returns module information including status and capabilities.
    """
    request = MCPRequest(method="modules/list", id="http-modules-list")

    if not server.initialized:
        await server.initialize()

    # Derive user id from the authenticated token user when present.
    user = auth.user
    derived_user_id = _get_derived_user_id(user)

    metadata = await _attach_api_key_metadata(auth, http_request)
    if user:
        if user.roles:
            metadata["roles"] = user.roles
        if user.permissions:
            metadata["permissions"] = user.permissions

    response = await server.handle_http_request(
        request,
        user_id=derived_user_id,
        metadata=metadata or None,
        server_auth_scope=auth.execution_scope,
    )

    if response.error:
        if response.error.code == -32001:
            raise HTTPException(
                status_code=403,
                detail=_mcp_permission_detail(
                    response,
                    hint="Permission denied for listing modules. Contact an admin.",
                    next_action="Use a token or API key with permission to list MCP modules.",
                ),
            )
        raise HTTPException(
            status_code=500,
            detail="Failed to list MCP modules",
            headers=_mcp_recovery_headers(
                "module_unavailable",
                "Check /api/v1/mcp/status for problem_modules.",
            ),
        )

    return response.result


@router.get("/modules/health")
async def get_modules_health(
    http_request: Request,
    principal: AuthPrincipal = Depends(RequirePermission(SYSTEM_LOGS)),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Get detailed health status of all modules; requires `system.logs` permission (or admin).

    Returns health checks and metrics for each module.
    """
    request = MCPRequest(method="modules/health", id="http-modules-health")

    if not server.initialized:
        await server.initialize()

    meta: dict[str, Any] = {"admin_override": True}
    if principal.roles:
        meta["roles"] = principal.roles
    if principal.permissions:
        meta["permissions"] = principal.permissions
    _attach_rg_ingress_metadata(meta, http_request)

    response = await server.handle_http_request(
        request,
        user_id=principal.principal_id,
        metadata=meta,
        server_auth_scope=_authenticated_execution_scope(
            principal=principal,
            user=None,
            api_key_info=None,
        ),
    )

    if response.error:
        if response.error.code == -32001:
            raise HTTPException(
                status_code=403,
                detail=_mcp_permission_detail(
                    response,
                    hint="Permission denied for listing modules. Contact an admin.",
                    next_action="Use an admin token or a principal with system.logs permission.",
                ),
            )
        raise HTTPException(
            status_code=500,
            detail="Failed to get MCP module health",
            headers=_mcp_recovery_headers(
                "module_unavailable",
                "Check /api/v1/mcp/status for problem_modules.",
            ),
        )

    return response.result


@router.get("/resources")
async def list_resources(
    http_request: Request,
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    List available MCP resources.

    Resources are filtered based on user permissions if authenticated.
    """
    request = MCPRequest(method="resources/list", id="http-resources-list")

    if not server.initialized:
        await server.initialize()

    # Derive user id from the authenticated token user when present.
    user = auth.user
    derived_user_id = _get_derived_user_id(user)

    metadata = await _attach_api_key_metadata(auth, http_request)
    if user:
        if user.roles:
            metadata["roles"] = user.roles
        if user.permissions:
            metadata["permissions"] = user.permissions

    response = await server.handle_http_request(
        request,
        user_id=derived_user_id,
        metadata=metadata or None,
        server_auth_scope=auth.execution_scope,
    )

    if response.error:
        if response.error.code == -32001:
            raise HTTPException(
                status_code=403,
                detail={
                    "message": response.error.message or "Insufficient permissions",
                    "hint": "Permission denied for listing resources. Contact an admin.",
                },
            )
        raise HTTPException(status_code=500, detail="Failed to list MCP resources")

    return response.result


@router.get("/prompts")
async def list_prompts(
    http_request: Request,
    cursor: str | None = Query(None, description="Opaque MCP prompt list cursor"),
    auth: McpAuthContext = Depends(get_mcp_auth_context),
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
) -> dict[str, Any]:
    """
    List available MCP prompts.

    Prompts are filtered based on user permissions if authenticated.
    """
    params = {"cursor": cursor} if cursor is not None else None
    request = MCPRequest(method="prompts/list", params=params, id="http-prompts-list")

    if not server.initialized:
        await server.initialize()

    # Derive user id from the authenticated token user when present.
    user = auth.user
    derived_user_id = _get_derived_user_id(user)

    metadata = await _attach_api_key_metadata(auth, http_request)
    if user:
        if user.roles:
            metadata["roles"] = user.roles
        if user.permissions:
            metadata["permissions"] = user.permissions

    response = await server.handle_http_request(
        request,
        user_id=derived_user_id,
        metadata=metadata or None,
        server_auth_scope=auth.execution_scope,
    )

    if response.error:
        if response.error.code == -32001:
            raise HTTPException(
                status_code=403,
                detail={
                    "message": response.error.message or "Insufficient permissions",
                    "hint": "Permission denied for listing prompts. Contact an admin.",
                },
            )
        raise HTTPException(status_code=500, detail="Failed to list MCP prompts")

    return response.result


# Authentication endpoints


def _demo_principal() -> TokenData:
    """Resolve current development-only grants after the demo route guard."""
    return TokenData(
        sub=os.getenv("MCP_DEMO_AUTH_SUBJECT", "admin_user"),
        username=os.getenv("MCP_DEMO_AUTH_USER", "admin"),
        roles=[UserRole.ADMIN.value],
        permissions=["*"],
    )


@router.post("/auth/token", response_model=AuthTokenResponse)
async def create_token(
    auth_request: AuthTokenRequest,
    request: Request,
    _guard: None = Depends(enforce_http_security),
):
    """
    Issue an MCP access token.

    Note: Direct username/password authentication for MCP is disabled by default.
    Use the primary AuthNZ login flow to obtain a JWT, or enable this endpoint
    explicitly via MCP_ENABLE_DEMO_AUTH=1 for development/testing only.
    """
    peer_ip = _require_demo_auth_enabled(request)
    demo_secret = os.getenv("MCP_DEMO_AUTH_SECRET", "")

    provided_secret = auth_request.api_key or auth_request.password or ""
    if not provided_secret or not secrets.compare_digest(provided_secret, demo_secret):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid demo auth secret.",
        )

    principal = _demo_principal()
    if auth_request.username and auth_request.username != principal.username:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid demo auth username.",
        )

    jwt_manager = _jwt_manager.get_jwt_manager()
    access_token = jwt_manager.create_access_token(
        subject=principal.sub,
        username=principal.username,
        roles=principal.roles,
        permissions=principal.permissions,
    )
    refresh_token, _ = jwt_manager.create_refresh_token(principal.sub, demo_username=principal.username)

    logger.warning(
        "Issued demo MCP token for development/testing use only.",
        extra={"audit": True, "client_ip": str(peer_ip)},
    )

    return AuthTokenResponse(
        access_token=access_token,
        expires_in=jwt_manager.config.jwt_access_token_expire_minutes * 60,
        refresh_token=refresh_token,
    )


@router.post("/auth/refresh", response_model=AuthTokenResponse)
async def refresh_token(
    auth_request: AuthRefreshRequest,
    request: Request,
    _guard: None = Depends(enforce_http_security),
):
    """
    Refresh authentication token.

    Exchange a valid refresh token for a new access token using rotation.
    The refresh token must be provided in the request JSON body.
    If `token_id` is not provided, the system attempts to locate it by scanning
    active refresh tokens (acceptable for in-memory DEV mode).
    """
    _require_demo_auth_enabled(request)

    jwt_manager = _jwt_manager.get_jwt_manager()
    refresh_token_value = auth_request.refresh_token
    token_id = auth_request.token_id
    # Attempt to find token_id if not provided
    resolved_token_id = token_id
    try:
        if not resolved_token_id:
            # Scan in-memory store (DEV): find first token_id matching token
            for tid, rt in jwt_manager._refresh_tokens.items():  # noqa: SLF001
                if rt.token == refresh_token_value and not rt.revoked:
                    resolved_token_id = tid
                    break
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS:
        resolved_token_id = token_id

    if not resolved_token_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    try:
        new_access, new_refresh, _new_tid = jwt_manager.rotate_refresh_token(
            refresh_token_value, resolved_token_id, demo_principal=_demo_principal()
        )
    except HTTPException:
        raise
    except _MCP_UNIFIED_NONCRITICAL_EXCEPTIONS as e:
        logger.error("Refresh token rotation failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to refresh token") from e

    return AuthTokenResponse(
        access_token=new_access,
        expires_in=jwt_manager.config.jwt_access_token_expire_minutes * 60,
        refresh_token=new_refresh,
    )


# Health check endpoint


@router.get("/health")
async def health_check(
    _guard: None = Depends(enforce_http_security),
    server: MCPServer = Depends(get_mcp_server_dep),
):
    """
    Health check endpoint for load balancers.

    Returns 200 if server is healthy, 503 if not.
    """

    if not server.initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server not initialized",
        )

    status_value = getattr(server, "liveness_status", None)
    if status_value is None:
        # Older injected servers may report an independent top-level status.
        server_status = await server.get_status()
        status_value = server_status.get("status") if isinstance(server_status, dict) else None

    if not isinstance(status_value, str) or status_value != "healthy":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MCP server is not healthy",
        )

    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Catalog endpoints
# ---------------------------------------------------------------------------


class MCPConnectionTestRequest(BaseModel):
    """Request body for testing connectivity to an external MCP server."""

    url: str
    auth_type: str = "none"
    secret: str | None = None
    auth_key_name: str | None = None


class MCPConnectionTestResponse(BaseModel):
    """Response for an MCP server connection test."""

    reachable: bool
    tools_discovered: list[str] = Field(default_factory=list)
    error: str | None = None


@router.get("/catalog")
async def list_mcp_catalog(
    archetype_key: str | None = None,
    _guard: None = Depends(enforce_http_security),
    _auth: McpAuthContext = Depends(get_mcp_auth_context),
):
    """Return the curated external MCP server catalog."""
    from tldw_Server_API.app.core.MCP_unified.catalog_loader import list_catalog_entries

    return list_catalog_entries(archetype_key=archetype_key)


def _is_private_ip(host: str) -> bool:
    """Return True if *host* resolves to a non-public IP address."""
    import socket

    try:
        resolved = socket.getaddrinfo(host, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        for _family, _type, _proto, _canonname, sockaddr in resolved:
            ip = ipaddress.ip_address(sockaddr[0])
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
                or not ip.is_global
            ):
                return True
    except (socket.gaierror, ValueError):
        return True  # fail closed: unresolvable hosts are rejected
    return False


def _canonicalize_catalog_probe_url(url: str) -> str | None:
    from urllib.parse import urlsplit, urlunsplit

    try:
        parsed = urlsplit(url)
    except ValueError:
        return None

    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not hostname or parsed.username or parsed.password:
        return None

    try:
        port = parsed.port
    except ValueError:
        return None

    default_port = 443 if scheme == "https" else 80
    netloc = hostname if port in (None, default_port) else f"{hostname}:{port}"
    normalized_path = (parsed.path or "").rstrip("/")
    return urlunsplit((scheme, netloc, normalized_path, "", ""))


def _resolve_catalog_probe_url(url: str) -> str | None:
    from tldw_Server_API.app.core.MCP_unified.catalog_loader import list_catalog_entries

    candidate = _canonicalize_catalog_probe_url(url)
    if candidate is None:
        return None

    for entry in list_catalog_entries():
        allowed = _canonicalize_catalog_probe_url(entry.url_template)
        if allowed and allowed == candidate:
            return allowed
    return None


async def _probe_mcp_connection(url: str, headers: dict[str, str]) -> None:
    from tldw_Server_API.app.core.http_client import _get_httpx_async_client

    http = _get_httpx_async_client()
    resp = await http.get(url, headers=headers, timeout=10.0)
    resp.raise_for_status()


@router.post("/catalog/test-connection", response_model=MCPConnectionTestResponse)
async def check_mcp_connection(
    req: MCPConnectionTestRequest,
    _guard: None = Depends(enforce_http_security),
    _auth: McpAuthContext = Depends(get_mcp_auth_context),
):
    """Test connectivity to an external MCP server URL.

    Currently validates reachability only. The ``tools_discovered`` field
    is reserved for a future enhancement that will parse the MCP server's
    tool listing response.
    """
    from urllib.parse import urlparse

    catalog_probe_url = _resolve_catalog_probe_url(req.url)
    if catalog_probe_url is None:
        return MCPConnectionTestResponse(
            reachable=False,
            error="URL must match a curated MCP catalog entry",
        )

    parsed = urlparse(catalog_probe_url)
    if parsed.scheme not in ("http", "https"):
        return MCPConnectionTestResponse(reachable=False, error="Only http and https URLs are allowed")

    supported_auth_types = {"none", "bearer", "api_key"}
    if req.auth_type not in supported_auth_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported auth_type: {req.auth_type}",
        )

    # SSRF protection: reject private/reserved IP ranges.
    hostname = parsed.hostname or ""
    if not hostname or _is_private_ip(hostname):
        return MCPConnectionTestResponse(reachable=False, error="Cannot connect to private or reserved addresses")
    _url_validation.assert_url_safe(catalog_probe_url)

    headers: dict[str, str] = {}
    if req.auth_type == "bearer" and req.secret:
        headers["Authorization"] = f"Bearer {req.secret}"
    elif req.auth_type == "api_key" and req.secret:
        headers[req.auth_key_name or "X-API-Key"] = req.secret
    try:
        await _probe_mcp_connection(catalog_probe_url, headers)
        return MCPConnectionTestResponse(reachable=True)
    except HTTPException:
        raise
    except Exception:
        logger.opt(exception=True).warning("MCP connection test failed for {}", catalog_probe_url)
        return MCPConnectionTestResponse(reachable=False, error="Connection failed")


# OpenAPI documentation customization


def customize_openapi():
    """Customize OpenAPI schema for better documentation"""
    from fastapi.openapi.utils import get_openapi

    def custom_openapi():
        if router.openapi_schema:
            return router.openapi_schema

        openapi_schema = get_openapi(
            title="MCP Unified API",
            version="3.0.0",
            description="""
            # Model Context Protocol (MCP) Unified API

            Production-ready MCP implementation with enhanced security and monitoring.

            ## Features
            - 🔒 **Secure by Default**: JWT authentication, RBAC, rate limiting
            - 🚀 **High Performance**: Connection pooling, caching, circuit breakers
            - 📊 **Observable**: Health checks, metrics, distributed tracing
            - 🔧 **Modular**: Extensible module system with hot-reload

            ## Authentication
            Most endpoints support optional authentication via Bearer token.
            Some endpoints require authentication or admin role.

            ## WebSocket
            The `/ws` endpoint provides full MCP protocol support over WebSocket.
            """,
            routes=router.routes,
        )

        # Add security schemes
        openapi_schema["components"]["securitySchemes"] = {
            "bearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"}
        }

        router.openapi_schema = openapi_schema
        return router.openapi_schema

    return custom_openapi


router.openapi = customize_openapi()
