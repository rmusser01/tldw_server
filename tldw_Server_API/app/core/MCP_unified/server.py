"""
Main MCP Server implementation for unified module

Handles WebSocket and HTTP connections with production-ready features.
"""

import asyncio
import ipaddress
import json
import math
import os
import re
import secrets
import threading
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.ip_allowlist import is_single_user_ip_allowed
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, is_single_user_profile_mode
from tldw_Server_API.app.core.Slides.standalone_html_validation_pool import (
    STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY,
)
from tldw_Server_API.app.core.Utils.app_services import app_services

from .auth.rate_limiter import RateLimitExceeded
from .auth_scope import project_authenticated_execution_scope
from .config import get_config, get_config_warnings, validate_config
from .interfaces.runtime import MCPRuntimeDependencies, WebSocketStream
from .jsonrpc_transport import (
    invalid_request_response,
    is_jsonrpc_keepalive,
    mcp_response_to_json,
    mcp_responses_to_json,
    parse_error_response,
    safe_jsonrpc_id,
)
from .module_surface import describe_module_surface
from .protocol import MCPError, MCPProtocol, MCPRequest, MCPResponse, RequestContext, _trusted_compat_claims_metadata
from .protocol_types import AuthenticatedExecutionScope
from .security.ip_filter import get_ip_access_controller
from .security.request_guards import enforce_client_certificate_headers
from .transport.guarded_slides_websocket import guarded_slides_websocket_metadata

_MCP_SERVER_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    HTTPException,
    WebSocketDisconnect,
    RateLimitExceeded,
)
_AUTHNZ_TOKEN_DETECTION_EXCEPTIONS = _MCP_SERVER_NONCRITICAL_EXCEPTIONS

_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{(?P<name>[A-Z0-9_]+)(?::-(?P<default>.*))?\}$")
_JSONRPC_EXPLICIT_NULL_ID_PREFIX = "__tldw_ws_jsonrpc_explicit_null_id_"
_DEFERRED_MODULE_SHUTDOWN_WAIT_SECONDS = 15.0


class _ModuleShutdownFailure(RuntimeError):
    """Private marker for a contained module teardown failure."""


def _safe_exception_family(exc: BaseException) -> str:
    """Return a bounded inert exception family for lifecycle logs."""

    try:
        name = type(exc).__name__
        if (
            type(name) is str
            and 1 <= len(name) <= 64
            and name.isascii()
            and (name[0].isalpha() or name[0] == "_")
            and all(character.isalnum() or character == "_" for character in name)
        ):
            return name
    except BaseException:  # noqa: BLE001 - hostile exceptions cannot break teardown.
        return "Exception"
    return "Exception"


async def _await_owned_shutdown_task(
    task: asyncio.Task[None],
    deferred_cancellation: asyncio.CancelledError | None,
) -> tuple[asyncio.CancelledError | None, Exception | None]:
    cancellation = deferred_cancellation
    while True:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
            if task.done():
                if task.cancelled():
                    return cancellation, None
                try:
                    task.result()
                except asyncio.CancelledError:
                    return cancellation, None
                except Exception as task_exc:  # noqa: BLE001 - caller logs safe family only.
                    return cancellation, task_exc
                return cancellation, None
        except Exception as exc:  # noqa: BLE001 - teardown errors are contained by the caller.
            return cancellation, exc
        else:
            return cancellation, None


def _websocket_transport_metadata(scope: dict[str, Any]) -> dict[str, Any]:
    """Copy trusted guarded-protocol state from an ASGI WebSocket scope."""

    return guarded_slides_websocket_metadata(scope)


def _is_authnz_exception(exc: Exception) -> bool:
    module = exc.__class__.__module__
    return module == "tldw_Server_API.app.core.AuthNZ.exceptions" or module.startswith(
        "tldw_Server_API.app.core.AuthNZ.exceptions."
    )


def _is_authnz_access_token(token: str) -> bool:
    """Return True when token is recognized as an MCP AuthNZ access token."""
    try:
        from tldw_Server_API.app.core.MCP_unified.adapters.tldw_runtime import (
            TldwServerAuthProvider,
        )

        if TldwServerAuthProvider().is_authnz_access_token(token):
            return True
    except _AUTHNZ_TOKEN_DETECTION_EXCEPTIONS:
        logger.debug("MCP AuthNZ provider token detection unavailable")
    except Exception as exc:  # noqa: BLE001 - AuthNZ exception types stay behind runtime providers.
        if not _is_authnz_exception(exc):
            raise
        logger.debug("MCP AuthNZ provider token detection failed: {error_type}", error_type=exc.__class__.__name__)

    try:
        payload = get_jwt_service().decode_access_token(token)
    except _AUTHNZ_TOKEN_DETECTION_EXCEPTIONS:
        return False
    except Exception as exc:  # noqa: BLE001 - AuthNZ exception types stay behind runtime providers.
        if not _is_authnz_exception(exc):
            raise
        return False
    return isinstance(payload, dict) and bool(payload.get("sub"))


_RUNNER_CLASS = "tldw_Server_API.app.core.MCP_unified.modules.implementations.skills_runner_module:SkillsRunnerModule"


def _resolve_env_placeholders(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_env_placeholders(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_placeholders(item) for item in value]
    if not isinstance(value, str):
        return value

    match = _ENV_PLACEHOLDER_RE.match(value.strip())
    if not match:
        return value
    env_name = match.group("name")
    default = match.group("default")
    return os.getenv(env_name, default if default is not None else "")


def _normalize_optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _is_absent_id_jsonrpc_notification(payload: Any) -> bool:
    """Return True for JSON-RPC notifications that must not emit WS responses."""
    return (
        isinstance(payload, dict)
        and payload.get("jsonrpc") == "2.0"
        and isinstance(payload.get("method"), str)
        and "id" not in payload
    )


def _jsonrpc_explicit_null_id_sentinel() -> str:
    """Return a request-local sentinel for explicit JSON-RPC null ids."""
    return f"{_JSONRPC_EXPLICIT_NULL_ID_PREFIX}{secrets.token_hex(8)}__"


def _replace_explicit_null_jsonrpc_ids(payload: Any, sentinels: set[str]) -> Any:
    """Preserve explicit JSON-RPC null ids through protocol notification handling."""
    if isinstance(payload, dict):
        if payload.get("jsonrpc") == "2.0" and "id" in payload and payload.get("id") is None:
            request_payload = dict(payload)
            sentinel = _jsonrpc_explicit_null_id_sentinel()
            sentinels.add(sentinel)
            request_payload["id"] = sentinel
            return request_payload
        return payload
    if isinstance(payload, list):
        return [_replace_explicit_null_jsonrpc_ids(item, sentinels) for item in payload]
    return payload


def _restore_explicit_null_jsonrpc_ids(response: MCPResponse | list[MCPResponse], sentinels: set[str]) -> None:
    """Restore transport-level explicit null ids before JSON serialization."""
    responses = response if isinstance(response, list) else [response]
    for item in responses:
        if isinstance(item.id, str) and item.id in sentinels:
            item.id = None


class _JWTManagerProxy:
    """Proxy for JWT manager to allow per-server monkeypatching without global side effects."""

    def __init__(self, manager: Any):
        self._manager = manager

    def __getattr__(self, name: str):
        return getattr(self._manager, name)


class WebSocketConnection:
    """Manages a single WebSocket connection"""

    def __init__(
        self,
        websocket: WebSocket,
        connection_id: str,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        cwd: Optional[str] = None,
        server_auth_scope: AuthenticatedExecutionScope | None = None,
    ):
        if server_auth_scope is not None and not isinstance(
            server_auth_scope,
            AuthenticatedExecutionScope,
        ):
            raise TypeError("server_auth_scope must be an AuthenticatedExecutionScope or None")
        self.websocket = websocket
        self.connection_id = connection_id
        self.client_id = client_id
        self.user_id = user_id
        self.metadata = metadata or {}
        self.session_id = session_id or connection_id
        self.workspace_id = workspace_id
        self.cwd = cwd
        self.server_auth_scope = server_auth_scope
        self.connected_at = datetime.now(timezone.utc)
        self.last_activity = self.connected_at
        self.message_count = 0
        self.error_count = 0
        self.request_times: deque[float] = deque(maxlen=1000)

    async def send_json(self, data: dict[str, Any]):
        """Send JSON data to client"""
        try:
            await self.websocket.send_json(data)
            self.last_activity = datetime.now(timezone.utc)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(connection_id=self.connection_id).error(f"Error sending to WebSocket {self.connection_id}: {e}")
            self.error_count += 1
            raise

    async def receive_json(self) -> dict[str, Any]:
        """Receive JSON data from client"""
        try:
            data = await self.websocket.receive_json()
            self.last_activity = datetime.now(timezone.utc)
            self.message_count += 1
            return data
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(connection_id=self.connection_id).error(
                f"Error receiving from WebSocket {self.connection_id}: {e}"
            )
            self.error_count += 1
            raise

    async def close(self, code: int = 1000, reason: str = ""):
        """Close the WebSocket connection"""
        try:
            await self.websocket.close(code=code, reason=reason)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(connection_id=self.connection_id).error(f"Error closing WebSocket {self.connection_id}: {e}")


@dataclass
class SessionData:
    """Lightweight in-memory session state for HTTP/WS MCP sessions."""

    session_id: str
    user_id: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_activity: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    uris_seen: deque[str] = field(default_factory=lambda: deque(maxlen=500))
    uris_index: set[str] = field(default_factory=set)
    client_info: dict[str, Any] = field(default_factory=dict)
    safe_config: dict[str, Any] = field(default_factory=dict)
    workspace_id: Optional[str] = None
    cwd: Optional[str] = None

    def touch(self):
        self.last_activity = datetime.now(timezone.utc)

    def add_seen_uri(self, uri: str, max_len: int):
        if uri in self.uris_index:
            return
        # Enforce bounded size
        if len(self.uris_seen) >= max_len:
            oldest = self.uris_seen.popleft()
            self.uris_index.discard(oldest)
        self.uris_seen.append(uri)
        self.uris_index.add(uri)


class MCPServer:
    """
    Production-ready MCP Server with WebSocket and HTTP support.

    Features:
    - WebSocket connection management
    - HTTP request handling
    - Connection pooling
    - Graceful shutdown
    - Health monitoring
    - Metrics collection
    """

    def __init__(self, dependencies: MCPRuntimeDependencies | None = None):
        self.config = get_config()
        if dependencies is None:
            self.protocol = MCPProtocol()
            self.dependencies = self.protocol.dependencies
        else:
            self.dependencies = dependencies
            self.protocol = MCPProtocol(dependencies=self.dependencies)
        self.module_registry = self.dependencies.module_registry
        self.auth_provider = self.dependencies.auth_provider
        self.lifecycle_guard = self.dependencies.lifecycle_guard
        self.permission_seeder = self.dependencies.permission_seeder
        self.module_config_provider = self.dependencies.module_config_provider
        self.policy_context_provider = self.dependencies.policy_context_provider
        self.environment_flags_provider = self.dependencies.environment_flags_provider
        self.websocket_stream_factory = self.dependencies.websocket_stream_factory
        self.jwt_manager = _JWTManagerProxy(self.auth_provider.get_mcp_jwt_manager())
        self.rbac_policy = self.dependencies.rbac_policy
        self.rate_limiter = self.dependencies.rate_limiter
        self.metrics_collector = self.dependencies.metrics_collector
        self._ws_auth_required_initial = self.config.ws_auth_required

        # Connection management
        self.connections: dict[str, WebSocketConnection] = {}
        self.connection_lock = asyncio.Lock()
        self._ip_connection_counts: dict[str, int] = {}

        # Session management (HTTP/WS)
        self.sessions: dict[str, SessionData] = {}
        self.session_lock = asyncio.Lock()

        # Server state
        self.initialized = False
        self._initialize_lock = asyncio.Lock()
        self.startup_time = datetime.now(timezone.utc)
        self.shutdown_event = asyncio.Event()
        self._configured_modules_for_status: dict[str, dict[str, Any]] = {}

        # Background tasks
        self.background_tasks: set[asyncio.Task] = set()
        self._resource_shutdown_task: asyncio.Task[None] | None = None
        self._module_shutdown_task: asyncio.Task[None] | None = None
        self._module_shutdown_complete = False
        self._module_shutdown_deferred = False
        self.lifecycle_guard.register_shutdown_transport_family(
            "mcp.websocket",
            active_count=self.get_active_connection_count,
            drain=self.drain_connections,
        )

        logger.info("MCP Server created")

    def _resolve_user_db_paths(self, user_id: Optional[str]) -> dict[str, str]:
        try:
            return self.dependencies.database_path_resolver.resolve_user_db_paths(user_id)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            return {}

    def _extract_api_key_permissions(self, info: Optional[dict[str, Any]]) -> list[str]:
        """Normalize API-key scope payloads through the injected host adapter."""
        try:
            return self.auth_provider.normalize_api_key_permissions(info)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "MCP API-key permission normalization failed: {}",
                self._mask_secrets(str(exc)),
            )
            return []

    def _policy_context_enabled(self) -> bool:
        """Return whether host MCP Hub policy metadata should be attached."""
        try:
            return bool(self.policy_context_provider.is_policy_context_enabled())
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "MCP policy-context flag resolution failed: {}",
                self._mask_secrets(str(exc)),
            )
            return False

    def _env_flag_enabled(self, name: str) -> bool:
        """Return host-normalized boolean state for an environment flag."""
        try:
            return bool(self.environment_flags_provider.env_flag_enabled(name))
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "MCP environment flag resolution failed for {}: {}",
                name,
                self._mask_secrets(str(exc)),
            )
            return False

    def _should_use_single_user_api_key_compat(self) -> bool:
        """Return whether mounted WS should accept single-user API-key compatibility."""
        flag = os.getenv("MCP_SINGLE_USER_COMPAT_SHIM", "").strip().lower()
        if flag in {"0", "false", "off"}:
            return False
        try:
            return bool(is_single_user_profile_mode())
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            logger.debug("MCP WS single-user profile detection failed closed", exc_info=True)
            return False

    def _single_user_compat_auth_via(self, api_key: Optional[str], *, client_ip: Optional[str]) -> Optional[str]:
        """Return mounted WS single-user compatibility auth source for an API key."""
        if not api_key or not self._should_use_single_user_api_key_compat():
            return None
        try:
            settings = get_settings()
            primary_key = getattr(settings, "SINGLE_USER_API_KEY", None)
            auth_via: Optional[str] = None
            if primary_key and secrets.compare_digest(api_key, str(primary_key)):
                auth_via = "single_user_api_key"
            if auth_via is None:
                return None
            if not is_single_user_ip_allowed(client_ip, settings):
                logger.warning(
                    "Single-user MCP WebSocket API key rejected due to client IP allowlist",
                    extra={"audit": True, "client_ip": client_ip or "unknown"},
                )
                return None
            return auth_via
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            logger.debug("MCP WS single-user API-key compatibility check failed closed", exc_info=True)
            return None

    def _is_truthy(self, value: Any) -> bool:
        """Return host-normalized truthiness, with a neutral local fallback."""
        try:
            return bool(self.environment_flags_provider.is_truthy(value))
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            return self._fallback_truthy(value)

    def _is_authnz_access_token(self, token: str) -> bool:
        """Return whether the injected auth provider recognizes an AuthNZ token."""
        try:
            return bool(self.auth_provider.is_authnz_access_token(token))
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "MCP AuthNZ token detection failed closed: {}",
                self._mask_secrets(str(exc)),
            )
            return False

    @staticmethod
    def _fallback_truthy(value: Any) -> bool:
        """Parse common boolean environment values without host imports."""
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "on"}

    @staticmethod
    def _env_flag_explicitly_disabled(name: str) -> bool:
        """Return True when an env flag is set to a common disabled value."""
        return os.getenv(name, "").strip().lower() in {"0", "false", "off", "no", "n"}

    @staticmethod
    def _module_status_entry(module_config: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """Return a sanitized status entry for a configured module."""
        module_id = str(module_config.get("id") or "").strip()
        if not module_id:
            return None
        enabled = bool(module_config.get("enabled", True))
        return module_id, {
            "enabled": enabled,
            "status": "not_loaded" if enabled else "disabled",
            "name": str(module_config.get("name") or module_id),
            "department": str(module_config.get("department") or "general"),
        }

    def _remember_configured_modules_for_status(self, modules: list[Any]) -> None:
        """Store sanitized configured-module metadata for status reporting."""
        remembered: dict[str, dict[str, Any]] = {}
        for module_config in modules:
            if not isinstance(module_config, dict):
                continue
            entry = self._module_status_entry(module_config)
            if entry is None:
                continue
            module_id, payload = entry
            remembered[module_id] = payload
        self._configured_modules_for_status = remembered

    def _default_media_db_path(self) -> str:
        """Return the host-provided default media DB path for module config."""
        try:
            return self.module_config_provider.default_media_db_path()
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "MCP default media DB path resolution failed: {}",
                self._mask_secrets(str(exc)),
            )
            return ""

    def _create_websocket_stream(self, websocket: WebSocket) -> WebSocketStream:
        """Create the host websocket stream wrapper for an accepted MCP session."""
        return self.websocket_stream_factory(
            websocket,
            heartbeat_interval_s=(float(self.config.ws_ping_interval) if self.config.ws_ping_interval else None),
            idle_timeout_s=(
                float(self.config.ws_idle_timeout_seconds) if self.config.ws_idle_timeout_seconds else None
            ),
            close_on_done=True,
            labels={"component": "mcp", "endpoint": "mcp_ws"},
        )

    def get_active_connection_count(self) -> int:
        return len(self.connections)

    async def drain_connections(self, timeout_s: float | None = None) -> None:
        await self._close_all_connections()

    async def _guard_websocket_start(self, websocket: WebSocket) -> bool:
        app = getattr(websocket, "app", None)
        if app is None:
            return True
        try:
            self.lifecycle_guard.assert_may_start_work(app, "mcp.websocket")
            return True
        except HTTPException:
            await websocket.close(code=1013, reason="shutdown_draining")
            return False

    @staticmethod
    def _mask_secrets(text: str) -> str:
        """Best-effort masking of bearer/API keys in strings."""
        try:
            if not text:
                return text
            import re as _re

            text = _re.sub(r"(Bearer)\s+[A-Za-z0-9._\-~+/=]+", r"\1 ****", text, flags=_re.IGNORECASE)
            patterns = [
                r"(api[_-]?key)\s*[:=]\s*([^\s,;]+)",
                r"(token)\s*[:=]\s*([^\s,;]+)",
                r"(access[_-]?token)\s*[:=]\s*([^\s,;]+)",
                r"(refresh[_-]?token)\s*[:=]\s*([^\s,;]+)",
            ]
            for p in patterns:
                text = _re.sub(p, lambda m: f"{m.group(1)}=****", text, flags=_re.IGNORECASE)
            return text
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            return text

    @staticmethod
    def _sanitize_status_reason(status: str, *, source: str = "health") -> str:
        """Map module problem states to stable public reason codes."""
        normalized = str(status or "").strip().lower()
        if source == "registration" and normalized == "error":
            return "module_registration_error"
        return {
            "degraded": "module_degraded",
            "inactive": "module_inactive",
            "not_loaded": "module_not_loaded",
            "unhealthy": "module_unhealthy",
            "error": "module_error",
        }.get(normalized, "module_problem")

    def _problem_module_entry(self, module_id: str, status: str, *, source: str = "health") -> dict[str, str]:
        """Build a user-facing problem module diagnostic."""
        return {
            "id": module_id,
            "status": status,
            "reason": self._sanitize_status_reason(status, source=source),
            "next_action": "Check module configuration and dependencies, then restart or disable the module.",
        }

    async def _problem_modules_from_health(
        self,
        health_results: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Summarize non-healthy module states for status responses."""
        problems: list[dict[str, str]] = []
        seen: set[str] = set()

        for module_id, health in health_results.items():
            status_value = getattr(getattr(health, "status", ""), "value", getattr(health, "status", ""))
            status = str(status_value or "unknown")
            seen.add(module_id)
            if status == "healthy":
                continue
            raw_reason = str(getattr(health, "message", "") or "").strip()
            if raw_reason:
                logger.debug(
                    "MCP module {} reported non-healthy status {}: {}",
                    module_id,
                    status,
                    self._mask_secrets(raw_reason),
                )
            problems.append(self._problem_module_entry(module_id, status))
            seen.add(module_id)

        try:
            registrations = await self.module_registry.list_registrations()
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            registrations = []
        for registration in registrations:
            if not isinstance(registration, dict):
                continue
            module_id = str(registration.get("module_id") or "").strip()
            if not module_id or module_id in seen:
                continue
            status = str(registration.get("status") or "unknown")
            if status not in {"degraded", "inactive", "error"}:
                continue
            raw_reason = str(registration.get("error_message") or "").strip()
            if raw_reason:
                logger.debug(
                    "MCP module {} registration status {}: {}",
                    module_id,
                    status,
                    self._mask_secrets(raw_reason),
                )
            problems.append(self._problem_module_entry(module_id, status, source="registration"))
            seen.add(module_id)

        for module_id, payload in sorted(self._configured_modules_for_status.items()):
            if module_id in seen or not isinstance(payload, dict):
                continue
            if payload.get("enabled") is not True:
                continue
            status = str(payload.get("status") or "not_loaded")
            if status not in {"not_loaded", "inactive"}:
                continue
            problems.append(self._problem_module_entry(module_id, status, source="configuration"))
            seen.add(module_id)

        return problems

    async def initialize(self):
        """Initialize the server and all modules"""
        if self.initialized:
            logger.warning("Server already initialized")
            return
        async with self._initialize_lock:
            if self.initialized:
                logger.warning("Server already initialized")
                return
            logger.info("Initializing MCP Server")

            try:
                # Fail fast on insecure production configurations
                flags = self.environment_flags_provider
                _test_mode = flags.is_test_mode() or flags.is_explicit_pytest_runtime()
                if not self.config.debug_mode and not _test_mode:
                    ok = validate_config()
                    if not ok:
                        raise RuntimeError("MCP configuration validation failed; refusing to start in production")
                # Warn if demo auth is enabled in a non-debug environment
                try:
                    if self._env_flag_enabled("MCP_ENABLE_DEMO_AUTH") and not self.config.debug_mode:
                        logger.warning(
                            "MCP_ENABLE_DEMO_AUTH is enabled - for development only; DO NOT USE IN PRODUCTION"
                        )
                except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                    pass
                # Start module health monitoring
                await self.module_registry.start_health_monitoring()

                # Start metrics collection
                if self.config.metrics_enabled:
                    try:
                        await self.metrics_collector.start_collection()
                    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                        logger.warning(f"MCP metrics collector start failed: {self._mask_secrets(str(e))}")

                # Register default modules (will be implemented when migrating modules)
                await self._register_default_modules()

                # Ensure default MCP permissions exist.
                await self._ensure_default_tool_permissions()

                # Start background tasks
                self._start_background_tasks()

                self.initialized = True
                logger.info("MCP Server initialized successfully")

            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Server initialization failed: {self._mask_secrets(str(e))}")
                raise

    async def _ensure_default_tool_permissions(self):
        """Seed MCP startup permissions if missing."""
        try:
            await self.permission_seeder.seed_default_tool_permissions()
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Seed default MCP permissions failed: {self._mask_secrets(str(e))}")

    async def _shutdown_modules_best_effort(self) -> None:
        failed = False
        try:
            await self.module_registry.shutdown_all()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - teardown is best effort.
            logger.warning(
                "MCP module shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(exc),
            )
            failed = True
        if failed:
            raise _ModuleShutdownFailure from None

    async def _shutdown_modules_after_protocol(self) -> None:
        await self.protocol.wait_for_shutdown_completion()
        await self._shutdown_modules_best_effort()

    def _module_shutdown_done(self, task: asyncio.Task[None]) -> None:
        owns_task = self._module_shutdown_task is task
        if owns_task:
            self._module_shutdown_task = None
        try:
            error = task.exception()
        except asyncio.CancelledError as exc:
            logger.warning(
                "MCP deferred module shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(exc),
            )
            return
        if error is not None:
            logger.warning(
                "MCP deferred module shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(error),
            )
            return
        if owns_task:
            self._module_shutdown_complete = True

    def _start_module_shutdown(self, *, deferred: bool) -> asyncio.Task[None] | None:
        if self._module_shutdown_complete:
            return None
        current = self._module_shutdown_task
        if current is not None:
            if not current.done():
                return current
            if not current.cancelled() and current.exception() is None:
                return current
            self._module_shutdown_task = None
        operation = (
            self._shutdown_modules_after_protocol()
            if deferred
            else self._shutdown_modules_best_effort()
        )
        task = asyncio.create_task(operation, name="mcp-module-registry-shutdown")
        self._module_shutdown_task = task
        self._module_shutdown_deferred = deferred
        task.add_done_callback(self._module_shutdown_done)
        return task

    def _start_resource_shutdown(self) -> asyncio.Task[None]:
        current = self._resource_shutdown_task
        if current is not None:
            if not current.done():
                return current
            if not current.cancelled() and current.exception() is None:
                return current
        task = asyncio.create_task(
            self._shutdown_resources(),
            name="mcp-server-resource-shutdown",
        )
        self._resource_shutdown_task = task
        return task

    async def _shutdown_resources(self) -> None:
        try:
            await self._close_all_connections()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - cleanup continues through ordinary failures.
            logger.warning(
                "MCP connection shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(exc),
            )

        for task in self.background_tasks:
            task.cancel()
        if self.background_tasks:
            await asyncio.gather(*self.background_tasks, return_exceptions=True)

        try:
            await self.protocol.shutdown()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - failure cannot skip module teardown.
            logger.warning(
                "MCP idempotency shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(exc),
            )

        defer_modules = self.protocol.has_pending_shutdown_work
        module_task = self._start_module_shutdown(deferred=defer_modules)
        self.initialized = False
        if defer_modules:
            logger.warning(
                "MCP module shutdown deferred pending_idempotency=true",
            )
        elif module_task is not None:
            # A snapshot thread or provider cleanup may outlive its cancelled caller.
            # Keep the registry task owned for wait_for_shutdown_completion().
            done, _ = await asyncio.wait({module_task}, timeout=_DEFERRED_MODULE_SHUTDOWN_WAIT_SECONDS)
            if done:
                await module_task
            else:
                self._module_shutdown_deferred = True
                defer_modules = True
                logger.warning("MCP module shutdown deferred pending_cleanup=true")

        logger.info(
            "MCP Server shutdown complete module_cleanup={module_cleanup}",
            module_cleanup="deferred" if defer_modules else "complete",
        )

    async def shutdown(self):
        """Gracefully shutdown the server."""
        logger.info("Shutting down MCP Server")
        self.shutdown_event.set()

        cleanup_task = self._start_resource_shutdown()
        deferred_cancellation, cleanup_error = await _await_owned_shutdown_task(
            cleanup_task,
            None,
        )
        if cleanup_error is not None:
            logger.warning(
                "MCP resource shutdown failed error_type={error_type}",
                error_type=_safe_exception_family(cleanup_error),
            )
        else:
            defer_modules = self.protocol.has_pending_shutdown_work
            module_task = self._start_module_shutdown(deferred=defer_modules)
            # The protocol can drain between calls. Never turn an already deferred
            # task into a blocking wait; bound a fresh retry after a prior failure.
            if module_task is not None and not self._module_shutdown_deferred:
                try:
                    await self.wait_for_shutdown_completion(timeout_seconds=_DEFERRED_MODULE_SHUTDOWN_WAIT_SECONDS)
                except asyncio.CancelledError as exc:
                    if deferred_cancellation is None:
                        deferred_cancellation = exc
        if deferred_cancellation is not None:
            raise deferred_cancellation

    async def wait_for_shutdown_completion(
        self,
        *,
        timeout_seconds: float = _DEFERRED_MODULE_SHUTDOWN_WAIT_SECONDS,
    ) -> bool:
        """Boundedly wait for any deferred module-registry teardown."""

        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")

        task = self._module_shutdown_task
        if task is None:
            return self._module_shutdown_complete

        deadline = asyncio.get_running_loop().time() + float(timeout_seconds)
        deferred_cancellation: asyncio.CancelledError | None = None
        completed = False
        while True:
            if task.done():
                completed = not task.cancelled()
                if completed:
                    try:
                        task.result()
                    except asyncio.CancelledError:
                        completed = False
                    except Exception as exc:  # noqa: BLE001 - teardown errors stay contained and logged.
                        logger.debug(
                            "MCP deferred module shutdown completion failed "
                            "error_type={error_type}",
                            error_type=_safe_exception_family(exc),
                        )
                        completed = False
                break

            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except TimeoutError:
                break
            except asyncio.CancelledError as exc:
                if deferred_cancellation is None:
                    deferred_cancellation = exc
            except Exception as exc:  # noqa: BLE001 - teardown errors stay contained and logged.
                logger.debug(
                    "MCP deferred module shutdown completion failed "
                    "error_type={error_type}",
                    error_type=_safe_exception_family(exc),
                )
                completed = False
                break
            else:
                completed = True
                break

        if not completed and not task.done():
            logger.warning(
                "MCP deferred module shutdown wait timed out timeout_seconds={timeout_seconds}",
                timeout_seconds=float(timeout_seconds),
            )
        if deferred_cancellation is not None:
            raise deferred_cancellation
        return completed

    async def _register_default_modules(self):
        """Register default modules via config/env-driven loader"""
        # Autoload modules from YAML config and/or MCP_MODULES env var
        try:
            import importlib

            # Lazy import yaml to avoid hard dependency during tests if not installed
            try:
                import yaml  # type: ignore
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                yaml = None

            modules_to_load = []

            # 1) YAML configuration
            cfg_path = os.getenv(
                "MCP_MODULES_CONFIG",
                "tldw_Server_API/Config_Files/mcp_modules.yaml",
            )
            if os.path.exists(cfg_path) and yaml is not None:
                try:
                    with open(cfg_path) as f:
                        data = yaml.safe_load(f) or {}
                    modules_cfg = data.get("modules", [])
                    if isinstance(modules_cfg, list):
                        modules_to_load.extend(modules_cfg)
                    logger.info(f"Loaded {len(modules_cfg)} MCP modules from {cfg_path}")
                except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                    logger.error(f"Failed to read MCP modules YAML {cfg_path}: {e}")
            elif os.path.exists(cfg_path) and yaml is None:
                logger.warning(f"MCP modules config found at {cfg_path} but PyYAML not installed; skipping")

            # 2) Environment variable list (comma-separated)
            # Example: MCP_MODULES="media=tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module:MediaModule"
            env_spec = os.getenv("MCP_MODULES", "").strip()
            if env_spec:
                for item in [s for s in env_spec.split(",") if s.strip()]:
                    try:
                        mod_id, class_ref = item.split("=", 1)
                        modules_to_load.append(
                            {
                                "id": mod_id.strip(),
                                "class": class_ref.strip(),
                                "enabled": True,
                            }
                        )
                    except ValueError:
                        logger.warning(f"Invalid MCP_MODULES item format: '{item}'")

            # 3) Optional default: enable media module if flag is set and nothing else specified
            enable_media_flag = self._env_flag_enabled("MCP_ENABLE_MEDIA_MODULE")
            test_mode = self.environment_flags_provider.is_test_mode()
            if enable_media_flag and not modules_to_load:
                default_media_path = self._default_media_db_path()
                modules_to_load.append(
                    {
                        "id": "media",
                        "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module:MediaModule",
                        "enabled": True,
                        "name": "Media",
                        "version": "1.0.0",
                        "department": "media",
                        "settings": {
                            "db_path": default_media_path,
                            "cache_ttl": 300,
                        },
                    }
                )
                logger.info("MCP_ENABLE_MEDIA_MODULE=true; queuing MediaModule for registration")

            # 4) Test convenience: default-enable media module when TEST_MODE unless explicitly disabled
            if test_mode and not any(m.get("id") == "media" for m in modules_to_load):
                if not self._env_flag_explicitly_disabled("MCP_ENABLE_MEDIA_MODULE"):
                    default_media_path = self._default_media_db_path()
                    modules_to_load.append(
                        {
                            "id": "media",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module:MediaModule",
                            "enabled": True,
                            "name": "Media",
                            "version": "1.0.0",
                            "department": "media",
                            "settings": {
                                "db_path": default_media_path,
                                "cache_ttl": 300,
                            },
                        }
                    )
                    logger.info("TEST_MODE auto-enabled MediaModule for deterministic tool catalogs")

            # 5) Filesystem module requires explicit opt-in for workspace-bounded fs primitives.
            if not any(m.get("id") == "filesystem" for m in modules_to_load if isinstance(m, dict)):
                if self._env_flag_enabled("MCP_ENABLE_FILESYSTEM_MODULE"):
                    modules_to_load.append(
                        {
                            "id": "filesystem",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.filesystem_module:FilesystemModule",
                            "enabled": True,
                            "name": "Filesystem",
                            "version": "1.0.0",
                            "department": "management",
                            "settings": {},
                        }
                    )
                    logger.info("MCP_ENABLE_FILESYSTEM_MODULE=true; queuing FilesystemModule for registration")
                else:
                    modules_to_load.append(
                        {
                            "id": "filesystem",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.filesystem_module:FilesystemModule",
                            "enabled": False,
                            "name": "Filesystem",
                            "version": "1.0.0",
                            "department": "management",
                            "settings": {},
                        }
                    )
                    logger.info(
                        "MCP filesystem module available but disabled; set MCP_ENABLE_FILESYSTEM_MODULE=true or enable it in YAML to opt in"
                    )

            # 6) Optional: Git module - disabled by default
            if self._env_flag_enabled("MCP_ENABLE_GIT_MODULE"):
                if not any(m.get("id") == "git" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append(
                        {
                            "id": "git",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.git_module:GitModule",
                            "enabled": True,
                            "name": "Git",
                            "version": "1.0.0",
                            "department": "management",
                            "settings": {},
                        }
                    )
                    logger.info("MCP_ENABLE_GIT_MODULE=true; queuing GitModule for registration")

            # 6a) Optional: LSP code intelligence module - disabled by default
            self._queue_optional_lsp_module(modules_to_load)

            # 6b) Optional: Web fetch module - disabled by default (external network).
            if self._env_flag_enabled("MCP_ENABLE_WEB_FETCH_MODULE"):
                if not any(m.get("id") == "web_fetch" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append(
                        {
                            "id": "web_fetch",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.web_fetch_module:WebFetchModule",
                            "enabled": True,
                            "name": "WebFetch",
                            "version": "1.0.0",
                            "department": "research",
                            "settings": {},
                        }
                    )
                    logger.info("MCP_ENABLE_WEB_FETCH_MODULE=true; queuing WebFetchModule for registration")

            # 6c) Optional: Web search module - disabled by default (external network).
            if self._env_flag_enabled("MCP_ENABLE_WEB_SEARCH_MODULE"):
                if not any(m.get("id") == "web_search" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append(
                        {
                            "id": "web_search",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.web_search_module:WebSearchModule",
                            "enabled": True,
                            "name": "WebSearch",
                            "version": "1.0.0",
                            "department": "research",
                            "settings": {},
                        }
                    )
                    logger.info("MCP_ENABLE_WEB_SEARCH_MODULE=true; queuing WebSearchModule for registration")

            # 6d) Optional: Web research module - disabled by default (composes search + fetch).
            if self._env_flag_enabled("MCP_ENABLE_WEB_RESEARCH_MODULE"):
                if not any(m.get("id") == "web_research" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append(
                        {
                            "id": "web_research",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.web_research_module:WebResearchModule",
                            "enabled": True,
                            "name": "WebResearch",
                            "version": "1.0.0",
                            "department": "research",
                            "settings": {},
                        }
                    )
                    logger.info("MCP_ENABLE_WEB_RESEARCH_MODULE=true; queuing WebResearchModule for registration")

            # 7) Optional: Sandbox module (code interpreter) - disabled by default
            if self._env_flag_enabled("MCP_ENABLE_SANDBOX_MODULE"):
                modules_to_load.append(
                    {
                        "id": "sandbox",
                        "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.sandbox_module:SandboxModule",
                        "enabled": True,
                        "name": "Sandbox Engine",
                        "version": "1.0.0",
                        "department": "management",
                        "settings": {},
                    }
                )
                logger.info("MCP_ENABLE_SANDBOX_MODULE=true; queuing SandboxModule for registration")

            # 8) Optional: Browser CDP module - enabled by explicit flag or configured CDP URL.
            browser_cdp_url = os.getenv("MCP_BROWSER_CDP_URL", "").strip()
            browser_cdp_disabled = self._env_flag_explicitly_disabled("MCP_ENABLE_BROWSER_CDP_MODULE")
            browser_cdp_enabled = self._env_flag_enabled("MCP_ENABLE_BROWSER_CDP_MODULE")
            if not browser_cdp_disabled and (browser_cdp_enabled or browser_cdp_url):
                if not any(m.get("id") == "browser_cdp" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append(
                        {
                            "id": "browser_cdp",
                            "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.browser_cdp_module:BrowserCDPModule",
                            "enabled": True,
                            "name": "Browser CDP",
                            "version": "1.0.0",
                            "department": "browser",
                            "settings": {
                                "debugger_url": "${MCP_BROWSER_CDP_URL:-}",
                                "request_timeout_seconds": "${MCP_BROWSER_CDP_REQUEST_TIMEOUT_SECONDS:-3.0}",
                                "observation_window_ms": "${MCP_BROWSER_CDP_OBSERVATION_WINDOW_MS:-250}",
                                "max_observation_window_ms": "${MCP_BROWSER_CDP_MAX_OBSERVATION_WINDOW_MS:-5000}",
                                "max_events": "${MCP_BROWSER_CDP_MAX_EVENTS:-100}",
                                "max_snapshot_nodes": "${MCP_BROWSER_CDP_MAX_SNAPSHOT_NODES:-200}",
                                "screenshot_max_bytes": "${MCP_BROWSER_CDP_SCREENSHOT_MAX_BYTES:-2000000}",
                                "allow_non_loopback": "${MCP_BROWSER_CDP_ALLOW_NON_LOOPBACK:-false}",
                            },
                        }
                    )
                    logger.info("MCP browser CDP module enabled/configured; queuing BrowserCDPModule for registration")

            # 9) Optional: RPG module for campaign/session orchestration tools.
            if self._env_flag_enabled("MCP_ENABLE_RPG_MODULE"):
                if not any(m.get("id") == "rpg" for m in modules_to_load if isinstance(m, dict)):
                    modules_to_load.append({
                        "id": "rpg",
                        "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.rpg_module:RPGModule",
                        "enabled": True,
                        "name": "RPG",
                        "version": "1.0.0",
                        "department": "management",
                        "settings": {},
                    })
                logger.info("MCP_ENABLE_RPG_MODULE=true; queuing RPGModule for registration")

            # Never route runner settings through generic autoload or its diagnostic logs.
            runner_entries = []
            for index, entry in enumerate(modules_to_load):
                if not isinstance(entry, dict):
                    continue
                if entry.get("id") == "skills_runner" or entry.get("class") == _RUNNER_CLASS:
                    runner_entries.append(entry)
                    modules_to_load[index] = {"id": "skills_runner", "enabled": False}
            if len(runner_entries) == 1 and runner_entries[0].get("enabled") is True:
                await self._register_skills_runner(runner_entries[0])
            elif len(runner_entries) > 1:
                logger.warning("MCP skills_runner unavailable: conflicting entries")

            self._remember_configured_modules_for_status(modules_to_load)

            # Register all specified modules
            from .modules.base import ModuleConfig  # Local import to avoid cycles

            for m in modules_to_load:
                if not m or not isinstance(m, dict):
                    continue
                if not m.get("enabled", True):
                    logger.info(f"Skipping disabled module: {m.get('id')}")
                    continue
                try:
                    module_id = m["id"]
                    class_ref = m["class"]
                    module_path, class_name = class_ref.split(":", 1)
                    # Restrict module autoload to allowed namespace for safety
                    allowed_prefixes = ("tldw_Server_API.app.core.MCP_unified.modules.implementations",)
                    if not any(module_path.startswith(p) for p in allowed_prefixes):
                        logger.warning(f"Blocked module autoload for '{class_ref}': outside allowed namespace")
                        continue
                    cls = getattr(importlib.import_module(module_path), class_name)

                    mc = ModuleConfig(
                        name=m.get("name", module_id),
                        version=m.get("version", "1.0.0"),
                        description=m.get("description", ""),
                        department=m.get("department", "general"),
                        enabled=True,
                        timeout_seconds=m.get("timeout_seconds", self.config.module_timeout),
                        max_retries=m.get("max_retries", self.config.module_max_retries),
                        circuit_breaker_threshold=m.get("circuit_breaker_threshold", 5),
                        circuit_breaker_timeout=m.get("circuit_breaker_timeout", 60),
                        max_concurrent=m.get("max_concurrent", 20),
                        circuit_breaker_backoff_factor=m.get("circuit_breaker_backoff_factor", 2.0),
                        circuit_breaker_max_timeout=m.get("circuit_breaker_max_timeout", 300),
                        settings=_resolve_env_placeholders(m.get("settings", {})),
                        circuit_breaker_factory=self.dependencies.circuit_breaker_factory,
                        tool_catalog_handler=self.protocol._handle_tools_list,
                    )
                    await self.module_registry.register_module(module_id, cls, mc)
                    logger.info(f"Registered MCP module: {module_id} ({class_ref})")
                except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                    logger.error(f"Failed to register module {m}: {self._mask_secrets(str(e))}")

        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Default modules registration failed: {self._mask_secrets(str(e))}")

    async def _register_skills_runner(self, entry: dict[str, Any]) -> None:
        """Construct a managed port only for a qualified, explicit YAML opt-in."""
        port = None
        try:
            from .interfaces.model_completion import ModelCompletionPortSettings
            from .modules.base import ModuleConfig
            from .modules.implementations.skills_runner_module import (
                SkillsRunnerModule,
                model_port_ready,
                validate_runner_config,
            )

            allowed = {
                "id",
                "class",
                "enabled",
                "name",
                "description",
                "department",
                "version",
                "max_retries",
                "max_concurrent",
                "timeout_seconds",
                "settings",
            }
            factory = self.dependencies.model_completion_port_factory
            if (
                entry.get("id") != "skills_runner"
                or entry.get("class") != _RUNNER_CLASS
                or not entry.keys() <= allowed
                or not self._policy_context_enabled()
                or not callable(factory)
            ):
                raise ValueError
            settings = entry["settings"].copy()
            for key in ("model", "provider"):
                placeholder = "${MCP_SKILLS_RUNNER_" + key.upper() + ":-}"
                if settings[key] == placeholder:
                    settings[key] = _resolve_env_placeholders(placeholder)
                elif "${" in settings[key]:
                    raise ValueError
            config = ModuleConfig(
                name="Skills Runner",
                version="0.1.0",
                department="agentic_execution",
                settings=settings,
                max_retries=entry.get("max_retries", 0),
                max_concurrent=entry.get("max_concurrent", 2),
                timeout_seconds=entry.get("timeout_seconds", 75),
                circuit_breaker_factory=self.dependencies.circuit_breaker_factory,
                skill_integrity_resolver=self.module_config_provider.skill_integrity_resolver,
            )
            validated = validate_runner_config(config)
            port = factory(
                ModelCompletionPortSettings(
                    provider=validated.provider,
                    model=validated.model,
                    run_timeout_seconds=validated.run_timeout_seconds,
                    cancellation_cleanup_seconds=validated.cancellation_cleanup_seconds,
                )
            )
            if not model_port_ready(port):
                raise ValueError
            config.model_completion_port = port
            await self.module_registry.register_module("skills_runner", SkillsRunnerModule, config)
            # The registry records initialization failures instead of raising them.
            port = None
            module = await self.module_registry.get_module("skills_runner")
            if module is None or not model_port_ready(config.model_completion_port):
                await self.module_registry.unregister_module("skills_runner")
                raise ValueError
        except Exception:  # noqa: BLE001 - isolate optional registration; never log selectors or factory errors
            logger.warning("MCP skills_runner unavailable: configuration or qualification failed")
        finally:
            if port is not None:
                try:
                    try:
                        await port.shutdown()
                    finally:
                        await port.wait_for_shutdown_completion()
                except Exception:  # noqa: BLE001 - unqualified ports may not implement cleanup
                    logger.warning("MCP skills_runner port cleanup failed")

    def _queue_optional_lsp_module(self, modules_to_load: list[dict[str, Any]]) -> None:
        if not self._env_flag_enabled("MCP_ENABLE_LSP_MODULE"):
            return
        if any(m.get("id") == "lsp" for m in modules_to_load if isinstance(m, dict)):
            return
        modules_to_load.append(
            {
                "id": "lsp",
                "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.lsp_module:LSPModule",
                "enabled": True,
                "name": "LSP Code Intelligence",
                "version": "1.0.0",
                "department": "code",
                "settings": {
                    "request_timeout_seconds": "${MCP_LSP_REQUEST_TIMEOUT_SECONDS:-5}",
                    "startup_timeout_seconds": "${MCP_LSP_STARTUP_TIMEOUT_SECONDS:-10}",
                    "idle_ttl_seconds": "${MCP_LSP_IDLE_TTL_SECONDS:-300}",
                    "ruff_command": "${MCP_LSP_RUFF_COMMAND:-}",
                    "pylsp_command": "${MCP_LSP_PYLSP_COMMAND:-}",
                },
            }
        )
        logger.info("MCP_ENABLE_LSP_MODULE=true; queuing LSPModule for registration")

    def _start_background_tasks(self):
        """Start background maintenance tasks"""
        # Connection cleanup task
        task = asyncio.create_task(self._connection_cleanup_loop())
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

        # Metrics collection task (optional)
        if self.config.metrics_enabled:
            task = asyncio.create_task(self._metrics_collection_loop())
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

        # Session cleanup task
        task = asyncio.create_task(self._session_cleanup_loop())
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

    async def _connection_cleanup_loop(self):
        """Periodically clean up stale connections"""
        while not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(60)  # Check every minute
                await self._cleanup_stale_connections()
            except asyncio.CancelledError:
                raise
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Error in connection cleanup: {e}")

    async def _cleanup_stale_connections(self):
        """Remove stale WebSocket connections"""
        async with self.connection_lock:
            stale_connections = []
            current_time = datetime.now(timezone.utc)

            for conn_id, connection in self.connections.items():
                # Check for stale connections (no activity for 5 minutes)
                if (current_time - connection.last_activity).total_seconds() > 300 or connection.error_count > 10:
                    stale_connections.append(conn_id)

            # Close stale connections
            for conn_id in stale_connections:
                logger.info(f"Closing stale connection: {conn_id}")
                connection = self.connections[conn_id]
                await connection.close(code=1001, reason="Connection timeout")
                del self.connections[conn_id]
                client_ip = str((connection.metadata or {}).get("client_ip") or "")
                self._decrement_ip_connection_count(client_ip)
            # Update connection gauge
            with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                self.metrics_collector.update_connection_count("websocket", len(self.connections))

    def _decrement_ip_connection_count(self, client_ip: str | None) -> None:
        """Release one reserved per-IP WebSocket slot."""
        if not client_ip:
            return
        try:
            if client_ip in self._ip_connection_counts and self._ip_connection_counts[client_ip] > 0:
                self._ip_connection_counts[client_ip] -= 1
                if self._ip_connection_counts[client_ip] == 0:
                    del self._ip_connection_counts[client_ip]
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass

    async def _metrics_collection_loop(self):
        """Periodically collect and log metrics"""
        while not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(300)  # Every 5 minutes
                await self._log_metrics()
            except asyncio.CancelledError:
                raise
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Error in metrics collection: {e}")

    async def _log_metrics(self):
        """Log server metrics"""
        metrics = await self.get_metrics()
        logger.info(f"Server metrics: {metrics}")

    # ------------------------
    # Session helpers
    # ------------------------

    async def _session_cleanup_loop(self):
        """Periodically evict stale sessions."""
        while not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(60)
                await self._cleanup_stale_sessions()
            except asyncio.CancelledError:
                raise
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Error in session cleanup: {e}")

    async def _cleanup_stale_sessions(self):
        ttl = timedelta(minutes=max(1, int(self.config.session_ttl_minutes)))
        cutoff = datetime.now(timezone.utc) - ttl
        async with self.session_lock:
            to_delete = [sid for sid, s in self.sessions.items() if s.last_activity < cutoff]
            for sid in to_delete:
                self.sessions.pop(sid, None)

    async def _get_or_create_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        cwd: Optional[str] = None,
    ) -> SessionData:
        workspace_key = _normalize_optional_text(workspace_id)
        cwd_key = _normalize_optional_text(cwd)
        async with self.session_lock:
            s = self.sessions.get(session_id)
            if s is None:
                # Enforce global cap
                if len(self.sessions) >= max(1, int(self.config.max_sessions)):
                    # Evict oldest
                    oldest_id = min(self.sessions, key=lambda k: self.sessions[k].last_activity)
                    self.sessions.pop(oldest_id, None)
                s = SessionData(
                    session_id=session_id,
                    user_id=user_id,
                    workspace_id=workspace_key,
                    cwd=cwd_key,
                )
                # Respect configured max URIs per session
                s.uris_seen = deque(maxlen=max(1, int(self.config.max_session_uris)))
                self.sessions[session_id] = s
            else:
                # Enforce session ownership binding
                if s.user_id is None:
                    if user_id is not None:
                        s.user_id = user_id
                else:
                    if user_id is None or str(s.user_id) != str(user_id):
                        raise PermissionError("Session is bound to a different user")
                existing_context_bound = s.workspace_id is not None or s.cwd is not None
                incoming_context_bound = workspace_key is not None or cwd_key is not None
                if not existing_context_bound and incoming_context_bound:
                    s.workspace_id = workspace_key
                    s.cwd = cwd_key
                elif existing_context_bound:
                    if s.workspace_id != workspace_key or s.cwd != cwd_key:
                        raise PermissionError("Workspace context mismatch")
            s.touch()
            return s

    def _merge_safe_config(self, current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
        """Merge allowlisted safe config keys with clamping."""
        if not incoming:
            return current
        out = dict(current)
        # Allowlist keys
        allow_int = {
            "snippet_length": (1, 2000),
            "max_tokens": (500, 200000),
            "sibling_window": (0, 10),
            "chars_per_token": (1, 20),
            "maxSessionUris": (10, 5000),
        }
        allow_bool = {"aliasMode", "compactShape"}
        allow_str = {"order_by"}
        for k, v in incoming.items():
            if k in allow_bool and isinstance(v, bool) or k in allow_str and isinstance(v, str):
                out[k] = v
            elif k in allow_int and isinstance(v, (int, float)):
                lo, hi = allow_int[k]
                out[k] = int(max(lo, min(int(v), hi)))
        return out

    async def handle_websocket(
        self,
        websocket: WebSocket,
        client_id: Optional[str] = None,
        auth_token: Optional[str] = None,
        api_key: Optional[str] = None,
        mcp_session_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        cwd: Optional[str] = None,
        runtime_metadata: Optional[dict[str, Any]] = None,
    ):
        """
        Handle a WebSocket connection.

        Args:
            websocket: FastAPI WebSocket instance
            client_id: Optional client identifier
            auth_token: Optional authentication token
        """
        connection_id = f"ws_{secrets.token_hex(16)}"
        websocket_state = getattr(websocket, "state", None)
        cookie_session_id = getattr(websocket_state, "single_user_session_id", None)
        user_id = (
            str(getattr(websocket_state, "user_id", "") or "")
            if cookie_session_id is not None
            else None
        ) or None
        server_auth_scope: AuthenticatedExecutionScope | None = None
        stable_session_id = _normalize_optional_text(mcp_session_id)
        workspace_key = _normalize_optional_text(workspace_id)
        cwd_key = _normalize_optional_text(cwd)

        controller = get_ip_access_controller()
        scope = getattr(websocket, "scope", {})
        metadata = _websocket_transport_metadata(
            scope if isinstance(scope, dict) else {}
        )
        if isinstance(runtime_metadata, dict):
            validation_pool = runtime_metadata.get(
                STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY
            )
            if validation_pool is not None:
                metadata[
                    STANDALONE_HTML_VALIDATION_POOL_METADATA_KEY
                ] = validation_pool
        if user_id is not None:
            principal = getattr(websocket_state, "auth_principal", None)
            try:
                server_auth_scope = project_authenticated_execution_scope(
                    authenticated_user_id=user_id,
                    principal_user_id=getattr(principal, "user_id", None),
                    principal_active_org_id=getattr(principal, "active_org_id", None),
                    principal_active_team_id=getattr(principal, "active_team_id", None),
                )
            except ValueError:
                await websocket.close(code=1008, reason="Authentication failed")
                return
            metadata["auth_via"] = "single_user_session"
            metadata["single_user_session_id"] = cookie_session_id
            metadata["roles"] = list(getattr(principal, "roles", []) or [])
            metadata["permissions"] = list(getattr(principal, "permissions", []) or [])
        forwarded_for = websocket.headers.get("x-forwarded-for") or websocket.headers.get("X-Forwarded-For")
        real_ip = websocket.headers.get("x-real-ip") or websocket.headers.get("X-Real-IP")
        raw_remote_ip = None
        try:
            raw_remote_ip = getattr(websocket.client, "host", None) or (
                websocket.client[0] if isinstance(websocket.client, (list, tuple)) else None
            )
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            raw_remote_ip = None

        resolved_ip = controller.resolve_client_ip(raw_remote_ip, forwarded_for, real_ip)
        # Test harness mapping and bypass: allow WS in pytest/TEST_MODE and map 'testclient' to loopback
        try:
            flags = self.environment_flags_provider
            _is_test_env = bool(flags.is_explicit_pytest_runtime() or flags.is_test_mode())
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            _is_test_env = False
        if resolved_ip == "testclient" or resolved_ip is None and _is_test_env:
            resolved_ip = "127.0.0.1"

        if not controller.is_allowed(resolved_ip) and not _is_test_env:
            with suppress(*_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                logger.warning(
                    "Rejecting MCP WebSocket connection from disallowed IP",
                    extra={"audit": True, "ip": resolved_ip or "unknown"},
                )
            await websocket.close(code=1008, reason="IP not allowed")
            return

        client_ip = resolved_ip or "unknown"

        try:
            enforce_client_certificate_headers(websocket.headers, remote_addr=raw_remote_ip)
        except HTTPException:
            await websocket.close(code=1008, reason="Client certificate required")
            return

        # Origin validation (enforce when ws_allowed_origins configured)
        try:
            allowed = list(self.config.ws_allowed_origins or [])
            if allowed:
                # Allow wildcard '*' if explicitly configured
                origin = websocket.headers.get("origin") or websocket.headers.get("Origin") or ""
                if "*" not in allowed:
                    # If no Origin header provided (e.g., non-browser TestClient), allow by default
                    if origin and origin not in allowed:
                        await websocket.close(code=1008, reason="Origin not allowed")
                        return
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            # Fail-safe: do not block if config parsing fails
            pass

        # Gate query parameter auth tokens if disabled by config
        if (auth_token or api_key) and not self.config.ws_allow_query_auth:
            try:
                # Emit a deprecation warning; ignore query tokens unless explicitly allowed
                logger.warning(
                    "WS query-parameter authentication is disabled; pass Authorization bearer token or X-API-KEY header instead"
                )
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass
            auth_token = None
            api_key = None

        # Prefer headers/subprotocol for auth if present
        try:
            # Authorization: Bearer <token>
            _authz = websocket.headers.get("authorization") or websocket.headers.get("Authorization")
            if _authz and _authz.lower().startswith("bearer "):
                auth_token = _authz.split(" ", 1)[1].strip()
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass
        try:
            # X-API-KEY header
            _xkey = websocket.headers.get("x-api-key") or websocket.headers.get("X-API-KEY")
            if _xkey:
                api_key = _xkey.strip()
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass
        try:
            # Sec-WebSocket-Protocol: bearer,<token>
            _proto = websocket.headers.get("sec-websocket-protocol") or websocket.headers.get("Sec-WebSocket-Protocol")
            if _proto and not auth_token:
                # pick first value that looks like bearer,<token>
                parts = [p.strip() for p in _proto.split(",")]
                if len(parts) >= 2 and parts[0].lower() == "bearer" and parts[1]:
                    auth_token = parts[1]
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass

        # Authenticate if token provided (prefer AuthNZ JWT, then MCP JWT)
        if auth_token:
            ok = False
            authnz_token_failed = False
            identity = None
            try:
                # Try AuthNZ JWT first for consistency with HTTP endpoints
                identity = await self.auth_provider.authenticate_authnz_websocket_token(
                    auth_token,
                    websocket=websocket,
                )
                if identity is not None:
                    if not identity.user_id:
                        raise ValueError("Authenticated identity is missing a user ID")
                    authenticated_user_id = identity.user_id
                    authenticated_scope = project_authenticated_execution_scope(
                        authenticated_user_id=authenticated_user_id,
                        principal_user_id=authenticated_user_id,
                        principal_active_org_id=identity.active_org_id,
                        principal_active_team_id=identity.active_team_id,
                    )
                    user_id = authenticated_user_id
                    server_auth_scope = authenticated_scope
                    ok = True
                    logger.info(f"WebSocket authenticated for user (AuthNZ JWT): {user_id}")
                    if identity.roles:
                        metadata["roles"] = list(identity.roles)
                    if identity.permissions:
                        metadata["permissions"] = list(identity.permissions)
                elif self._is_authnz_access_token(auth_token):
                    authnz_token_failed = True
                    if not api_key:
                        await websocket.close(code=1008, reason="Authentication failed")
                        return
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"AuthNZ JWT auth failed: {self._mask_secrets(str(e))}")
                if identity is not None:
                    await websocket.close(code=1008, reason="Authentication failed")
                    return
                if self._is_authnz_access_token(auth_token):
                    authnz_token_failed = True
                    if not api_key:
                        await websocket.close(code=1008, reason="Authentication failed")
                        return
            # Try MCP JWT only when the token is not an AuthNZ access token
            if not ok and not authnz_token_failed:
                try:
                    token_data = self.jwt_manager.verify_token(auth_token)
                    user_id = token_data.sub
                    server_auth_scope = None
                    ok = True
                    logger.info(f"WebSocket authenticated for user (MCP JWT): {user_id}")
                    if token_data.roles:
                        metadata["roles"] = token_data.roles
                    if token_data.permissions:
                        metadata["permissions"] = token_data.permissions
                except HTTPException as _e:
                    logger.debug(f"MCP JWT auth failed: {self._mask_secrets(str(_e))}")
            if auth_token and not ok and not api_key:
                await websocket.close(code=1008, reason="Authentication failed")
                return

        # API key auth (optional)
        if api_key and not user_id:
            compat_auth_via = self._single_user_compat_auth_via(api_key, client_ip=client_ip)
            if compat_auth_via is not None:
                settings = get_settings()
                user_id = str(getattr(settings, "SINGLE_USER_FIXED_ID", "1"))
                server_auth_scope = None
                metadata.update(
                    _trusted_compat_claims_metadata(
                        auth_via=compat_auth_via,
                        compat_claims_source="mounted_ws",
                    )
                )
                roles = metadata.setdefault("roles", [])
                if "admin" not in roles:
                    roles.append("admin")
                logger.info("WebSocket authenticated via mounted single-user compatibility key")
            else:
                try:
                    # Enforce allowed IPs for API keys by forwarding resolved client IP
                    info = await self.auth_provider.validate_api_key(
                        api_key,
                        ip_address=client_ip,
                    )
                    if info and info.get("user_id"):
                        authenticated_user_id = str(info["user_id"])
                        authenticated_scope = project_authenticated_execution_scope(
                            authenticated_user_id=authenticated_user_id,
                            api_key_info=info,
                        )
                        user_id = authenticated_user_id
                        server_auth_scope = authenticated_scope
                        # Attach org/team context
                        if info.get("org_id") is not None:
                            metadata["org_id"] = info.get("org_id")
                        if info.get("team_id") is not None:
                            metadata["team_id"] = info.get("team_id")
                        roles = metadata.setdefault("roles", [])
                        if "api_client" not in roles:
                            roles.append("api_client")
                        try:
                            scopes = self._extract_api_key_permissions(info)
                            if scopes:
                                metadata["api_key_scopes"] = list(scopes)
                                metadata["auth_via"] = "api_key"
                                perms = metadata.setdefault("permissions", [])
                                for scope in scopes:
                                    if scope not in perms:
                                        perms.append(scope)
                        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                            pass
                        logger.info(f"WebSocket authenticated via API key for user: {user_id}")
                    else:
                        await websocket.close(code=1008, reason="Authentication failed")
                        return
                except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                    logger.warning(f"WebSocket API key authentication failed: {self._mask_secrets(str(e))}")
                    await websocket.close(code=1008, reason="Authentication failed")
                    return

        # Optionally require authentication for WS (production hardening)
        ws_auth_required = self.config.ws_auth_required
        try:
            if _is_test_env:
                # Honor test env override to avoid stale cached config in pytest.
                import os as _os

                override = _os.getenv("MCP_WS_AUTH_REQUIRED")
                if override is not None:
                    override_val = self._is_truthy(override)
                    if self.config.ws_auth_required == self._ws_auth_required_initial:
                        ws_auth_required = override_val
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass
        if ws_auth_required and not user_id:
            await websocket.close(code=1008, reason="Authentication required")
            return

        if stable_session_id:
            metadata["session_id"] = stable_session_id
        if workspace_key:
            metadata["workspace_id"] = workspace_key
        if cwd_key:
            metadata["cwd"] = cwd_key
        metadata["client_ip"] = client_ip

        if not await self._guard_websocket_start(websocket):
            return

        try:
            if stable_session_id:
                await self._get_or_create_session(
                    stable_session_id,
                    user_id=user_id,
                    workspace_id=workspace_key,
                    cwd=cwd_key,
                )
        except PermissionError as exc:
            await websocket.close(code=1008, reason=str(exc))
            return

        # Check connection limits (global and per-IP)
        async with self.connection_lock:
            if len(self.connections) >= self.config.ws_max_connections:
                logger.warning("Maximum WebSocket connections reached")
                await websocket.close(code=1013, reason="Server at capacity")
                return
            # Enforce per-IP cap if configured
            if self.config.ws_max_connections_per_ip > 0:
                count = self._ip_connection_counts.get(client_ip, 0)
                if count >= self.config.ws_max_connections_per_ip:
                    # Record rejection metric
                    try:
                        bucket = self._ip_bucket(client_ip)
                        self.metrics_collector.record_ws_rejection("per_ip_cap", bucket)
                    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                        pass
                    await websocket.close(code=1013, reason="Too many connections from IP")
                    return
            # Reserve a slot for this IP before accepting to avoid race conditions
            self._ip_connection_counts[client_ip] = self._ip_connection_counts.get(client_ip, 0) + 1
            # Do not call websocket.accept() here; WebSocketStream.start() will accept after we finish checks.

            # Create connection object
            connection = WebSocketConnection(
                websocket=websocket,
                connection_id=connection_id,
                client_id=client_id,
                user_id=user_id,
                metadata=metadata,
                session_id=stable_session_id or connection_id,
                workspace_id=workspace_key,
                cwd=cwd_key,
                server_auth_scope=server_auth_scope,
            )

            self.connections[connection_id] = connection
            # per-IP count already reserved; nothing to do here
            # Update connection gauge
            with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                self.metrics_collector.update_connection_count("websocket", len(self.connections))

        logger.bind(connection_id=connection_id, user_id=user_id, client_ip=client_ip).info(
            f"WebSocket connected: {connection_id} (user={user_id}, ip={client_ip})"
        )

        # Initialize unified WS lifecycle (ping/idle/error) and accept the socket
        stream: Optional[WebSocketStream] = None
        try:
            stream = self._create_websocket_stream(websocket)
            await stream.start()
            # Handle messages (domain JSON-RPC payloads go through send_json; no event-wrapping)
            await self._handle_websocket_messages(connection, stream)

        except WebSocketDisconnect:
            logger.bind(connection_id=connection_id).info(f"WebSocket disconnected: {connection_id}")
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(connection_id=connection_id).error(f"WebSocket error for {connection_id}: {e}")
            # Preserve JSON-RPC transport semantics: do not emit non-JSON-RPC error frames here.
            # Close the socket with 1011 (internal error).
            with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                await connection.close(code=1011, reason="Internal error")
            with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                self.metrics_collector.record_connection_error("websocket", "exception")
        finally:
            # Remove the connection before stopping the background tasks. `stream.stop()`
            # is an await, and an await inside a finally that is already unwinding a
            # cancellation re-raises immediately -- which would abandon the rest of this
            # block, leaving the connection in the registry and its per-IP count never
            # decremented, so that client's connection quota leaks for the life of the
            # process. Deregistration is the load-bearing half; stopping the ping/idle
            # loops is best effort.
            # Deregister before stopping the background tasks. An await inside a finally
            # that is already unwinding a cancellation re-raises immediately, abandoning
            # everything after it -- which here would leave a stale entry in
            # self.connections and an undecremented per-IP count, so that client's
            # connection quota leaks for the life of the process. An ordinary client
            # disconnect arrives as WebSocketDisconnect rather than a cancellation, so
            # this is hardening for the cancelled paths (shutdown, task.cancel) rather
            # than a fix for a reproduced leak; deregistration is the load-bearing half
            # either way and stopping the ping/idle loops is best effort.
            async with self.connection_lock:
                removed = self.connections.pop(connection_id, None)
                if removed is not None:
                    self._decrement_ip_connection_count(client_ip)
            if stream is not None:
                with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                    await stream.stop()

            logger.bind(connection_id=connection_id).info(f"WebSocket cleanup complete: {connection_id}")
            # Update connection gauge
            with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                self.metrics_collector.update_connection_count("websocket", len(self.connections))

    async def _handle_websocket_messages(
        self,
        connection: WebSocketConnection,
        stream: WebSocketStream,
    ) -> None:
        """Handle incoming WebSocket messages"""
        while True:
            sess: Optional[SessionData] = None
            # Receive message
            try:
                data = await connection.receive_json()
                # Mark activity for idle timer on receive
                with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                    stream.mark_activity()
            except json.JSONDecodeError as e:
                await stream.send_json(mcp_response_to_json(parse_error_response(f"Parse error: {str(e)}")))
                continue

            # Check message size
            message_size = len(json.dumps(data))
            if message_size > self.config.ws_max_message_size:
                await stream.send_json(
                    mcp_response_to_json(
                        invalid_request_response(
                            "Message too large",
                            request_id=safe_jsonrpc_id(data.get("id")) if isinstance(data, dict) else None,
                        )
                    )
                )
                continue

            # Exact transport keepalives are consumed by the WebSocket transport.
            if is_jsonrpc_keepalive(data):
                continue

            if isinstance(data, dict) and data.get("jsonrpc") != "2.0":
                await stream.send_json(mcp_response_to_json(invalid_request_response("Invalid request")))
                continue

            is_notification = _is_absent_id_jsonrpc_notification(data)
            explicit_null_id_sentinels: set[str] = set()
            protocol_data = _replace_explicit_null_jsonrpc_ids(data, explicit_null_id_sentinels)

            # Per-session rate limit: requests per window
            try:
                now_ts = datetime.now(timezone.utc).timestamp()
                connection.request_times.append(now_ts)
                window = max(1, int(self.config.ws_session_rate_limit_window_seconds))
                threshold = max(1, int(self.config.ws_session_rate_limit_count))
                # Prune
                while connection.request_times and (now_ts - connection.request_times[0]) > window:
                    connection.request_times.popleft()
                if len(connection.request_times) > threshold:
                    await stream.send_json(
                        mcp_response_to_json(
                            MCPResponse(
                                error=MCPError(code=-32002, message="Session rate limit exceeded"),
                                id=safe_jsonrpc_id(data.get("id")) if isinstance(data, dict) else None,
                            )
                        )
                    )
                    with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                        self.metrics_collector.record_ws_session_closure("session_rate")
                    # Close with 1013 (try again later), matching prior behavior
                    try:
                        await stream.ws.close(code=1013, reason="Session rate limit exceeded")
                    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                        with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                            await connection.close(code=1013, reason="Session rate limit exceeded")
                    break
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass

            # Ensure session exists and update with client/safe config if applicable
            try:
                sess = await self._get_or_create_session(
                    connection.session_id,
                    connection.user_id,
                    workspace_id=connection.workspace_id,
                    cwd=connection.cwd,
                )
                # If this is initialize, capture clientInfo and optional config
                if isinstance(protocol_data, dict) and protocol_data.get("method") == "initialize":
                    try:
                        params = protocol_data.get("params") or {}
                        client_info = params.get("clientInfo") or {}
                        if isinstance(client_info, dict):
                            sess.client_info.update(client_info)
                        # Optional config param for WS (either dict or base64-encoded JSON)
                        cfg = params.get("config")
                        safe_incoming: dict[str, Any] = {}
                        if isinstance(cfg, dict):
                            safe_incoming = cfg
                        elif isinstance(cfg, str):
                            import base64
                            import json as _json

                            try:
                                decoded = base64.b64decode(cfg).decode("utf-8")
                                safe_incoming = _json.loads(decoded)
                            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                                safe_incoming = {}
                        if safe_incoming:
                            sess.safe_config = self._merge_safe_config(sess.safe_config, safe_incoming)
                    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                        pass
                sess.touch()
            except PermissionError:
                # Session ownership mismatch - return authorization error and close
                with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                    await stream.send_json(
                        mcp_response_to_json(
                            MCPResponse(
                                error=MCPError(code=-32001, message="Session is bound to a different user"),
                                id=safe_jsonrpc_id(data.get("id")) if isinstance(data, dict) else None,
                            )
                        )
                    )
                with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
                    await stream.ws.close(code=1008, reason="Session ownership mismatch")
                break
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass

            # Create request context
            context_metadata = dict(connection.metadata)
            try:
                if sess and sess.workspace_id:
                    context_metadata["workspace_id"] = sess.workspace_id
                if sess and sess.cwd:
                    context_metadata["cwd"] = sess.cwd
                context_metadata["mcp_policy_context_enabled"] = self._policy_context_enabled()
                if sess and sess.safe_config:
                    context_metadata["safe_config"] = dict(sess.safe_config)
                if sess:
                    context_metadata["seen_uris"] = list(sess.uris_seen)
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass
            context = RequestContext(
                request_id=protocol_data.get("id", "unknown") if isinstance(protocol_data, dict) else "unknown",
                user_id=connection.user_id,
                client_id=connection.client_id,
                session_id=connection.session_id,
                metadata=context_metadata,
                db_paths=self._resolve_user_db_paths(connection.user_id),
                server_auth_scope=connection.server_auth_scope,
            )

            # Process MCP request (supports single, notification, and batch)
            try:
                response = await self.protocol.process_request(protocol_data, context)
                # Persist seen URIs back into session (if updated by tools)
                try:
                    if sess and isinstance(context.metadata, dict):
                        seen = context.metadata.get("seen_uris")
                        if isinstance(seen, list):
                            max_len = max(1, int(self.config.max_session_uris))
                            for uri in seen:
                                if isinstance(uri, str) and uri:
                                    sess.add_seen_uri(uri, max_len)
                except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                    pass
                if response is None:
                    # Notification - no reply
                    continue
                if is_notification:
                    continue
                _restore_explicit_null_jsonrpc_ids(response, explicit_null_id_sentinels)
                await stream.send_json(mcp_responses_to_json(response))
            except RateLimitExceeded as e:
                await stream.send_json(
                    mcp_response_to_json(
                        MCPResponse(
                            error=MCPError(
                                code=-32002,
                                message=f"Rate limit exceeded. Retry after {e.retry_after} seconds",
                                data={"hint": "Reduce request frequency or wait before retrying."},
                            ),
                            id=safe_jsonrpc_id(data.get("id")) if isinstance(data, dict) else None,
                        )
                    )
                )
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Error processing WebSocket message: {self._mask_secrets(str(e))}")
                await stream.send_json(
                    mcp_response_to_json(
                        MCPResponse(
                            error=MCPError(code=-32603, message="Internal error"),
                            id=safe_jsonrpc_id(data.get("id")) if isinstance(data, dict) else None,
                        )
                    )
                )

    def _ip_bucket(self, ip: str) -> str:
        """Return a coarse bucket label for an IP to avoid high-cardinality metrics."""
        try:
            ip_obj = ipaddress.ip_address(ip)
            if ip_obj.is_loopback:
                return "loopback"
            if ip_obj.is_private:
                return "private"
            if ip_obj.is_link_local:
                return "link_local"
            if ip_obj.is_reserved:
                return "reserved"
            return "public"
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            return "unknown"

    async def handle_http_request(
        self,
        request: MCPRequest,
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        server_auth_scope: AuthenticatedExecutionScope | None = None,
    ) -> MCPResponse:
        """
        Handle an HTTP MCP request.

        Args:
            request: MCP request
            client_id: Optional client identifier
            user_id: Optional user identifier (from auth)

        Returns:
            MCP response
        """
        # Pull session_id and safe_config from metadata when present
        session_id: Optional[str] = None
        safe_cfg: dict[str, Any] = {}
        try:
            if metadata:
                raw_sid = metadata.get("session_id")
                if isinstance(raw_sid, str) and raw_sid:
                    session_id = raw_sid
                sc = metadata.get("safe_config")
                if isinstance(sc, dict):
                    safe_cfg = sc
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            session_id = None
            safe_cfg = {}
        # Always clamp safe_config with allowlist, even without a session.
        try:
            if safe_cfg:
                safe_cfg = self._merge_safe_config({}, safe_cfg)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            safe_cfg = {}

        # If we have a session id, ensure session exists and merge safe config
        sess: Optional[SessionData] = None
        try:
            if session_id:
                sess = await self._get_or_create_session(session_id, user_id)
                if safe_cfg:
                    sess.safe_config = self._merge_safe_config(sess.safe_config, safe_cfg)
                # If initialize, capture clientInfo
                if request.method == "initialize" and isinstance(request.params, dict):
                    ci = (request.params or {}).get("clientInfo")
                    if isinstance(ci, dict):
                        sess.client_info.update(ci)
                sess.touch()
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e)) from e
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass

        # Create request context
        metadata_map = dict(metadata or {})
        metadata_map["mcp_transport"] = "http"
        try:
            if sess and sess.safe_config:
                metadata_map["safe_config"] = dict(sess.safe_config)
            elif safe_cfg:
                metadata_map["safe_config"] = safe_cfg
            if sess:
                metadata_map["seen_uris"] = list(sess.uris_seen)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass
        context = RequestContext(
            request_id=request.id or "http_request",
            user_id=user_id,
            client_id=client_id,
            session_id=session_id,
            metadata=metadata_map,
            db_paths=self._resolve_user_db_paths(user_id),
            server_auth_scope=server_auth_scope,
        )

        # Process request
        try:
            response = await self.protocol.process_request(request, context)
            try:
                if sess and isinstance(context.metadata, dict):
                    seen = context.metadata.get("seen_uris")
                    if isinstance(seen, list):
                        max_len = max(1, int(self.config.max_session_uris))
                        for uri in seen:
                            if isinstance(uri, str) and uri:
                                sess.add_seen_uri(uri, max_len)
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass
            return response
        except RateLimitExceeded as e:
            raise HTTPException(
                status_code=429,
                detail={
                    "message": f"Rate limit exceeded. Retry after {e.retry_after} seconds",
                    "hint": "Throttle tool calls or wait for the cooldown before retrying.",
                },
            ) from e
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Error processing HTTP request: {self._mask_secrets(str(e))}")
            raise HTTPException(status_code=500, detail="Internal server error") from e

    async def handle_http_batch(
        self,
        requests: list[MCPRequest],
        client_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        server_auth_scope: AuthenticatedExecutionScope | None = None,
    ) -> Optional[list[MCPResponse]]:
        """
        Handle a batch of HTTP MCP requests with consistent session semantics.
        """
        # Pull session_id and safe_config from metadata when present
        session_id: Optional[str] = None
        safe_cfg: dict[str, Any] = {}
        try:
            if metadata:
                raw_sid = metadata.get("session_id")
                if isinstance(raw_sid, str) and raw_sid:
                    session_id = raw_sid
                sc = metadata.get("safe_config")
                if isinstance(sc, dict):
                    safe_cfg = sc
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            session_id = None
            safe_cfg = {}
        # Clamp safe_config with allowlist
        try:
            if safe_cfg:
                safe_cfg = self._merge_safe_config({}, safe_cfg)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            safe_cfg = {}

        # If we have a session id, ensure session exists and merge safe config
        sess: Optional[SessionData] = None
        try:
            if session_id:
                sess = await self._get_or_create_session(session_id, user_id)
                if safe_cfg:
                    sess.safe_config = self._merge_safe_config(sess.safe_config, safe_cfg)
                # Capture clientInfo from any initialize request in the batch
                for req in requests:
                    try:
                        if req.method == "initialize" and isinstance(req.params, dict):
                            ci = (req.params or {}).get("clientInfo")
                            if isinstance(ci, dict):
                                sess.client_info.update(ci)
                    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                        continue
                sess.touch()
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e)) from e
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass

        # Create request context
        metadata_map = dict(metadata or {})
        metadata_map["mcp_transport"] = "http"
        try:
            if sess and sess.safe_config:
                metadata_map["safe_config"] = dict(sess.safe_config)
            elif safe_cfg:
                metadata_map["safe_config"] = safe_cfg
            if sess:
                metadata_map["seen_uris"] = list(sess.uris_seen)
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
            pass
        context = RequestContext(
            request_id="http_batch",
            user_id=user_id,
            client_id=client_id,
            session_id=session_id,
            metadata=metadata_map,
            db_paths=self._resolve_user_db_paths(user_id),
            server_auth_scope=server_auth_scope,
        )

        # Process batch request
        try:
            response = await self.protocol.process_request(requests, context)
            try:
                if sess and isinstance(context.metadata, dict):
                    seen = context.metadata.get("seen_uris")
                    if isinstance(seen, list):
                        max_len = max(1, int(self.config.max_session_uris))
                        for uri in seen:
                            if isinstance(uri, str) and uri:
                                sess.add_seen_uri(uri, max_len)
            except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
                pass
            if response is None:
                return None
            if isinstance(response, MCPResponse):
                return [response]
            return response
        except RateLimitExceeded as e:
            raise HTTPException(
                status_code=429,
                detail={
                    "message": f"Rate limit exceeded. Retry after {e.retry_after} seconds",
                    "hint": "Throttle tool calls or wait for the cooldown before retrying.",
                },
            ) from e
        except _MCP_SERVER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Error processing HTTP batch request: {self._mask_secrets(str(e))}")
            raise HTTPException(status_code=500, detail="Internal server error") from e

    async def _close_all_connections(self):
        """Close all WebSocket connections"""
        async with self.connection_lock:
            tasks = []
            for connection in self.connections.values():
                tasks.append(connection.close(code=1001, reason="Server shutdown"))

            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            self.connections.clear()

    @property
    def liveness_status(self) -> str:
        """Report server initialization without refreshing module health."""
        return "healthy" if self.initialized else "initializing"

    async def get_status(self) -> dict[str, Any]:
        """Get server status"""
        uptime = (datetime.now(timezone.utc) - self.startup_time).total_seconds()

        # Get module health
        health_results = await self.module_registry.check_all_health()
        surface_modules = {
            module_id: dict(payload)
            for module_id, payload in self._configured_modules_for_status.items()
            if payload.get("enabled") is False
        }
        for module_id, health in health_results.items():
            entry = dict(surface_modules.get(module_id, {}))
            entry["enabled"] = True
            entry["status"] = health.status.value
            surface_modules[module_id] = entry
        module_surface = describe_module_surface(surface_modules)
        problem_modules = await self._problem_modules_from_health(health_results)
        config_warnings = get_config_warnings()

        # Get connection stats
        connection_stats = {
            "total": len(self.connections),
            "authenticated": sum(1 for c in self.connections.values() if c.user_id),
            "anonymous": sum(1 for c in self.connections.values() if not c.user_id),
        }

        return {
            "status": self.liveness_status,
            "version": "3.0.0",
            "uptime_seconds": uptime,
            "connections": connection_stats,
            "modules": {
                "total": len(health_results),
                "healthy": sum(1 for h in health_results.values() if h.is_healthy),
                "degraded": sum(1 for h in health_results.values() if h.is_operational and not h.is_healthy),
                "unhealthy": sum(1 for h in health_results.values() if not h.is_operational),
            },
            "surface": module_surface,
            "problem_modules": problem_modules,
            "config_warnings": config_warnings,
        }

    async def get_metrics(self) -> dict[str, Any]:
        """Get server metrics"""
        # Collect module metrics
        module_metrics = {}
        modules = await self.module_registry.get_all_modules()

        for module_id, module in modules.items():
            metrics = module.get_metrics()
            module_metrics[module_id] = {
                "requests": metrics.total_requests,
                "errors": metrics.failed_requests,
                "error_rate": metrics.error_rate,
                "avg_latency_ms": metrics.avg_latency_ms,
            }

        # Connection metrics
        total_messages = sum(c.message_count for c in self.connections.values())
        total_errors = sum(c.error_count for c in self.connections.values())

        return {
            "connections": {
                "active": len(self.connections),
                "total_messages": total_messages,
                "total_errors": total_errors,
            },
            "modules": module_metrics,
        }


# Serializes first-time creation of the container's ``mcp_server`` slot.
_server_lock = threading.Lock()


def get_mcp_server() -> MCPServer:
    """Get the MCP server from the app-service container, creating it on first use.

    Fallback for code with no request or constructor argument; request handlers take it via
    ``Depends(get_mcp_server_dep)``.
    """
    services = app_services()
    if services.mcp_server is None:
        with _server_lock:
            if services.mcp_server is None:
                services.mcp_server = MCPServer()
    return services.mcp_server


async def reset_mcp_server() -> None:
    """Shut down the container's MCP server, empty the slot, and reset the module registry."""
    services = app_services()
    taken, services.mcp_server = services.mcp_server, None
    if taken is not None:
        with suppress(_MCP_SERVER_NONCRITICAL_EXCEPTIONS):
            await taken.shutdown()
    try:
        from .modules.registry import reset_module_registry

        await reset_module_registry()
    except _MCP_SERVER_NONCRITICAL_EXCEPTIONS:
        pass


@asynccontextmanager
async def lifespan(app):
    """
    FastAPI lifespan manager for server initialization and shutdown.

    Usage in main.py:
    ```python
    from tldw_Server_API.app.core.MCP_unified.server import lifespan

    app = FastAPI(lifespan=lifespan)
    ```
    """
    # Startup
    server = get_mcp_server()
    await server.initialize()
    logger.info("MCP Server started")

    yield

    # Shutdown
    await server.shutdown()
    logger.info("MCP Server stopped")
