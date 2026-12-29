"""Manager scaffold for external MCP server federation."""

from __future__ import annotations

import asyncio
import errno
import inspect
import re
import socket
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

from loguru import logger
from mcp_unified.federation.models import VirtualExternalTool
from mcp_unified.federation.tool_discovery import IncompleteToolCatalog
from websockets.exceptions import ConnectionClosed

from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPTransportError
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

from .config_schema import (
    ExternalMCPServerConfig,
    ExternalServerRegistryPartialLoadError,
    load_external_server_registry,
)
from .transports import (
    BrokeredExternalCredential,
    ExternalMCPTransportAdapter,
    ExternalToolCallResult,
    adapter_supports_runtime_auth,
    build_transport_adapter,
)

_EXTERNAL_SERVER_INITIALIZATION_FAILED = "external_server_initialization_failed"
_EXTERNAL_SERVER_DISCOVERY_FAILED = "external_server_discovery_failed"
_EXTERNAL_SERVER_HEALTH_CHECK_FAILED = "external_server_health_check_failed"
_EXTERNAL_SERVER_CONNECT_FAILED = "external_server_connect_failed"
_EXTERNAL_SERVER_CALL_TIMEOUT = "external_server_call_timeout"
_EXTERNAL_SERVER_CALL_FAILED = "external_server_call_failed"
_EXTERNAL_SERVER_CIRCUIT_OPEN = "external_server_circuit_open"
_T = TypeVar("_T")


class _CircuitOpen(RuntimeError):
    """The server is cooling down after consecutive failed operations."""


def _is_transient(error: Exception) -> bool:
    """Recognize transport failures, including a lost discovery continuation."""
    cause = error.__cause__ if isinstance(error, IncompleteToolCatalog) else error
    if isinstance(cause, (TimeoutError, ConnectionError, EOFError, ConnectionClosed, ACPTransportError)):
        return True
    if isinstance(cause, socket.gaierror):
        return cause.errno == socket.EAI_AGAIN
    return isinstance(cause, OSError) and cause.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH}


async def _sleep_or_stop(delay: float, stopping: asyncio.Event | None) -> bool:
    """Sleep for ``delay`` seconds unless ``stopping`` fires first. Returns True if stopped."""
    if stopping is not None and stopping.is_set():
        return True
    if stopping is None:
        await asyncio.sleep(delay)
        return False
    sleep_task = asyncio.create_task(asyncio.sleep(delay))
    stop_task = asyncio.create_task(stopping.wait())
    try:
        done, pending = await asyncio.wait(
            {sleep_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if sleep_task in done:
            await sleep_task
        return stopping.is_set()
    except BaseException:
        for task in (sleep_task, stop_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(sleep_task, stop_task, return_exceptions=True)
        raise


async def _retry_safe(
    server: ExternalMCPServerConfig,
    operation: Callable[[], Awaitable[_T]],
    *,
    stopping: asyncio.Event | None = None,
) -> _T:
    """Retry a replay-safe stage only, with the initial request counted as attempt one."""
    attempts = 0
    while True:
        attempts += 1
        try:
            return await operation()
        except Exception as exc:
            if attempts >= server.retries.max_attempts or not _is_transient(exc):
                raise
            if await _sleep_or_stop(server.retries.backoff_seconds, stopping):
                raise


@contextmanager
def _record_outcome(breaker: CircuitBreaker) -> Iterator[None]:
    """Record one logical adapter operation, excluding cancellation and local checks."""
    try:
        yield
    except Exception:
        breaker.record_failure()
        raise
    else:
        breaker.record_success()


@dataclass(slots=True)
class ExternalServerTelemetry:
    """Per-server operational counters and latency snapshots."""

    connect_attempts: int = 0
    connect_successes: int = 0
    connect_failures: int = 0
    discovery_attempts: int = 0
    discovery_successes: int = 0
    discovery_failures: int = 0
    call_attempts: int = 0
    call_successes: int = 0
    call_failures: int = 0
    call_timeouts: int = 0
    call_upstream_errors: int = 0
    policy_denials: int = 0
    last_discovered_tool_count: int = 0
    total_connect_latency_ms: float = 0.0
    total_discovery_latency_ms: float = 0.0
    total_call_latency_ms: float = 0.0
    last_connect_latency_ms: float | None = None
    last_discovery_latency_ms: float | None = None
    last_call_latency_ms: float | None = None
    last_error: str | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "connect_attempts": self.connect_attempts,
            "connect_successes": self.connect_successes,
            "connect_failures": self.connect_failures,
            "discovery_attempts": self.discovery_attempts,
            "discovery_successes": self.discovery_successes,
            "discovery_failures": self.discovery_failures,
            "call_attempts": self.call_attempts,
            "call_successes": self.call_successes,
            "call_failures": self.call_failures,
            "call_timeouts": self.call_timeouts,
            "call_upstream_errors": self.call_upstream_errors,
            "policy_denials": self.policy_denials,
            "last_discovered_tool_count": self.last_discovered_tool_count,
            "last_connect_latency_ms": self.last_connect_latency_ms,
            "last_discovery_latency_ms": self.last_discovery_latency_ms,
            "last_call_latency_ms": self.last_call_latency_ms,
            "avg_connect_latency_ms": (
                round(self.total_connect_latency_ms / self.connect_attempts, 3) if self.connect_attempts else None
            ),
            "avg_discovery_latency_ms": (
                round(self.total_discovery_latency_ms / self.discovery_attempts, 3) if self.discovery_attempts else None
            ),
            "avg_call_latency_ms": (
                round(self.total_call_latency_ms / self.call_attempts, 3) if self.call_attempts else None
            ),
            "last_error": self.last_error,
        }


@dataclass(slots=True)
class _ServerAccess:
    """Serialize use of one adapter while allowing independent health probes."""

    operation: asyncio.Lock = field(default_factory=asyncio.Lock)
    health: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_reconcile: int = 0


class ExternalServerManager:
    """Lifecycle and routing manager for external MCP federation.

    This manager is intentionally conservative: discovery failures are isolated to
    the impacted external server and do not crash MCP Unified startup.
    """

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = config_path
        self._server_loader: (
            Callable[[], Awaitable[list[ExternalMCPServerConfig]] | list[ExternalMCPServerConfig]] | None
        ) = None
        self._servers: dict[str, ExternalMCPServerConfig] = {}
        self._adapters: dict[str, ExternalMCPTransportAdapter] = {}
        self._virtual_tools: dict[str, VirtualExternalTool] = {}
        self._discovery_errors: dict[str, str] = {}
        self._telemetry: dict[str, ExternalServerTelemetry] = {}
        self._initialized = False
        self._circuits: dict[str, tuple[ExternalMCPServerConfig, CircuitBreaker]] = {}
        # A failed replacement must neither trip the retained adapter's breaker
        # nor lose its own cooldown when that adapter serves another request.
        self._candidates: dict[str, tuple[ExternalMCPServerConfig, CircuitBreaker]] = {}
        self._access: dict[str, _ServerAccess] = {}
        self._reconcile_sequence = 0
        self._last_full_reconcile = 0
        self._active_reconciles = 0
        self._startup_lock = asyncio.Lock()
        self._closing: set[asyncio.Task[None]] = set()
        self._shutdown_task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._credential_broker: (
            Callable[..., Awaitable[BrokeredExternalCredential | None] | BrokeredExternalCredential | None] | None
        ) = None

    def _admit(self, server: ExternalMCPServerConfig, *, candidate: bool = False) -> CircuitBreaker:
        """Gate an operation under the server lock, including the single recovery probe."""
        circuits = self._candidates if candidate else self._circuits
        entry = circuits.get(server.id)
        if entry is None or entry[0] != server:
            policy = server.circuit_breaker
            breaker = CircuitBreaker(
                name=f"mcp_external:{server.id}",
                config=CircuitBreakerConfig(
                    failure_threshold=policy.failure_threshold,
                    recovery_timeout=policy.recovery_timeout_seconds,
                    max_recovery_timeout=policy.recovery_timeout_seconds,
                    success_threshold=1,
                    emit_metrics=False,
                ),
            )
            circuits[server.id] = (server, breaker)
        else:
            breaker = entry[1]
        if not breaker.can_attempt():
            raise _CircuitOpen(_EXTERNAL_SERVER_CIRCUIT_OPEN)
        return breaker

    def with_server_loader(
        self,
        server_loader: Callable[[], Awaitable[list[ExternalMCPServerConfig]] | list[ExternalMCPServerConfig]],
    ) -> ExternalServerManager:
        self._server_loader = server_loader
        return self

    def with_credential_broker(
        self,
        credential_broker: Callable[
            ..., Awaitable[BrokeredExternalCredential | None] | BrokeredExternalCredential | None
        ],
    ) -> ExternalServerManager:
        self._credential_broker = credential_broker
        return self

    @property
    def initialized(self) -> bool:
        return self._initialized

    async def initialize(self) -> None:
        """Load config, construct adapters, and attempt initial discovery."""

        async with self._startup_lock:
            if self._initialized:
                return
            if self._shutdown_task is not None:
                await asyncio.shield(self._shutdown_task)
                # Invalidate snapshots requested while the manager was stopped.
                self._access = {}
                self._shutdown_task = None
                self._stopping = asyncio.Event()
            try:
                await self._initialize()
            except (Exception, asyncio.CancelledError):
                await self.shutdown()
                raise

    async def _initialize(self) -> None:
        servers, load_errors = await self._load_configured_server_snapshot()
        if self._shutdown_task is not None:
            return
        self._servers = {s.id: s for s in servers if s.enabled}
        self._adapters = {}
        self._virtual_tools = {}
        self._discovery_errors = dict(load_errors)
        self._telemetry = {server.id: ExternalServerTelemetry() for server in self._servers.values()}

        for server in list(self._servers.values()):
            if self._shutdown_task is not None:
                return
            try:
                async with self._server_access(server.id).operation:
                    self._adapters[server.id] = build_transport_adapter(server)
                    await self._refresh_server_tools(server.id, connect=True)
                    self._discovery_errors.pop(server.id, None)
            except Exception as exc:
                self._discovery_errors[server.id] = _EXTERNAL_SERVER_INITIALIZATION_FAILED
                self._clear_server_tools(server.id)
                logger.warning(
                    "External MCP server initialization/discovery failed",
                    error_type=type(exc).__name__,
                )

        self._initialized = self._shutdown_task is None

    def _server_access(self, server_id: str) -> _ServerAccess:
        """Allocate ownership synchronously on the manager's event loop."""
        if server_id not in self._access:
            self._access[server_id] = _ServerAccess()
        return self._access[server_id]

    async def shutdown(self) -> None:
        """Stop admission immediately and drain independently, even if a waiter cancels."""
        if self._shutdown_task is None:
            self._initialized = False
            self._stopping.set()
            self._virtual_tools.clear()
            self._shutdown_task = asyncio.create_task(self._drain())
        await asyncio.shield(self._shutdown_task)

    async def _drain(self) -> None:
        """Wait for active calls and discovery before disposing each owned adapter."""

        async def drain_server(sid: str) -> None:
            async with self._server_access(sid).operation:
                await self._remove_server_runtime(sid)

        await asyncio.gather(*(drain_server(sid) for sid in set(self._access) | set(self._adapters)))
        # A cancelled reconcile may have detached an adapter and left its close running.
        if self._closing:
            await asyncio.gather(*self._closing)
        self._access = {}
        self._servers.clear()
        self._virtual_tools.clear()
        self._discovery_errors.clear()
        self._telemetry.clear()
        self._circuits.clear()
        self._candidates.clear()

    async def refresh_discovery(self, server_id: str | None = None) -> dict[str, Any]:
        """Refresh one or all servers without holding up unrelated operations."""
        target_ids = [server_id] if server_id else sorted(self._adapters)
        errors: dict[str, str] = {}

        async def refresh(sid: str, adapter: ExternalMCPTransportAdapter | None) -> None:
            if adapter is None:
                errors[sid] = "unknown_server"
                return
            async with self._server_access(sid).operation:
                if self._shutdown_task is not None or self._adapters.get(sid) is not adapter:
                    errors[sid] = "unknown_server"
                    return
                error = await self._refresh_live_server(sid)
                if error:
                    errors[sid] = error

        await asyncio.gather(*(refresh(sid, self._adapters.get(sid)) for sid in target_ids))
        return {
            "refreshed_servers": len(target_ids) - len(errors),
            "total_servers": len(target_ids),
            "virtual_tools": len(self._virtual_tools),
            "errors": errors,
        }

    async def _refresh_live_server(self, sid: str, *, reconnect: bool = False) -> str | None:
        """Refresh a locked adapter. Incomplete catalogs retain the last complete inventory."""
        try:
            if not await self._refresh_server_tools(sid, connect=reconnect):
                return "unknown_server"
            self._discovery_errors.pop(sid, None)
            return None
        except _CircuitOpen:
            return _EXTERNAL_SERVER_CIRCUIT_OPEN
        except Exception as exc:
            self._discovery_errors[sid] = _EXTERNAL_SERVER_DISCOVERY_FAILED
            if not isinstance(exc, IncompleteToolCatalog):
                self._clear_server_tools(sid)
            logger.warning(
                "External MCP server discovery refresh failed for server '{}'",
                sid,
                error_type=type(exc).__name__,
            )
            return _EXTERNAL_SERVER_DISCOVERY_FAILED

    async def reconcile_servers(self, server_id: str | None = None) -> dict[str, Any]:
        """Reconcile a configuration snapshot independently for each server."""
        self._reconcile_sequence += 1
        self._active_reconciles += 1
        try:
            return await self._reconcile_snapshot(server_id, self._reconcile_sequence)
        finally:
            self._active_reconciles -= 1
            # Retain removal markers only while earlier snapshots could still arrive.
            if not self._active_reconciles:
                for sid in self._access.keys() - self._servers.keys():
                    self._access.pop(sid)

    async def _reconcile_snapshot(self, server_id: str | None, sequence: int) -> dict[str, Any]:
        generation = self._access
        if self._startup_lock.locked():
            # Startup owns the initial snapshot and must publish it first.
            async with self._startup_lock:
                generation = self._access
        servers, load_errors = await self._load_configured_server_snapshot()
        if not server_id and generation is self._access:
            # Absence from a full registry also supersedes a pending first addition.
            self._last_full_reconcile = max(sequence, self._last_full_reconcile)
        configured_by_id = {server.id: server for server in servers}
        scope_ids = (
            {server_id}
            if server_id
            else set(configured_by_id) | set(load_errors) | set(self._servers) | set(self._access)
        )
        reconciled = 0
        refreshed = 0
        errors: dict[str, str] = {}

        async def reconcile(sid: str) -> None:
            nonlocal reconciled, refreshed
            if generation is not self._access or self._shutdown_task is not None:
                errors[sid] = "unknown_server"
                return
            access = self._server_access(sid)
            async with access.operation:
                # A slow registry read may finish after a newer reconcile has committed.
                if (
                    generation is not self._access
                    or self._shutdown_task is not None
                    or sequence < max(access.last_reconcile, self._last_full_reconcile)
                ):
                    errors[sid] = "external_server_reconcile_superseded"
                    return
                access.last_reconcile = sequence
                if sid in load_errors:
                    errors[sid] = self._discovery_errors[sid] = load_errors[sid]
                    return

                next_server = configured_by_id.get(sid)
                if next_server is None or not next_server.enabled:
                    self._candidates.pop(sid, None)
                    if sid in self._servers or sid in self._adapters:
                        await self._remove_server_runtime(sid)
                        reconciled += 1
                    elif server_id is not None:
                        errors[sid] = "unknown_server"
                    return

                current = self._servers.get(sid)
                if (
                    current is None
                    or sid not in self._adapters
                    or self._server_fingerprint(current) != self._server_fingerprint(next_server)
                ):
                    try:
                        replaced = await self._replace_server(next_server)
                    except _CircuitOpen:
                        errors[sid] = _EXTERNAL_SERVER_CIRCUIT_OPEN
                        return
                    if not replaced:
                        errors[sid] = _EXTERNAL_SERVER_DISCOVERY_FAILED
                        return
                    reconciled += 1
                else:
                    self._candidates.pop(sid, None)
                    self._servers[sid] = next_server
                    error = await self._refresh_live_server(sid, reconnect=True)
                    if error:
                        errors[sid] = error
                        return
                refreshed += 1

        await asyncio.gather(*(reconcile(sid) for sid in sorted(scope_ids)))
        return {
            "server_id": server_id,
            "reconciled_servers": reconciled,
            "refreshed_servers": refreshed,
            "total_servers": len(scope_ids),
            "virtual_tools": len(self._virtual_tools),
            "errors": errors,
        }

    async def _replace_server(self, server: ExternalMCPServerConfig) -> bool:
        """Discover a candidate completely before publishing its adapter and tools together."""
        sid = server.id
        candidate: ExternalMCPTransportAdapter | None = None
        breaker = self._admit(server, candidate=True)
        try:
            candidate = build_transport_adapter(server)
            with _record_outcome(breaker):
                tools = await self._load_tools(server, candidate, connect=True)
        except asyncio.CancelledError:
            if sid not in self._servers:
                self._candidates.pop(sid, None)
            if candidate is not None:
                await self._dispose_adapter(sid, candidate)
            raise
        except Exception as exc:
            self._get_telemetry(sid)
            self._discovery_errors[sid] = _EXTERNAL_SERVER_DISCOVERY_FAILED
            if sid not in self._servers:
                self._servers[sid] = server
                self._clear_server_tools(sid)
            if candidate is not None:
                await self._dispose_adapter(sid, candidate)
            logger.warning(
                "External MCP adapter replacement failed during reconcile for server '{}'",
                sid,
                error_type=type(exc).__name__,
            )
            return False

        if self._shutdown_task is not None:
            await self._dispose_adapter(sid, candidate)
            return False

        old = self._adapters.get(sid)
        self._servers[sid] = server
        self._adapters[sid] = candidate
        self._circuits[sid] = self._candidates.pop(sid)
        self._clear_server_tools(sid)
        self._virtual_tools.update(tools)
        self._discovery_errors.pop(sid, None)
        if old is not None:
            await self._dispose_adapter(sid, old, published=True)
        return True

    async def list_servers(self) -> list[dict[str, Any]]:
        """Return summarized status for configured external servers."""

        rows: list[dict[str, Any]] = []
        for server_id in sorted(self._servers):
            if self._shutdown_task is not None:
                return []
            # Probes may overlap calls and replacement discovery. Retry a probe
            # displaced by a swap before reporting status or recording an error.
            async with self._server_access(server_id).health:
                while True:
                    adapter = self._adapters.get(server_id)
                    if adapter is None or self._shutdown_task is not None:
                        checks = {"configured": True, "connected": False}
                        break
                    try:
                        checks = await adapter.health_check()
                    except Exception:
                        if self._adapters.get(server_id) is not adapter:
                            continue
                        self._discovery_errors[server_id] = _EXTERNAL_SERVER_HEALTH_CHECK_FAILED
                        checks = {"configured": True, "connected": False, "error": True}
                    if self._adapters.get(server_id) is adapter:
                        break
            server = self._servers.get(server_id)
            if server is None:
                continue
            connected = bool(checks.get("connected"))
            discovery_ok = server_id not in self._discovery_errors
            telemetry = self._snapshot_telemetry(server.id)
            if telemetry["circuit_state"] == "open":
                status = "unhealthy"
            elif connected and discovery_ok:
                status = "degraded" if telemetry["circuit_state"] == "half_open" else "healthy"
            elif connected or discovery_ok:
                status = "degraded"
            else:
                status = "unhealthy"

            rows.append(
                {
                    "id": server.id,
                    "name": server.name,
                    "transport": server.transport.value,
                    "tool_count": self._count_tools_for_server(server.id),
                    "status": status,
                    "discovery_ok": discovery_ok,
                    "checks": checks,
                    "last_error": self._discovery_errors.get(server.id),
                    "telemetry": telemetry,
                }
            )
        return rows if self._shutdown_task is None else []

    def list_virtual_tools(self) -> list[VirtualExternalTool]:
        """Return all currently discovered virtual tools."""

        return [self._virtual_tools[name].copy() for name in sorted(self._virtual_tools)]

    def get_virtual_tool_write_flag(self, virtual_tool_name: str) -> bool | None:
        """Return a virtual tool's write flag without copying catalog entries."""

        virtual_tool = self._virtual_tools.get(virtual_tool_name)
        if virtual_tool is None:
            return None
        return bool(virtual_tool.is_write)

    async def execute_virtual_tool(
        self,
        virtual_tool_name: str,
        arguments: dict[str, Any],
        context: Any | None = None,
    ) -> dict[str, Any]:
        """Route a namespaced virtual tool execution to its external adapter."""

        tool = self._virtual_tools.get(virtual_tool_name)
        if tool is None:
            raise ValueError(f"Unknown external virtual tool '{virtual_tool_name}'")
        adapter = self._adapters.get(tool.server_id)
        async with self._server_access(tool.server_id).operation:
            if self._shutdown_task is not None or self._adapters.get(tool.server_id) is not adapter:
                raise ValueError(f"Unknown external virtual tool '{virtual_tool_name}'")
            return await self._execute_virtual_tool_unlocked(
                virtual_tool_name=virtual_tool_name,
                arguments=arguments,
                context=context,
            )

    async def _execute_virtual_tool_unlocked(
        self,
        virtual_tool_name: str,
        arguments: dict[str, Any],
        context: Any | None = None,
    ) -> dict[str, Any]:
        virtual_tool = self._virtual_tools.get(virtual_tool_name)
        if virtual_tool is None:
            raise ValueError(f"Unknown external virtual tool '{virtual_tool_name}'")

        server_id = virtual_tool.server_id
        upstream_tool_name = virtual_tool.upstream_tool_name
        adapter = self._adapters.get(server_id)
        if adapter is None:
            raise ValueError(f"Unknown external server '{server_id}'")

        # Cached discovery is inventory; only current configuration authorizes a call.
        try:
            servers, load_errors = await self._load_configured_server_snapshot()
            server_cfg = next(
                (server for server in servers if server.id == server_id and server.enabled),
                None,
            )
            bound_config = self._server_fingerprint(self._servers[server_id])
            current_config = self._server_fingerprint(server_cfg) if server_cfg is not None else None
        except Exception as exc:
            logger.warning(
                "External MCP execution configuration unavailable for server '{}'",
                server_id,
                error_type=type(exc).__name__,
            )
            raise PermissionError("Current external server configuration is unavailable") from exc

        if server_id in load_errors or server_cfg is None:
            raise PermissionError("Current external server configuration is unavailable")
        for key in ("name", "enabled", "policy"):
            bound_config.pop(key, None)
            current_config.pop(key, None)
        if bound_config != current_config:
            raise PermissionError("Current external server configuration requires reconciliation")

        if not server_cfg.policy.allows_tool(upstream_tool_name):
            self._mark_policy_denial(
                server_id,
                (f"External tool '{upstream_tool_name}' is blocked by local policy for server '{server_id}'"),
            )
            raise PermissionError(
                f"External tool '{upstream_tool_name}' is blocked by local policy for server '{server_id}'"
            )

        call_args = dict(arguments or {})
        if virtual_tool.is_write:
            if not server_cfg.policy.allow_writes:
                self._mark_policy_denial(
                    server_id,
                    (
                        f"External write tool '{upstream_tool_name}' is disabled by local policy "
                        f"for server '{server_id}'"
                    ),
                )
                raise PermissionError(
                    f"External write tool '{upstream_tool_name}' is disabled by local policy for server '{server_id}'"
                )
            if server_cfg.policy.require_write_confirmation and not bool(call_args.get("__confirm_write")):
                self._mark_policy_denial(
                    server_id,
                    "Write confirmation required. Re-run with '__confirm_write': true.",
                )
                raise PermissionError("Write confirmation required. Re-run with '__confirm_write': true.")
            call_args.pop("__confirm_write", None)

        breaker = self._admit(self._servers[server_id])
        runtime_auth = await self._resolve_runtime_auth(
            server_id=server_id,
            upstream_tool_name=upstream_tool_name,
            call_args=call_args,
            context=context,
        )
        # Once sent, even a timed-out tool invocation may have taken effect.
        with _record_outcome(breaker):
            result = await self._call_external_tool(
                server_id=server_id,
                adapter=adapter,
                upstream_tool_name=upstream_tool_name,
                call_args=call_args,
                context=context,
                runtime_auth=runtime_auth,
            )
        metadata = dict(result.metadata or {})
        return {
            "content": result.content,
            "is_error": result.is_error,
            "server_id": server_id,
            "upstream_tool": upstream_tool_name,
            "metadata": metadata,
        }

    @staticmethod
    def parse_virtual_tool_name(virtual_tool_name: str) -> tuple[str, str]:
        """Parse `ext.<server_id>.<tool_name>` into `(server_id, tool_name)` parts."""

        if not virtual_tool_name.startswith("ext."):
            raise ValueError("External tool names must start with 'ext.'")

        parts = virtual_tool_name.split(".", 2)
        if len(parts) != 3 or not parts[1] or not parts[2]:
            raise ValueError("External tool name must match 'ext.<server_id>.<tool_name>'")

        return parts[1], parts[2]

    async def _load_tools(
        self,
        server: ExternalMCPServerConfig,
        adapter: ExternalMCPTransportAdapter,
        *,
        connect: bool,
    ) -> dict[str, VirtualExternalTool]:
        """Retry each safe stage independently without publishing a partial catalog."""
        if connect:
            await _retry_safe(
                server,
                lambda: self._connect_adapter(server.id, adapter),
                stopping=self._stopping,
            )
            if self._shutdown_task is not None or self._stopping.is_set():
                return {}
        return await _retry_safe(
            server,
            lambda: self._discover_server_tools(server_id=server.id, server_cfg=server, adapter=adapter),
            stopping=self._stopping,
        )

    async def _refresh_server_tools(self, server_id: str, *, connect: bool = False) -> bool:
        """Refresh discovery cache for a single server."""

        server = self._servers[server_id]
        with _record_outcome(self._admit(server)):
            server_tools = await self._load_tools(server, self._adapters[server_id], connect=connect)

        if self._shutdown_task is not None:
            return False
        # Replace only this server's tools while preserving other caches.
        self._clear_server_tools(server_id)
        self._virtual_tools.update(server_tools)
        return True

    async def _discover_server_tools(
        self,
        *,
        server_id: str,
        server_cfg: ExternalMCPServerConfig,
        adapter: ExternalMCPTransportAdapter,
    ) -> dict[str, VirtualExternalTool]:
        """List and normalize tools for a server without mutating the live tool cache."""

        telemetry = self._get_telemetry(server_id)
        telemetry.discovery_attempts += 1
        started_at = time.perf_counter()
        try:
            tools = await adapter.list_tools()

            server_tools: dict[str, VirtualExternalTool] = {}

            for tool in tools:
                if not server_cfg.policy.allows_tool(tool.name):
                    continue
                virtual_name = self._virtual_tool_name(server_id, tool.name)
                tool_metadata = dict(tool.metadata or {})
                server_tools[virtual_name] = VirtualExternalTool(
                    virtual_name=virtual_name,
                    server_id=server_id,
                    upstream_tool_name=tool.name,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    metadata=tool_metadata,
                    is_write=self._is_write_tool(tool.name, tool_metadata),
                )

            telemetry.discovery_successes += 1
            telemetry.last_discovered_tool_count = len(server_tools)
            return server_tools
        except Exception:
            telemetry.discovery_failures += 1
            telemetry.last_error = _EXTERNAL_SERVER_DISCOVERY_FAILED
            raise
        finally:
            latency_ms = self._elapsed_ms(started_at)
            telemetry.last_discovery_latency_ms = latency_ms
            telemetry.total_discovery_latency_ms += latency_ms

    async def _load_configured_servers(self) -> list[ExternalMCPServerConfig]:
        if self._server_loader is not None:
            loaded = self._server_loader()
            return list(await loaded if inspect.isawaitable(loaded) else loaded)
        cfg = load_external_server_registry(self.config_path)
        return list(cfg.servers)

    async def _load_configured_server_snapshot(
        self,
    ) -> tuple[list[ExternalMCPServerConfig], dict[str, str]]:
        try:
            return await self._load_configured_servers(), {}
        except ExternalServerRegistryPartialLoadError as exc:
            return list(exc.servers), dict(exc.errors)

    async def _remove_server_runtime(self, server_id: str) -> None:
        adapter = self._adapters.pop(server_id, None)
        self._servers.pop(server_id, None)
        self._clear_server_tools(server_id)
        self._discovery_errors.pop(server_id, None)
        self._telemetry.pop(server_id, None)
        self._circuits.pop(server_id, None)
        self._candidates.pop(server_id, None)
        if adapter is not None:
            await self._dispose_adapter(server_id, adapter, published=True)

    async def _dispose_adapter(
        self, server_id: str, adapter: ExternalMCPTransportAdapter, *, published: bool = False
    ) -> None:
        """Keep a detached transport owned through cancellation and shutdown."""

        health = self._server_access(server_id).health if published else None

        async def retire() -> None:
            if health is not None:
                # After detachment no new probe can select this adapter.
                async with health:
                    await self._close_adapter(server_id, adapter)
            else:
                await self._close_adapter(server_id, adapter)

        task = asyncio.create_task(retire())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
        await asyncio.shield(task)

    async def _close_adapter(self, server_id: str, adapter: ExternalMCPTransportAdapter) -> None:
        try:
            await adapter.close()
        except Exception as exc:
            logger.warning(
                "External MCP adapter close failed for {}; error_type={}",
                server_id,
                type(exc).__name__,
            )

    @staticmethod
    def _server_fingerprint(server: ExternalMCPServerConfig) -> dict[str, Any]:
        if hasattr(server, "model_dump"):
            return server.model_dump(mode="json")  # type: ignore[attr-defined]
        return server.dict()

    @staticmethod
    def _virtual_tool_name(server_id: str, tool_name: str) -> str:
        return f"ext.{server_id}.{tool_name}"

    def _clear_server_tools(self, server_id: str) -> None:
        self._virtual_tools = {name: tool for name, tool in self._virtual_tools.items() if tool.server_id != server_id}

    def _count_tools_for_server(self, server_id: str) -> int:
        return sum(1 for tool in self._virtual_tools.values() if tool.server_id == server_id)

    def _get_telemetry(self, server_id: str) -> ExternalServerTelemetry:
        telemetry = self._telemetry.get(server_id)
        if telemetry is None:
            telemetry = ExternalServerTelemetry()
            self._telemetry[server_id] = telemetry
        return telemetry

    def _snapshot_telemetry(self, server_id: str) -> dict[str, Any]:
        snapshot = self._get_telemetry(server_id).snapshot()
        entry = self._circuits.get(server_id) or self._candidates.get(server_id)
        snapshot["circuit_state"] = entry[1].state.name.lower() if entry else "closed"
        return snapshot

    async def _connect_adapter(self, server_id: str, adapter: ExternalMCPTransportAdapter) -> None:
        telemetry = self._get_telemetry(server_id)
        telemetry.connect_attempts += 1
        started_at = time.perf_counter()
        try:
            await adapter.connect()
            telemetry.connect_successes += 1
        except Exception:
            telemetry.connect_failures += 1
            telemetry.last_error = _EXTERNAL_SERVER_CONNECT_FAILED
            raise
        finally:
            latency_ms = self._elapsed_ms(started_at)
            telemetry.last_connect_latency_ms = latency_ms
            telemetry.total_connect_latency_ms += latency_ms

    async def _call_external_tool(
        self,
        *,
        server_id: str,
        adapter: ExternalMCPTransportAdapter,
        upstream_tool_name: str,
        call_args: dict[str, Any],
        context: Any | None,
        runtime_auth: BrokeredExternalCredential | None,
    ) -> ExternalToolCallResult:
        telemetry = self._get_telemetry(server_id)
        telemetry.call_attempts += 1
        started_at = time.perf_counter()
        try:
            call_kwargs: dict[str, Any] = {"context": context}
            supports_runtime_auth = adapter_supports_runtime_auth(adapter)
            if supports_runtime_auth:
                call_kwargs["runtime_auth"] = runtime_auth
            result = await adapter.call_tool(
                upstream_tool_name,
                call_args,
                **call_kwargs,
            )
            if runtime_auth is not None and supports_runtime_auth:
                metadata = dict(result.metadata or {})
                metadata.update(self._public_runtime_auth_metadata(runtime_auth))
                metadata["credential_injection"] = self._summarize_runtime_auth(runtime_auth)
                result.metadata = metadata
            telemetry.call_successes += 1
            if result.is_error:
                telemetry.call_upstream_errors += 1
                error_text = self._extract_error_text(result)
                if error_text:
                    telemetry.last_error = error_text
            return result
        except TimeoutError:
            telemetry.call_failures += 1
            telemetry.call_timeouts += 1
            telemetry.last_error = _EXTERNAL_SERVER_CALL_TIMEOUT
            raise
        except Exception:
            telemetry.call_failures += 1
            telemetry.last_error = _EXTERNAL_SERVER_CALL_FAILED
            raise
        finally:
            latency_ms = self._elapsed_ms(started_at)
            telemetry.last_call_latency_ms = latency_ms
            telemetry.total_call_latency_ms += latency_ms

    def _mark_policy_denial(self, server_id: str, message: str) -> None:
        telemetry = self._get_telemetry(server_id)
        telemetry.policy_denials += 1
        telemetry.last_error = message

    @staticmethod
    def _public_runtime_auth_metadata(
        runtime_auth: BrokeredExternalCredential,
    ) -> dict[str, Any]:
        metadata = runtime_auth.metadata or {}
        if not isinstance(metadata, dict):
            return {}
        public: dict[str, Any] = {}
        for key in ("credential_mode", "credential_source"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                public[key] = value
        return public

    @staticmethod
    def _extract_error_text(result: ExternalToolCallResult) -> str | None:
        content = result.content
        if isinstance(content, str):
            text = content.strip()
            return text or None
        if isinstance(content, dict):
            text = content.get("text")
            if isinstance(text, str):
                stripped = text.strip()
                if stripped:
                    return stripped
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    stripped = text.strip()
                    if stripped:
                        return stripped
        return None

    async def _resolve_runtime_auth(
        self,
        *,
        server_id: str,
        upstream_tool_name: str,
        call_args: dict[str, Any],
        context: Any | None,
    ) -> BrokeredExternalCredential | None:
        if self._credential_broker is None:
            return None
        broker_result = self._credential_broker(
            server_id=server_id,
            tool_name=upstream_tool_name,
            arguments=dict(call_args or {}),
            context=context,
        )
        resolved = await broker_result if inspect.isawaitable(broker_result) else broker_result
        if resolved is None:
            return None
        if isinstance(resolved, BrokeredExternalCredential):
            return resolved
        if isinstance(resolved, dict):
            return BrokeredExternalCredential(
                headers=dict(resolved.get("headers") or {}),
                env=dict(resolved.get("env") or {}),
                metadata=dict(resolved.get("metadata") or {}),
            )
        raise TypeError("credential broker must return BrokeredExternalCredential, dict, or None")

    @staticmethod
    def _summarize_runtime_auth(runtime_auth: BrokeredExternalCredential) -> dict[str, Any]:
        return {
            "headers": sorted(str(name) for name in (runtime_auth.headers or {})),
            "env": sorted(str(name) for name in (runtime_auth.env or {})),
        }

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((time.perf_counter() - started_at) * 1000.0, 3)

    @staticmethod
    def _is_write_tool(tool_name: str, metadata: dict[str, Any]) -> bool:
        """Best-effort write classification for external tools."""

        annotations = metadata.get("annotations")
        if isinstance(annotations, dict):
            read_only_hint = annotations.get("readOnlyHint")
            if isinstance(read_only_hint, bool):
                return not read_only_hint

        for key in ("read_only", "readOnly", "is_read_only"):
            value = metadata.get(key)
            if isinstance(value, bool):
                return not value

        category = str(metadata.get("category") or "").strip().lower()
        if category in {"read", "discovery", "search"}:
            return False
        if category in {"ingestion", "management", "write", "mutation", "admin"}:
            return True

        lowered = str(tool_name).lower()
        tokens = [token for token in re.split(r"[^a-z0-9]+", lowered) if token]
        write_tokens = {
            "create",
            "update",
            "delete",
            "remove",
            "write",
            "set",
            "insert",
            "upsert",
            "patch",
            "put",
            "post",
            "ingest",
            "import",
            "exec",
            "execute",
            "run",
        }
        return any(token in write_tokens for token in tokens)


__all__ = ["ExternalServerManager", "VirtualExternalTool"]
