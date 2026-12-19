"""Registry-backed non-spawning external federation manager."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from mcp_unified.federation.tool_discovery import IncompleteToolCatalog
from mcp_unified.storage.models import AuditEvent, ExternalServerDefinition

from . import grant_policy
from .models import (
    ExternalToolCallResult,
    FederatedToolResult,
    FederationPolicyDenied,
    VirtualExternalTool,
)
from .transports import ExternalFederationTransport


class ExternalFederationManager:
    """Standalone external federation shell with no process-spawning transports."""

    def __init__(
        self,
        *,
        registry_store: Any,
        transport_factory: Callable[[ExternalServerDefinition], ExternalFederationTransport],
        audit_store: Any | None = None,
    ) -> None:
        self._registry_store = registry_store
        self._transport_factory = transport_factory
        self._audit_store = audit_store
        self._servers: dict[str, ExternalServerDefinition] = {}
        self._transports: dict[str, ExternalFederationTransport] = {}
        self._virtual_tools: dict[str, VirtualExternalTool] = {}
        self._last_errors: dict[str, str | None] = {}
        self._last_lifecycle_errors: list[dict[str, Any]] = []
        self._started = False
        self._lock = asyncio.Lock()

    @property
    def started(self) -> bool:
        """Return whether the manager has an active logical lifecycle."""
        return self._started

    @property
    def last_lifecycle_errors(self) -> list[dict[str, Any]]:
        """Return cleanup or lifecycle errors captured during best-effort operations."""
        return deepcopy(self._last_lifecycle_errors)

    async def start(self) -> None:
        """Load enabled registry definitions and connect fake transports."""
        async with self._lock:
            await self._stop_unlocked()
            servers = await self._load_enabled_servers()
            current_server: ExternalServerDefinition | None = None
            try:
                for server in servers:
                    current_server = server
                    transport = self._transport_factory(server)
                    self._servers[server.id] = server
                    self._transports[server.id] = transport
                    self._last_errors[server.id] = None
                    await transport.connect()
                    await self._audit(
                        "external_server.lifecycle",
                        payload={
                            "reason_code": "started",
                            "server_id": server.id,
                            "transport": server.transport,
                            "spawns_process": False,
                        },
                        target_type="external_server",
                        target_id=server.id,
                    )
                    await self._refresh_server_tools_unlocked(server.id)
            except asyncio.CancelledError:
                await asyncio.shield(self._stop_unlocked())
                raise
            except Exception as exc:  # noqa: BLE001 - adapters may raise arbitrary lifecycle errors.
                if current_server is not None:
                    self._last_errors[current_server.id] = self._exception_summary(exc)
                    await self._audit_best_effort(
                        "external_server.lifecycle",
                        payload={
                            "reason_code": "start_failed",
                            "server_id": current_server.id,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        },
                        target_type="external_server",
                        target_id=current_server.id,
                    )
                await self._stop_unlocked()
                raise
            else:
                self._started = True

    async def stop(self) -> None:
        """Close active fake transports and clear runtime state."""
        async with self._lock:
            await self._stop_unlocked()

    async def refresh(self, server_id: str | None = None) -> dict[str, Any]:
        """Refresh virtual tool metadata for one server or all loaded servers."""
        async with self._lock:
            target_ids = [server_id] if server_id else sorted(self._servers)
            refreshed = 0
            errors: dict[str, str] = {}
            for target_id in target_ids:
                if target_id not in self._servers:
                    errors[target_id] = "unknown_server"
                    continue
                try:
                    await self._refresh_server_tools_unlocked(target_id)
                    refreshed += 1
                except Exception as exc:  # noqa: BLE001 - adapters may raise arbitrary discovery errors.
                    errors[target_id] = "external_server_discovery_failed"
                    self._last_errors[target_id] = self._exception_summary(exc)
                    if not isinstance(exc, IncompleteToolCatalog):
                        self._clear_server_tools(target_id)
                    audit_error = await self._audit_best_effort(
                        "external_server.discovery",
                        payload={
                            "reason_code": "external_server_discovery_failed",
                            "server_id": target_id,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        },
                        target_type="external_server",
                        target_id=target_id,
                    )
                    if audit_error is not None:
                        self._last_lifecycle_errors.append(audit_error)
            return {
                "refreshed_servers": refreshed,
                "total_servers": len(target_ids),
                "virtual_tools": len(self._virtual_tools),
                "errors": errors,
            }

    async def list_servers(self) -> list[dict[str, Any]]:
        """Return summarized health for loaded external server definitions."""
        async with self._lock:
            snapshots = [
                (
                    server_id,
                    server.model_copy(deep=True),
                    self._transports.get(server_id),
                    self._last_errors.get(server_id),
                    self._count_tools_for_server(server_id),
                )
                for server_id, server in sorted(self._servers.items())
            ]

        rows: list[dict[str, Any]] = []
        for _server_id, server, transport, last_error, tool_count in snapshots:
            checks = {"configured": True, "connected": False, "spawns_process": False}
            if transport is not None:
                checks = await transport.health_check()
            connected = bool(checks.get("connected"))
            status = self._server_status(connected=connected, last_error=last_error)
            rows.append(
                {
                    "id": server.id,
                    "name": server.name,
                    "transport": server.transport,
                    "tool_count": tool_count,
                    "status": status,
                    "checks": dict(checks),
                    "last_error": last_error,
                }
            )
        return rows

    async def list_virtual_tools(self) -> list[VirtualExternalTool]:
        """Return discovered virtual tools sorted by namespaced tool name."""
        async with self._lock:
            return [
                deepcopy(self._virtual_tools[name])
                for name in sorted(self._virtual_tools)
            ]

    async def execute_virtual_tool(
        self,
        virtual_tool_name: str,
        arguments: dict[str, Any] | None,
        *,
        effective_policy: Any,
        actor_id: str | None = None,
        context: Any = None,
    ) -> FederatedToolResult:
        """Execute a virtual external tool after effective-policy checks pass."""
        async with self._lock:
            virtual_tool = self._virtual_tools.get(virtual_tool_name)
            if virtual_tool is None:
                raise ValueError(f"Unknown external virtual tool '{virtual_tool_name}'")

            server = self._servers.get(virtual_tool.server_id)
            if server is None:
                raise ValueError(f"External server '{virtual_tool.server_id}' is unavailable")
            profile_id = self._policy_profile_id(effective_policy)
            deny_reason = self._deny_reason(
                server=server,
                virtual_tool=virtual_tool,
                effective_policy=effective_policy,
            )
            if deny_reason is not None:
                await self._audit_execution(
                    event_type="external_tool.denied",
                    reason_code=deny_reason,
                    virtual_tool=virtual_tool,
                    actor_id=actor_id,
                    profile_id=profile_id,
                )
                raise FederationPolicyDenied(
                    deny_reason,
                    f"External tool '{virtual_tool_name}' denied: {deny_reason}",
                    payload={
                        "reason_code": deny_reason,
                        "server_id": virtual_tool.server_id,
                        "virtual_tool_name": virtual_tool_name,
                    },
                )

            transport = self._transports.get(virtual_tool.server_id)
            if transport is None:
                raise ValueError(f"External server '{virtual_tool.server_id}' is unavailable")
            result = await transport.call_tool(
                virtual_tool.upstream_tool_name,
                deepcopy(arguments or {}),
                context=context,
            )
            await self._audit_execution(
                event_type="external_tool.allowed",
                reason_code="allowed",
                virtual_tool=virtual_tool,
                actor_id=actor_id,
                profile_id=profile_id,
            )
            return self._federated_result(virtual_tool, result)

    async def _load_enabled_servers(self) -> list[ExternalServerDefinition]:
        if hasattr(self._registry_store, "list_server_definitions"):
            rows = await self._registry_store.list_server_definitions(enabled=True)
        else:
            rows = await self._registry_store.list_servers()
        servers: list[ExternalServerDefinition] = []
        for row in rows:
            server = self._coerce_server_definition(row)
            if server.enabled:
                servers.append(server)
        return servers

    @staticmethod
    def _coerce_server_definition(row: Any) -> ExternalServerDefinition:
        if isinstance(row, ExternalServerDefinition):
            return row.model_copy(deep=True)
        if isinstance(row, dict):
            return ExternalServerDefinition(**deepcopy(row))
        raise TypeError("external registry rows must be ExternalServerDefinition or dict")

    async def _stop_unlocked(self) -> None:
        errors: list[dict[str, Any]] = []
        try:
            for server_id, transport in list(self._transports.items()):
                close_error: dict[str, Any] | None = None
                try:
                    await transport.close()
                except Exception as exc:  # noqa: BLE001 - shutdown must continue across adapter failures.
                    close_error = self._lifecycle_error(
                        server_id=server_id,
                        operation="close",
                        exc=exc,
                    )
                    errors.append(close_error)

                payload: dict[str, Any] = {
                    "reason_code": "stopped",
                    "server_id": server_id,
                    "spawns_process": False,
                }
                if close_error is not None:
                    payload["close_error"] = close_error
                audit_error = await self._audit_best_effort(
                    "external_server.lifecycle",
                    payload=payload,
                    target_type="external_server",
                    target_id=server_id,
                )
                if audit_error is not None:
                    errors.append(audit_error)
        finally:
            self._servers = {}
            self._transports = {}
            self._virtual_tools = {}
            self._last_errors = {}
            self._started = False
            self._last_lifecycle_errors = errors

        if errors:
            audit_error = await self._audit_best_effort(
                "external_server.lifecycle_error",
                payload={
                    "reason_code": "stop_errors",
                    "errors": deepcopy(errors),
                },
            )
            if audit_error is not None:
                self._last_lifecycle_errors.append(audit_error)

    async def _refresh_server_tools_unlocked(self, server_id: str) -> None:
        transport = self._transports[server_id]
        tools = await transport.list_tools()
        self._clear_server_tools(server_id)
        for tool in tools:
            virtual_name = self._virtual_tool_name(server_id, tool.name)
            metadata = deepcopy(tool.metadata or {})
            metadata.setdefault("external_server_id", server_id)
            metadata.setdefault("upstream_tool_name", tool.name)
            self._virtual_tools[virtual_name] = VirtualExternalTool(
                virtual_name=virtual_name,
                server_id=server_id,
                upstream_tool_name=tool.name,
                description=tool.description,
                input_schema=deepcopy(tool.input_schema),
                metadata=metadata,
                is_write=grant_policy.is_write_tool(tool.name, metadata),
            )
        self._last_errors[server_id] = None
        await self._audit(
            "external_server.discovery",
            payload={
                "reason_code": "discovered",
                "server_id": server_id,
                "tool_count": len(tools),
            },
            target_type="external_server",
            target_id=server_id,
        )

    def _deny_reason(
        self,
        *,
        server: ExternalServerDefinition,
        virtual_tool: VirtualExternalTool,
        effective_policy: Any,
    ) -> str | None:
        if grant_policy.tool_matches_any(
            virtual_tool,
            self._policy_list(effective_policy, "denied_tools"),
        ):
            return "tool_denied"
        if not grant_policy.has_server_grant(
            self._policy_dicts(effective_policy, "external_server_grants"), virtual_tool
        ):
            return "external_server_not_granted"
        allowed_tools = self._policy_list(effective_policy, "allowed_tools")
        if allowed_tools and not grant_policy.tool_matches_any(virtual_tool, allowed_tools):
            return "tool_not_allowed"
        if grant_policy.missing_credential_slots(
            server=server,
            grants=self._policy_dicts(effective_policy, "credential_grants"),
        ):
            return "required_credential_grant_missing"
        return None

    @staticmethod
    def _policy_list(effective_policy: Any, field_name: str) -> list[str]:
        values = ExternalFederationManager._policy_value(effective_policy, field_name, [])
        if isinstance(values, str):
            return [values]
        if isinstance(values, Iterable) and not isinstance(values, (bytes, dict)):
            return [str(value) for value in values if str(value).strip()]
        return []

    @staticmethod
    def _policy_dicts(effective_policy: Any, field_name: str) -> list[dict[str, Any]]:
        values = ExternalFederationManager._policy_value(effective_policy, field_name, [])
        if isinstance(values, dict):
            return [deepcopy(values)]
        if not isinstance(values, Iterable) or isinstance(values, (str, bytes)):
            return []
        return [
            deepcopy(value)
            for value in values
            if isinstance(value, dict)
        ]

    @staticmethod
    def _policy_profile_id(effective_policy: Any) -> str | None:
        value = ExternalFederationManager._policy_value(effective_policy, "profile_id", None)
        return str(value) if value is not None else None

    @staticmethod
    def _policy_value(effective_policy: Any, field_name: str, default: Any) -> Any:
        if isinstance(effective_policy, dict):
            return effective_policy.get(field_name, default)
        return getattr(effective_policy, field_name, default)

    async def _audit_execution(
        self,
        *,
        event_type: str,
        reason_code: str,
        virtual_tool: VirtualExternalTool,
        actor_id: str | None,
        profile_id: str | None,
    ) -> None:
        await self._audit(
            event_type,
            actor_id=actor_id,
            profile_id=profile_id,
            target_type="external_tool",
            target_id=virtual_tool.virtual_name,
            payload={
                "reason_code": reason_code,
                "server_id": virtual_tool.server_id,
                "virtual_tool_name": virtual_tool.virtual_name,
                "upstream_tool_name": virtual_tool.upstream_tool_name,
            },
        )

    async def _audit(
        self,
        event_type: str,
        *,
        payload: dict[str, Any],
        actor_id: str | None = None,
        profile_id: str | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
    ) -> None:
        if self._audit_store is None:
            return
        event = AuditEvent(
            id=f"mcp-fed-{uuid4().hex}",
            event_type=event_type,
            actor_id=actor_id,
            profile_id=profile_id,
            target_type=target_type,
            target_id=target_id,
            payload=deepcopy(payload),
            created_at=datetime.now(timezone.utc),
        )
        await self._audit_store.append_event(event)

    async def _audit_best_effort(
        self,
        event_type: str,
        *,
        payload: dict[str, Any],
        actor_id: str | None = None,
        profile_id: str | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            await self._audit(
                event_type,
                payload=payload,
                actor_id=actor_id,
                profile_id=profile_id,
                target_type=target_type,
                target_id=target_id,
            )
        except Exception as exc:  # noqa: BLE001 - audit failures must not block cleanup.
            return self._lifecycle_error(
                server_id=target_id,
                operation="audit",
                exc=exc,
            )
        return None

    @staticmethod
    def _server_status(*, connected: bool, last_error: str | None) -> str:
        if connected and last_error is None:
            return "healthy"
        if connected or last_error is None:
            return "degraded"
        return "unhealthy"

    @staticmethod
    def _exception_summary(exc: BaseException) -> str:
        message = str(exc).strip()
        error_type = type(exc).__name__
        return f"{error_type}: {message}" if message else error_type

    @staticmethod
    def _lifecycle_error(
        *,
        server_id: str | None,
        operation: str,
        exc: BaseException,
    ) -> dict[str, Any]:
        return {
            "server_id": server_id,
            "operation": operation,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }

    @staticmethod
    def _virtual_tool_name(server_id: str, tool_name: str) -> str:
        return f"ext.{server_id}.{tool_name}"

    def _clear_server_tools(self, server_id: str) -> None:
        self._virtual_tools = {
            name: tool
            for name, tool in self._virtual_tools.items()
            if tool.server_id != server_id
        }

    def _count_tools_for_server(self, server_id: str) -> int:
        return sum(1 for tool in self._virtual_tools.values() if tool.server_id == server_id)

    @staticmethod
    def _federated_result(
        virtual_tool: VirtualExternalTool,
        result: ExternalToolCallResult,
    ) -> FederatedToolResult:
        return FederatedToolResult(
            content=deepcopy(result.content),
            is_error=result.is_error,
            metadata=deepcopy(result.metadata),
            server_id=virtual_tool.server_id,
            upstream_tool_name=virtual_tool.upstream_tool_name,
            virtual_tool_name=virtual_tool.virtual_name,
        )
