from __future__ import annotations

import asyncio
import json
import sqlite3
from builtins import anext
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from weakref import WeakSet

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import pytest
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management
from tldw_Server_API.app.core.Audit.unified_audit_service import (
    AuditContext,
    AuditEvent,
    AuditEventType,
    UnifiedAuditService,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.exceptions import BadRequestError, ResourceNotFoundError
from tldw_Server_API.app.services import mcp_hub_service


class _NeverDisconnectedRequest:
    async def is_disconnected(self) -> bool:
        return False


def _make_principal(
    *,
    roles: list[str] | None = None,
    permissions: list[str] | None = None,
    team_ids: list[int] | None = None,
    org_ids: list[int] | None = None,
) -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        subject="1",
        token_type="access",
        jti=None,
        roles=roles or [],
        permissions=permissions or [],
        is_admin=False,
        org_ids=org_ids or [],
        team_ids=team_ids or [],
    )


class _FakeService:
    async def refresh_external_server_discovery(self, server_id, executor):
        return await executor(server_id)

    async def list_acp_profiles(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def get_permission_profile(self, profile_id: int) -> dict[str, Any] | None:
        return {
            "id": profile_id,
            "name": "Docs Profile",
            "owner_scope_type": "global",
            "owner_scope_id": None,
            "mode": "custom",
            "policy_document": {"capabilities": ["network.external"]},
            "is_active": True,
        }

    async def get_policy_assignment(self, assignment_id: int) -> dict[str, Any] | None:
        return {
            "id": assignment_id,
            "target_type": "persona",
            "target_id": "researcher",
            "owner_scope_type": "global",
            "owner_scope_id": None,
            "profile_id": 7,
            "inline_policy_document": {"capabilities": ["network.external"]},
            "approval_policy_id": None,
            "is_active": True,
        }

    async def list_external_servers(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "docs",
                "name": "Docs",
                "enabled": True,
                "owner_scope_type": "global",
                "owner_scope_id": None,
                "transport": "websocket",
                "config": {"url": "wss://docs.example/ws"},
                "secret_configured": True,
                "key_hint": "cdef",
                "server_source": "managed",
                "legacy_source_ref": None,
                "superseded_by_server_id": None,
                "binding_count": 2,
                "runtime_executable": True,
                "auth_template_present": True,
                "auth_template_valid": True,
                "auth_template_blocked_reason": None,
                "credential_slots": [
                    {
                        "server_id": "docs",
                        "slot_name": "token_readonly",
                        "display_name": "Read-only token",
                        "secret_kind": "bearer_token",
                        "privilege_class": "read",
                        "is_required": True,
                        "secret_configured": True,
                    }
                ],
                "created_by": 1,
                "updated_by": 1,
                "created_at": None,
                "updated_at": None,
            }
        ]

    async def get_external_server_auth_template(self, *, server_id: str) -> dict[str, Any]:
        assert server_id == "docs"
        return {
            "mode": "template",
            "mappings": [
                {
                    "slot_name": "token_readonly",
                    "target_type": "header",
                    "target_name": "Authorization",
                    "prefix": "Bearer ",
                    "suffix": "",
                    "required": True,
                }
            ],
        }

    async def update_external_server_auth_template(
        self,
        *,
        server_id: str,
        auth_template: dict[str, Any],
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert server_id == "docs"
        assert actor_id == 1
        return auth_template

    async def import_legacy_external_server(self, *, server_id: str, actor_id: int | None):
        assert actor_id == 1
        assert server_id == "legacy-docs"
        return {
            "id": server_id,
            "name": "Legacy Docs",
            "enabled": True,
            "owner_scope_type": "global",
            "owner_scope_id": None,
            "transport": "websocket",
            "config": {"url": "wss://docs.example/ws"},
            "secret_configured": False,
            "key_hint": None,
            "server_source": "managed",
            "legacy_source_ref": "yaml:legacy-docs",
            "superseded_by_server_id": None,
            "binding_count": 0,
            "runtime_executable": True,
            "created_by": actor_id,
            "updated_by": actor_id,
            "created_at": None,
            "updated_at": None,
        }

    async def list_profile_credential_bindings(self, *, profile_id: int) -> list[dict[str, Any]]:
        assert profile_id == 7
        return [
            {
                "id": 1,
                "binding_target_type": "profile",
                "binding_target_id": "7",
                "external_server_id": "docs",
                "slot_name": "token_readonly",
                "credential_ref": "server",
                "binding_mode": "grant",
                "usage_rules": {},
                "created_by": 1,
                "updated_by": 1,
                "created_at": None,
                "updated_at": None,
            }
        ]

    async def upsert_profile_credential_binding(
        self,
        *,
        profile_id: int,
        external_server_id: str,
        slot_name: str | None = None,
        managed_secret_ref_id: int | None = None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert profile_id == 7
        assert external_server_id == "docs"
        assert slot_name in {None, "token_readonly"}
        assert managed_secret_ref_id is None
        assert actor_id == 1
        return {
            "id": 1,
            "binding_target_type": "profile",
            "binding_target_id": "7",
            "external_server_id": "docs",
            "slot_name": slot_name or "token_readonly",
            "credential_ref": "server",
            "binding_mode": "grant",
            "usage_rules": {},
            "created_by": 1,
            "updated_by": 1,
            "created_at": None,
            "updated_at": None,
        }

    async def delete_profile_credential_binding(
        self,
        *,
        profile_id: int,
        external_server_id: str,
        slot_name: str | None = None,
        actor_id: int | None,
    ) -> bool:
        assert profile_id == 7
        assert external_server_id == "docs"
        assert slot_name in {None, "token_readonly"}
        assert actor_id == 1
        return True

    async def list_assignment_credential_bindings(self, *, assignment_id: int) -> list[dict[str, Any]]:
        assert assignment_id == 11
        return [
            {
                "id": 2,
                "binding_target_type": "assignment",
                "binding_target_id": "11",
                "external_server_id": "docs",
                "slot_name": "token_write",
                "credential_ref": "server",
                "binding_mode": "disable",
                "usage_rules": {},
                "created_by": 1,
                "updated_by": 1,
                "created_at": None,
                "updated_at": None,
            }
        ]

    async def upsert_assignment_credential_binding(
        self,
        *,
        assignment_id: int,
        external_server_id: str,
        slot_name: str | None = None,
        binding_mode: str,
        managed_secret_ref_id: int | None = None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert assignment_id == 11
        assert external_server_id == "docs"
        assert slot_name in {None, "token_write"}
        assert binding_mode == "disable"
        assert managed_secret_ref_id is None
        assert actor_id == 1
        return {
            "id": 2,
            "binding_target_type": "assignment",
            "binding_target_id": "11",
            "external_server_id": "docs",
            "slot_name": slot_name or "token_write",
            "credential_ref": "server",
            "binding_mode": "disable",
            "usage_rules": {},
            "created_by": 1,
            "updated_by": 1,
            "created_at": None,
            "updated_at": None,
        }

    async def delete_assignment_credential_binding(
        self,
        *,
        assignment_id: int,
        external_server_id: str,
        slot_name: str | None = None,
        actor_id: int | None,
    ) -> bool:
        assert assignment_id == 11
        assert external_server_id == "docs"
        assert slot_name in {None, "token_write"}
        assert actor_id == 1
        return True

    async def resolve_effective_external_access(
        self,
        *,
        assignment_id: int,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert assignment_id == 11
        assert actor_id == 1
        return {
            "servers": [
                {
                    "server_id": "docs",
                    "server_name": "Docs",
                    "granted_by": "profile",
                    "disabled_by_assignment": True,
                    "server_source": "managed",
                    "superseded_by_server_id": None,
                    "secret_available": True,
                    "runtime_executable": False,
                    "blocked_reason": "disabled_by_assignment",
                    "slots": [
                        {
                            "slot_name": "token_readonly",
                            "display_name": "Read-only token",
                            "granted_by": "profile",
                            "disabled_by_assignment": False,
                            "secret_available": True,
                            "runtime_usable": True,
                            "blocked_reason": None,
                        },
                        {
                            "slot_name": "token_write",
                            "display_name": "Write token",
                            "granted_by": "assignment",
                            "disabled_by_assignment": True,
                            "secret_available": True,
                            "runtime_usable": False,
                            "blocked_reason": "disabled_by_assignment",
                        },
                    ],
                }
            ]
        }

    async def set_external_server_secret(self, *, server_id: str, secret_value: str, actor_id: int | None):
        assert actor_id == 1
        assert server_id == "docs"
        assert secret_value == "abc123secret"
        return {
            "server_id": server_id,
            "secret_configured": True,
            "key_hint": "cdef",
            "updated_at": None,
        }

    async def list_external_server_credential_slots(self, *, server_id: str) -> list[dict[str, Any]]:
        assert server_id == "docs"
        return [
            {
                "server_id": "docs",
                "slot_name": "token_readonly",
                "display_name": "Read-only token",
                "secret_kind": "bearer_token",
                "privilege_class": "read",
                "is_required": True,
                "secret_configured": True,
            }
        ]

    async def create_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
        display_name: str,
        secret_kind: str,
        privilege_class: str,
        is_required: bool,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert server_id == "docs"
        assert slot_name == "token_readonly"
        assert display_name == "Read-only token"
        assert secret_kind == "bearer_token"
        assert privilege_class == "read"
        assert is_required is True
        assert actor_id == 1
        return {
            "server_id": server_id,
            "slot_name": slot_name,
            "display_name": display_name,
            "secret_kind": secret_kind,
            "privilege_class": privilege_class,
            "is_required": is_required,
            "secret_configured": False,
        }

    async def update_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
        display_name: str | None = None,
        secret_kind: str | None = None,
        privilege_class: str | None = None,
        is_required: bool | None = None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert server_id == "docs"
        assert slot_name == "token_readonly"
        assert display_name == "Updated read-only token"
        assert actor_id == 1
        return {
            "server_id": server_id,
            "slot_name": slot_name,
            "display_name": display_name,
            "secret_kind": secret_kind or "bearer_token",
            "privilege_class": privilege_class or "read",
            "is_required": True if is_required is None else is_required,
            "secret_configured": True,
        }

    async def delete_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
        actor_id: int | None,
    ) -> bool:
        assert server_id == "docs"
        assert slot_name == "token_readonly"
        assert actor_id == 1
        return True

    async def set_external_server_slot_secret(
        self,
        *,
        server_id: str,
        slot_name: str,
        secret_value: str,
        actor_id: int | None,
    ) -> dict[str, Any]:
        assert server_id == "docs"
        assert slot_name == "token_readonly"
        assert secret_value == "abc123secret"
        assert actor_id == 1
        return {
            "server_id": server_id,
            "slot_name": slot_name,
            "secret_configured": True,
            "key_hint": "cdef",
            "updated_at": None,
        }

    async def clear_external_server_slot_secret(
        self,
        *,
        server_id: str,
        slot_name: str,
        actor_id: int | None,
    ) -> bool:
        assert server_id == "docs"
        assert slot_name == "token_readonly"
        assert actor_id == 1
        return True


class _ScopeAuditRepo:
    async def create_permission_profile(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "id": 44,
            "name": "Team Profile",
            "owner_scope_type": "team",
            "owner_scope_id": 7,
            "mode": "custom",
            "path_scope_object_id": None,
            "policy_document": {},
            "is_active": True,
        }


class _FakeBrokerService:
    async def get_slot_status(
        self,
        *,
        server_id: str,
        slot_name: str,
        profile_id: int | None = None,
        assignment_id: int | None = None,
    ) -> dict[str, Any]:
        binding_target_type = "profile" if profile_id is not None else "assignment"
        binding_target_id = str(profile_id if profile_id is not None else assignment_id)
        return {
            "server_id": server_id,
            "slot_name": slot_name,
            "binding_target_type": binding_target_type,
            "binding_target_id": binding_target_id,
            "credential_ref": "server",
            "managed_secret_ref_id": None,
            "state": "ready",
            "blocked_reason": None,
            "backend_name": "local_encrypted_v1",
            "expires_at": None,
        }


class _FakeExternalFederationManager:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.calls: list[str | None] = []

    async def reconcile_servers(self, server_id: str | None = None) -> dict[str, Any]:
        self.calls.append(server_id)
        return dict(self.result)


class _FakeExternalFederationModule:
    def __init__(self, manager: _FakeExternalFederationManager) -> None:
        self._manager = manager
        self.invalidated = 0

    def invalidate_capability_caches(self) -> None:
        self.invalidated += 1


class _FakeModuleRegistry:
    def __init__(
        self,
        module: Any | None,
        *,
        raise_lookup: bool = False,
        refresh_ok: bool = True,
    ) -> None:
        self.module = module
        self.raise_lookup = raise_lookup
        self.refresh_ok = refresh_ok
        self.refresh_calls: list[str] = []

    async def get_module(self, module_id: str) -> Any | None:
        if self.raise_lookup:
            raise RuntimeError("registry unavailable")
        if module_id == "external_federation":
            return self.module
        return None

    async def get_all_modules(self) -> dict[str, Any]:
        if self.raise_lookup:
            raise RuntimeError("registry unavailable")
        return {"fallback": self.module} if self.module is not None else {}

    async def refresh_module_registries(self, module_id: str) -> bool:
        self.refresh_calls.append(module_id)
        return self.refresh_ok


class _FakeMcpServer:
    def __init__(
        self,
        module: Any | None,
        *,
        initialized: bool = True,
        registry: _FakeModuleRegistry | None = None,
    ) -> None:
        self.initialized = initialized
        self.initialize_calls = 0
        self.module_registry = registry or _FakeModuleRegistry(module)

    async def initialize(self) -> None:
        self.initialize_calls += 1
        self.initialized = True


def _external_server_row(
    *,
    server_id: str = "docs",
    name: str = "Docs",
    enabled: bool = True,
    owner_scope_type: str = "global",
    owner_scope_id: int | None = None,
    transport: str = "stdio",
    config: dict[str, Any] | None = None,
    secret_configured: bool = False,
    server_source: str = "managed",
    superseded_by_server_id: str | None = None,
    runtime_executable: bool = True,
    auth_template_present: bool = False,
    auth_template_valid: bool = False,
    auth_template_blocked_reason: str | None = "no_auth_template",
    credential_slots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": server_id,
        "name": name,
        "enabled": enabled,
        "owner_scope_type": owner_scope_type,
        "owner_scope_id": owner_scope_id,
        "transport": transport,
        "config": config or {},
        "secret_configured": secret_configured,
        "key_hint": "hint",
        "server_source": server_source,
        "legacy_source_ref": None,
        "superseded_by_server_id": superseded_by_server_id,
        "binding_count": 0,
        "runtime_executable": runtime_executable,
        "auth_template_present": auth_template_present,
        "auth_template_valid": auth_template_valid,
        "auth_template_blocked_reason": auth_template_blocked_reason,
        "credential_slots": credential_slots or [],
        "created_by": 1,
        "updated_by": 1,
        "created_at": None,
        "updated_at": None,
    }


def _required_slot(
    *,
    server_id: str = "docs",
    slot_name: str = "api_key",
    secret_configured: bool = False,
    is_required: bool = True,
) -> dict[str, Any]:
    return {
        "server_id": server_id,
        "slot_name": slot_name,
        "display_name": "API key",
        "secret_kind": "api_key",
        "privilege_class": "read",
        "is_required": is_required,
        "secret_configured": secret_configured,
    }


def _registry_entry(
    *,
    tool_name: str,
    module: str,
    metadata_warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "tool_name": tool_name,
        "display_name": tool_name,
        "description": None,
        "module": module,
        "module_display_name": module,
        "category": "external",
        "risk_class": "low",
        "capabilities": [],
        "mutates_state": False,
        "uses_filesystem": False,
        "uses_processes": False,
        "uses_network": False,
        "uses_credentials": False,
        "supports_arguments_preview": False,
        "path_boundable": False,
        "path_argument_hints": [],
        "metadata_source": "explicit",
        "metadata_warnings": metadata_warnings or [],
    }


class _ConfigurableExternalServerService(_FakeService):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    async def refresh_external_server_discovery(self, server_id, executor):
        result = await executor(server_id)
        for row in self.rows:
            if server_id is None or row["id"] == server_id:
                row["last_error_category"] = "discovery_failed" if row["id"] in result.get("errors", {}) else None
        return result

    async def list_external_servers(self, **kwargs: Any) -> list[dict[str, Any]]:
        owner_scope_type = kwargs.get("owner_scope_type")
        owner_scope_id = kwargs.get("owner_scope_id")
        if owner_scope_type is None:
            return list(self.rows)
        return [
            row
            for row in self.rows
            if row.get("owner_scope_type") == owner_scope_type
            and row.get("owner_scope_id") == owner_scope_id
        ]


class _FakeToolRegistry:
    def __init__(self, entries: list[dict[str, Any]] | None = None) -> None:
        self.entries = entries or []

    async def list_entries(self) -> list[dict[str, Any]]:
        return list(self.entries)

    async def list_modules(self) -> list[dict[str, Any]]:
        modules: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            module = str(entry["module"])
            modules.setdefault(
                module,
                {
                    "module": module,
                    "display_name": str(entry.get("module_display_name") or module),
                    "tool_count": 0,
                    "risk_summary": {},
                    "metadata_warnings": [],
                },
            )
            modules[module]["tool_count"] += 1
        return list(modules.values())

    async def get_summary(self) -> dict[str, list[dict[str, Any]]]:
        return {"entries": await self.list_entries(), "modules": await self.list_modules()}


def _build_app(
    *,
    principal: AuthPrincipal | None,
    fail_with_401: bool,
    service: Any | None = None,
    registry: Any | None = None,
    refresh_executor: Any | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(mcp_hub_management.router, prefix="/api/v1")

    async def _fake_get_auth_principal(_request: Request) -> AuthPrincipal:  # type: ignore[override]
        if fail_with_401:
            raise HTTPException(
                status_code=401,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        assert principal is not None
        return principal

    app.dependency_overrides[auth_deps.get_auth_principal] = _fake_get_auth_principal
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: service or _FakeService()
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_tool_registry_dep] = (
        lambda: registry or _FakeToolRegistry()
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_credential_broker_service] = lambda: _FakeBrokerService()
    refresh_dependency = getattr(mcp_hub_management, "get_mcp_hub_external_refresh_executor", None)
    if refresh_dependency is not None and refresh_executor is not None:
        app.dependency_overrides[refresh_dependency] = lambda: refresh_executor
    return app


@pytest.mark.unit
async def test_refresh_external_server_discovery_requires_mutation_permission(monkeypatch) -> None:
    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.server.get_mcp_server",
        lambda: _FakeMcpServer(module=None),
        raising=False,
    )
    app = _build_app(
        principal=_make_principal(permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/refresh-discovery")

    assert resp.status_code == 403
    assert "system.configure" in resp.json()["detail"]


@pytest.mark.unit
async def test_refresh_external_server_discovery_reconciles_live_runtime(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": "docs",
            "reconciled_servers": 1,
            "refreshed_servers": 1,
            "total_servers": 1,
            "virtual_tools": 2,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    server = _FakeMcpServer(module=module, initialized=False)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: server, raising=False)

    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery",
            json={"server_id": "docs"},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["ok"] is True
    assert payload["server_id"] == "docs"
    assert payload["refreshed_servers"] == 1
    assert payload["virtual_tools"] == 2
    assert payload["requires_restart"] is False
    assert manager.calls == ["docs"]
    assert server.initialize_calls == 1
    assert module.invalidated == 1
    assert server.module_registry.refresh_calls == ["external_federation"]


@pytest.mark.unit
async def test_refresh_external_server_discovery_accepts_query_server_id(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": "docs",
            "reconciled_servers": 1,
            "refreshed_servers": 1,
            "total_servers": 1,
            "virtual_tools": 2,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: _FakeMcpServer(module=module), raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/refresh-discovery?server_id=docs")

    assert resp.status_code == 200
    assert manager.calls == ["docs"]


@pytest.mark.unit
async def test_refresh_external_server_discovery_normalizes_body_server_id_before_conflict_check(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": "docs",
            "reconciled_servers": 1,
            "refreshed_servers": 1,
            "total_servers": 1,
            "virtual_tools": 2,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: _FakeMcpServer(module=module), raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery?server_id=docs",
            json={"server_id": " docs "},
        )

    assert resp.status_code == 200
    assert resp.json()["server_id"] == "docs"
    assert manager.calls == ["docs"]


@pytest.mark.unit
async def test_refresh_external_server_discovery_rejects_unknown_body_fields(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": None,
            "reconciled_servers": 0,
            "refreshed_servers": 0,
            "total_servers": 0,
            "virtual_tools": 0,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: _FakeMcpServer(module=module), raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery",
            json={"server_id": "docs", "unexpected": True},
        )

    assert resp.status_code == 422
    assert manager.calls == []


@pytest.mark.unit
async def test_refresh_external_server_discovery_rejects_conflicting_query_and_body_server_id(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": None,
            "reconciled_servers": 0,
            "refreshed_servers": 0,
            "total_servers": 0,
            "virtual_tools": 0,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: _FakeMcpServer(module=module), raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery?server_id=query-docs",
            json={"server_id": "body-docs"},
        )

    assert resp.status_code == 422
    assert manager.calls == []


@pytest.mark.unit
async def test_refresh_external_server_discovery_rejects_blank_body_server_id(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": None,
            "reconciled_servers": 0,
            "refreshed_servers": 0,
            "total_servers": 0,
            "virtual_tools": 0,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: _FakeMcpServer(module=module), raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery",
            json={"server_id": "   "},
        )

    assert resp.status_code == 422
    assert manager.calls == []


@pytest.mark.unit
async def test_refresh_external_server_discovery_returns_503_when_runtime_module_unavailable(monkeypatch) -> None:
    server = _FakeMcpServer(module=None, initialized=True)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: server, raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/refresh-discovery")

    assert resp.status_code == 503
    payload = resp.json()
    assert payload["detail"]["requires_restart"] is True
    assert "external federation" in payload["detail"]["message"].lower()


@pytest.mark.unit
async def test_refresh_external_server_discovery_returns_503_when_module_registry_lookup_fails(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": None,
            "reconciled_servers": 0,
            "refreshed_servers": 0,
            "total_servers": 0,
            "virtual_tools": 0,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    registry = _FakeModuleRegistry(module, raise_lookup=True)
    server = _FakeMcpServer(module=module, registry=registry)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: server, raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/refresh-discovery")

    assert resp.status_code == 503
    payload = resp.json()
    assert payload["detail"]["requires_restart"] is True
    assert "external federation" in payload["detail"]["message"].lower()


@pytest.mark.unit
async def test_refresh_external_server_discovery_surfaces_module_registry_refresh_failure(monkeypatch) -> None:
    manager = _FakeExternalFederationManager(
        {
            "server_id": "docs",
            "reconciled_servers": 1,
            "refreshed_servers": 1,
            "total_servers": 1,
            "virtual_tools": 2,
            "errors": {},
        }
    )
    module = _FakeExternalFederationModule(manager)
    registry = _FakeModuleRegistry(module, refresh_ok=False)
    server = _FakeMcpServer(module=module, registry=registry)
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: server, raising=False)
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/refresh-discovery",
            json={"server_id": "docs"},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["ok"] is False
    assert payload["errors"] == {"module_registry": "module_registry_refresh_failed"}
    assert registry.refresh_calls == ["external_federation"]


@pytest.mark.unit
async def test_mcp_hub_events_stream_replays_governance_audit_events(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUDIT_STORAGE_MODE", "shared")
    monkeypatch.setenv("AUDIT_SHARED_DB_PATH", str(tmp_path / "audit_shared.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setattr(
        mcp_hub_service,
        "_mcp_hub_event_bus",
        mcp_hub_service.McpHubEventBus(max_events=32),
        raising=False,
    )

    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services

    await shutdown_all_audit_services()
    try:
        event_id = await mcp_hub_service.publish_mcp_hub_event(
            event_type="mcp_hub.external_server.created",
            action="external_server.created",
            actor_id=1,
            resource_type="mcp_external_server",
            resource_id="docs",
            metadata={"owner_scope_type": "team", "owner_scope_id": 7},
        )
        app = _build_app(
            principal=_make_principal(roles=["admin"], permissions=[]),
            fail_with_401=False,
        )

        with TestClient(app) as client:
            resp = client.get(
                "/api/v1/mcp/hub/events/stream",
                params={"replay": "true", "limit": "1", "event_type": "mcp_hub.external_server.created"},
            )
    finally:
        await shutdown_all_audit_services()
        monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", None, raising=False)

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert f"id: {event_id}" in resp.text
    assert "event: mcp_hub.external_server.created" in resp.text
    assert '"resource_type": "mcp_external_server"' in resp.text
    assert '"resource_id": "docs"' in resp.text


@pytest.mark.unit
async def test_mcp_hub_event_stream_permission_replay_is_tenant_scoped(restarted_governance_store) -> None:
    reader = await restarted_governance_store([("system-tenant", 2, "workspace.update", "global", None)])

    class EndAfterReplay:
        async def is_disconnected(self):
            return True

    try:
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=EndAfterReplay(), after_event_id=None, event_type=None, owner_scope_type=None,
            owner_scope_id=None, replay=True, limit=1, principal=_make_principal(permissions=["system.configure"]),
        )
        assert [frame async for frame in response.body_iterator] == []
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_mcp_hub_event_stream_subscribes_before_replay(monkeypatch, restarted_governance_store) -> None:
    live_event = {
        "event_id": "evt_live_race",
        "event_type": "mcp_hub.external_server.updated",
        "action": "external_server.updated",
        "actor_id": 1,
        "resource_type": "mcp_external_server",
        "resource_id": "docs-race",
        "metadata": {"owner_scope_type": "global", "owner_scope_id": None},
    }

    class _RaceBus(mcp_hub_service.McpHubEventBus):
        async def replay(self, **_kwargs: Any) -> list[dict[str, Any]]:
            await self.publish(live_event)
            return []

    race_bus = _RaceBus(max_events=4)

    async def _fake_bus() -> _RaceBus:
        return race_bus

    reader = await restarted_governance_store([])
    monkeypatch.setattr(mcp_hub_service, "get_mcp_hub_event_bus", _fake_bus)

    try:
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(),  # type: ignore[arg-type]  # Replay race test supplies only the disconnect probe.
            after_event_id=None,
            event_type=["mcp_hub.external_server.updated"],
            owner_scope_type=None,
            owner_scope_id=None,
            replay=True,
            limit=1,
            principal=_make_principal(roles=["admin"], permissions=[]),
        )
        chunk = await asyncio.wait_for(anext(response.body_iterator), timeout=0.5)
        text = chunk.decode() if isinstance(chunk, bytes) else str(chunk)

        assert "evt_live_race" in text
        assert "docs-race" in text
    finally:
        await reader.stop()


@pytest.mark.unit
def test_mcp_hub_audit_row_normalizes_prefixed_actions() -> None:
    event = mcp_hub_service._audit_row_to_mcp_hub_event(
        {
            "event_id": "evt_1",
            "timestamp": "2026-04-30T00:00:00Z",
            "metadata": json.dumps(
                {
                    "action": "mcp_hub.permission_profile.create",
                    "actor_id": 1,
                    "resource_type": "mcp_permission_profile",
                    "resource_id": "44",
                }
            ),
        }
    )

    assert event is not None
    assert event["event_type"] == "mcp_hub.permission_profile.create"


@pytest.mark.unit
async def test_mcp_hub_scoped_audit_metadata_includes_scope_id(monkeypatch) -> None:
    captured: list[dict[str, Any] | None] = []

    async def _capture_emit(**kwargs: Any) -> None:
        captured.append(kwargs.get("metadata"))

    monkeypatch.setattr(mcp_hub_service, "emit_mcp_hub_audit", _capture_emit)
    service = mcp_hub_service.McpHubService(repo=_ScopeAuditRepo())  # type: ignore[arg-type]

    await service.create_permission_profile(
        name="Team Profile",
        owner_scope_type="team",
        owner_scope_id=7,
        mode="custom",
        path_scope_object_id=None,
        policy_document={},
        actor_id=1,
    )

    assert captured == [{"name": "Team Profile", "owner_scope_type": "team", "owner_scope_id": 7}]
    assert mcp_hub_management._event_matches_visible_scope(
        {"metadata": captured[0]},
        [("team", 7)],
    )


@pytest.mark.unit
async def test_mcp_hub_durable_audit_replay_survives_event_ring_eviction(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUDIT_STORAGE_MODE", "shared")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    monkeypatch.setattr(
        mcp_hub_service,
        "_mcp_hub_event_bus",
        mcp_hub_service.McpHubEventBus(max_events=1),
        raising=False,
    )

    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services

    await shutdown_all_audit_services()
    try:
        await mcp_hub_service.emit_mcp_hub_audit(
            action="external_server.created",
            actor_id=1,
            resource_type="mcp_external_server",
            resource_id="docs-old",
            metadata={"owner_scope_type": "global", "owner_scope_id": None},
        )
        first_event = (await (await mcp_hub_service.get_mcp_hub_event_bus()).replay(limit=1))[0]

        await mcp_hub_service.emit_mcp_hub_audit(
            action="external_server.updated",
            actor_id=1,
            resource_type="mcp_external_server",
            resource_id="docs-new",
            metadata={"owner_scope_type": "global", "owner_scope_id": None},
        )

        ring_events = await (await mcp_hub_service.get_mcp_hub_event_bus()).replay()
        assert [event["resource_id"] for event in ring_events] == ["docs-new"]

        replayed = await mcp_hub_service.replay_mcp_hub_audit_events(
            principal_user_id=1,
            after_event_id=str(first_event["event_id"]),
            event_types={"mcp_hub.external_server.updated"},
            limit=10,
            allow_cross_tenant=True,
        )
    finally:
        await shutdown_all_audit_services()
        monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", None, raising=False)

    assert [event["resource_id"] for event in replayed] == ["docs-new"]
    assert replayed[0]["event_type"] == "mcp_hub.external_server.updated"
    assert replayed[0]["source"] == "mcp_hub.audit"


@pytest.fixture
async def restarted_governance_store(tmp_path, monkeypatch):
    """Open a fresh reader after persisting tied events in reverse ID order."""
    async def seed(rows, storage_mode="shared"):
        path = str(tmp_path / "audit.db")
        writer = UnifiedAuditService(db_path=path, storage_mode=storage_mode, inline_io=True)
        await writer.initialize(start_background_tasks=False)
        timestamp = datetime.now(timezone.utc)
        events = [
            AuditEvent(
                event_id=event_id,
                timestamp=timestamp,
                event_type=AuditEventType.CONFIG_CHANGED,
                context=AuditContext(user_id=str(actor), endpoint="/api/v1/mcp/hub"),
                action=action,
                resource_type="workspace",
                resource_id=event_id,
                metadata={"owner_scope_type": scope, "owner_scope_id": scope_id},
            )
            for event_id, actor, action, scope, scope_id in reversed(rows)
        ]
        (tmp_path / "audit_fallback_queue.jsonl").write_text(
            "".join(json.dumps(event.to_dict()) + "\n" for event in events),
            encoding="utf-8",
        )
        try:
            assert await writer.replay_fallback_queue() == len(rows)
        finally:
            await writer.stop()

        reader = UnifiedAuditService(db_path=path, storage_mode=storage_mode, inline_io=True)
        await reader.initialize(start_background_tasks=False)

        async def get_reader(_principal):
            return reader

        monkeypatch.setattr(mcp_hub_service, "get_or_create_audit_service_for_user_id_optional", get_reader)
        monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", mcp_hub_service.McpHubEventBus())
        return reader

    return seed


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", ["shared", "per_user"])
async def test_resume_from_old_durable_cursor_in_equal_time_order(restarted_governance_store, storage_mode):
    ids = [f"evt-{i:04d}" for i in range(1100)]
    reader = await restarted_governance_store(
        [(event_id, 1, "workspace.update", "user", 1) for event_id in ids], storage_mode,
    )
    try:
        for limit, expected in [(1, ids[1:2]), (None, ids[1:])]:
            replayed = await mcp_hub_service.replay_mcp_hub_audit_events(
                principal_user_id=1, after_event_id=ids[0], limit=limit,
                allow_cross_tenant=storage_mode == "shared",
            )
            assert [event["event_id"] for event in replayed] == expected
    finally:
        await reader.stop()


@pytest.mark.unit
@pytest.mark.parametrize("replay", [False, True])
async def test_live_id_retention_is_bounded_over_long_stream(restarted_governance_store, replay: bool) -> None:
    """Measure actual ID lifetimes while consuming the real SSE generator one frame at a time."""
    reader = await restarted_governance_store([])
    bus = await mcp_hub_service.get_mcp_hub_event_bus()
    retained: WeakSet[TrackedId] = WeakSet()
    count = 100_000

    class TrackedId(str):
        def __str__(self) -> str:
            # Preserve weak-reference support through the bus's str() coercion.
            return self

    class LiveRequest:
        published = 0

        async def is_disconnected(self) -> bool:
            if self.published == count:
                return True
            event_id = TrackedId(str(self.published))
            retained.add(event_id)
            await bus.publish({
                "event_id": event_id,
                "event_type": "mcp_hub.workspace.update",
                "metadata": {"owner_scope_type": "user", "owner_scope_id": 1},
            })
            self.published += 1
            return False

    try:
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=LiveRequest(), after_event_id=None, event_type=None,
            owner_scope_type=None, owner_scope_id=None, replay=replay, limit=None, principal=_make_principal(),
        )
        received = 0
        async for frame in response.body_iterator:
            assert frame.startswith(f"id: {received}\n")
            received += 1
            if received % 10_000 == 0:
                assert 0 < len(retained) <= bus.dedup_capacity
        assert received == count
        assert not bus._subscribers
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_duplicate_handoff_from_audit_ring_and_queue_expires_after_live_window(
    restarted_governance_store, monkeypatch,
) -> None:
    """An overlapping ID is delivered once, and becomes eligible again after eviction."""
    reader = await restarted_governance_store([("shared", 1, "workspace.update", "user", 1)])
    bus = mcp_hub_service.McpHubEventBus(max_events=2, max_queue_size=2)
    monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", bus)

    async def publish(event_id: str) -> None:
        await bus.publish({
            "event_id": event_id,
            "event_type": "mcp_hub.workspace.update",
            "metadata": {"owner_scope_type": "user", "owner_scope_id": 1},
        })

    try:
        await publish("shared")
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id=None, event_type=None,
            owner_scope_type=None, owner_scope_id=None, replay=True, limit=6, principal=_make_principal(),
        )
        frames = response.body_iterator
        assert (await anext(frames)).splitlines()[0] == "id: shared"
        await publish("shared")  # Already in the ring snapshot, now queued during durable replay.
        for event_id in ("a", "b", "c", "d", "shared"):
            await publish(event_id)
            frame = await asyncio.wait_for(anext(frames), timeout=2)
            assert frame.splitlines()[0] == f"id: {event_id}"
        with pytest.raises(StopAsyncIteration):
            await anext(frames)
        assert not bus._subscribers
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_governance_replay_handoff_filters_before_limit(restarted_governance_store):
    reader = await restarted_governance_store([
        ("a", 1, "workspace.create", "org", 7),
        ("b", 2, "workspace.update", "org", 7),
        ("c", 1, "workspace.update", "user", 1),
        ("d", 1, "workspace.create", "org", 7),
        ("e", 1, "workspace.update", "org", 7),
    ], storage_mode="per_user")
    principal = _make_principal(org_ids=[7])
    kwargs = {
        "event_type": "mcp_hub.workspace.update",
        "action": "workspace.update",
        "actor_id": 1,
        "resource_type": "workspace",
        "metadata": {"owner_scope_type": "org", "owner_scope_id": 7},
    }
    try:
        await mcp_hub_service.publish_mcp_hub_event(event_id="e", resource_id="e", **kwargs)
        await mcp_hub_service.publish_mcp_hub_event(event_id="ring-only", resource_id="ring-only", **kwargs)
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id="a", event_type=["mcp_hub.workspace.update"],
            owner_scope_type="org", owner_scope_id=7, replay=True, limit=3, principal=principal,
        )
        stream = response.body_iterator
        assert (await anext(stream)).splitlines()[0] == "id: e"
        await mcp_hub_service.publish_mcp_hub_event(event_id="live", resource_id="live", **kwargs)
        assert (await asyncio.wait_for(anext(stream), 2)).splitlines()[0] == "id: ring-only"
        assert (await asyncio.wait_for(anext(stream), 2)).splitlines()[0] == "id: live"
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_governance_replay_selective_limit_reads_bounded_pages(restarted_governance_store, monkeypatch):
    rows = [(f"evt-{i:04d}", 1, "workspace.create", "user", 1) for i in range(1100)]
    rows.append(("last", 1, "workspace.update", "user", 1))
    reader = await restarted_governance_store(rows, storage_mode="per_user")
    fetches = 0
    original_snapshot = reader.event_query_snapshot

    @asynccontextmanager
    async def snapshot(**scope):
        async with original_snapshot(**scope) as query:
            async def count_queries(**kwargs):
                nonlocal fetches
                fetches += 1
                return await query(**kwargs)

            yield count_queries

    monkeypatch.setattr(reader, "event_query_snapshot", snapshot)
    try:
        events = await mcp_hub_service.replay_mcp_hub_audit_events(
            principal_user_id=1, after_event_id="evt-0000", event_types={"mcp_hub.workspace.update"}, limit=1,
        )
        assert [event["event_id"] for event in events] == ["last"]
        assert 1 < fetches < 12
    finally:
        await reader.stop()


@pytest.mark.unit
@pytest.mark.parametrize("cursor", ["absent", "hidden-durable", "hidden-ring"])
async def test_missing_and_hidden_anchors_only_follow_new_visible_events(restarted_governance_store, cursor):
    reader = await restarted_governance_store([
        ("hidden-durable", 1, "workspace.update", "org", 8),
        ("visible-durable", 1, "workspace.update", "org", 7),
    ], storage_mode="per_user")
    bus = await mcp_hub_service.get_mcp_hub_event_bus()
    async def publish(event_id, org):
        return await bus.publish({
            "event_id": event_id, "event_type": "mcp_hub.workspace.update",
            "metadata": {"owner_scope_type": "org", "owner_scope_id": org},
        })

    try:
        await publish("hidden-ring", 8)
        await publish("visible-ring", 7)

        class RequestWithLiveEvent:
            async def is_disconnected(self):
                await publish("new-live", 7)
                return False

        response = await mcp_hub_management.stream_mcp_hub_events(
            request=RequestWithLiveEvent(), after_event_id=cursor, event_type=None,
            owner_scope_type="org", owner_scope_id=7, replay=True, limit=1, principal=_make_principal(org_ids=[7]),
        )
        assert [chunk.splitlines()[0] async for chunk in response.body_iterator] == ["id: new-live"]
    finally:
        await reader.stop()


@pytest.mark.unit
@pytest.mark.parametrize("retention", [False, True])
async def test_live_handoff_allows_late_commit_and_suppresses_queued_duplicate(
    restarted_governance_store, tmp_path, retention,
):
    reader = await restarted_governance_store([
        ("old", 1, "workspace.update", "user", 1),
        ("a", 1, "workspace.update", "user", 1),
        ("c", 1, "workspace.update", "user", 1),
        ("e", 1, "workspace.update", "user", 1),
    ], storage_mode="per_user")
    bus = await mcp_hub_service.get_mcp_hub_event_bus()

    async def publish(event_id):
        await bus.publish({
            "event_id": event_id, "event_type": "mcp_hub.workspace.update",
            "metadata": {"owner_scope_type": "user", "owner_scope_id": 1},
        })

    try:
        # This event was inserted last and has the highest physical rowid.
        with sqlite3.connect(reader.db_path) as db:
            db.execute("UPDATE audit_events SET timestamp = '2000-01-01' WHERE event_id = 'old'")
            old_rowid = db.execute("SELECT rowid FROM audit_events WHERE event_id = 'old'").fetchone()[0]
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id="a", event_type=None,
            owner_scope_type=None, owner_scope_id=None, replay=True, limit=4, principal=_make_principal(),
        )
        stream = response.body_iterator
        assert (await anext(stream)).splitlines()[0] == "id: c"

        if retention:
            await reader.cleanup_old_logs()
        # Commit a new row inside the first page's timestamp/ID interval.
        first = (await reader.query_events(user_id="1", limit=1))[0]
        late = AuditEvent(
            event_id="d", timestamp=datetime.fromisoformat(first["timestamp"]),
            event_type=AuditEventType.CONFIG_CHANGED,
            context=AuditContext(user_id="1", endpoint="/api/v1/mcp/hub"),
            resource_type="workspace", resource_id="d", action="workspace.update",
            metadata={"owner_scope_type": "user", "owner_scope_id": 1},
        )
        (tmp_path / "audit_fallback_queue.jsonl").write_text(json.dumps(late.to_dict()) + "\n", encoding="utf-8")
        assert await reader.replay_fallback_queue() == 1
        if retention:
            with sqlite3.connect(reader.db_path) as db:
                assert db.execute("SELECT rowid FROM audit_events WHERE event_id = 'd'").fetchone()[0] == old_rowid
        await publish("c")
        await publish("d")
        await publish("d")
        await publish("new")
        await publish("sentinel")
        assert [chunk.splitlines()[0] async for chunk in stream] == ["id: e", "id: d", "id: new"]
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_queued_publications_at_or_before_cursor_are_excluded(restarted_governance_store):
    reader = await restarted_governance_store([
        ("a", 1, "workspace.update", "user", 1),
        ("b", 1, "workspace.update", "user", 1),
        ("c", 1, "workspace.update", "user", 1),
    ], "per_user")
    bus = await mcp_hub_service.get_mcp_hub_event_bus()
    try:
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id="b", event_type=None,
            owner_scope_type=None, owner_scope_id=None, replay=True, limit=2, principal=_make_principal(),
        )
        frames = response.body_iterator
        assert (await anext(frames)).splitlines()[0] == "id: c"
        for event_id in ("a", "b", "next"):
            await bus.publish({"event_id": event_id, "event_type": "mcp_hub.workspace.update"})
        assert [frame.splitlines()[0] async for frame in frames] == ["id: next"]
    finally:
        await reader.stop()


@pytest.mark.unit
@pytest.mark.parametrize("count", [3, 5])
async def test_queue_overflow_recovers_ring_or_closes_for_reconnect(restarted_governance_store, monkeypatch, count):
    reader = await restarted_governance_store([("anchor", 1, "workspace.create", "org", 7)], "per_user")
    bus = mcp_hub_service.McpHubEventBus(max_events=4, max_queue_size=2)
    monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", bus)
    try:
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id=None, event_type=None,
            owner_scope_type=None, owner_scope_id=None, replay=True, limit=count + 1, principal=_make_principal(org_ids=[7]),
        )
        frames = response.body_iterator
        assert (await anext(frames)).splitlines()[0] == "id: anchor"
        for i in range(count):
            await bus.publish({"event_id": str(i), "event_type": "mcp_hub.workspace.update",
                               "actor_id": 2, "metadata": {"owner_scope_type": "org", "owner_scope_id": 7}})
        if count == 3:
            for expected in ("id: 0", "id: 1", "id: 2"):
                assert (await asyncio.wait_for(anext(frames), 2)).splitlines()[0] == expected
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(frames), 2)
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_live_queue_overflow_while_waiting_preserves_publication_order(monkeypatch):
    bus = mcp_hub_service.McpHubEventBus(max_events=4, max_queue_size=2)
    monkeypatch.setattr(mcp_hub_service, "_mcp_hub_event_bus", bus)

    async def publish_burst():
        for event_id in ("one", "two", "three"):
            await bus.publish({"event_id": event_id, "event_type": "mcp_hub.workspace.update"})

    class ScheduleBurst:
        started = False

        async def is_disconnected(self):
            if not self.started:
                self.started = True
                asyncio.create_task(publish_burst())
            return False

    response = await mcp_hub_management.stream_mcp_hub_events(
        request=ScheduleBurst(), after_event_id=None, event_type=None, owner_scope_type=None,
        owner_scope_id=None, replay=False, limit=3, principal=_make_principal(),
    )
    stream = response.body_iterator
    for expected in ("id: one", "id: two", "id: three"):
        assert (await asyncio.wait_for(anext(stream), 2)).splitlines()[0] == expected
    await stream.aclose()


@pytest.mark.unit
async def test_shared_org_live_visibility_preserves_durable_tenant_scope(restarted_governance_store):
    reader = await restarted_governance_store([("durable-only", 2, "workspace.update", "org", 7)])
    bus = await mcp_hub_service.get_mcp_hub_event_bus()

    async def publish(event_id, scope_type, scope_id):
        await bus.publish({"event_id": event_id, "event_type": "mcp_hub.workspace.update", "actor_id": 2,
                           "metadata": {"owner_scope_type": scope_type, "owner_scope_id": scope_id}})

    try:
        await publish("private-ring", "user", 2)
        await publish("org-ring", "org", 7)
        response = await mcp_hub_management.stream_mcp_hub_events(
            request=_NeverDisconnectedRequest(), after_event_id=None, event_type=None, owner_scope_type=None,
            owner_scope_id=None, replay=True, limit=2, principal=_make_principal(org_ids=[7]),
        )
        frames = response.body_iterator
        assert (await anext(frames)).splitlines()[0] == "id: org-ring"
        await publish("private-queued", "user", 2)
        await publish("other-org", "org", 8)
        await publish("org-queued", "org", 7)
        assert [frame.splitlines()[0] async for frame in frames] == ["id: org-queued"]
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_persisted_mutation_still_publishing_at_live_handoff(restarted_governance_store, monkeypatch):
    reader = await restarted_governance_store([("anchor", 1, "workspace.create", "user", 1)], "per_user")
    stored = asyncio.Event()
    resume = asyncio.Event()
    publish = mcp_hub_service.publish_mcp_hub_event

    async def pause_publication(**kwargs):
        stored.set()
        await resume.wait()
        return await publish(**kwargs)

    monkeypatch.setattr(mcp_hub_service, "publish_mcp_hub_event", pause_publication)
    emitter = asyncio.create_task(mcp_hub_service.emit_mcp_hub_audit(
        action="workspace.update", actor_id=1, resource_type="workspace", resource_id="new",
        metadata={"owner_scope_type": "user", "owner_scope_id": 1},
    ))
    try:
        await asyncio.wait_for(stored.wait(), 2)
        first_live_check = True

        class ResumePendingWriter:
            async def is_disconnected(self):
                nonlocal first_live_check
                if first_live_check:
                    first_live_check = False
                    resume.set()
                    await emitter
                    await publish(event_id="next", event_type="mcp_hub.workspace.update", action="workspace.update",
                                  actor_id=1, resource_type="workspace", resource_id="next")
                return False

        response = await mcp_hub_management.stream_mcp_hub_events(
            request=ResumePendingWriter(), after_event_id="anchor", event_type=None, owner_scope_type=None,
            owner_scope_id=None, replay=True, limit=2, principal=_make_principal(),
        )
        frames = [frame async for frame in response.body_iterator]
        assert '"source": "mcp_hub.audit"' in frames[0]
        assert frames[1].splitlines()[0] == "id: next"
    finally:
        resume.set()
        await emitter
        await reader.stop()


@pytest.mark.unit
async def test_mcp_hub_durable_replay_scopes_non_admin_queries(restarted_governance_store) -> None:
    reader = await restarted_governance_store([
        ("mine", 1, "workspace.update", "global", None),
        ("other", 2, "workspace.update", "global", None),
    ], "per_user")
    try:
        replayed = await mcp_hub_service.replay_mcp_hub_audit_events(principal_user_id=1, limit=10)
        assert [event["event_id"] for event in replayed] == ["mine"]
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_mcp_hub_durable_replay_allows_admin_cross_tenant_queries(restarted_governance_store) -> None:
    reader = await restarted_governance_store([("other", 2, "workspace.update", "global", None)])
    try:
        replayed = await mcp_hub_service.replay_mcp_hub_audit_events(
            principal_user_id=1, limit=10, allow_cross_tenant=True,
        )
        assert [event["event_id"] for event in replayed] == ["other"]
    finally:
        await reader.stop()


@pytest.mark.unit
async def test_get_mcp_hub_profiles_requires_auth() -> None:
    app = _build_app(principal=None, fail_with_401=True)
    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/acp-profiles")
    assert resp.status_code == 401


@pytest.mark.unit
async def test_set_external_secret_returns_masked_only() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/secret",
            json={"secret": "abc123secret"},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["secret_configured"] is True
    assert "abc123secret" not in json.dumps(payload)


@pytest.mark.unit
async def test_set_external_secret_not_found_maps_to_404() -> None:
    class _MissingService(_FakeService):
        async def set_external_server_secret(self, *, server_id: str, secret_value: str, actor_id: int | None):
            raise ResourceNotFoundError("mcp_external_server", identifier=server_id)

    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _MissingService()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/secret",
            json={"secret": "abc123secret"},
        )
    assert resp.status_code == 404


@pytest.mark.unit
async def test_set_external_secret_bad_request_maps_to_400() -> None:
    class _BadPayloadService(_FakeService):
        async def set_external_server_secret(self, *, server_id: str, secret_value: str, actor_id: int | None):
            raise BadRequestError("Secret value is required")

    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _BadPayloadService()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/secret",
            json={"secret": "abc123secret"},
        )
    assert resp.status_code == 400


@pytest.mark.unit
async def test_list_external_servers_includes_source_state_fields() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/external-servers")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload[0]["server_source"] == "managed"
    assert payload[0]["binding_count"] == 2
    assert payload[0]["runtime_executable"] is True
    assert payload[0]["auth_template_present"] is True
    assert payload[0]["auth_template_valid"] is True
    assert payload[0]["auth_template_blocked_reason"] is None


@pytest.mark.unit
async def test_mcp_hub_readiness_redacts_config_and_maps_no_auth_stdio() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(
                server_id="local-docs",
                name="Local Docs",
                transport="stdio",
                config={"command": "docs-server", "env": {"TOKEN": "super-secret-token"}},
                secret_configured=False,
                auth_template_present=False,
                auth_template_valid=False,
                auth_template_blocked_reason="no_auth_template",
            )
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    payload = resp.json()
    body = json.dumps(payload)
    assert "super-secret-token" not in body
    assert "command" not in body
    server = payload["servers"][0]
    assert server["server_id"] == "local-docs"
    assert server["credential_state"] == "not_required"
    assert server["primary_reason_code"] == "discovery_not_run"
    assert "refresh_discovery" in server["allowed_actions"]


@pytest.mark.unit
async def test_mcp_hub_readiness_maps_missing_required_slot_and_zero_tools() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(
                auth_template_present=True,
                auth_template_valid=True,
                auth_template_blocked_reason=None,
                credential_slots=[_required_slot(secret_configured=False)],
            )
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    server = resp.json()["servers"][0]
    assert server["credential_state"] == "required_missing"
    assert server["primary_reason_code"] == "auth_missing"
    assert server["reason_codes"] == ["auth_missing", "discovery_not_run"]
    assert "open_credentials" in server["allowed_actions"]


@pytest.mark.unit
async def test_mcp_hub_readiness_maps_invalid_auth_template_to_preflight_failed() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(
                auth_template_present=True,
                auth_template_valid=False,
                auth_template_blocked_reason="missing_slot_mapping",
                credential_slots=[],
            )
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    server = resp.json()["servers"][0]
    assert server["credential_state"] == "unknown"
    assert server["primary_reason_code"] == "preflight_failed"
    assert "preflight_failed" in server["reason_codes"]
    assert "validate" in server["allowed_actions"]


@pytest.mark.unit
async def test_mcp_hub_readiness_maps_non_stdio_without_auth_state_as_unknown() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(
                server_id="remote-docs",
                transport="websocket",
                secret_configured=False,
                auth_template_present=False,
                auth_template_valid=False,
                auth_template_blocked_reason=None,
                credential_slots=[],
            )
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    server = resp.json()["servers"][0]
    assert server["credential_state"] == "unknown"
    assert server["primary_reason_code"] == "discovery_not_run"


@pytest.mark.unit
async def test_mcp_hub_readiness_maps_configured_optional_slot_as_configured() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(
                auth_template_present=False,
                auth_template_valid=False,
                auth_template_blocked_reason=None,
                credential_slots=[
                    _required_slot(
                        slot_name="optional_token",
                        secret_configured=True,
                        is_required=False,
                    )
                ],
            )
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    server = resp.json()["servers"][0]
    assert server["credential_state"] == "configured"
    assert server["primary_reason_code"] == "discovery_not_run"


@pytest.mark.unit
async def test_mcp_hub_readiness_maps_disabled_or_nonexecutable_runtime_unavailable() -> None:
    service = _ConfigurableExternalServerService(
        [
            _external_server_row(server_id="disabled", enabled=False),
            _external_server_row(server_id="missing-runtime", runtime_executable=False),
        ]
    )
    registry = _FakeToolRegistry(
        [
            _registry_entry(tool_name="ext.disabled.search", module="external.disabled"),
            _registry_entry(tool_name="ext.missing-runtime.search", module="external.missing-runtime"),
        ]
    )
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=registry,
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    servers = {server["server_id"]: server for server in resp.json()["servers"]}
    assert servers["disabled"]["primary_reason_code"] == "runtime_unavailable"
    assert servers["missing-runtime"]["primary_reason_code"] == "runtime_unavailable"


@pytest.mark.unit
async def test_mcp_hub_readiness_ignores_builtin_module_collision() -> None:
    service = _ConfigurableExternalServerService([_external_server_row(server_id="docs")])
    registry = _FakeToolRegistry([_registry_entry(tool_name="docs.search", module="docs")])
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=registry,
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    server = resp.json()["servers"][0]
    assert server["tool_count"] == 0
    assert server["primary_reason_code"] == "discovery_not_run"


@pytest.mark.unit
async def test_mcp_hub_readiness_counts_authoritative_external_tool_as_ready() -> None:
    service = _ConfigurableExternalServerService([_external_server_row(server_id="docs")])
    registry = _FakeToolRegistry([_registry_entry(tool_name="ext.docs.search", module="docs")])
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=registry,
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    payload = resp.json()
    server = payload["servers"][0]
    assert server["tool_count"] == 1
    assert server["display_state"] == "ready"
    assert server["primary_reason_code"] is None
    assert payload["ready_server_count"] == 1


@pytest.mark.unit
async def test_mcp_hub_readiness_reports_successful_zero_tool_discovery() -> None:
    row = _external_server_row(server_id="docs")
    row["last_successful_discovery_at"] = "2026-06-27T07:00:00Z"
    service = _ConfigurableExternalServerService([row])
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    payload = resp.json()
    server = payload["servers"][0]
    assert server["tool_count"] == 0
    assert server["display_state"] == "no_tools"
    assert server["primary_reason_code"] == "no_tools_returned"
    assert payload["no_tool_server_count"] == 1


@pytest.mark.unit
async def test_mcp_hub_readiness_omits_persisted_internal_error_text() -> None:
    row = _external_server_row(server_id="docs")
    row["last_error_category"] = "unreachable"
    row["last_error_message"] = "Failed with secret token sk-live-review"
    service = _ConfigurableExternalServerService([row])
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/mcp/hub/readiness")

    assert resp.status_code == 200
    body = json.dumps(resp.json())
    assert "sk-live-review" not in body
    server = resp.json()["servers"][0]
    assert server["last_error_category"] == "unreachable"
    assert server["last_error_message"] is None


@pytest.mark.unit
async def test_mcp_hub_validate_allows_visible_readiness_without_mutation_permission() -> None:
    class _RefreshExecutor:
        calls = 0

        async def __call__(self, server_id: str) -> dict[str, Any]:
            self.calls += 1
            return {"refreshed_servers": 1, "total_servers": 1, "virtual_tools": 1, "errors": {}}

    service = _ConfigurableExternalServerService([_external_server_row(server_id="docs")])
    refresh_executor = _RefreshExecutor()
    read_only_app = _build_app(
        principal=_make_principal(),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
        refresh_executor=refresh_executor,
    )
    with TestClient(read_only_app) as client:
        allowed = client.post("/api/v1/mcp/hub/external-servers/docs/validate")

    assert allowed.status_code == 200
    assert allowed.json()["server_id"] == "docs"
    assert allowed.json()["current_operation"] is None
    assert refresh_executor.calls == 0


@pytest.mark.unit
async def test_mcp_hub_refresh_checks_visibility_executes_refresh_and_sanitizes_errors() -> None:
    class _RefreshExecutor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def __call__(self, server_id: str) -> dict[str, Any]:
            self.calls.append(server_id)
            return {
                "refreshed_servers": 0,
                "total_servers": 1,
                "virtual_tools": 0,
                "errors": {server_id: "failed with super-secret-token"},
            }

    service = _ConfigurableExternalServerService(
        [_external_server_row(server_id="docs", owner_scope_type="team", owner_scope_id=7)]
    )
    refresh_executor = _RefreshExecutor()
    scoped_app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[], team_ids=[7]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
        refresh_executor=refresh_executor,
    )

    with TestClient(scoped_app) as client:
        hidden = client.post("/api/v1/mcp/hub/external-servers/private/refresh-discovery")
        visible = client.post("/api/v1/mcp/hub/external-servers/docs/refresh-discovery")

    assert hidden.status_code == 404
    assert visible.status_code == 200
    payload = visible.json()
    assert refresh_executor.calls == ["docs"]
    assert payload["server_id"] == "docs"
    assert payload["primary_reason_code"] == "discovery_failed"
    assert payload["last_error_category"] == "discovery_failed"
    assert payload["last_error_message"] == "Discovery refresh failed."
    body = json.dumps(payload)
    assert "super-secret-token" not in body
    assert payload["refresh_result"]["errors"] == {"docs": "Discovery refresh failed."}


@pytest.mark.unit
async def test_mcp_hub_refresh_success_clears_stale_discovery_error_state() -> None:
    class _RefreshExecutor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def __call__(self, server_id: str) -> dict[str, Any]:
            self.calls.append(server_id)
            return {"refreshed_servers": 1, "total_servers": 1, "virtual_tools": 0, "errors": {}}

    row = _external_server_row(server_id="docs")
    row["last_error_category"] = "discovery_failed"
    row["last_error_message"] = "Previous discovery failure with secret detail"
    service = _ConfigurableExternalServerService([row])
    refresh_executor = _RefreshExecutor()
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=service,
        registry=_FakeToolRegistry(),
        refresh_executor=refresh_executor,
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/docs/refresh-discovery")

    assert resp.status_code == 200
    payload = resp.json()
    assert refresh_executor.calls == ["docs"]
    assert "discovery_failed" not in payload["reason_codes"]
    assert payload["last_error_category"] is None
    assert payload["last_error_message"] is None


@pytest.mark.unit
async def test_mcp_hub_refresh_rejects_non_operational_visible_servers_without_execution() -> None:
    class _RefreshExecutor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def __call__(self, server_id: str) -> dict[str, Any]:
            self.calls.append(server_id)
            return {"refreshed_servers": 1, "total_servers": 1, "virtual_tools": 1, "errors": {}}

    blocked_rows = [
        _external_server_row(server_id="disabled", enabled=False),
        _external_server_row(server_id="superseded", superseded_by_server_id="replacement"),
        _external_server_row(server_id="legacy", server_source="legacy"),
        _external_server_row(server_id="missing-runtime", runtime_executable=False),
    ]
    refresh_executor = _RefreshExecutor()
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
        service=_ConfigurableExternalServerService(blocked_rows),
        registry=_FakeToolRegistry(),
        refresh_executor=refresh_executor,
    )

    with TestClient(app) as client:
        responses = [
            client.post(f"/api/v1/mcp/hub/external-servers/{row['id']}/refresh-discovery")
            for row in blocked_rows
        ]

    assert [response.status_code for response in responses] == [409, 409, 409, 409]
    assert [
        response.json()["detail"] for response in responses
    ] == ["External server is not available for discovery refresh"] * 4
    assert refresh_executor.calls == []


@pytest.mark.unit
async def test_mcp_hub_refresh_executor_initializes_server_before_module_lookup(monkeypatch) -> None:
    manager = _FakeExternalFederationManager({
        "server_id": "docs", "reconciled_servers": 1, "refreshed_servers": 1,
        "total_servers": 1, "virtual_tools": 1, "errors": {},
    })

    class _RefreshModule(_FakeExternalFederationModule):
        async def execute_with_circuit_breaker(self, operation: Any, *args: Any, **kwargs: Any) -> Any:
            return await operation(*args, **kwargs)

    class _ModuleRegistry(_FakeModuleRegistry):
        def __init__(self, server: "_McpServer") -> None:
            super().__init__(_RefreshModule(manager))
            self.server = server
            self.lookup_before_initialize = False

        async def find_module_for_tool(self, tool_name: str) -> _RefreshModule:
            assert tool_name == "external.tools.refresh"
            self.lookup_before_initialize = not self.server.initialized
            return self.module

    class _McpServer:
        def __init__(self) -> None:
            self.initialized = False
            self.initialize_calls = 0
            self.module_registry = _ModuleRegistry(self)

        async def initialize(self) -> None:
            self.initialize_calls += 1
            self.initialized = True

    server = _McpServer()
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.server.get_mcp_server", lambda: server)

    result = await mcp_hub_management._execute_external_refresh_tool("docs")

    assert server.initialize_calls == 1
    assert server.module_registry.lookup_before_initialize is False
    assert result["server_id"] == "docs"  # nosec B101 - pytest behavioral oracle, not a runtime guard.
    assert manager.calls == ["docs"]  # nosec B101 - pytest behavioral oracle, not a runtime guard.
    assert server.module_registry.refresh_calls == ["external_federation"]  # nosec B101 - pytest behavioral oracle, not a runtime guard.


@pytest.mark.unit
async def test_mcp_hub_refresh_serializes_same_server_concurrent_requests() -> None:
    class _RefreshExecutor:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        async def __call__(self, server_id: str) -> dict[str, Any]:
            assert server_id == "docs"
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.02)
            self.active -= 1
            return {"refreshed_servers": 1, "total_servers": 1, "virtual_tools": 1, "errors": {}}

    refresh_executor = _RefreshExecutor()
    service = _ConfigurableExternalServerService([_external_server_row(server_id="docs")])
    registry = _FakeToolRegistry([_registry_entry(tool_name="ext.docs.search", module="external.docs")])

    async def _call_refresh() -> Any:
        return await mcp_hub_management.refresh_single_external_server_discovery(
            server_id="docs",
            principal=_make_principal(roles=["admin"], permissions=[]),
            svc=service,
            registry=registry,
            refresh_executor=refresh_executor,
        )

    await asyncio.gather(_call_refresh(), _call_refresh())

    assert refresh_executor.max_active == 1


@pytest.mark.unit
async def test_import_legacy_external_server_endpoint_returns_managed_row() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        resp = client.post("/api/v1/mcp/hub/external-servers/legacy-docs/import")

    assert resp.status_code == 201
    payload = resp.json()
    assert payload["id"] == "legacy-docs"
    assert payload["server_source"] == "managed"
    assert payload["legacy_source_ref"] == "yaml:legacy-docs"


@pytest.mark.unit
async def test_profile_credential_binding_endpoints_round_trip() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        list_resp = client.get("/api/v1/mcp/hub/permission-profiles/7/credential-bindings")
        put_resp = client.put("/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs")
        delete_resp = client.delete("/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs")

    assert list_resp.status_code == 200
    assert list_resp.json()[0]["binding_mode"] == "grant"
    assert put_resp.status_code == 200
    assert put_resp.json()["external_server_id"] == "docs"
    assert delete_resp.status_code == 200
    assert delete_resp.json()["ok"] is True


@pytest.mark.unit
async def test_profile_slot_write_binding_requires_credential_grant_authority() -> None:
    class _WriteSlotService(_FakeService):
        async def list_external_server_credential_slots(self, *, server_id: str) -> list[dict[str, Any]]:
            assert server_id == "docs"
            return [
                {
                    "server_id": "docs",
                    "slot_name": "token_write",
                    "display_name": "Write token",
                    "secret_kind": "api_key",
                    "privilege_class": "write",
                    "is_required": False,
                    "secret_configured": True,
                }
            ]

        async def upsert_profile_credential_binding(
            self,
            *,
            profile_id: int,
            external_server_id: str,
            slot_name: str | None = None,
            actor_id: int | None,
        ) -> dict[str, Any]:
            assert profile_id == 7
            assert external_server_id == "docs"
            assert slot_name == "token_write"
            assert actor_id == 1
            return {
                "id": 9,
                "binding_target_type": "profile",
                "binding_target_id": "7",
                "external_server_id": "docs",
                "slot_name": "token_write",
                "credential_ref": "slot",
                "binding_mode": "grant",
                "usage_rules": {},
                "created_by": 1,
                "updated_by": 1,
                "created_at": None,
                "updated_at": None,
            }

    app = _build_app(
        principal=_make_principal(permissions=["system.configure", "grant.credentials.read"]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _WriteSlotService()
    with TestClient(app) as client:
        resp = client.put("/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs/token_write")

    assert resp.status_code == 403
    assert "grant.credentials.write" in resp.json()["detail"]


@pytest.mark.unit
async def test_profile_server_binding_uses_default_slot_grant_authority() -> None:
    class _DefaultWriteSlotService(_FakeService):
        async def list_external_server_credential_slots(self, *, server_id: str) -> list[dict[str, Any]]:
            assert server_id == "docs"
            return [
                {
                    "server_id": "docs",
                    "slot_name": "bearer_token",
                    "display_name": "Bearer token",
                    "secret_kind": "bearer_token",
                    "privilege_class": "write",
                    "is_required": True,
                    "secret_configured": True,
                }
            ]

        async def upsert_profile_credential_binding(
            self,
            *,
            profile_id: int,
            external_server_id: str,
            slot_name: str | None = None,
            actor_id: int | None,
        ) -> dict[str, Any]:
            assert profile_id == 7
            assert external_server_id == "docs"
            assert slot_name is None
            assert actor_id == 1
            return {
                "id": 10,
                "binding_target_type": "profile",
                "binding_target_id": "7",
                "external_server_id": "docs",
                "slot_name": "bearer_token",
                "credential_ref": "server",
                "binding_mode": "grant",
                "usage_rules": {},
                "created_by": 1,
                "updated_by": 1,
                "created_at": None,
                "updated_at": None,
            }

    app = _build_app(
        principal=_make_principal(permissions=["system.configure", "grant.credentials.read"]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _DefaultWriteSlotService()
    with TestClient(app) as client:
        resp = client.put("/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs")

    assert resp.status_code == 403
    assert "grant.credentials.write" in resp.json()["detail"]


@pytest.mark.unit
async def test_assignment_credential_binding_and_external_access_endpoints_round_trip() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        list_resp = client.get("/api/v1/mcp/hub/policy-assignments/11/credential-bindings")
        put_resp = client.put(
            "/api/v1/mcp/hub/policy-assignments/11/credential-bindings/docs",
            json={"binding_mode": "disable"},
        )
        preview_resp = client.get("/api/v1/mcp/hub/policy-assignments/11/external-access")

    assert list_resp.status_code == 200
    assert list_resp.json()[0]["binding_mode"] == "disable"
    assert put_resp.status_code == 200
    assert put_resp.json()["binding_mode"] == "disable"
    assert preview_resp.status_code == 200
    assert preview_resp.json()["servers"][0]["blocked_reason"] == "disabled_by_assignment"


@pytest.mark.unit
async def test_assignment_disable_does_not_require_credential_grant_authority() -> None:
    app = _build_app(
        principal=_make_principal(permissions=["system.configure"]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        put_resp = client.put(
            "/api/v1/mcp/hub/policy-assignments/11/credential-bindings/docs/token_write",
            json={"binding_mode": "disable"},
        )

    assert put_resp.status_code == 200
    assert put_resp.json()["binding_mode"] == "disable"


@pytest.mark.unit
async def test_external_server_credential_slot_endpoints_round_trip() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        list_resp = client.get("/api/v1/mcp/hub/external-servers/docs/credential-slots")
        create_resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots",
            json={
                "slot_name": "token_readonly",
                "display_name": "Read-only token",
                "secret_kind": "bearer_token",
                "privilege_class": "read",
                "is_required": True,
            },
        )
        update_resp = client.put(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots/token_readonly",
            json={"display_name": "Updated read-only token"},
        )
        set_secret_resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots/token_readonly/secret",
            json={"secret": "abc123secret"},
        )
        clear_secret_resp = client.delete(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots/token_readonly/secret"
        )
        delete_resp = client.delete(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots/token_readonly"
        )

    assert list_resp.status_code == 200
    assert list_resp.json()[0]["slot_name"] == "token_readonly"
    assert create_resp.status_code == 201
    assert create_resp.json()["secret_configured"] is False
    assert update_resp.status_code == 200
    assert update_resp.json()["display_name"] == "Updated read-only token"
    assert set_secret_resp.status_code == 200
    assert set_secret_resp.json()["slot_name"] == "token_readonly"
    assert clear_secret_resp.status_code == 200
    assert clear_secret_resp.json()["ok"] is True
    assert delete_resp.status_code == 200
    assert delete_resp.json()["ok"] is True


@pytest.mark.unit
async def test_create_external_server_credential_slot_admin_requires_grant_authority() -> None:
    class _AdminSlotService(_FakeService):
        async def create_external_server_credential_slot(
            self,
            *,
            server_id: str,
            slot_name: str,
            display_name: str,
            secret_kind: str,
            privilege_class: str,
            is_required: bool,
            actor_id: int | None,
        ) -> dict[str, Any]:
            assert server_id == "docs"
            assert slot_name == "token_admin"
            assert privilege_class == "admin"
            assert actor_id == 1
            return {
                "server_id": server_id,
                "slot_name": slot_name,
                "display_name": display_name,
                "secret_kind": secret_kind,
                "privilege_class": privilege_class,
                "is_required": is_required,
                "secret_configured": False,
            }

    app = _build_app(
        principal=_make_principal(permissions=["system.configure"]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _AdminSlotService()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots",
            json={
                "slot_name": "token_admin",
                "display_name": "Admin token",
                "secret_kind": "bearer_token",
                "privilege_class": "admin",
                "is_required": True,
            },
        )

    assert resp.status_code == 403
    assert "grant.credentials.admin" in resp.json()["detail"]


@pytest.mark.unit
async def test_update_external_server_credential_slot_privilege_escalation_requires_grant_authority() -> None:
    class _EscalatingSlotService(_FakeService):
        async def list_external_server_credential_slots(self, *, server_id: str) -> list[dict[str, Any]]:
            assert server_id == "docs"
            return [
                {
                    "server_id": "docs",
                    "slot_name": "token_readonly",
                    "display_name": "Read-only token",
                    "secret_kind": "bearer_token",
                    "privilege_class": "read",
                    "is_required": True,
                    "secret_configured": True,
                }
            ]

        async def update_external_server_credential_slot(
            self,
            *,
            server_id: str,
            slot_name: str,
            display_name: str | None = None,
            secret_kind: str | None = None,
            privilege_class: str | None = None,
            is_required: bool | None = None,
            actor_id: int | None,
        ) -> dict[str, Any]:
            assert server_id == "docs"
            assert slot_name == "token_readonly"
            assert privilege_class == "write"
            assert actor_id == 1
            return {
                "server_id": server_id,
                "slot_name": slot_name,
                "display_name": display_name or "Read-only token",
                "secret_kind": secret_kind or "bearer_token",
                "privilege_class": "write",
                "is_required": True if is_required is None else is_required,
                "secret_configured": True,
            }

    app = _build_app(
        principal=_make_principal(permissions=["system.configure"]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _EscalatingSlotService()
    with TestClient(app) as client:
        resp = client.put(
            "/api/v1/mcp/hub/external-servers/docs/credential-slots/token_readonly",
            json={"privilege_class": "write"},
        )

    assert resp.status_code == 403
    assert "grant.credentials.write" in resp.json()["detail"]


@pytest.mark.unit
async def test_external_server_auth_template_endpoints_round_trip() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        get_resp = client.get("/api/v1/mcp/hub/external-servers/docs/auth-template")
        put_resp = client.put(
            "/api/v1/mcp/hub/external-servers/docs/auth-template",
            json={
                "mode": "template",
                "mappings": [
                    {
                        "slot_name": "token_readonly",
                        "target_type": "header",
                        "target_name": "Authorization",
                        "prefix": "Bearer ",
                        "suffix": "",
                        "required": True,
                    }
                ],
            },
        )

    assert get_resp.status_code == 200
    assert get_resp.json()["mappings"][0]["target_type"] == "header"
    assert put_resp.status_code == 200
    assert put_resp.json()["mappings"][0]["slot_name"] == "token_readonly"


@pytest.mark.unit
async def test_slot_binding_endpoints_round_trip() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        profile_put_resp = client.put(
            "/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs/token_readonly"
        )
        profile_delete_resp = client.delete(
            "/api/v1/mcp/hub/permission-profiles/7/credential-bindings/docs/token_readonly"
        )
        assignment_put_resp = client.put(
            "/api/v1/mcp/hub/policy-assignments/11/credential-bindings/docs/token_write",
            json={"binding_mode": "disable"},
        )
        assignment_delete_resp = client.delete(
            "/api/v1/mcp/hub/policy-assignments/11/credential-bindings/docs/token_write"
        )
        preview_resp = client.get("/api/v1/mcp/hub/policy-assignments/11/external-access")

    assert profile_put_resp.status_code == 200
    assert profile_put_resp.json()["slot_name"] == "token_readonly"
    assert profile_delete_resp.status_code == 200
    assert profile_delete_resp.json()["ok"] is True
    assert assignment_put_resp.status_code == 200
    assert assignment_put_resp.json()["slot_name"] == "token_write"
    assert assignment_delete_resp.status_code == 200
    assert assignment_delete_resp.json()["ok"] is True
    assert preview_resp.status_code == 200
    assert preview_resp.json()["servers"][0]["slots"][1]["blocked_reason"] == "disabled_by_assignment"


@pytest.mark.unit
async def test_slot_status_endpoints_support_action_style_routes() -> None:
    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    with TestClient(app) as client:
        profile_status_resp = client.get(
            "/api/v1/mcp/hub/permission-profiles/7/credential-bindings/status/docs/token_readonly"
        )
        assignment_status_resp = client.get(
            "/api/v1/mcp/hub/policy-assignments/11/credential-bindings/status/docs/token_write"
        )

    assert profile_status_resp.status_code == 200
    assert profile_status_resp.json()["binding_target_type"] == "profile"
    assert profile_status_resp.json()["slot_name"] == "token_readonly"
    assert assignment_status_resp.status_code == 200
    assert assignment_status_resp.json()["binding_target_type"] == "assignment"
    assert assignment_status_resp.json()["slot_name"] == "token_write"


@pytest.mark.unit
async def test_set_external_secret_alias_bad_request_maps_to_400_for_multislot_server() -> None:
    class _AmbiguousSecretService(_FakeService):
        async def set_external_server_secret(self, *, server_id: str, secret_value: str, actor_id: int | None):
            raise BadRequestError("Server-level secret alias is only valid for default-slot servers")

    app = _build_app(
        principal=_make_principal(roles=["admin"], permissions=[]),
        fail_with_401=False,
    )
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: _AmbiguousSecretService()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/mcp/hub/external-servers/docs/secret",
            json={"secret": "abc123secret"},
        )

    assert resp.status_code == 400
