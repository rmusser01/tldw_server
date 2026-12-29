"""Tests for MCP tools/list batched RBAC permission resolution (TASK-13513).

Covers:
- Decision parity between the legacy per-call ``AuthNZRBAC.check_permission``
  path and the batched ``resolve_permission_context`` +
  ``check_permission_with_context`` path.
- Exact-deny override beating a role-derived allow.
- ``tools/list`` resolving the user's permission context once per request
  (exactly 3 pool queries regardless of tool count).
- Trusted compatibility claims keeping the RBAC path lazy (0 queries).
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import AuthNZRBAC
from tldw_Server_API.app.core.MCP_unified.auth.rbac import Action, Resource
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.registry import get_module_registry
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol, MCPRequest, RequestContext
from tldw_Server_API.app.core.MCP_unified.protocol_types import _trusted_compat_claims_metadata


pytestmark = pytest.mark.unit


_USER_ID = "7"
_TOOL_COUNT = 12
_MODULE_ID = "rbac_batch_query_count_test"


class FakeRBACPool:
    """Async pool double answering the AuthNZ RBAC queries from canned state.

    Dispatches on SQL shape so both the legacy per-permission queries and the
    batched context queries are served, counting every call.
    """

    def __init__(
        self,
        *,
        is_admin: bool = False,
        overrides: dict[str, int] | None = None,
        role_permissions: set[str] | None = None,
        explode: bool = False,
    ) -> None:
        self.is_admin = is_admin
        self.overrides: dict[str, int] = {name: int(granted) for name, granted in (overrides or {}).items()}
        self.role_permissions: set[str] = set(role_permissions or ())
        self.explode = explode
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []

    async def fetchone(self, sql: str, *params: Any) -> dict[str, Any] | None:
        self.calls.append(("fetchone", sql, params))
        if self.explode:
            raise RuntimeError("pool exploded")
        if "r.name = 'admin'" in sql:
            return {"1": 1} if self.is_admin else None
        if "up.granted" in sql:
            name = params[1]
            if name in self.overrides:
                return {"granted": self.overrides[name]}
            return None
        if "role_permissions" in sql:
            name = params[1]
            return {"1": 1} if name in self.role_permissions else None
        return None

    async def fetchall(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        self.calls.append(("fetchall", sql, params))
        if self.explode:
            raise RuntimeError("pool exploded")
        if "up.granted" in sql:
            return [{"name": name, "granted": granted} for name, granted in sorted(self.overrides.items())]
        if "role_permissions" in sql:
            return [{"name": name} for name in sorted(self.role_permissions)]
        return []

    async def execute(self, sql: str, *params: Any) -> None:
        self.calls.append(("execute", sql, params))
        return None


# (id, resource, action, resource_id)
_CHECKS = [
    ("tool_execute_primary", Resource.TOOL, Action.EXECUTE, "tool_a"),
    ("tool_execute_other_name", Resource.TOOL, Action.EXECUTE, "tool_b"),
    ("media_read", Resource.MEDIA, Action.READ, None),
    ("modules_read", Resource.MODULE, Action.READ, "mod_x"),
]

# Canned user states covering every decision branch of check_permission.
_SCENARIOS: dict[str, dict[str, Any]] = {
    "admin": {"is_admin": True},
    "explicit_allow": {"overrides": {"tools.execute:tool_a": 1}},
    "explicit_deny": {"overrides": {"tools.execute:tool_a": 0}},
    "wildcard_allow_override": {"overrides": {"tools.execute:*": 1}},
    "wildcard_deny_override": {"overrides": {"tools.execute:*": 0}},
    "role_derived": {"role_permissions": {"tools.execute:tool_a"}},
    "wildcard_role": {"role_permissions": {"tools.execute:*"}},
    "no_permission": {},
    "deny_override_beats_role": {
        "overrides": {"tools.execute:tool_a": 0},
        "role_permissions": {"tools.execute:tool_a"},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario_id", sorted(_SCENARIOS))
@pytest.mark.parametrize("check_id", [check[0] for check in _CHECKS])
async def test_check_permission_with_context_matches_legacy_path(scenario_id: str, check_id: str) -> None:
    _check_id, resource, action, resource_id = next(check for check in _CHECKS if check[0] == check_id)

    legacy = AuthNZRBAC(db_pool=FakeRBACPool(**_SCENARIOS[scenario_id]))
    legacy_result = await legacy.check_permission(_USER_ID, resource, action, resource_id)

    batched = AuthNZRBAC(db_pool=FakeRBACPool(**_SCENARIOS[scenario_id]))
    context = await batched.resolve_permission_context(_USER_ID)
    batched_result = batched.check_permission_with_context(context, resource, action, resource_id)

    assert batched_result == legacy_result


@pytest.mark.asyncio
async def test_exact_deny_override_beats_role_allow() -> None:
    pool = FakeRBACPool(overrides={"tools.execute:tool_a": 0}, role_permissions={"tools.execute:tool_a"})
    rbac = AuthNZRBAC(db_pool=pool)
    context = await rbac.resolve_permission_context(_USER_ID)

    assert rbac.check_permission_with_context(context, Resource.TOOL, Action.EXECUTE, "tool_a") is False


@pytest.mark.asyncio
async def test_resolve_permission_context_fail_safe_denies_all() -> None:
    rbac = AuthNZRBAC(db_pool=FakeRBACPool(explode=True))

    context = await rbac.resolve_permission_context(_USER_ID)

    assert context.denied_all is True
    for _check_id, resource, action, resource_id in _CHECKS:
        assert rbac.check_permission_with_context(context, resource, action, resource_id) is False
    # Parity: the legacy path also denies (fail-safe) when the pool explodes.
    legacy = AuthNZRBAC(db_pool=FakeRBACPool(explode=True))
    assert await legacy.check_permission(_USER_ID, Resource.TOOL, Action.EXECUTE, "tool_a") is False


@pytest.mark.asyncio
async def test_resolve_permission_context_without_user_makes_no_queries() -> None:
    pool = FakeRBACPool(is_admin=True)
    rbac = AuthNZRBAC(db_pool=pool)

    context = await rbac.resolve_permission_context(None)

    assert pool.calls == []
    assert rbac.check_permission_with_context(context, Resource.TOOL, Action.EXECUTE, "tool_a") is False


class _RBACToolModule(BaseModule):
    """Minimal module exposing a deterministic catalog of read-only tools."""

    async def on_initialize(self) -> None:
        return None

    async def on_shutdown(self) -> None:
        return None

    async def check_health(self) -> dict[str, bool]:
        return {"ok": True}

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        return {"ok": True}

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": f"rbac_batch.tool_{index}",
                "description": f"Batched RBAC probe tool {index}",
                "inputSchema": {"type": "object", "properties": {}},
            }
            for index in range(_TOOL_COUNT)
        ]


@pytest.mark.asyncio
async def test_tools_list_issues_exactly_three_rbac_queries() -> None:
    registry = get_module_registry()
    await registry.register_module(_MODULE_ID, _RBACToolModule, ModuleConfig(name=_MODULE_ID))
    try:
        pool = FakeRBACPool(role_permissions={"modules.read", "tools.execute:rbac_batch.tool_0"})
        proto = MCPProtocol()
        proto.rbac_policy = AuthNZRBAC(db_pool=pool)
        context = RequestContext(request_id="rbac-batch-count", user_id=_USER_ID, client_id="c1")
        request = MCPRequest(method="tools/list", params={}, id="rbac-batch-count")

        response = await proto.process_request(request, context)

        assert response.error is None
        tools = response.result["tools"]
        listed = {tool["name"]: tool["canExecute"] for tool in tools if tool["name"].startswith("rbac_batch.")}
        assert len(listed) == _TOOL_COUNT
        assert listed["rbac_batch.tool_0"] is True  # role-derived allow
        assert listed["rbac_batch.tool_1"] is False  # no matching permission

        kinds = [kind for kind, _sql, _params in pool.calls]
        assert len(pool.calls) == 3  # admin + user overrides + role permissions, independent of tool count
        assert kinds.count("fetchone") == 1  # admin check
        assert kinds.count("fetchall") == 2  # overrides + roles
        # The resolved context uses the normalized numeric user id.
        assert all(params == (int(_USER_ID),) for _kind, _sql, params in pool.calls)
    finally:
        with contextlib.suppress(Exception):
            await registry.unregister_module(_MODULE_ID)


@pytest.mark.asyncio
async def test_tools_list_trusted_claims_skip_rbac_queries() -> None:
    registry = get_module_registry()
    await registry.register_module(_MODULE_ID, _RBACToolModule, ModuleConfig(name=_MODULE_ID))
    try:
        pool = FakeRBACPool(is_admin=True)
        proto = MCPProtocol()
        proto.rbac_policy = AuthNZRBAC(db_pool=pool)
        context = RequestContext(
            request_id="rbac-batch-trusted",
            user_id=_USER_ID,
            client_id="c1",
            metadata={
                **_trusted_compat_claims_metadata(
                    auth_via="single_user_api_key",
                    compat_claims_source="mounted_http",
                ),
                # Trusted compat claims additionally require admin claims
                # (protocol_types._has_trusted_compat_claims).
                "roles": ["admin"],
            },
        )
        request = MCPRequest(method="tools/list", params={}, id="rbac-batch-trusted")

        response = await proto.process_request(request, context)

        assert response.error is None
        tools = response.result["tools"]
        listed = [tool["name"] for tool in tools if tool["name"].startswith("rbac_batch.")]
        assert len(listed) == _TOOL_COUNT
        # Trusted claims resolve via scopes only: the batched context must stay lazy.
        assert pool.calls == []
    finally:
        with contextlib.suppress(Exception):
            await registry.unregister_module(_MODULE_ID)


@pytest.mark.asyncio
async def test_resolve_permission_context_admin_short_circuits_after_one_query() -> None:
    pool = FakeRBACPool(is_admin=True, overrides={"tools.execute:tool_a": 0}, role_permissions={"media.read"})
    rbac = AuthNZRBAC(db_pool=pool)

    context = await rbac.resolve_permission_context(_USER_ID)

    assert context.is_admin is True
    assert len(pool.calls) == 1
    assert pool.calls[0][0] == "fetchone"
    assert rbac.check_permission_with_context(context, Resource.TOOL, Action.EXECUTE, "tool_a") is True


@pytest.mark.asyncio
async def test_tools_list_preserves_two_arg_permission_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = get_module_registry()
    await registry.register_module(_MODULE_ID, _RBACToolModule, ModuleConfig(name=_MODULE_ID))
    try:
        pool = FakeRBACPool(role_permissions={"modules.read"})
        proto = MCPProtocol()
        proto.rbac_policy = AuthNZRBAC(db_pool=pool)
        module_calls: list[str | None] = []
        tool_calls: list[str] = []

        async def _module_override(context: RequestContext, module_id: str | None) -> bool:
            module_calls.append(module_id)
            return module_id == _MODULE_ID

        async def _tool_override(context: RequestContext, tool_name: str, *, is_write: bool | None = None) -> bool:
            tool_calls.append(tool_name)
            return tool_name.endswith("_0")

        monkeypatch.setattr(proto, "_has_module_permission", _module_override)
        monkeypatch.setattr(proto, "_has_tool_permission", _tool_override)

        context = RequestContext(request_id="rbac-override-compat", user_id=_USER_ID, client_id="c1")
        request = MCPRequest(method="tools/list", params={}, id="rbac-override-compat")

        response = await proto.process_request(request, context)

        assert response.error is None
        listed = {
            tool["name"]: tool["canExecute"]
            for tool in response.result["tools"]
            if tool["name"].startswith("rbac_batch.")
        }
        assert len(listed) == _TOOL_COUNT
        assert listed["rbac_batch.tool_0"] is True
        assert listed["rbac_batch.tool_1"] is False
        assert _MODULE_ID in module_calls
        assert len(tool_calls) == _TOOL_COUNT
        assert pool.calls == []
    finally:
        with contextlib.suppress(Exception):
            await registry.unregister_module(_MODULE_ID)


@pytest.mark.asyncio
async def test_batched_rbac_check_keys_by_user_and_fails_safe() -> None:
    class _MultiUserPolicy:
        def __init__(self) -> None:
            self.resolved_users: list[str] = []

        async def resolve_permission_context(self, user_id: str) -> str:
            self.resolved_users.append(user_id)
            if user_id == "boom":
                raise RuntimeError("backend failure")
            return f"ctx:{user_id}"

        def check_permission_with_context(
            self,
            ctx: str,
            resource: Resource,
            action: Action,
            resource_id: str | None = None,
        ) -> bool:
            return ctx == "ctx:alice"

    proto = MCPProtocol()
    policy = _MultiUserPolicy()
    proto.rbac_policy = policy
    batched = proto._make_batched_rbac_check()
    assert batched is not None

    assert await batched(None, Resource.TOOL, Action.EXECUTE, "t1") is False
    assert await batched("", Resource.TOOL, Action.EXECUTE, "t1") is False
    assert await batched("alice", Resource.TOOL, Action.EXECUTE, "t1") is True
    assert await batched("alice", Resource.TOOL, Action.EXECUTE, "t2") is True
    assert await batched("bob", Resource.TOOL, Action.EXECUTE, "t1") is False
    assert await batched("boom", Resource.TOOL, Action.EXECUTE, "t1") is False
    assert policy.resolved_users == ["alice", "bob", "boom"]


@pytest.mark.asyncio
async def test_execution_started_during_discovery_uses_live_permissions() -> None:
    """A separate tools/call task must not inherit the listing's permission view."""
    pool = FakeRBACPool(role_permissions={"modules.read", "tools.execute:summary"})
    protocol = MCPProtocol()
    protocol.rbac_policy = AuthNZRBAC(db_pool=pool)
    module = _RBACToolModule(ModuleConfig(name=_MODULE_ID))
    protocol.module_registry = SimpleNamespace(
        get_all_modules=AsyncMock(return_value={_MODULE_ID: module}),
        find_module_for_tool=AsyncMock(return_value=None),
    )
    listed_context = RequestContext(request_id="list", user_id=_USER_ID)
    live_context = RequestContext(request_id="call", user_id=_USER_ID)
    call = MCPRequest(method="tools/call", params={"name": "summary"}, id="call")
    decisions = []

    async def load_tools() -> list[dict[str, Any]]:
        # Module visibility has already resolved the listing's permissions.
        pool.overrides["tools.execute:summary"] = 0
        decisions.append(await asyncio.create_task(protocol._check_authorization(call, live_context)))
        response = await asyncio.create_task(protocol.process_request(call, live_context))
        assert response.error is not None
        assert response.error.code == -32001
        return [{"name": "summary", "inputSchema": {"type": "object"}}]

    module.get_tools = AsyncMock(side_effect=load_tools)
    first = await protocol._handle_tools_list({}, listed_context)
    assert first["tools"][0]["canExecute"] is True
    assert decisions == [False]
    second = await protocol._handle_tools_list({}, listed_context)
    assert second["tools"][0]["canExecute"] is False


@pytest.mark.asyncio
async def test_listing_respects_custom_scalar_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embedders can supply their own scalar check even with a batch-capable policy."""
    protocol = MCPProtocol()
    pool = FakeRBACPool(is_admin=True)
    protocol.rbac_policy = AuthNZRBAC(db_pool=pool)
    module = _RBACToolModule(ModuleConfig(name=_MODULE_ID))
    protocol.module_registry = SimpleNamespace(get_all_modules=AsyncMock(return_value={_MODULE_ID: module}))
    custom_check = AsyncMock(return_value=False)
    monkeypatch.setattr(protocol, "_rbac_check", custom_check)
    result = await protocol._handle_tools_list({}, RequestContext(request_id="list", user_id=_USER_ID))
    assert result["tools"] == []
    custom_check.assert_awaited_once()
    assert not pool.calls

    async def selective_check(
        _user_id: str | None,
        resource: Resource,
        _action: Action,
        resource_id: str | None = None,
    ) -> bool:
        if resource is Resource.MODULE:
            return True
        return resource is Resource.TOOL and resource_id == "rbac_batch.tool_0"

    monkeypatch.setattr(protocol, "_rbac_check", selective_check)
    listed = await protocol._handle_tools_list({}, RequestContext(request_id="list-2", user_id=_USER_ID))
    tool_map = {tool["name"]: tool["canExecute"] for tool in listed["tools"]}
    assert tool_map["rbac_batch.tool_0"] is True
    assert any(not allowed for name, allowed in tool_map.items() if name != "rbac_batch.tool_0")
    assert all(not allowed for name, allowed in tool_map.items() if name != "rbac_batch.tool_0")
    assert not pool.calls
