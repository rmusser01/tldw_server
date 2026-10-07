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

import contextlib
from typing import Any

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
