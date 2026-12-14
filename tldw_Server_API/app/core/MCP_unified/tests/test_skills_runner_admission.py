"""Mounted authorization and dispatch for the opt-in Skills runner."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityResolver
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.adapters.tldw_runtime import build_default_runtime_dependencies
from tldw_Server_API.app.core.MCP_unified.auth.rate_limiter import RateLimitExceeded
from tldw_Server_API.app.core.MCP_unified.interfaces.model_completion import (
    ModelCompletionCapabilities,
    ModelCompletionFailure,
    ModelCompletionResult,
    ModelFailureDomain,
)
from tldw_Server_API.app.core.MCP_unified.interfaces.runtime import AuthenticatedIdentity
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.protocol_types import (
    AuthenticatedExecutionScope,
    InvalidParamsException,
    RequestContext,
)
from tldw_Server_API.app.core.MCP_unified.server import MCPServer
from tldw_Server_API.app.core.Skills.skills_service import SkillsService
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services.mcp_hub_approval_service import McpHubApprovalService

pytestmark = pytest.mark.integration
_CONFIG = Path(__file__).resolve().parents[4] / "Config_Files" / "mcp_modules.yaml"


def _entry():
    data = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    return next(m for m in data["modules"] if m["id"] == "skills_runner") | {"enabled": True}


@pytest.fixture
def host(tmp_path, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData

    monkeypatch.setenv("MCP_ENABLE_MEDIA_MODULE", "false")
    monkeypatch.delenv("MCP_MODULES", raising=False)
    monkeypatch.setenv("MCP_SKILLS_RUNNER_PROVIDER", "openai")
    monkeypatch.setenv("MCP_SKILLS_RUNNER_MODEL", "private-selector")
    monkeypatch.setenv("MCP_HUB_POLICY_ENFORCEMENT_ENABLED", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "42" / "ChaChaNotes.db"
    config = tmp_path / "modules.yaml"
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(config))
    deps = build_default_runtime_dependencies()
    deps.module_registry = ModuleRegistry()
    deps.tool_use_recorder = Mock(record_tool_use=AsyncMock())
    deps.metrics_collector = Mock()
    deps.auth_provider = Mock(
        is_authnz_access_token=Mock(return_value=True),
        authenticate_authnz_websocket_token=AsyncMock(
            return_value=AuthenticatedIdentity(user_id="42", roles=["admin"], permissions=["*"])
        ),
    )
    deps.rbac_policy = Mock(check_permission=AsyncMock(return_value=True))
    deps.rate_limiter = Mock(check_rate_limit=AsyncMock(return_value=None))
    deps.tool_call_hook_manager = Mock(
        before_tool_call=AsyncMock(return_value=None), after_tool_call=AsyncMock(return_value=None)
    )
    rules = [{"pattern": "Skill(review)", "outcome": "allow"}]
    policy = {
        "enabled": True,
        "selected_assignment_id": 41,
        "allowed_tools": ["skills.run"],
        "denied_tools": [],
        "policy_document": {"permission_rules": rules},
    }
    deps.effective_policy_resolver = Mock(resolve_for_context=AsyncMock(return_value=policy))
    repo = Mock(
        get_approval_policy=AsyncMock(return_value={"is_active": True, "mode": "allow_silently"}),
        find_active_approval_decision=AsyncMock(return_value=None),
    )
    deps.approval_evaluator = McpHubApprovalService(repo)
    resolver = Mock(return_value=None)
    port = Mock(
        capabilities=ModelCompletionCapabilities(True, True, True, True, True),
        is_healthy=Mock(return_value=True),
        complete=AsyncMock(return_value=ModelCompletionResult("private-output")),
        shutdown=AsyncMock(),
        wait_for_shutdown_completion=AsyncMock(),
    )
    factory = Mock(return_value=port)
    deps.model_completion_port_factory = factory
    server = MCPServer(dependencies=deps)
    monkeypatch.setattr(app_services(), "mcp_server", server)
    auth = endpoint.McpAuthContext(
        user=TokenData(sub="42", roles=["admin"], permissions=["*"]),
        principal=None,
        api_key_info=None,
        raw_api_key=None,
    )

    async def authenticated():
        return auth

    async def start(entry):
        config.write_text(yaml.safe_dump({"modules": [entry]}), encoding="utf-8")
        await server._register_default_modules()
        server.initialized = True

    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_auth_context] = authenticated
    return SimpleNamespace(
        app=app,
        deps=deps,
        path=path,
        start=start,
        server=server,
        auth=auth,
        factory=factory,
        port=port,
        resolver=resolver,
        policy=policy,
        rules=rules,
        repo=repo,
    )


@pytest.fixture
async def running(host):
    h = host
    h.deps.module_config_provider.skill_integrity_resolver = h.resolver
    await h.start(_entry())
    try:
        h.factory.assert_called_once()
        assert h.factory.call_args.args[0].model == "private-selector"
        directory = h.path.parent / "skills" / "review"
        directory.mkdir(parents=True)
        raw = b"---\ncontext: fork\n---\nprivate-instructions $ARGUMENTS"
        (directory / "SKILL.md").write_bytes(raw)
        db = CharactersRAGDB(h.path, client_id="42")
        try:
            service = SkillsService(42, h.path.parent, db)
            resolver = ContextIntegrityResolver(ContextIntegrityBootState("enforce", False, None, None))
            resolver.approve_asset_digest(
                service._skill_asset_id("review"), digest=service._skill_digest("review", {"SKILL.md": raw})
            )
        finally:
            db.close_all_connections()
        h.resolver.return_value = resolver

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app), base_url="http://testserver") as client:

            async def rpc(method, params):
                response = await client.post(
                    "/api/v1/mcp/request",
                    json={
                        "jsonrpc": "2.0",
                        "method": method,
                        "id": "runner",
                        "params": params,
                    },
                )
                assert response.status_code == 200
                return response.json()

            async def call(name="review", text="private-argument", key=None):
                params = {"name": "skills.run", "arguments": {"skill_name": name, "arguments": text}}
                if key is not None:
                    params["idempotencyKey"] = key
                return await rpc("tools/call", params)

            h.call = call
            h.rpc = rpc
            h.client = client
            yield h
    finally:
        await h.server.shutdown()


def test_host_resolver_observes_late_lifespan_publication(monkeypatch):
    from tldw_Server_API.app.core.Context_Integrity import resolver

    publication = Mock(side_effect=[None, object()])
    monkeypatch.setattr(resolver, "get_global_context_integrity_resolver", publication)
    provider = build_default_runtime_dependencies().module_config_provider
    publication.assert_not_called()
    assert provider.skill_integrity_resolver() is None
    assert provider.skill_integrity_resolver() is not None


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_concurrent": True},
        {"max_concurrent": 0},
        {"max_concurrent": 1000000},
        {"max_retries": 1},
        {"timeout_seconds": 70},
        {"enabled": "true"},
        {"settings": {"provider": "openai", "model": " "}},
        {"settings": {"provider": "openai", "model": "m", "api_key": "private-key"}},
        {"settings": {"provider": "openai", "model": "m", "fallback": ["other"]}},
        {"settings": {"provider": "openai", "model": "m", "max_output_chars": False}},
    ],
)
async def test_misconfiguration_never_builds_port(host, overrides):
    await host.start(_entry() | overrides)
    host.factory.assert_not_called()
    assert await host.deps.module_registry.find_module_for_tool("skills.run") is None


async def test_enabled_mounted_catalog_and_replay(running):
    h = running
    listing = await h.rpc("tools/list", {})
    tool = next(item for item in listing["result"]["tools"] if item["name"] == "skills.run")
    assert tool["canExecute"] is True
    assert tool["annotations"]["readOnlyHint"] is False
    assert all(tool["metadata"][k] is True for k in ("write_capable", "uses_network", "rate_limit_fail_closed"))
    logs = []
    sink = logger.add(logs.append, level="DEBUG")
    try:
        first = await h.call(key="one")
        assert "result" in first
        assert "private-output" in json.dumps(first["result"])
        assert set(first["result"]["content"][0]["json"]) == {
            "status",
            "skill_name",
            "skill_version",
            "execution_mode",
            "output",
            "tools_used",
            "supporting_files_used",
            "dry_run",
        }
        assert first["result"]["eval"]["tool_name"] == "skills.run"
        replay = await h.call(key="one")
        assert replay["result"] == first["result"]
        post = h.deps.tool_call_hook_manager.after_tool_call
        post.assert_awaited_once()
        events = h.deps.tool_use_recorder.record_tool_use.await_args_list
        assert [event.args[0].execution_origin for event in events] == ["executed", "cached"]
        h.deps.metrics_collector.record_idempotency_hit.assert_called_once()
        assert any(log.record["extra"].get("audit") and log.record["extra"]["status"] == "success" for log in logs)
        assert post.await_args_list[0].args[0].status == "success"
        assert post.await_args_list[0].args[0].is_write is True
        conflict = await h.call(key="one", text="different")
        assert "error" in conflict
        h.port.complete.assert_awaited_once()
        h.auth.execution_scope = AuthenticatedExecutionScope(active_team_id=7, active_org_id=8)
        assert "result" in await h.call(key="one")
        assert h.port.complete.await_count == 2
        assert h.port.complete.call_args.args[1].active_team_id == 7
        h.rules.clear()
        assert "error" in await h.call(key="one")
        assert h.port.complete.await_count == 2
        assert events[-1].args[0].execution_origin == "failed_before_execution"
    finally:
        logger.remove(sink)
    for sensitive in ("private-output", "private-argument", "private-instructions", "private-selector"):
        assert sensitive not in "".join(logs)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "disabled",
        "unmatched",
        "deny",
        "malformed",
        "tool",
        "write",
        "hook",
        "unavailable",
        "read",
        "rbac",
        "governance",
        "unassigned",
        "no-tools",
        "ask-without-policy",
        "inactive",
        "approval-error",
        "tool-rule",
        "scope",
    ],
)
async def test_policy_denials_precede_capture(running, case, monkeypatch):
    h = running
    if case == "missing":
        h.rules.clear()
    elif case == "disabled":
        h.policy["enabled"] = False
    elif case == "unmatched":
        h.rules[0]["pattern"] = "Skill(other)"
    elif case == "deny":
        h.rules.append({"pattern": "Skill(review)", "outcome": "deny"})
    elif case == "malformed":
        h.rules[0]["outcome"] = "maybe"
    elif case == "tool":
        h.policy["denied_tools"] = ["skills.run"]
    elif case == "write":
        monkeypatch.setattr(h.server.config, "disable_write_tools", True)
    elif case == "hook":
        h.deps.tool_call_hook_manager.before_tool_call.return_value = {"action": "deny"}
    elif case == "unavailable":
        h.deps.effective_policy_resolver.resolve_for_context.side_effect = RuntimeError("private-failure")
    elif case == "read":
        h.auth.api_key_info = {"scopes": ["read"]}
    elif case == "rbac":
        h.deps.rbac_policy.check_permission.return_value = False
    elif case == "governance":
        monkeypatch.setattr(
            h.server.protocol, "_run_governance_preflight", AsyncMock(side_effect=PermissionError("blocked"))
        )
    elif case == "scope":
        h.auth.user.permissions = ["mcp:tool:skills.get"]
    elif case == "unassigned":
        h.policy["selected_assignment_id"] = None
    elif case == "no-tools":
        h.policy["allowed_tools"] = []
    elif case == "tool-rule":
        h.rules.append({"pattern": "skills.run", "outcome": "deny"})
    elif case == "approval-error":
        monkeypatch.setattr(h.deps.approval_evaluator, "evaluate_tool_call", AsyncMock(side_effect=RuntimeError))
    elif case in ("ask-without-policy", "inactive"):
        h.rules[0]["outcome"] = "ask"
        if case == "inactive":
            h.policy["approval_policy_id"] = 11
            h.repo.get_approval_policy.return_value = {"is_active": False}
    response = await h.call()
    assert "error" in response
    h.resolver.assert_not_called()
    h.port.complete.assert_not_called()


async def test_runner_rejects_implicit_string_grants_even_in_mixed_rule_lists(running):
    running.rules.append("Skill(review)")
    assert (await running.call())["error"]["code"] == -32001
    running.port.complete.assert_not_called()


async def test_ask_uses_matching_scope_and_never_elevates_tool_denial(running):
    h = running
    h.rules[0]["outcome"] = "ask"
    h.rules.append({"pattern": "Skill(another)", "outcome": "ask"})
    h.policy["approval_policy_id"] = 11
    rejected = await h.call()
    assert rejected["error"]["data"]["approval"]["reason"] == "skill_permission_required"
    assert "private-argument" not in json.dumps(rejected)
    original = h.repo.find_active_approval_decision.call_args.kwargs

    def match(**kwargs):
        if all(
            kwargs[key] == original[key]
            for key in ("approval_policy_id", "scope_key", "tool_name", "context_key", "conversation_id")
        ):
            return {"decision": "approved", "consume_on_match": False}
        return None

    h.repo.find_active_approval_decision.side_effect = match
    assert "result" in await h.call(key="approval")
    assert "approval" in (await h.call(name="another"))["error"]["data"]
    assert "approval" in (await h.call(text="other"))["error"]["data"]
    h.auth.execution_scope = AuthenticatedExecutionScope(active_team_id=9)
    assert "approval" in (await h.call())["error"]["data"]
    h.auth.execution_scope = None
    h.policy["selected_assignment_id"] = 42
    assert "approval" in (await h.call(key="approval"))["error"]["data"]
    h.policy["selected_assignment_id"] = 41
    h.policy["denied_tools"] = ["skills.run"]
    assert "error" in await h.call()
    h.port.complete.assert_awaited_once()


async def test_failed_result_not_replayed_and_resolver_is_late_bound(running):
    h = running
    resolver = h.resolver.return_value
    h.resolver.return_value = None
    assert "skills_unavailable" in json.dumps(await h.call(key="attempt"))
    h.port.complete.assert_not_called()
    h.resolver.return_value = resolver
    h.port.complete.side_effect = ModelCompletionFailure("model_quota_exceeded", ModelFailureDomain.REQUEST)
    assert "skill_run_quota_exceeded" in json.dumps(await h.call(key="attempt"))
    assert h.deps.tool_call_hook_manager.after_tool_call.await_args.args[0].status == "failure"
    h.port.complete.side_effect = None
    assert "private-output" in json.dumps(await h.call(key="attempt"))
    assert h.port.complete.await_count == 2


async def test_http_execution_replays_original_version_until_new_key(running):
    h = running
    body = {"tool_name": "skills.run", "arguments": {"skill_name": "review"}, "idempotencyKey": "one"}

    async def execute(payload):
        response = await h.client.post("/api/v1/mcp/tools/execute", json=payload)
        assert response.status_code == 200
        return response.json()["result"]["content"][0]["json"]

    first = await execute(body)
    raw = b"---\ncontext: fork\n---\nrevised instructions"
    (h.path.parent / "skills" / "review" / "SKILL.md").write_bytes(raw)
    from tldw_Server_API.app.core.Skills.skills_service import skill_asset_id, skill_digest

    h.resolver.return_value.approve_asset_digest(
        skill_asset_id(42, "review"), digest=skill_digest(42, "review", {"SKILL.md": raw})
    )
    assert await execute(body) == first
    h.port.complete.assert_awaited_once()
    conflict = await h.client.post(
        "/api/v1/mcp/tools/execute", json=body | {"arguments": {"skill_name": "review", "arguments": "different"}}
    )
    assert conflict.status_code == 400
    latest = await execute(body | {"idempotencyKey": "two"})
    assert latest["skill_version"] == first["skill_version"] + 1
    assert h.port.complete.await_count == 2


async def test_request_identifiers_are_not_logged_or_traced(running, monkeypatch):
    from tldw_Server_API.app.core.MCP_unified import MCPRequest

    h = running
    observed = []

    def trace(name, attributes):
        observed.append((name, attributes))
        return nullcontext(Mock())

    monkeypatch.setattr(h.server.protocol.telemetry, "trace_context", trace)
    sink = logger.add(lambda msg: observed.append((str(msg), msg.record["extra"])), level="DEBUG")
    try:
        result = await h.server.handle_http_request(
            MCPRequest(
                method="tools/call",
                id="private-request-id",
                params={"name": "skills.run", "arguments": {"skill_name": "review"}},
            ),
            client_id="private-client-id",
            user_id="42",
            metadata={"mcp_policy_context_enabled": True},
        )
        assert result.id == "private-request-id" and result.result
        with TestClient(h.app) as client:
            with client.websocket_connect(
                "/api/v1/mcp/ws?client_id=private-client-id", headers={"Authorization": "Bearer test"}
            ) as ws:
                ws.send_json({"jsonrpc": "2.0", "method": "ping", "id": "private-request-id"})
                assert ws.receive_json()["id"] == "private-request-id"
        assert any("WebSocket cleanup complete" in name for name, _ in observed)
    finally:
        logger.remove(sink)
    assert {"mcp.request", "mcp.tool_call"} <= {name for name, _ in observed}
    assert "private-request-id" not in repr(observed)
    assert "private-client-id" not in repr(observed)


@pytest.mark.parametrize("blocked", [False, True])
async def test_mounted_path_resolution_keeps_storage_paths_private(running, monkeypatch, tmp_path, blocked):
    root = tmp_path / "private-storage-root"
    if blocked:
        root.touch()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(root))
    logs = []
    sink = logger.add(lambda msg: logs.append((str(msg), msg.record["extra"])), level="DEBUG")
    try:
        response = await running.call()
    finally:
        logger.remove(sink)
    running.port.complete.assert_not_called()
    assert str(root) not in repr(logs)
    assert response["result"]["content"][0]["json"]["reason_code"] == (
        "skills_unavailable" if blocked else "skill_not_found"
    )


async def test_execute_binds_approval_to_the_mcp_session(running):
    running.rules[0]["outcome"] = "ask"
    running.policy["approval_policy_id"] = 11
    for session in ("conversation-a", "conversation-b"):
        response = await running.client.post(
            "/api/v1/mcp/tools/execute",
            headers={"mcp-session-id": session},
            json={"tool_name": "skills.run", "arguments": {"skill_name": "review"}},
        )
        assert response.status_code == 403
        assert running.repo.find_active_approval_decision.call_args.kwargs["conversation_id"] == session
        assert response.json()["detail"]["approval"]["conversation_id"] == session
    running.port.complete.assert_not_called()


async def test_execute_preserves_approval_challenge(running):
    h = running
    h.rules[0]["outcome"] = "ask"
    h.policy["approval_policy_id"] = 11
    execute = await h.client.post(
        "/api/v1/mcp/tools/execute",
        json={"tool_name": "skills.run", "arguments": {"skill_name": "review", "arguments": "private-argument"}},
    )
    assert execute.status_code == 403
    detail = execute.json()["detail"]
    assert detail["reason_code"] == "approval_required"
    challenge = detail["approval"]
    assert challenge["approval_policy_id"] == 11
    assert challenge["scope_key"] == h.repo.find_active_approval_decision.call_args.kwargs["scope_key"]
    assert "private-argument" not in execute.text
    h.port.complete.assert_not_called()


@pytest.mark.parametrize("case", ["factory", "unhealthy", "unsupported", "lost-health"])
async def test_port_qualification_and_cleanup(host, case):
    if case == "factory":
        host.factory.side_effect = RuntimeError("private-factory")
    elif case == "unhealthy":
        host.port.is_healthy.return_value = False
    elif case == "lost-health":
        host.port.is_healthy.side_effect = [True, False]
    else:
        host.port.capabilities = ModelCompletionCapabilities(True, False, True, True, True)
    logs = []
    sink = logger.add(logs.append)
    try:
        await host.start(_entry())
    finally:
        logger.remove(sink)
    assert "private-" not in "".join(logs)
    assert await host.deps.module_registry.find_module_for_tool("skills.run") is None
    if case != "factory":
        host.port.shutdown.assert_awaited_once()
        host.port.wait_for_shutdown_completion.assert_awaited_once()


@pytest.mark.parametrize("outage", [True, False])
async def test_rate_limit_prevents_capture(running, outage):
    h = running

    def limit(key, **kwargs):
        if ":tool:skills.run:" in key:
            if outage:
                raise RuntimeError("private-rate")
            raise RateLimitExceeded(10)

    h.deps.rate_limiter.check_rate_limit.side_effect = limit
    if outage:
        result = await h.call(key="blocked")
        assert "rate_limit_unavailable" in json.dumps(result)
        assert "private-rate" not in json.dumps(result)
    else:
        result = await h.client.post(
            "/api/v1/mcp/request",
            json={
                "jsonrpc": "2.0",
                "method": "tools/call",
                "id": 1,
                "params": {"name": "skills.run", "arguments": {"skill_name": "review"}},
            },
        )
        assert result.status_code == 429
    h.resolver.assert_not_called()
    h.port.complete.assert_not_called()


async def test_consumed_lease_cannot_replay_success(running):
    h = running
    h.rules[0]["outcome"] = "ask"
    h.policy["approval_policy_id"] = 11
    h.repo.find_active_approval_decision.return_value = {"decision": "approved", "consume_on_match": True}
    h.repo.consume_active_approval_decision = AsyncMock(side_effect=[{"decision": "approved"}, None])
    assert "result" in await h.call(key="once")
    assert "approval" in (await h.call(key="once"))["error"]["data"]
    h.port.complete.assert_awaited_once()


async def test_runner_shutdown_is_registry_owned(running):
    await running.server.shutdown()
    running.port.shutdown.assert_awaited_once()
    running.port.wait_for_shutdown_completion.assert_awaited_once()


async def test_batch_execute_and_websocket_require_skill_permission(running):
    h = running
    h.rules[0]["pattern"] = "Skill(other)"
    params = {"name": "skills.run", "arguments": {"skill_name": "review"}}
    request = {"jsonrpc": "2.0", "method": "tools/call", "params": params, "id": "check"}
    batch = await h.client.post("/api/v1/mcp/request/batch", json=[request])
    assert batch.json()[0]["error"]["code"] == -32001
    execute = await h.client.post(
        "/api/v1/mcp/tools/execute", json={"tool_name": "skills.run", "arguments": params["arguments"]}
    )
    assert execute.status_code == 403
    with TestClient(h.app) as client:
        with client.websocket_connect(
            "/api/v1/mcp/ws?client_id=skills-test", headers={"Authorization": "Bearer test"}
        ) as ws:
            ws.send_json(request)
            assert ws.receive_json()["error"]["code"] == -32001
    assert h.deps.effective_policy_resolver.resolve_for_context.await_count == 3
    h.resolver.assert_not_called()
    h.port.complete.assert_not_called()


async def test_hub_assignment_uses_authenticated_active_scope_only(running):
    from tldw_Server_API.app.core.MCP_unified.adapters.tldw_policy import _load_mcp_hub_policy_resolver_module

    h = running
    assignment = {
        "id": 41,
        "target_type": "default",
        "owner_scope_type": "team",
        "owner_scope_id": 7,
        "inline_policy_document": {"allowed_tools": ["skills.run"], "permission_rules": h.rules},
    }

    def assignments(*, owner_scope_type, owner_scope_id, **kwargs):
        return [assignment] if (owner_scope_type, owner_scope_id) == ("team", 7) else []

    repo = Mock(
        list_policy_assignments=AsyncMock(side_effect=assignments),
        get_policy_override_by_assignment=AsyncMock(return_value=None),
        list_policy_assignment_workspaces=AsyncMock(return_value=[]),
    )
    resolver = _load_mcp_hub_policy_resolver_module().McpHubPolicyResolver(repo)
    h.deps.effective_policy_resolver.resolve_for_context.side_effect = resolver.resolve_for_context
    h.auth.execution_scope = AuthenticatedExecutionScope(active_team_id=7)

    async def listed():
        catalog = await h.rpc("tools/list", {})
        return next(item["canExecute"] for item in catalog["result"]["tools"] if item["name"] == "skills.run")

    assert await listed() is True
    assert "result" in await h.call(key="active")
    h.auth.execution_scope = AuthenticatedExecutionScope(active_team_id=8)
    assert await listed() is False
    assert (await h.call(key="active"))["error"]["code"] == -32001
    context = RequestContext(
        "runner",
        user_id="42",
        metadata={"mcp_policy_context_enabled": True, "team_id": 7, "team_ids": [7]},
        db_paths={"chacha": str(h.path)},
    )
    with pytest.raises(PermissionError):
        await h.server.protocol.prepare_tool_call(
            {"name": "skills.run", "arguments": {"skill_name": "review"}}, context
        )
    h.port.complete.assert_awaited_once()


async def test_prepared_runner_rejects_changed_scope_and_refreshes_policy(running):
    h = running
    protocol = h.server.protocol
    context = RequestContext(
        "runner", user_id="42", metadata={"mcp_policy_context_enabled": True}, db_paths={"chacha": str(h.path)}
    )
    params = {"name": "skills.run", "arguments": {"skill_name": "review"}}
    prepared = await protocol.prepare_tool_call(params, context, idempotency_key="bound")
    context.server_auth_scope = AuthenticatedExecutionScope(active_team_id=9)
    with pytest.raises(InvalidParamsException):
        await protocol.execute_prepared_tool_call(prepared)
    h.deps.effective_policy_resolver.resolve_for_context.return_value = None
    with pytest.raises(PermissionError):
        await protocol.prepare_tool_call(params, context, idempotency_key="bound")
    h.port.complete.assert_not_called()
