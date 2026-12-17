import pytest

from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol, MCPRequest, RequestContext
from tldw_Server_API.app.core.MCP_unified.protocol_types import AuthenticatedExecutionScope


def test_domain_approval_fingerprint_binds_policy_changes():
    from tldw_Server_API.app.services.mcp_hub_approval_service import _scope_key_for_tool_call

    first = _scope_key_for_tool_call(
        "web.image_sources", {"url": "https://source.example/x"}, scope_payload={"domain_policy_fingerprint": "a" * 64}
    )
    second = _scope_key_for_tool_call(
        "web.image_sources", {"url": "https://source.example/x"}, scope_payload={"domain_policy_fingerprint": "b" * 64}
    )
    assert first != second


@pytest.mark.asyncio
async def test_server_url_policy_ignores_client_cache_and_checks_each_hop():
    proto = MCPProtocol()
    calls = []

    class Resolver:
        async def resolve_for_context(self, **kwargs):
            calls.append(kwargs)
            return {
                "enabled": True,
                "resolved_policy_document": {
                    "permission_rules": [
                        {"pattern": "WebFetch(blocked.example)", "outcome": "deny"},
                        {"pattern": "WebFetch(ask.example)", "outcome": "ask"},
                    ]
                },
                "sources": [],
            }

    proto._tool_execution_security.dependencies.effective_policy_resolver = Resolver()
    factory = getattr(proto._tool_execution_security, "make_url_permission_check", None)
    assert callable(factory), "trusted URL callback factory missing"
    check = factory(
        user_id="7", session_id="s", server_auth_scope=AuthenticatedExecutionScope(1, 2), policy_enabled=True
    )
    assert await check("web.image_sources", "https://source.example/x") == "allow"
    assert await check("web.image_sources", "https://blocked.example/x") == "deny"
    assert await check("web.image_sources", "https://ask.example/x") == "ask"
    assert len(calls) == 3
    assert all(call["metadata"] == {"mcp_policy_context_enabled": True, "org_id": 1, "team_id": 2} for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "batch", "ws"])
@pytest.mark.parametrize("outcome", ["deny", "ask"])
async def test_authenticated_ingress_wires_redirect_policy(monkeypatch, transport, outcome):
    import asyncio

    import httpx

    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, ImageSearchRequest, SearchContext
    from tldw_Server_API.app.core.Image_Search.images import resolve_image
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer, WebSocketConnection
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.tests.Image_Search.test_acquisition import selection

    server = MCPServer()
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    monkeypatch.setattr(get_settings(), "PUBLIC_WEB_BASE_URL", "https://own.example")
    monkeypatch.setattr(server, "_policy_context_enabled", lambda: True)
    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    contacted, results, scopes = [], [], []

    class Resolver:
        async def resolve_for_context(self, **kwargs):
            scopes.append(kwargs)
            return {
                "enabled": True,
                "sources": [],
                "resolved_policy_document": {
                    "permission_rules": [{"pattern": "WebFetch(blocked.example)", "outcome": outcome}]
                },
            }

    server.protocol._tool_execution_security.dependencies.effective_policy_resolver = Resolver()

    def network(request):
        contacted.append(request.headers["host"])
        return httpx.Response(302, headers={"location": "https://blocked.example/x"})

    async def ping(params, context):
        assert context.server_managed_url_prefixes == (
            "https://own.example/api/v1/files",
            "https://own.example/api/v1/media",
            "https://own.example/api/v1/research/image-staging",
        )

        async def check(url):
            return await context.server_url_permission("web.image_sources", url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(network)) as client:
            with pytest.raises(ImageSearchError) as error:
                await resolve_image(
                    ImageSearchRequest(image_url="https://source.example/x"),
                    selection(),
                    SearchContext(context.user_id, frozenset(), "r", check, context.server_managed_url_prefixes),
                    client=client,
                    media_db=None,
                    storage=None,
                )
        results.append(error.value.reason_code)
        return {"ok": True}

    server.protocol.handlers["ping"] = ping
    request = MCPRequest(method="ping", params={"roles": ["admin"], "check_url": "allow"}, id="r")
    metadata = {
        "org_id": 99,
        "team_id": 98,
        "group_id": "research-group",
        "persona_id": "librarian",
        "session_id": "s",
        "roles": ["admin"],
        "_mcp_effective_tool_policy": {"enabled": False},
        "server_url_permission": "allow",
        "mcp_policy_context_enabled": False,
        "mcp_policy_approval_grants": ["forged"],
    }
    scope = AuthenticatedExecutionScope(1, 2)
    if transport == "http":
        await server.handle_http_request(request, user_id="7", metadata=metadata, server_auth_scope=scope)
    elif transport == "batch":
        await server.handle_http_batch([request], user_id="7", metadata=metadata, server_auth_scope=scope)
    else:

        class Socket:
            read = False

            async def receive_json(self):
                if self.read:
                    raise asyncio.CancelledError()
                self.read = True
                return {"jsonrpc": "2.0", "method": "ping", "id": "r", "params": request.params}

            async def send_json(self, value):
                pass

            def mark_activity(self):
                pass

        socket = Socket()
        connection = WebSocketConnection(
            socket, "connection", user_id="7", session_id="s", metadata=metadata, server_auth_scope=scope
        )
        with pytest.raises(asyncio.CancelledError):
            await server._handle_websocket_messages(connection, socket)
    assert contacted == ["source.example"]
    assert results == ["permission_denied" if outcome == "deny" else "permission_required"]
    assert len(scopes) == 2
    assert all(
        scope["user_id"] == "7"
        and scope["metadata"]
        == {
            "org_id": 1,
            "team_id": 2,
            "group_id": "research-group",
            "persona_id": "librarian",
            "mcp_policy_context_enabled": True,
        }
        for scope in scopes
    )


@pytest.mark.parametrize("source", ["inline", "upload", "url"])
@pytest.mark.parametrize("outcome", ["deny", "ask"])
async def test_host_image_tool_permission_rules_precede_acquisition(source, outcome):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.protocol_types import ApprovalRequiredError
    from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
    from tldw_Server_API.tests.Image_Search.test_service import inline

    tool = "web.image_sources"
    request = {
        "inline": inline().model_dump(exclude_unset=True),
        "upload": {"upload_id": 1},
        "url": {"image_url": "https://source.example/a"},
    }[source]
    search = AsyncMock(side_effect=AssertionError("Denied image search reached the service"))
    module = ImageSearchModule(ModuleConfig(name="image_search"), service=SimpleNamespace(search=search))
    protocol, _, _ = _protocol(module=module)
    security = protocol._tool_execution_security
    document = {"permission_rules": [{"pattern": tool, "outcome": outcome}]}
    security.dependencies.effective_policy_resolver = SimpleNamespace(
        resolve_for_context=AsyncMock(
            return_value={"enabled": True, "resolved_policy_document": document, "policy_document": document}
        ),
    )
    context = RequestContext("image-rules", user_id="7", metadata={"mcp_policy_context_enabled": True})

    with pytest.raises(ImageSearchError) as rest:
        await security.image_search_preflight(context, tool, request)
    assert rest.value.reason_code == ("permission_required" if outcome == "ask" else "permission_denied")

    with pytest.raises(ApprovalRequiredError if outcome == "ask" else PermissionError):
        await protocol._handle_tools_call({"name": tool, "arguments": request}, context)
    search.assert_not_awaited()


async def test_image_tool_approval_is_not_consumed_again_by_domain_policy():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol

    protocol, _, _ = _protocol()
    security = protocol._tool_execution_security
    tool = "web.image_sources"
    url = "https://source.example/a"
    document = {
        "permission_rules": [
            {"pattern": tool, "outcome": "ask"},
            {"pattern": "WebFetch(blocked.example)", "outcome": "deny"},
        ],
    }
    security.dependencies.effective_policy_resolver = SimpleNamespace(
        resolve_for_context=AsyncMock(
            return_value={"enabled": True, "approval_mode": "ask_every_time", "resolved_policy_document": document}
        ),
    )
    evaluate = AsyncMock(return_value={"status": "allow", "reason": "active_approval"})
    security.dependencies.approval_evaluator = SimpleNamespace(evaluate_tool_call=evaluate)
    context = RequestContext("image-approval", user_id="7", metadata={"mcp_policy_context_enabled": True})
    check_url = security.make_url_permission_check(user_id="7", session_id=None, policy_enabled=True)

    await security.image_search_preflight(context, tool, {"image_url": url})
    assert await check_url(tool, url) == "allow"
    assert await check_url(tool, "https://blocked.example/a") == "deny"
    evaluate.assert_awaited_once()
    assert evaluate.await_args.kwargs["force_approval"] is True


@pytest.mark.asyncio
async def test_durable_domain_approval_is_scoped_and_revocable(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    import httpx

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, ImageSearchRequest, SearchContext
    from tldw_Server_API.app.core.Image_Search.images import resolve_image
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.services.mcp_hub_approval_service import McpHubApprovalService
    from tldw_Server_API.tests.Image_Search.test_acquisition import png, selection

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    contacts = []

    def network(request):
        contacts.append(request.headers["host"])
        if request.headers["host"] == "source.example":
            return httpx.Response(302, headers={"location": "https://ask.example/a"})
        return httpx.Response(200, headers={"content-type": "image/png"}, content=png())

    pool = DatabasePool(
        get_settings().model_copy(
            update={"DATABASE_URL": f"sqlite:///{tmp_path / 'auth.db'}", "AUTH_MODE": "single_user"}
        )
    )
    await pool.initialize()
    repo = McpHubRepo(pool)
    await repo.ensure_tables()
    service = McpHubApprovalService(repo)
    captured = []
    document = {"permission_rules": [{"pattern": "WebFetch(ask.example)", "outcome": "ask"}]}
    policy = {
        "enabled": True,
        "approval_mode": "ask_every_time",
        "resolved_policy_document": document,
        "sources": [{"assignment_id": 1}],
        "selected_assignment_id": 1,
    }

    class Resolver:
        async def resolve_for_context(self, **kwargs):
            return policy

    class Evaluator:
        async def evaluate_tool_call(self, **kwargs):
            result = await service.evaluate_tool_call(**kwargs)
            captured.append((kwargs, result))
            return result

    security = MCPProtocol()._tool_execution_security
    security.dependencies.effective_policy_resolver = Resolver()
    security.dependencies.approval_evaluator = Evaluator()
    factory = security.make_url_permission_check
    check = factory(
        user_id="7", session_id="s", server_auth_scope=AuthenticatedExecutionScope(1, 2), policy_enabled=True
    )
    url = "https://ask.example/a"
    try:
        assert await check("web.image_sources", url) == "ask"
        from tldw_Server_API.app.services.mcp_hub_approval_service import (
            _context_key_for_request,
            _conversation_id_for_request,
            _scope_key_for_tool_call,
        )

        lookup, result = captured[-1]
        assert result["approval"]["reason"] == "image_approval_unavailable"
        assert "scope_key" not in result["approval"]
        # Seed an existing exact decision, never derive new approval authority from the safe envelope.
        row = await service.record_decision(
            approval_policy_id=None,
            context_key=_context_key_for_request(lookup["context"]),
            conversation_id=_conversation_id_for_request(lookup["context"]),
            tool_name="web.image_sources",
            scope_key=_scope_key_for_tool_call(
                "web.image_sources", lookup["tool_args"], scope_payload=lookup["scope_payload"]
            ),
            decision="approved",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        assert await check("web.image_sources", url) == "allow"

        async def check_source(url):
            return await check("web.image_sources", url)

        search_context = SearchContext("7", frozenset(), "r", check_source)
        async with httpx.AsyncClient(transport=httpx.MockTransport(network)) as client:
            image = await resolve_image(
                ImageSearchRequest(image_url="https://source.example/x"),
                selection(),
                search_context,
                client=client,
                media_db=None,
                storage=None,
            )
        assert image.data == png() and contacts == ["source.example", "ask.example"]
        assert await check("web.image_sources", "https://ask.example/b") == "ask"
        assert await check("web.image_similar", url) == "ask"
        for overrides in (
            {"user_id": "8"},
            {"session_id": "other"},
            {"server_auth_scope": AuthenticatedExecutionScope(3, 2)},
            {"server_auth_scope": AuthenticatedExecutionScope(1, 4)},
        ):
            scope = {
                "user_id": "7",
                "session_id": "s",
                "server_auth_scope": AuthenticatedExecutionScope(1, 2),
                "policy_enabled": True,
            }
            scope.update(overrides)
            assert await factory(**scope)("web.image_sources", url) == "ask"
        policy["sources"] = [{"assignment_id": 2}]
        assert await check("web.image_sources", url) == "ask"
        policy["sources"] = [{"assignment_id": 1}]
        document["permission_rules"].append({"pattern": "WebFetch(other.example)", "outcome": "deny"})
        assert await check("web.image_sources", url) == "ask"
        document["permission_rules"].pop()
        assert await check("web.image_sources", url) == "allow"
        await repo.expire_approval_decision(row["id"], expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        assert await check("web.image_sources", url) == "ask"
        contacts.clear()
        async with httpx.AsyncClient(transport=httpx.MockTransport(network)) as client:
            with pytest.raises(ImageSearchError) as error:
                await resolve_image(
                    ImageSearchRequest(image_url="https://source.example/x"),
                    selection(),
                    search_context,
                    client=client,
                    media_db=None,
                    storage=None,
                )
        assert error.value.reason_code == "permission_required" and contacts == ["source.example"]
    finally:
        await pool.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scoped_permissions_do_not_override_rbac():
    class _RBACDeny:
        async def check_permission(self, *_args, **_kwargs):
            return False

    proto = MCPProtocol()
    proto.rbac_policy = _RBACDeny()

    req = MCPRequest(method="tools/call", params={"name": "media.search"}, id="1")
    ctx = RequestContext(
        request_id="r1",
        user_id="1",
        client_id="unit",
        metadata={"permissions": ["mcp:tool:media.search"]},
    )

    allowed = await proto._check_authorization(req, ctx)
    assert allowed is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scoped_permissions_restrict_when_present():
    class _RBACAllow:
        async def check_permission(self, *_args, **_kwargs):
            return True

    proto = MCPProtocol()
    proto.rbac_policy = _RBACAllow()
    req = MCPRequest(method="tools/call", params={"name": "media.search"}, id="2")

    ctx_unscoped = RequestContext(
        request_id="r2",
        user_id="1",
        client_id="unit",
        metadata={"permissions": ["system.logs"]},
    )
    assert await proto._check_authorization(req, ctx_unscoped) is True

    ctx_mismatch = RequestContext(
        request_id="r3",
        user_id="1",
        client_id="unit",
        metadata={"permissions": ["mcp:tool:other"]},
    )
    assert await proto._check_authorization(req, ctx_mismatch) is False

    ctx_match = RequestContext(
        request_id="r4",
        user_id="1",
        client_id="unit",
        metadata={"permissions": ["mcp:tool:media.search"]},
    )
    assert await proto._check_authorization(req, ctx_match) is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tools_list_allowed_with_tool_scope():
    class _RBACAllow:
        async def check_permission(self, *_args, **_kwargs):
            return True

    proto = MCPProtocol()
    proto.rbac_policy = _RBACAllow()
    req = MCPRequest(method="tools/list", params={}, id="list-1")

    ctx = RequestContext(
        request_id="list-ctx",
        user_id="1",
        client_id="unit",
        metadata={"permissions": ["mcp:tool:media.search"]},
    )

    allowed = await proto._check_authorization(req, ctx)
    assert allowed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_forged_single_user_compat_metadata_does_not_bypass_rbac():
    class _RBACDeny:
        async def check_permission(self, *_args, **_kwargs):
            return False

    proto = MCPProtocol()
    proto.rbac_policy = _RBACDeny()
    ctx = RequestContext(
        request_id="forged",
        user_id="1",
        client_id="unit",
        metadata={
            "roles": ["admin"],
            "permissions": ["*"],
            "trusted_auth_claims": True,
            "auth_via": "single_user_api_key",
            "compat_claims_source": "mounted_http",
            "_server_auth_compat_sentinel": "client-supplied",
        },
    )

    assert await proto._has_module_permission(ctx, "media") is False
    assert await proto._has_tool_permission(ctx, "media.search") is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_server_created_single_user_compat_metadata_allows_default_tools_list():
    from tldw_Server_API.app.core.MCP_unified.protocol import _trusted_compat_claims_metadata

    class _RBACDeny:
        async def check_permission(self, *_args, **_kwargs):
            return False

    proto = MCPProtocol()
    proto.rbac_policy = _RBACDeny()
    ctx = RequestContext(
        request_id="trusted",
        user_id="1",
        client_id="unit",
        metadata={
            **_trusted_compat_claims_metadata(
                auth_via="single_user_api_key",
                compat_claims_source="mounted_http",
            ),
            "roles": ["admin"],
        },
    )

    assert await proto._has_module_permission(ctx, "media") is True
    assert await proto._has_tool_permission(ctx, "media.search") is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_server_created_single_user_compat_metadata_allows_tools_call_authorization():
    from tldw_Server_API.app.core.MCP_unified.protocol import _trusted_compat_claims_metadata

    class _RBACDeny:
        async def check_permission(self, *_args, **_kwargs):
            return False

    proto = MCPProtocol()
    proto.rbac_policy = _RBACDeny()
    req = MCPRequest(method="tools/call", params={"name": "media.search", "arguments": {}}, id="trusted-call")
    ctx = RequestContext(
        request_id="trusted-call",
        user_id="1",
        client_id="unit",
        metadata={
            **_trusted_compat_claims_metadata(
                auth_via="single_user_api_key",
                compat_claims_source="mounted_http",
            ),
            "roles": ["admin"],
        },
    )

    assert await proto._check_authorization(req, ctx) is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_server_created_single_user_compat_metadata_allows_resources_and_prompts():
    from tldw_Server_API.app.core.MCP_unified.protocol import _trusted_compat_claims_metadata

    class _RBACDeny:
        async def check_permission(self, *_args, **_kwargs):
            return False

    proto = MCPProtocol()
    proto.rbac_policy = _RBACDeny()
    ctx = RequestContext(
        request_id="trusted-resource-prompt",
        user_id="1",
        client_id="unit",
        metadata={
            **_trusted_compat_claims_metadata(
                auth_via="single_user_api_key",
                compat_claims_source="mounted_http",
            ),
            "roles": "admin",
        },
    )

    assert await proto._check_authorization(MCPRequest(method="resources/list", id="resources"), ctx) is True
    assert await proto._check_authorization(MCPRequest(method="prompts/list", id="prompts"), ctx) is True
