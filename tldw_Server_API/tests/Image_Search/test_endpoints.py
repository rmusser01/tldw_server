"""REST transport consumes the same service without enabling MCP network routes."""

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
from tldw_Server_API.tests.Image_Search.test_service import inline
from tldw_Server_API.tests.Image_Search.test_service import service as service


@pytest.fixture
async def client(service, monkeypatch):
    from tldw_Server_API.app.api.v1.API_Deps.mcp_deps import get_mcp_server_dep
    from tldw_Server_API.app.api.v1.endpoints import image_search
    from tldw_Server_API.app.api.v1.endpoints.mcp_unified_endpoint import McpAuthContext, get_mcp_auth_context
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer

    instance, submissions, _, _ = service
    app = FastAPI()
    app.state.image_search_service = instance
    app.state.image_search_staging = None
    app.include_router(image_search.router, prefix="/api/v1/research")
    auth = McpAuthContext(user=TokenData(sub="u1"), principal=None, api_key_info=None, raw_api_key=None)
    app.dependency_overrides[get_mcp_auth_context] = lambda: auth
    server = MCPServer()
    protocol, _, _ = _protocol()
    server.protocol = protocol
    app.state.image_security = protocol._tool_execution_security
    monkeypatch.setattr(server, "_policy_context_enabled", lambda: True)
    app.dependency_overrides[get_mcp_server_dep] = lambda: server
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session, submissions, auth, app


async def test_rest_uses_the_mounted_mcp_security_dependency(client):
    from tldw_Server_API.app.api.v1.API_Deps.mcp_deps import get_mcp_server_dep

    session, submissions, _, app = client
    resolve_server = app.dependency_overrides[get_mcp_server_dep]
    calls = []

    def tracked_server():
        calls.append("request")
        return resolve_server()

    app.dependency_overrides[get_mcp_server_dep] = tracked_server
    response = await session.get("/api/v1/research/image-backends")

    assert response.status_code == 200
    assert calls == ["request"]
    assert submissions == []


@pytest.mark.parametrize(
    "raw",
    [
        {"upload_id": True},
        {"image_url": None},
        {"upload_id": 1, "limit": True},
        {"upload_id": 1, "unexpected": "private-image"},
        {"upload_id": 1, "mime_type": "image/png"},
        {"image_base64": "aG\x00k=", "mime_type": "image/png"},
    ],
)
async def test_rest_rejects_original_arguments_without_private_native_error_input(client, raw):
    session, submissions, _, _ = client
    response = await session.post("/api/v1/research/image-sources", json=raw)
    assert response.status_code == 422
    assert "input" not in response.text and "private-image" not in response.text
    assert submissions == []


@pytest.mark.parametrize(
    "policy",
    [
        {"enabled": True, "denied_tools": ["web.image_sources"]},
        {"enabled": True, "approval_mode": "ask_every_time"},
    ],
)
@pytest.mark.parametrize("uploaded", [False, True])
async def test_rest_inline_profile_denial_and_approval_match_mcp_without_submission(client, policy, uploaded):
    from types import SimpleNamespace

    from tldw_Server_API.app.services.mcp_hub_approval_service import McpHubApprovalService
    from tldw_Server_API.tests.MCP_unified.test_mcp_hub_approval_service import _FakeApprovalRepo

    session, submissions, _, app = client
    security = app.state.image_security

    async def resolve(**kwargs):
        return policy

    security.dependencies.effective_policy_resolver = SimpleNamespace(resolve_for_context=resolve)
    repo = _FakeApprovalRepo()
    security.dependencies.approval_evaluator = McpHubApprovalService(repo=repo)
    response = await session.post(
        "/api/v1/research/image-sources", json={"upload_id": 1} if uploaded else inline().model_dump(exclude_unset=True)
    )
    assert response.status_code == 403
    assert response.json()["operation"] == "sources"
    assert submissions == [] and repo.decisions == []
    if "denied_tools" in policy:
        response = await session.get("/api/v1/research/image-backends")
        assert "sources" not in [operation for backend in response.json() for operation in backend["operations"]]


async def test_rest_and_mcp_failure_envelopes_preserve_operation_and_safe_retry_delay(client):
    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext

    session, submissions, _, app = client
    instance = app.state.image_search_service

    async def limited(*args, **kwargs):
        submissions.append("sent")
        raise ImageSearchError("rate_limited", "Provider rate limit exceeded", retry_after_seconds=7)

    instance.adapters["b"] = limited
    response = await session.post("/api/v1/research/image-sources", json=inline().model_dump(exclude_unset=True))
    module = ImageSearchModule(ModuleConfig(name="image_search"), service=instance)
    result = await module.execute_tool(
        "web.image_sources", inline().model_dump(exclude_unset=True), RequestContext("retry", user_id="u1")
    )
    assert response.status_code == 429
    for envelope in (response.json(), result):
        assert envelope["operation"] == "sources" and envelope["retry_after_seconds"] == 7
    assert submissions == ["sent", "sent"]


@pytest.mark.parametrize("uploaded", [False, True])
async def test_rest_enforced_governance_denies_before_any_image_acquisition(client, monkeypatch, tmp_path, uploaded):
    from tldw_Server_API.app.core.Governance.service import GovernanceService
    from tldw_Server_API.app.core.Governance.store import GovernanceStore

    session, submissions, _, app = client
    store = GovernanceStore(sqlite_path=str(tmp_path / "governance.db"))
    await store.ensure_schema()
    async with store._connect() as db:
        await db.execute(
            "INSERT INTO governance_rules (category, title, action, priority) VALUES (?, ?, ?, ?)",
            ("web", "Deny web", "deny", 10),
        )
        await db.commit()
    app.state.image_security._governance_service = GovernanceService(store=store)
    monkeypatch.setenv("GOVERNANCE_ROLLOUT_MODE", "enforce")
    response = await session.post(
        "/api/v1/research/image-sources", json={"upload_id": 1} if uploaded else inline().model_dump(exclude_unset=True)
    )
    assert response.status_code == 403 and submissions == []


@pytest.mark.parametrize("declared", [True, False])
async def test_rest_wire_limit_bounds_stream_before_json_buffering(client, declared):
    session, submissions, _, _ = client
    consumed = []

    async def chunks():
        for index in range(6):
            consumed.append(index)
            yield b"x" * (1024 * 1024)

    headers = {"content-type": "application/json"}
    if declared:
        headers["content-length"] = str(4_210_689)
    response = await session.post("/api/v1/research/image-sources", content=chunks(), headers=headers)
    assert response.status_code == 413
    assert consumed == ([] if declared else list(range(5)))
    assert submissions == []


def test_production_and_minimal_router_catalogs_include_image_search():
    from tldw_Server_API.app.api.v1.router_groups.content import iter_content_router_specs
    from tldw_Server_API.app.api.v1.router_groups.minimal import iter_minimal_test_router_specs

    for specs in (iter_content_router_specs(), iter_minimal_test_router_specs()):
        spec = next(spec for spec in specs if spec.name == "image_search")
        assert spec.prefix == "/api/v1/research"
        assert {route.path for route in spec.resolve_router().routes} == {
            "/image-sources",
            "/image-similar",
            "/image-identify",
            "/image-backends",
            "/image-staging/{token}",
        }


async def test_rest_and_mcp_resolve_identical_file_ids_in_each_real_owner_database(client, monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext
    from tldw_Server_API.tests.Image_Generation.test_reference_images import _create_test_image_media
    from tldw_Server_API.tests.Image_Search.test_images import image_bytes

    session, submissions, auth, app = client
    instance = app.state.image_search_service
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owner-databases"))
    instance.backend_configs["b"].allowed_user_ids = ["777", "888"]
    instance.media_db_factory = lambda context: managed_media_db_for_owner(int(context.user_id))
    originals = {"777": image_bytes(size=(10, 10)), "888": image_bytes(size=(11, 10))}
    for owner, data in originals.items():
        with managed_media_db_for_owner(int(owner)) as db:
            media_id = _create_test_image_media(db, title="Image", content="", content_hash=owner)
            path = await instance.storage.store(owner, media_id, "image.png", data)
            db.insert_media_file(
                media_id=media_id, file_type="original", storage_path=path, mime_type="image/png", file_size=len(data)
            )
            assert db.get_media_file(media_id)["id"] == 1
    module = ImageSearchModule(ModuleConfig(name="image_search"), service=instance)
    await module.initialize()
    try:
        for owner, expected in originals.items():
            auth.user.sub = owner
            response = await session.post("/api/v1/research/image-sources", json={"upload_id": 1})
            assert response.status_code == 200
            assert submissions[-1][2] == expected
            result = await module.execute_tool(
                "web.image_sources", {"upload_id": 1}, RequestContext("owned", user_id=owner)
            )
            assert result["ok"] and submissions[-1][2] == expected
        with managed_media_db_for_owner(888) as db:
            db.soft_delete_media_file(1)
        response = await session.post("/api/v1/research/image-sources", json={"upload_id": 1})
        assert response.status_code == 404
        result = await module.execute_tool(
            "web.image_sources", {"upload_id": 1}, RequestContext("deleted", user_id="888")
        )
        assert result["reason_code"] == "image_not_found"
        assert len(submissions) == 4
    finally:
        await module.shutdown()


async def test_rest_search_and_discovery_work_without_mcp_routes_and_recheck_operation_scope(client):
    session, submissions, auth, app = client
    assert not any("/mcp" in getattr(route, "path", "") for route in app.routes)
    response = await session.post("/api/v1/research/image-sources", json=inline().model_dump(exclude_unset=True))
    assert response.status_code == 200 and response.json()["result_count"] == 1
    response = await session.get("/api/v1/research/image-backends")
    assert response.json()[0]["default_operations"] == ["sources"]
    auth.user.permissions = ["mcp:tool:unrelated"]
    response = await session.post("/api/v1/research/image-sources", json=inline().model_dump(exclude_unset=True))
    assert response.status_code == 403
    assert len(submissions) == 1
    response = await session.get("/api/v1/research/image-backends")
    assert response.json() == []


async def test_auth_and_staging_unavailability_are_native_and_no_store(client):
    session, submissions, auth, _ = client
    auth.user = None
    assert (await session.get("/api/v1/research/image-backends")).status_code == 401
    response = await session.get("/api/v1/research/image-staging/unknown-token")
    assert response.status_code == 404 and response.headers["cache-control"] == "no-store"
    assert submissions == []


async def test_image_backends_enforces_ip_allowlist_and_client_cert_and_maps_errors(client, monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import image_search as image_search_ep
    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError

    session, _, _, app = client
    ip_calls = []
    cert_calls = []

    async def check_ip(request):
        ip_calls.append(request.url.path)

    def check_cert(request):
        cert_calls.append(request.url.path)

    monkeypatch.setattr(image_search_ep, "_enforce_ip_allowlist", check_ip)
    monkeypatch.setattr(image_search_ep, "enforce_client_certificate", check_cert)

    # GET /image-backends must run both guards; GET /image-staging/{token} must bypass them.
    ok = await session.get("/api/v1/research/image-backends")
    assert ok.status_code == 200
    assert ip_calls == ["/api/v1/research/image-backends"]
    assert cert_calls == ["/api/v1/research/image-backends"]

    staged = await session.get("/api/v1/research/image-staging/unknown-token")
    assert staged.status_code == 404
    assert ip_calls == ["/api/v1/research/image-backends"]
    assert cert_calls == ["/api/v1/research/image-backends"]

    # Blocked IP refuses GET /image-backends with 403.
    async def deny_ip(_request):
        raise HTTPException(status_code=403, detail="IP not allowed")

    monkeypatch.setattr(image_search_ep, "_enforce_ip_allowlist", deny_ip)
    denied = await session.get("/api/v1/research/image-backends")
    assert denied.status_code == 403

    # ImageSearchError from backends() maps via _error instead of escaping as 500.
    monkeypatch.setattr(image_search_ep, "_enforce_ip_allowlist", check_ip)

    async def timeout_backends(_context):
        raise ImageSearchError("deadline_exceeded", "Image search deadline exceeded")

    monkeypatch.setattr(app.state.image_search_service, "backends", timeout_backends)
    timed_out = await session.get("/api/v1/research/image-backends")
    assert timed_out.status_code == 504
    assert timed_out.json()["reason_code"] == "deadline_exceeded"
