"""Real retained-image upload, discovery and authenticated REST/MCP dispatch."""

import base64
import json
import os
import secrets
import time
from functools import partial

import httpx
import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.server import MCPServer
from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
from tldw_Server_API.tests.Files.test_files_reference_images_endpoint import _png_bytes
from tldw_Server_API.tests.Files.test_files_reference_images_endpoint import client_with_user as client_with_user
from tldw_Server_API.tests.Image_Search.test_service import service as service

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def research_routes(monkeypatch):
    """Opt in to the research routes disabled by the global test configuration."""
    monkeypatch.setenv(
        "ROUTES_DISABLE", ",".join(key for key in os.environ.get("ROUTES_DISABLE", "").split(",") if key != "research")
    )
    monkeypatch.setenv("ROUTES_ENABLE", os.environ.get("ROUTES_ENABLE", "") + ",research")


def upload_image(client):
    """Submit the supported retained-image form through the production route."""
    response = client.post(
        "/api/v1/media/add",
        data={"media_type": "image", "keep_original_file": "true", "perform_analysis": "false"},
        files={"files": ("sample.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    item = response.json()["results"][0]
    assert item["status"] == "Success", item
    assert type(item["original_file_id"]) is int and item["original_file_id"] > 0
    return item


def test_uploaded_image_is_discoverable_without_search_backend(client_with_user):
    item = upload_image(client_with_user)
    response = client_with_user.get("/api/v1/files/reference-images")
    assert response.status_code == 200, response.text
    assert item["original_file_id"] in {entry["file_id"] for entry in response.json()["items"]}


@pytest.fixture
async def searchable_upload(client_with_user, service, monkeypatch):
    """Use the established app/auth/storage fixtures and one shared dispatcher."""
    from tldw_Server_API.app.api.v1.API_Deps.mcp_deps import get_mcp_server_dep
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Storage import get_storage_backend

    # The existing upload fixture overrides User(321); align cached single-user
    # settings so the real API-key resolver authenticates that same principal.
    monkeypatch.setattr(get_settings(), "SINGLE_USER_FIXED_ID", 321)
    instance, submissions, config, _ = service
    config.allowed_user_ids = ["321"]
    instance.storage = get_storage_backend()
    instance.media_db_factory = lambda context: managed_media_db_for_owner(int(context.user_id))
    registry = ModuleRegistry()
    await registry.register_module(
        "image_search", partial(ImageSearchModule, service=instance), ModuleConfig(name="image_search")
    )
    module = await registry.get_module("image_search")
    protocol, _, _ = _protocol(module=module)
    protocol.module_registry = registry
    server = MCPServer()
    server.protocol, server.module_registry, server.initialized = protocol, registry, True
    monkeypatch.setitem(client_with_user.app.dependency_overrides, get_mcp_server_dep, lambda: server)
    monkeypatch.setattr(client_with_user.app.state, "image_search_service", instance, raising=False)
    client_with_user.headers["X-API-KEY"] = get_settings().SINGLE_USER_API_KEY
    try:
        initialized = client_with_user.post(
            "/api/v1/mcp/request",
            json={"jsonrpc": "2.0", "id": "init", "method": "initialize", "params": {}},
        )
        assert initialized.status_code == 200 and "result" in initialized.json(), initialized.text
        client_with_user.headers["mcp-session-id"] = initialized.headers["mcp-session-id"]
        assert (
            client_with_user.post(
                "/api/v1/mcp/request", json={"jsonrpc": "2.0", "method": "notifications/initialized"}
            ).status_code
            == 204
        )
        yield client_with_user, instance, submissions
    finally:
        await registry.shutdown_all()


def mcp_search(client, file_id):
    response = client.post(
        "/api/v1/mcp/request",
        json={
            "jsonrpc": "2.0",
            "id": "search",
            "method": "tools/call",
            "params": {"name": "web.image_sources", "arguments": {"upload_id": file_id}},
        },
    )
    assert response.status_code == 200, response.text
    envelope = response.json()
    assert "error" not in envelope, envelope
    return envelope["result"]["content"][0]["json"]


async def test_upload_discovery_and_both_transports_share_original_bytes(searchable_upload, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

    client, _, submissions = searchable_upload

    def forbidden(*args, **kwargs):
        pytest.fail("Image upload reached an inference or search hook")

    for name in (
        "process_document_like_item",
        "process_batch_media",
        "persist_claims_if_applicable",
        "schedule_media_add_embeddings",
        "sync_media_add_results_to_collections",
    ):
        monkeypatch.setattr(persistence, name, forbidden)
    item = upload_image(client)
    assert submissions == []
    with managed_media_db_for_owner(321) as db:
        original = db.get_media_file(item["db_id"], "original")
        assert original["id"] == item["original_file_id"]
        assert db.get_media_by_id(item["db_id"])["owner_user_id"] == 321
    discovery = client.get("/api/v1/files/reference-images")
    assert item["original_file_id"] in {entry["file_id"] for entry in discovery.json()["items"]}
    inventory = client.get("/api/v1/research/image-backends")
    assert inventory.status_code == 200 and inventory.json()[0]["default_operations"] == ["sources"]
    response = client.post("/api/v1/research/image-sources", json={"upload_id": item["original_file_id"]})
    assert response.status_code == 200, response.text
    assert response.json()["result_count"] == 1
    assert mcp_search(client, item["original_file_id"])["result_count"] == 1
    assert submissions == [("sources", 5, _png_bytes(), None)] * 2


@pytest.mark.parametrize("deleted", ["file", "trash"])
async def test_deleted_original_is_hidden_and_rejected_by_both_transports(searchable_upload, deleted):
    client, _, submissions = searchable_upload
    item = upload_image(client)
    with managed_media_db_for_owner(321) as db:
        if deleted == "file":
            db.soft_delete_media_file(item["original_file_id"])
        else:
            db.mark_as_trash(item["db_id"])
    assert client.get("/api/v1/files/reference-images").json()["items"] == []
    response = client.post("/api/v1/research/image-sources", json={"upload_id": item["original_file_id"]})
    assert response.status_code == 404 and response.json()["reason_code"] == "image_not_found"
    assert mcp_search(client, item["original_file_id"])["reason_code"] == "image_not_found"
    assert submissions == []


async def test_private_policy_denies_both_transports_before_storage_read(searchable_upload, monkeypatch):
    client, instance, submissions = searchable_upload
    item = upload_image(client)
    instance.private_submission = "disabled"

    def forbidden(*args, **kwargs):
        pytest.fail("Denied private submission read storage")

    monkeypatch.setattr(instance.storage, "retrieve", forbidden)
    monkeypatch.setattr(instance.storage, "retrieve_stream", forbidden)
    response = client.post("/api/v1/research/image-sources", json={"upload_id": item["original_file_id"]})
    assert response.status_code == 403 and response.json()["reason_code"] == "private_submission_denied"
    assert mcp_search(client, item["original_file_id"])["reason_code"] == "private_submission_denied"
    assert submissions == []


async def test_rest_and_initialized_mcp_share_ten_request_allowance(searchable_upload):
    client, _, submissions = searchable_upload
    item = upload_image(client)
    file_id = item["original_file_id"]
    for _ in range(5):
        assert client.post("/api/v1/research/image-sources", json={"upload_id": file_id}).status_code == 200
        assert mcp_search(client, file_id)["ok"] is True
    response = client.post("/api/v1/research/image-sources", json={"upload_id": file_id})
    assert response.status_code == 429 and response.json()["reason_code"] == "rate_limited"
    assert mcp_search(client, file_id)["reason_code"] == "rate_limited"
    assert len(submissions) == 10


async def test_other_owner_cannot_discover_or_search_uploaded_original(searchable_upload, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    client, instance, submissions = searchable_upload
    item = upload_image(client)
    instance.backend_configs["b"].allowed_user_ids.append("999")
    # Scoped authentication must receive a credential belonging to this test owner.
    other_key = secrets.token_urlsafe(32)
    monkeypatch.setattr(get_settings(), "SINGLE_USER_FIXED_ID", 999)
    monkeypatch.setattr(get_settings(), "SINGLE_USER_API_KEY", other_key)
    client.headers["X-API-KEY"] = other_key
    client.app.dependency_overrides[get_request_user] = lambda: User(
        id=999, username="other", email=None, is_active=True
    )
    client.headers.pop("mcp-session-id")
    assert client.get("/api/v1/files/reference-images").json()["items"] == []

    def forbidden(*args, **kwargs):
        pytest.fail("Another user's search reached original storage")

    monkeypatch.setattr(instance.storage, "retrieve_stream", forbidden)
    response = client.post("/api/v1/research/image-sources", json={"upload_id": item["original_file_id"]})
    assert response.status_code == 404 and response.json()["reason_code"] == "image_not_found", response.text
    assert mcp_search(client, item["original_file_id"])["reason_code"] == "image_not_found"
    assert submissions == []


@pytest.mark.parametrize(
    "operation,payload,expected",
    [
        ("sources", {"results": [{}]}, "provider_response_invalid"),
        ("identify", {"results": [{"name": "Lamp", "entity_type": "object"}]}, "provider_response_invalid"),
        ("sources", "oversized", "provider_response_invalid"),
        ("sources", "timeout", "backend_unavailable"),
        (
            "identify",
            {
                "results": [],
                "warnings": [
                    {"code": "insufficient_identification_evidence", "message": "No supported identity evidence"}
                ],
            },
            None,
        ),
    ],
)
async def test_custom_wire_failures_and_valid_no_evidence_remain_distinct(
    searchable_upload, monkeypatch, operation, payload, expected
):
    """Real HTTP adapter validates bytes and typed results before either transport returns."""
    from tldw_Server_API.app.core.Image_Search.providers import custom_http
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.tests.Image_Search.test_config import setup_backend

    (
        client,
        instance,
        _,
    ) = searchable_upload
    item = upload_image(client)
    config = instance.backend_configs["b"]
    config.self_hosted, config.forwards_externally = True, False
    config.base_url = "http://private.example:8080"
    _, facts = setup_backend(max_results=5)
    calls = []

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json=facts.model_dump())
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if payload == "timeout":
            raise httpx.ReadTimeout("synthetic private provider detail", request=request)
        if payload == "oversized":
            return httpx.Response(200, content=b"x" * (2 * 1024 * 1024 + 1))
        return httpx.Response(
            200, json={"schema_version": 1, "ok": True, "truncated": False, "warnings": [], **payload}
        )

    monkeypatch.setattr(egress, "_resolve_host_ips", lambda *args, **kwargs: ["192.168.10.8"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as provider:
        await custom_http.get_capabilities(client=provider, config=config, now=time.monotonic())
        instance.provider_client = provider
        instance.adapters["b"] = custom_http.search
        instance.defaults[operation] = "b"
        response = client.post(f"/api/v1/research/image-{operation}", json={"upload_id": item["original_file_id"]})
        mcp = client.post(
            "/api/v1/mcp/request",
            json={
                "jsonrpc": "2.0",
                "id": "custom",
                "method": "tools/call",
                "params": {"name": f"web.image_{operation}", "arguments": {"upload_id": item["original_file_id"]}},
            },
        )
    assert mcp.status_code == 200 and "error" not in mcp.json(), mcp.text
    for result in (response.json(), mcp.json()["result"]["content"][0]["json"]):
        if expected is not None:
            assert result["ok"] is False and result["reason_code"] == expected, result
        else:
            assert result["ok"] is True and result["results"] == []
            assert result["warnings"][0]["code"] == "insufficient_identification_evidence"
        assert result["operation"] == operation
    assert response.status_code == (200 if expected is None else 503 if expected == "backend_unavailable" else 502)
    assert len(calls) == 2
    for path, body in calls:
        assert path == f"/v1/{operation}"
        assert base64.b64decode(body["image_base64"], validate=True) == _png_bytes()
        assert "upload_id" not in body and body["limit"] == 5
