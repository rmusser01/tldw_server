from configparser import ConfigParser
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app import main as app_main
from tldw_Server_API.app.api.v1.endpoints import setup as setup_endpoint
from tldw_Server_API.app.core.Setup import setup_manager
from tldw_Server_API.app.core.Setup.first_run_state import (
    REQUIRED_FIRST_RUN_STEPS,
    FirstRunStateStore,
    FirstRunStatus,
)
from tldw_Server_API.app.core.Setup.provider_catalog import REQUIRED_SETUP_PROVIDER_KEYS
from tldw_Server_API.app.services.setup_mcp_tools_service import McpToolsApplyResult

pytestmark = pytest.mark.integration


def _persist_required_first_run_step_data(
    store: FirstRunStateStore,
    *,
    skip_steps: set[str] | None = None,
) -> None:
    step_payloads = {
        "setup_path": {"acknowledged": True, "setup_path_key": "local"},
        "privacy_security": {"acknowledged": True, "local_only": True},
        "providers": {
            "acknowledged": True,
            "default_provider": "openai",
            "default_model": "gpt-4.1-mini",
        },
        "ingest_defaults": {
            "acknowledged": True,
            "allow_local_file_ingest": False,
            "chunking_profile": "balanced",
            "metadata_mode": "automatic",
        },
        "audio_defaults": {"acknowledged": True, "mode": "skip"},
        "optional_advanced": {
            "acknowledged": True,
            "rag": "defer",
            "storage_paths": "defer",
        },
    }
    skipped = skip_steps or set()
    for step, payload in step_payloads.items():
        if step not in skipped:
            store.update_step(step, payload)


app = app_main.app
app_main._shared_is_explicit_pytest_runtime = lambda: True


@pytest.fixture
def setup_client():
    # These setup API tests exercise handlers only. Entering TestClient lifespan
    # starts background services, and context-manager shutdown has timed out here.
    from tldw_Server_API.app.services.app_lifecycle import reset_lifecycle_state

    reset_lifecycle_state(app)
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()
        reset_lifecycle_state(app)


def _setup_needs_setup(monkeypatch):
    monkeypatch.setattr(
        setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": True,
            "setup_completed": False,
            "needs_setup": True,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )


def _setup_completed(monkeypatch):
    monkeypatch.setattr(
        setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": True,
            "setup_completed": True,
            "completed": True,
            "needs_setup": False,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )


class _FakeMcpToolRegistry:
    async def list_entries(self):
        return []


class _FakeMcpToolsService:
    def __init__(
        self,
        *,
        result: McpToolsApplyResult | None = None,
        validate_result=None,
        recovery_status_result=None,
    ) -> None:
        self.tool_registry = _FakeMcpToolRegistry()
        self.result = result
        self.apply_requests = []
        self.validate_result = validate_result
        self.validate_requests = []
        self.recovery_status_result = recovery_status_result
        self.recovery_status_requests = []

    async def apply_selection(self, **kwargs):
        self.apply_requests.append(kwargs)
        return self.result or McpToolsApplyResult(
            status="applied",
            profile_id=7,
            assignment_id=11,
            catalog_version="2026-07-04.v1",
            selected_pack_ids=["research"],
            selected_addon_ids=[],
            effective_tool_count=3,
            effective_tools=["knowledge.search", "knowledge.get", "mcp.tools.list"],
            disabled_addons=[],
            validation_state="not_run",
            step_payload={
                "acknowledged": True,
                "selected_pack_ids": ["research"],
                "selected_addon_ids": [],
                "confirmed_addon_ids": [],
                "confirmation_version": None,
                "validation_state": "not_run",
                "profile_id": 7,
                "assignment_id": 11,
                "catalog_version": "2026-07-04.v1",
                "effective_tool_count": 3,
                "validated_at": None,
                "validation_message": None,
                "last_validation_run_id": None,
            },
        )

    async def validate_selection(self, **kwargs):
        self.validate_requests.append(kwargs)
        if self.validate_result is None:
            pytest.fail("validation should not run before MCP tool packs are saved")
        return self.validate_result

    async def recovery_status(self, **kwargs):
        self.recovery_status_requests.append(kwargs)
        return self.recovery_status_result


def _fake_mcp_validation_result(**overrides):
    payload = {
        "status": "validated",
        "validation_state": "built_in_passed",
        "profile_id": 7,
        "assignment_id": 11,
        "catalog_version": "2026-07-04.v1",
        "selected_pack_ids": ["research"],
        "selected_addon_ids": [],
        "effective_tool_count": 3,
        "validated_at": "2026-07-04T12:00:00+00:00",
        "validation_message": "Built-in MCP tool check passed.",
        "last_validation_run_id": "validation-test",
        "sample_tool_name": "mcp.tools.list",
        "external_status": "not_configured",
    }
    payload.update(overrides)
    payload.setdefault(
        "step_payload",
        {
            "acknowledged": True,
            "selected_pack_ids": payload["selected_pack_ids"],
            "selected_addon_ids": payload["selected_addon_ids"],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": payload["validation_state"],
            "profile_id": payload["profile_id"],
            "assignment_id": payload["assignment_id"],
            "catalog_version": payload["catalog_version"],
            "effective_tool_count": payload["effective_tool_count"],
            "validated_at": payload["validated_at"],
            "validation_message": payload["validation_message"],
            "last_validation_run_id": payload["last_validation_run_id"],
            "sample_tool_name": payload["sample_tool_name"],
            "external_status": payload["external_status"],
        },
    )
    payload.setdefault("policy_document", {"allowed_tools": ["notes.delete"]})
    return SimpleNamespace(**payload)


def _override_mcp_tools_service(monkeypatch, service: _FakeMcpToolsService) -> None:
    factory = getattr(setup_endpoint, "get_setup_mcp_tools_service", None)
    if factory is not None:
        monkeypatch.setitem(app.dependency_overrides, factory, lambda: service)


def _override_mcp_tools_admin_guard(monkeypatch) -> None:
    monkeypatch.setitem(app.dependency_overrides, setup_endpoint._require_system_configure_access, lambda: None)


def _fail_if_state_update_reaches_endpoint(*_args, **_kwargs):
    pytest.fail("terminal first-run state should be rejected by the shared write guard")


def _make_setup_metadata_request(
    *,
    client_host: str,
    host: str,
    forwarded_for: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Request:
    headers = [(b"host", host.encode("ascii"))]
    if forwarded_for is not None:
        headers.append((b"x-forwarded-for", forwarded_for.encode("ascii")))
    for key, value in (extra_headers or {}).items():
        headers.append((key.encode("ascii"), value.encode("ascii")))
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/v1/setup/first-run/metadata",
            "headers": headers,
            "client": (client_host, 4444),
            "scheme": "http",
            "server": (host, 80),
        }
    )


def test_first_run_state_returns_retryable_error_then_original_progress(monkeypatch, tmp_path, setup_client):
    path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", path)
    setup_endpoint.FirstRunStateStore(path).update_step("providers", {"default_provider": "openai"})
    original = type(path).open

    def unreadable(target, *args, **kwargs):
        if target == path:
            raise PermissionError("private filesystem details")
        return original(target, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(type(path), "open", unreadable)
        failed = setup_client.get("/api/v1/setup/first-run/state")
    assert failed.status_code == 503
    assert failed.json()["detail"] == "first_run_state_unavailable"
    recovered = setup_client.get("/api/v1/setup/first-run/state")
    assert recovered.status_code == 200
    assert recovered.json()["step_data"]["providers"]["default_provider"] == "openai"
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_setup_complete_preserves_retryable_503_when_first_run_state_unavailable(
    monkeypatch,
    tmp_path,
    setup_client,
):
    path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", path)
    _setup_needs_setup(monkeypatch)
    setup_endpoint.FirstRunStateStore(path).update_step("providers", {"default_provider": "openai"})
    original = type(path).open

    def unreadable(target, *args, **kwargs):
        if target == path:
            raise PermissionError("private filesystem details")
        return original(target, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(type(path), "open", unreadable)
        failed = setup_client.post("/api/v1/setup/complete", json={})

    assert failed.status_code == 503
    assert failed.json()["detail"] == "first_run_state_unavailable"


def test_first_run_state_endpoint_returns_backend_state(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "not_started"
    assert body["first_chat"]["completed"] is False


def test_first_run_skip_endpoint_records_skipped(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post("/api/v1/setup/first-run/skip", json={"reason": "user_skip"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "skipped"
    assert body["skip_reason"] == "user_skip"


@pytest.mark.parametrize("reason", ["hf_abcdef1234567890", "/Users/me/.env"])
def test_first_run_skip_endpoint_filters_unsafe_reason_before_persistence(
    monkeypatch,
    tmp_path,
    setup_client,
    reason,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/skip",
        json={"reason": reason},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "skipped"
    assert body["skip_reason"] is None
    assert reason not in str(body)
    assert FirstRunStateStore(state_path).load().skip_reason is None
    assert reason not in state_path.read_text(encoding="utf-8")


def test_first_run_metadata_returns_auth_and_setup_path_guidance(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)

    response = setup_client.get("/api/v1/setup/first-run/metadata")

    assert response.status_code == 200
    body = response.json()
    assert "auth_mode" in body
    assert "manual_auth_required" in body
    assert "bundled_single_user_auth_available" in body
    assert "frontend_origin" in body["connection"]
    assert "api_origin" in body["connection"]
    assert body["connection"]["browser_access"] in {"local", "lan", "remote", "unknown"}
    assert {path["key"] for path in body["setup_paths"]} >= {
        "docker_single_user",
        "local_single_user",
        "multi_user",
    }
    assert body["multi_user_exit"]["guide_path"]


def test_first_run_provider_catalog_returns_required_provider_keys(setup_client):
    response = setup_client.get("/api/v1/setup/first-run/providers/catalog")

    assert response.status_code == 200
    body = response.json()
    keys = {provider["provider_key"] for provider in body["providers"]}
    assert set(REQUIRED_SETUP_PROVIDER_KEYS) <= keys


def test_first_run_mcp_tools_catalog_returns_defaults(setup_client, monkeypatch, tmp_path):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _override_mcp_tools_service(monkeypatch, _FakeMcpToolsService())

    response = setup_client.get("/api/v1/setup/first-run/mcp-tools/catalog")

    assert response.status_code == 200
    body = response.json()
    assert body["catalog_version"] == "2026-07-04.v1"
    assert {pack["pack_id"] for pack in body["packs"]} >= {"research", "learning", "writing"}


def test_first_run_mcp_tools_routes_are_rate_limited():
    expected_routes = {
        ("GET", "/setup/first-run/mcp-tools/catalog"),
        ("POST", "/setup/first-run/mcp-tools/apply"),
        ("POST", "/setup/first-run/mcp-tools/validate"),
        ("GET", "/setup/admin/mcp-tools/status"),
        ("POST", "/setup/admin/mcp-tools/validate"),
    }
    routes_by_key = {}
    for route in setup_endpoint.router.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", set()) or set()
        dependencies = {
            dependency.call for dependency in getattr(getattr(route, "dependant", None), "dependencies", [])
        }
        for method in methods:
            routes_by_key[(method, path)] = dependencies

    for key in expected_routes:
        assert setup_endpoint.check_rate_limit in routes_by_key[key]


def test_first_run_mcp_tools_catalog_after_completion_requires_system_configure(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    _override_mcp_tools_service(monkeypatch, _FakeMcpToolsService())

    async def _admin_without_system_configure(_request):
        return SimpleNamespace(is_admin=True, permissions=[])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _admin_without_system_configure)

    response = setup_client.get("/api/v1/setup/first-run/mcp-tools/catalog")

    assert response.status_code == 403
    assert response.json()["detail"] == "system_configure_required"


def test_first_run_mcp_tools_state_rejects_raw_external_config(setup_client, monkeypatch, tmp_path):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "mcp_tools", "data": {"endpoint_config": {"url": "https://example.test"}}},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"


def test_first_run_mcp_tools_apply_rejects_unknown_raw_config_fields(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "endpoint_config": {"url": "https://example.test"},
        },
    )

    assert response.status_code == 422
    assert service.apply_requests == []


def test_first_run_mcp_tools_apply_persists_numeric_profile_and_assignment(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)

    async def _fail_auth_resolution(_request):
        pytest.fail("auth principal should not be resolved during incomplete first-run setup")

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _fail_auth_resolution)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={"selected_pack_ids": ["research"], "selected_addon_ids": []},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["profile_id"] == 7
    assert isinstance(body["profile_id"], int)
    assert body["assignment_id"] == 11
    assert isinstance(body["assignment_id"], int)
    state = FirstRunStateStore(state_path).load()
    assert state.step_data["mcp_tools"]["profile_id"] == 7
    assert state.step_data["mcp_tools"]["assignment_id"] == 11


@pytest.mark.parametrize(
    "payload",
    [
        {
            "selected_pack_ids": ["research", "/Users/me/.env"],
            "selected_addon_ids": ["hf_abcdef1234567890"],
        },
        {
            "selected_pack_ids": ["research", "https://user:secret@example.test/simple"],
            "selected_addon_ids": [],
        },
        {
            "selected_pack_ids": ["research"],
            "selected_addon_ids": ["https://user:secret@example.test/simple"],
        },
        {
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": ["https://user:secret@example.test/simple"],
        },
        {
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmation_version": "https://user:secret@example.test/simple",
        },
    ],
)
def test_first_run_mcp_tools_apply_rejects_unsafe_selection_before_service_call(
    setup_client,
    monkeypatch,
    tmp_path,
    payload,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json=payload,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    assert service.apply_requests == []
    assert "mcp_tools" not in FirstRunStateStore(state_path).load().step_data


def test_first_run_mcp_tools_apply_after_completion_rejects_before_service_call(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)
    auth_calls = []

    async def _admin_principal(request):
        auth_calls.append(request.url.path)
        return SimpleNamespace(is_admin=True, permissions=["system.configure"])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _admin_principal)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={"selected_pack_ids": ["research"], "selected_addon_ids": []},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"
    assert auth_calls == ["/api/v1/setup/first-run/mcp-tools/apply"]
    assert service.apply_requests == []


def test_first_run_mcp_tools_apply_after_completion_requires_admin_auth(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)
    auth_calls = []

    async def _missing_principal(request):
        auth_calls.append(request.url.path)
        return None

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _missing_principal)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={"selected_pack_ids": ["research"], "selected_addon_ids": []},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "system_configure_required"
    assert auth_calls == ["/api/v1/setup/first-run/mcp-tools/apply"]
    assert service.apply_requests == []


def test_first_run_mcp_tools_apply_after_completion_records_actor_id(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    service = _FakeMcpToolsService()
    _override_mcp_tools_service(monkeypatch, service)

    async def _admin_principal(_request):
        return SimpleNamespace(user_id=42, permissions=["system.configure"])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _admin_principal)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={"selected_pack_ids": ["research"], "selected_addon_ids": []},
    )

    assert response.status_code == 200
    assert service.apply_requests[0]["actor_id"] == 42


def test_first_run_mcp_tools_apply_returns_conflict_for_profile_conflict(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    service = _FakeMcpToolsService(
        result=McpToolsApplyResult(
            status="conflict",
            profile_id=7,
            assignment_id=None,
            catalog_version="2026-07-04.v1",
            selected_pack_ids=["research"],
            selected_addon_ids=[],
            effective_tool_count=3,
            effective_tools=["knowledge.search", "knowledge.get", "mcp.tools.list"],
            disabled_addons=[],
            validation_state="not_run",
            step_payload={},
            conflict={"reason": "profile_manually_changed", "profile_id": 7},
        )
    )
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/apply",
        json={"selected_pack_ids": ["research"], "selected_addon_ids": []},
    )

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["status"] == "conflict"
    assert detail["conflict"]["reason"] == "profile_manually_changed"
    assert "mcp_tools" not in FirstRunStateStore(state_path).load().step_data


def test_first_run_mcp_tools_validate_rejects_before_packs_saved(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    _override_mcp_tools_service(monkeypatch, _FakeMcpToolsService())

    response = setup_client.post("/api/v1/setup/first-run/mcp-tools/validate", json={})

    assert response.status_code == 409
    assert response.json()["detail"] == "mcp_tools_selection_required"


def test_first_run_mcp_tools_validate_request_has_no_ignored_fields():
    assert setup_endpoint.McpToolsValidateRequest.model_fields == {}


def test_first_run_mcp_tools_validate_rejects_unknown_execution_fields(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post(
        "/api/v1/setup/first-run/mcp-tools/validate",
        json={"tool_name": "notes.delete", "arguments": {}, "endpoint_config": {}},
    )

    assert response.status_code == 422
    assert service.validate_requests == []


def test_first_run_mcp_tools_validate_persists_safe_service_result_during_incomplete_setup(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post("/api/v1/setup/first-run/mcp-tools/validate", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "validated"
    assert body["validation_state"] == "built_in_passed"
    assert body["validation_message"] == "Built-in MCP tool check passed."
    assert body["sample_tool_name"] == "mcp.tools.list"
    assert body["external_status"] == "not_configured"
    assert service.validate_requests[0]["saved_state"]["profile_id"] == 7
    state = FirstRunStateStore(state_path).load()
    mcp_tools = state.step_data["mcp_tools"]
    assert mcp_tools["validation_state"] == "built_in_passed"
    assert mcp_tools["sample_tool_name"] == "mcp.tools.list"
    assert mcp_tools["external_status"] == "not_configured"
    assert "policy_document" not in mcp_tools


def test_first_run_mcp_tools_validate_after_completion_without_auth_returns_403(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()
    auth_calls = []

    async def _missing_principal(request):
        auth_calls.append(request.url.path)
        return None

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _missing_principal)
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)

    response = setup_client.post("/api/v1/setup/first-run/mcp-tools/validate", json={})

    assert response.status_code == 403
    assert response.json()["detail"] == "system_configure_required"
    assert auth_calls == ["/api/v1/setup/first-run/mcp-tools/validate"]
    assert service.validate_requests == []
    state = FirstRunStateStore(state_path).load()
    assert state.status == FirstRunStatus.COMPLETED
    assert state.step_data["mcp_tools"]["validation_state"] == "not_run"


def test_admin_mcp_tools_validate_rejects_unknown_execution_fields(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    _override_mcp_tools_admin_guard(monkeypatch)
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )

    response = setup_client.post(
        "/api/v1/setup/admin/mcp-tools/validate",
        json={"tool_name": "notes.delete", "arguments": {}, "endpoint_config": {}},
    )

    assert response.status_code == 422
    assert service.validate_requests == []


def test_admin_mcp_tools_validate_after_completion_requires_system_configure(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)

    async def _non_admin_principal(_request):
        return SimpleNamespace(is_admin=False, permissions=[])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _non_admin_principal)

    response = setup_client.post("/api/v1/setup/admin/mcp-tools/validate", json={})

    assert response.status_code == 403
    assert response.json()["detail"] == "system_configure_required"
    assert service.validate_requests == []


def test_admin_mcp_tools_status_and_validate_reject_admin_without_system_configure(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    service = _FakeMcpToolsService(validate_result=_fake_mcp_validation_result())
    _override_mcp_tools_service(monkeypatch, service)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )

    async def _admin_without_system_configure(_request):
        return SimpleNamespace(is_admin=True, permissions=[])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", _admin_without_system_configure)

    status_response = setup_client.get("/api/v1/setup/admin/mcp-tools/status")
    validate_response = setup_client.post("/api/v1/setup/admin/mcp-tools/validate", json={})

    assert status_response.status_code == 403
    assert status_response.json()["detail"] == "system_configure_required"
    assert validate_response.status_code == 403
    assert validate_response.json()["detail"] == "system_configure_required"
    assert service.validate_requests == []


def test_admin_mcp_tools_status_and_validate_use_saved_state_without_reopening_first_run(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    _override_mcp_tools_admin_guard(monkeypatch)
    _override_mcp_tools_service(monkeypatch, _FakeMcpToolsService(validate_result=_fake_mcp_validation_result()))
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()

    status_response = setup_client.get("/api/v1/setup/admin/mcp-tools/status")
    validate_response = setup_client.post("/api/v1/setup/admin/mcp-tools/validate", json={})

    assert status_response.status_code == 200
    assert status_response.json()["status"] == "saved"
    assert status_response.json()["validation_state"] == "not_run"
    assert validate_response.status_code == 200
    assert validate_response.json()["status"] == "validated"
    assert validate_response.json()["validation_state"] == "built_in_passed"
    assert validate_response.json()["validation_message"] == "Built-in MCP tool check passed."
    assert validate_response.json()["sample_tool_name"] == "mcp.tools.list"
    assert validate_response.json()["external_status"] == "not_configured"
    state = FirstRunStateStore(state_path).load()
    assert state.status == FirstRunStatus.COMPLETED
    assert state.step_data["mcp_tools"]["validation_state"] == "not_run"


def test_admin_mcp_tools_status_reports_profile_manual_change(
    setup_client,
    monkeypatch,
    tmp_path,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_completed(monkeypatch)
    _override_mcp_tools_admin_guard(monkeypatch)
    service = _FakeMcpToolsService(
        recovery_status_result=_fake_mcp_validation_result(
            status="profile_manually_changed",
            validation_state="not_run",
            validation_message="Generated MCP profile was changed in MCP Hub.",
        )
    )
    _override_mcp_tools_service(monkeypatch, service)
    store = FirstRunStateStore(state_path)
    store.update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": None,
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
        },
    )

    status_response = setup_client.get("/api/v1/setup/admin/mcp-tools/status")

    assert status_response.status_code == 200
    assert status_response.json()["status"] == "profile_manually_changed"
    assert status_response.json()["validation_message"] == "Generated MCP profile was changed in MCP Hub."
    assert service.recovery_status_requests[0]["saved_state"]["profile_id"] == 7
    assert service.recovery_status_requests[0]["saved_state"]["selected_pack_ids"] == ["research"]


def test_first_run_provider_save_masks_key_and_writes_config(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text("[API]\ndefault_api = openai\n", encoding="utf-8")
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    raw_key = "sk-abcdefghijklmnopqrstuvwxyz"
    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": raw_key, "make_default": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider_key"] == "openai"
    assert body["status"] == "saved"
    assert body["masked_api_key"] == "sk-...wxyz"
    assert body["make_default"] is True
    assert raw_key not in str(body)
    config_text = config_path.read_text(encoding="utf-8")
    assert "openai_api_key = sk-abcdefghijklmnopqrstuvwxyz" in config_text
    assert "default_api = openai" in config_text


def test_first_run_provider_save_places_new_key_in_api_section(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text(
        "[API]\ndefault_api = openai\n\n[Local-API]\nollama_api_IP = http://127.0.0.1:11434/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": "sk-abcdefghijklmnopqrstuvwxyz"},
    )

    parser = ConfigParser()
    parser.optionxform = str
    parser.read(config_path, encoding="utf-8")
    assert response.status_code == 200
    assert response.json()["status"] == "saved"
    assert parser.get("API", "openai_api_key") == "sk-abcdefghijklmnopqrstuvwxyz"
    assert not parser.has_option("Local-API", "openai_api_key")


def test_first_run_provider_save_rejects_blank_hosted_api_key_without_config_write(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text("[API]\ndefault_api = openai\n", encoding="utf-8")
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": "   "},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "provider_api_key_required"
    config_text = config_path.read_text(encoding="utf-8")
    assert "openai_api_key" not in config_text


def test_first_run_provider_save_keeps_existing_hosted_key_on_blank_update(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text(
        "[API]\ndefault_api = openai\nopenai_api_key = sk-existing-secret\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={
            "provider_key": "openai",
            "api_key": "   ",
            "model": "gpt-4.1-mini",
            "make_default": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["credential_configured"] is True
    assert body["masked_api_key"] is None
    parser = ConfigParser()
    parser.optionxform = str
    parser.read(config_path, encoding="utf-8")
    assert parser.get("API", "openai_api_key") == "sk-existing-secret"
    assert parser.get("API", "openai_model") == "gpt-4.1-mini"


def test_first_run_provider_save_writes_kobold_runtime_endpoint_key(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text("[API]\ndefault_api = openai\n\n[Local-API]\n", encoding="utf-8")
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_endpoint.setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={
            "provider_key": "koboldcpp",
            "base_url": "http://127.0.0.1:5001/api/v1/generate",
            "make_default": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["make_default"] is True
    config_text = config_path.read_text(encoding="utf-8")
    assert "default_api = kobold" in config_text
    assert "kobold_api_IP = http://127.0.0.1:5001/api/v1/generate" in config_text
    assert "kobold_openai_api_IP" not in config_text


def test_first_run_provider_save_marks_existing_local_endpoint_key_configured(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    config_path = tmp_path / "config.txt"
    config_path.write_text(
        "[API]\ndefault_api = openai\n\n[Local-API]\nollama_api_key = local-existing-token\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(setup_endpoint.setup_manager, "get_config_file_path", lambda: config_path)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={
            "provider_key": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "llama3.1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["credential_configured"] is True
    assert body["masked_api_key"] is None
    parser = ConfigParser()
    parser.optionxform = str
    parser.read(config_path, encoding="utf-8")
    assert parser.get("Local-API", "ollama_api_key") == "local-existing-token"
    assert parser.get("Local-API", "ollama_api_IP") == "http://127.0.0.1:11434/v1"


def test_completed_setup_rejects_provider_save_through_first_run_write_guard(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": "sk-abcdefghijklmnopqrstuvwxyz"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"


def test_first_run_provider_save_refreshes_runtime_config_cache(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    writes: list[dict[str, dict[str, str]]] = []
    refresh_calls: list[bool] = []

    def _capture_update_config(updates, *, create_backup=True):  # noqa: ARG001
        writes.append(updates)
        return None

    monkeypatch.setattr(setup_endpoint.setup_manager, "update_config", _capture_update_config)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.clear_config_cache",
        lambda: refresh_calls.append(True),
        raising=False,
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": "sk-abcdefghijklmnopqrstuvwxyz"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["requires_restart"] is False
    assert writes == [{"API": {"openai_api_key": "sk-abcdefghijklmnopqrstuvwxyz"}}]
    assert refresh_calls == [True]


def test_first_run_provider_save_requires_restart_when_cache_refresh_fails(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    monkeypatch.setattr(setup_endpoint.setup_manager, "update_config", lambda updates: None)

    def _raise_refresh_failure():
        raise RuntimeError("raw refresh failure")

    monkeypatch.setattr("tldw_Server_API.app.core.config.clear_config_cache", _raise_refresh_failure, raising=False)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers",
        json={"provider_key": "openai", "api_key": "sk-abcdefghijklmnopqrstuvwxyz"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "saved"
    assert body["requires_restart"] is True
    assert body["failure_category"] == "config_cache_refresh_failed"
    assert "raw refresh failure" not in str(body)


def test_first_run_first_chat_endpoint_records_success_on_ready_response(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    async def _fake_verify_first_chat(*, provider, model, prompt):
        assert provider == "openai"
        assert model == "gpt-4.1-mini"
        assert prompt == "Say hello."
        return {
            "status": "ready",
            "provider": provider,
            "model": model,
            "response_id": "chatcmpl-first-run",
            "response_text": "Hello from setup.",
            "failure_category": None,
            "message": None,
        }

    monkeypatch.setattr("tldw_Server_API.app.core.Setup.first_chat_verifier.verify_first_chat", _fake_verify_first_chat, raising=False)

    response = setup_client.post(
        "/api/v1/setup/first-run/first-chat",
        json={"provider": "openai", "model": "gpt-4.1-mini", "prompt": "Say hello."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["response_text"] == "Hello from setup."
    state = FirstRunStateStore(state_path).load()
    assert state.first_chat.completed is True
    assert state.first_chat.provider == "openai"
    assert state.first_chat.model == "gpt-4.1-mini"
    assert state.first_chat.response_id == "chatcmpl-first-run"


@pytest.mark.parametrize("model", ["/models/gemma/model.gguf", r"C:\models\gemma.gguf"])
def test_first_run_first_chat_preserves_local_model_identifier(
    monkeypatch, tmp_path, setup_client, model,
):
    async def resolve_principal(request):
        return SimpleNamespace(permissions=["system.configure"])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", resolve_principal)
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    async def verify_model(*, provider, model, prompt):
        return {"status": "ready", "provider": provider, "model": model,
                "response_id": "chatcmpl-local", "response_text": "Hello."}

    monkeypatch.setattr("tldw_Server_API.app.core.Setup.first_chat_verifier.verify_first_chat", verify_model)
    response = setup_client.post(
        "/api/v1/setup/first-run/first-chat",
        json={"provider": "llamacpp", "model": model},
    )

    assert response.status_code == 200
    assert response.json()["model"] == model
    restored = setup_client.get("/api/v1/setup/first-run/state")
    assert restored.json()["first_chat"]["model"] == model


def test_first_run_first_chat_endpoint_failure_does_not_record_or_echo_raw_details(
    monkeypatch,
    tmp_path,
    setup_client,
):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
    from tldw_Server_API.app.core.Setup import first_chat_verifier

    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    raw_detail = "bad sk-secret-token at /Users/local/private/config.txt"

    async def _fake_call_chat_completion(**_kwargs):
        raise ChatAuthenticationError(raw_detail, provider="openai")

    monkeypatch.setattr(first_chat_verifier, "_call_chat_completion", _fake_call_chat_completion)

    response = setup_client.post(
        "/api/v1/setup/first-run/first-chat",
        json={"provider": "openai", "model": "gpt-4.1-mini"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["failure_category"] == "auth_failed"
    assert body["response_id"] is None
    assert body["response_text"] is None
    rendered_body = str(body)
    assert "sk-secret-token" not in rendered_body
    assert "/Users/local/private" not in rendered_body
    state = FirstRunStateStore(state_path).load()
    assert state.first_chat.completed is False


@pytest.mark.parametrize(
    "payload",
    [
        {"provider": "sk-secret-token", "model": "gpt-4.1-mini"},
        {"provider": "openai", "model": "/Users/me/.env"},
        {"provider": "llamacpp", "model": "/opt/models/sk-secret-model.gguf"},
        {"provider": "llamacpp", "model": "/models/sk-secret-token/gemma.gguf"},
    ],
)
def test_first_run_first_chat_endpoint_rejects_unsafe_provider_or_model_before_verify(
    monkeypatch,
    tmp_path,
    setup_client,
    payload,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    async def _fake_verify_first_chat(**_kwargs):
        pytest.fail("unsafe first-chat metadata should be rejected before verification")

    monkeypatch.setattr("tldw_Server_API.app.core.Setup.first_chat_verifier.verify_first_chat", _fake_verify_first_chat, raising=False)

    response = setup_client.post("/api/v1/setup/first-run/first-chat", json=payload)

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


def test_first_run_complete_rejects_without_first_chat(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/complete",
        json={"acknowledged_steps": list(REQUIRED_FIRST_RUN_STEPS)},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "first_chat_required"
    assert completion_calls == []


def test_first_run_complete_rejects_acknowledgements_without_persisted_required_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    FirstRunStateStore(state_path).record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/complete",
        json={"acknowledged_steps": list(REQUIRED_FIRST_RUN_STEPS)},
    )

    assert response.status_code == 409
    assert response.json()["detail"].startswith("required_steps_missing:")
    assert completion_calls == []
    assert FirstRunStateStore(state_path).load().status == FirstRunStatus.FIRST_CHAT_COMPLETE


def test_first_run_complete_rejects_missing_required_acknowledgements(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store, skip_steps={"audio_defaults"})
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )

    acknowledged_steps = [step for step in REQUIRED_FIRST_RUN_STEPS if step != "audio_defaults"]
    response = setup_client.post(
        "/api/v1/setup/first-run/complete",
        json={"acknowledged_steps": acknowledged_steps},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "required_steps_missing:audio_defaults"
    assert completion_calls == []
    assert FirstRunStateStore(state_path).load().status == FirstRunStatus.FIRST_CHAT_COMPLETE


def test_first_run_complete_succeeds_after_first_chat_and_required_acknowledgements(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []

    def _mark_legacy_complete(completed):
        state = FirstRunStateStore(state_path).load()
        assert state.status == FirstRunStatus.COMPLETED
        assert set(state.acknowledged_steps) == set(REQUIRED_FIRST_RUN_STEPS)
        completion_calls.append(completed)

    monkeypatch.setattr(setup_endpoint.setup_manager, "mark_setup_completed", _mark_legacy_complete)

    response = setup_client.post(
        "/api/v1/setup/first-run/complete",
        json={"acknowledged_steps": list(REQUIRED_FIRST_RUN_STEPS)},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert completion_calls == [True]
    assert FirstRunStateStore(state_path).load().status == FirstRunStatus.COMPLETED


def test_first_run_defaults_endpoints_persist_state_and_allow_skip_or_defer(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    ingest_response = setup_client.post(
        "/api/v1/setup/first-run/ingest-defaults",
        json={
            "allow_local_file_ingest": True,
            "chunking_profile": "balanced",
            "metadata_mode": "basic",
            "allowed_local_roots": [str(tmp_path / "ingest")],
        },
    )
    audio_response = setup_client.post(
        "/api/v1/setup/first-run/audio-defaults",
        json={
            "mode": "skip",
            "stt_provider": None,
            "tts_provider": None,
            "tts_voice": None,
        },
    )
    advanced_response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "skip",
            "values": {"notes": "state-only"},
        },
    )

    assert ingest_response.json() == {
        "status": "saved",
        "step": "ingest_defaults",
        "requires_restart": False,
    }
    assert audio_response.json() == {
        "status": "saved",
        "step": "audio_defaults",
        "requires_restart": False,
    }
    assert advanced_response.json() == {
        "status": "saved",
        "step": "optional_advanced",
        "requires_restart": False,
    }
    assert ingest_response.status_code == 200
    assert audio_response.status_code == 200
    assert advanced_response.status_code == 200
    state = FirstRunStateStore(state_path).load()
    assert state.step_data["ingest_defaults"]["acknowledged"] is True
    assert state.step_data["ingest_defaults"]["chunking_profile"] == "balanced"
    assert "allowed_local_roots" not in state.step_data["ingest_defaults"]
    assert str(tmp_path / "ingest") not in state_path.read_text(encoding="utf-8")
    assert state.step_data["audio_defaults"]["mode"] == "skip"
    assert state.step_data["optional_advanced"]["rag"] == "defer"
    assert state.step_data["optional_advanced"]["storage_paths"] == "skip"


def test_first_run_optional_advanced_allows_common_public_value_keys(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {
                "default_value": "balanced",
                "display_input": "compact",
                "token_budget": "small",
            },
        },
    )

    assert response.status_code == 200
    state = FirstRunStateStore(state_path).load()
    assert state.step_data["optional_advanced"]["values"] == {
        "default_value": "balanced",
        "display_input": "compact",
        "token_budget": "small",
    }


def test_first_run_optional_advanced_allows_storage_path_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    storage_root = str(tmp_path / "storage" / "media")

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "configure",
            "values": {
                "storage_paths": [storage_root],
                "storage_locations": {"media": storage_root},
            },
        },
    )

    assert response.status_code == 200
    state = FirstRunStateStore(state_path).load()
    assert state.step_data["optional_advanced"]["values"]["storage_paths"] == [storage_root]
    assert state.step_data["optional_advanced"]["values"]["storage_locations"] == {
        "media": storage_root,
    }


def test_first_run_ingest_defaults_rejects_relative_escape_roots(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/ingest-defaults",
        json={
            "allow_local_file_ingest": True,
            "chunking_profile": "balanced",
            "metadata_mode": "automatic",
            "allowed_local_roots": ["../outside"],
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_allowed_local_roots"


def test_first_run_optional_advanced_rejects_secret_like_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"api_key": "sk-secret-token"},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


@pytest.mark.parametrize(
    "secret_text",
    [
        "debug sk-secret-token",
        "cached hf_abcdef1234567890",
        "token github_pat_abcdef1234567890",
        "authorization Bearer secret-token-value",
    ],
)
def test_first_run_optional_advanced_rejects_embedded_secret_like_values(
    monkeypatch,
    tmp_path,
    setup_client,
    secret_text,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"notes": secret_text},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


@pytest.mark.parametrize(
    "secret_key",
    [
        "hf_abcdef1234567890",
        "/Users/me/.env",
    ],
)
def test_first_run_optional_advanced_rejects_secret_or_path_like_nested_keys(
    monkeypatch,
    tmp_path,
    setup_client,
    secret_key,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"notes": {secret_key: "state-only"}},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


def test_first_run_optional_advanced_rejects_nested_path_like_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"notes": {"debug_path": "/Users/me/.env"}},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


def test_first_run_optional_advanced_rejects_embedded_path_like_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"notes": "debug file is /Users/me/.env"},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


@pytest.mark.parametrize(
    "path_text",
    [
        "debug file is /root/.env",
        "config lives at /opt/app/config.txt",
        "volume path /Volumes/Data/.env",
        "mount path /mnt/data/config.txt",
    ],
)
def test_first_run_optional_advanced_rejects_broader_embedded_path_like_values(
    monkeypatch,
    tmp_path,
    setup_client,
    path_text,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/optional-advanced",
        json={
            "rag": "defer",
            "storage_paths": "defer",
            "values": {"notes": path_text},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL
    assert not state_path.exists()


def test_generic_first_run_state_rejects_invalid_ingest_roots(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "ingest_defaults",
            "data": {
                "acknowledged": True,
                "allow_local_file_ingest": True,
                "allowed_local_roots": ["../outside"],
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_allowed_local_roots"
    assert not state_path.exists()


def test_generic_first_run_state_validates_but_does_not_persist_ingest_roots(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    raw_root = str(tmp_path / "ingest")

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "ingest_defaults",
            "data": {
                "acknowledged": True,
                "allow_local_file_ingest": True,
                "chunking_profile": "balanced",
                "metadata_mode": "automatic",
                "allowed_local_roots": [raw_root],
            },
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert "allowed_local_roots" not in body["step_data"]["ingest_defaults"]
    state = FirstRunStateStore(state_path).load()
    assert "allowed_local_roots" not in state.step_data["ingest_defaults"]
    assert raw_root not in state_path.read_text(encoding="utf-8")


def test_first_run_provider_validate_returns_typed_response_without_token_echo(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    raw_token = "secret-local-token"

    async def _fake_validate(payload, *, configured_endpoint):
        assert payload.api_key == raw_token
        assert configured_endpoint.matches(payload.base_url)
        return setup_endpoint.SetupProviderValidationResponse(
            provider_key=payload.provider_key,
            status="ready",
            models=["local-model"],
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Setup.provider_validation.validate_local_openai_endpoint", _fake_validate)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers/validate",
        json={
            "provider_key": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "local-model",
            "api_key": raw_token,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "provider_key": "ollama",
        "status": "ready",
        "failure_category": None,
        "message": None,
        "models": ["local-model"],
        "validation_level": None,
        "can_gate_first_chat": False,
    }
    assert raw_token not in str(body)


def test_first_run_kobold_provider_validate_uses_native_validator(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    raw_token = "secret-local-token"

    async def _fail_openai_validate(payload, *, configured_endpoint):  # noqa: ARG001
        pytest.fail("koboldcpp validation should not use OpenAI-compatible /models")

    async def _fake_kobold_validate(payload, *, configured_endpoint):
        assert payload.provider_key == "koboldcpp"
        assert payload.base_url == "http://127.0.0.1:5001/api/v1/generate"
        assert payload.api_key == raw_token
        assert configured_endpoint.matches(payload.base_url)
        return setup_endpoint.SetupProviderValidationResponse(
            provider_key=payload.provider_key,
            status="ready",
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Setup.provider_validation.validate_local_openai_endpoint", _fail_openai_validate)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Setup.provider_validation.validate_native_kobold_endpoint",
        _fake_kobold_validate,
        raising=False,
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/providers/validate",
        json={
            "provider_key": "koboldcpp",
            "base_url": "http://127.0.0.1:5001/api/v1/generate",
            "api_key": raw_token,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider_key"] == "koboldcpp"
    assert body["status"] == "ready"
    assert raw_token not in str(body)


def test_remote_provider_validation_guard_precedes_scope_and_network(monkeypatch, tmp_path):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    class ScopeMustNotBeCreated:
        @staticmethod
        def from_url(_url):
            pytest.fail("scope must be created only after first-run write authorization")

    async def network_must_not_run(*_args, **_kwargs):
        pytest.fail("provider validation network I/O must not run before authorization")

    monkeypatch.setattr("tldw_Server_API.app.core.Utils.egress.ConfiguredEndpointScope", ScopeMustNotBeCreated)
    monkeypatch.setattr("tldw_Server_API.app.core.Setup.provider_validation.validate_local_openai_endpoint", network_must_not_run)

    client = TestClient(app, client=("203.0.113.10", 50000))
    try:
        response = client.post(
            "/api/v1/setup/first-run/providers/validate",
            headers={"host": "server.example"},
            json={
                "provider_key": "ollama",
                "base_url": "http://10.0.0.5:11434/v1",
            },
        )
    finally:
        client.close()

    assert response.status_code == 403
    assert response.json() == {
        "detail": "Setup writes are only available from localhost unless remote setup access is explicitly enabled.",
    }
    assert not state_path.exists()


def test_first_run_hosted_provider_validate_rejects_blank_key_with_typed_response(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/providers/validate",
        json={"provider_key": "openai", "api_key": "   "},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider_key"] == "openai"
    assert body["status"] == "failed"
    assert body["failure_category"] == "provider_api_key_required"


def test_first_run_hosted_provider_validate_accepts_plausible_key_without_echo(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    raw_key = "sk-abcdefghijklmnopqrstuvwxyz"

    response = setup_client.post(
        "/api/v1/setup/first-run/providers/validate",
        json={"provider_key": "openai", "api_key": raw_key},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider_key"] == "openai"
    assert body["status"] == "accepted"
    assert body["failure_category"] is None
    assert raw_key not in str(body)


def test_first_run_metadata_classifies_forwarded_remote_browser_as_remote(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    original_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[setup_endpoint.require_local_setup_access] = lambda: None
    try:
        response = setup_client.get(
            "/api/v1/setup/first-run/metadata",
            headers={
                "host": "localhost",
                "x-forwarded-for": "203.0.113.10",
            },
        )
    finally:
        app.dependency_overrides = original_overrides

    assert response.status_code == 200
    body = response.json()
    assert body["connection"]["browser_access"] == "remote"
    assert body["bundled_single_user_auth_available"] is False
    assert body["manual_auth_required"] is True


def test_first_run_metadata_ignores_spoofed_local_forwarded_for_from_remote_client(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="203.0.113.10",
        host="example.test",
        forwarded_for="127.0.0.1",
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_rejects_mixed_forwarded_for_chain_from_trusted_local_proxy(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        forwarded_for="127.0.0.1, 203.0.113.10",
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_rejects_conflicting_forwarded_client_headers(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        forwarded_for="127.0.0.1",
        extra_headers={"forwarded": "for=203.0.113.10"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_classifies_x_real_ip_from_trusted_local_proxy_as_remote(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        extra_headers={"x-real-ip": "203.0.113.10"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_classifies_forwarded_for_from_trusted_local_proxy_as_remote(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        extra_headers={"forwarded": "for=203.0.113.10;proto=https"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_rejects_mixed_forwarded_header_chain_from_trusted_local_proxy(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        extra_headers={"forwarded": "for=127.0.0.1, for=203.0.113.10"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "remote"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_treats_malformed_forwarded_header_chain_as_unknown(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        extra_headers={"forwarded": "for=127.0.0.1, for=not-an-ip"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "unknown"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_first_run_metadata_proxy_evidence_without_client_ip_is_not_local(monkeypatch):
    _setup_needs_setup(monkeypatch)
    request = _make_setup_metadata_request(
        client_host="127.0.0.1",
        host="localhost",
        extra_headers={"x-forwarded-proto": "https"},
    )

    metadata = setup_endpoint.build_first_run_metadata(request)

    assert metadata.connection.browser_access == "unknown"
    assert metadata.bundled_single_user_auth_available is False
    assert metadata.manual_auth_required is True


def test_completed_setup_rejects_first_run_writes(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    store.mark_completed()

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"


@pytest.mark.parametrize(
    "state_factory",
    [
        "completed",
        "skipped",
        "blocked",
    ],
)
def test_setup_config_allows_terminal_first_run_state_for_recovery_surface(
    monkeypatch,
    tmp_path,
    setup_client,
    state_factory,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    if state_factory == "completed":
        _persist_required_first_run_step_data(store)
        store.record_first_chat_success(
            provider="openai",
            model="gpt-4.1-mini",
            response_id="chatcmpl-test",
        )
        store.mark_completed()
    elif state_factory == "skipped":
        store.mark_skipped(reason="user_skip")
    else:
        state_path.write_text("{", encoding="utf-8")
        assert store.load().status == FirstRunStatus.BLOCKED
    writes: list[dict[str, dict[str, str]]] = []

    def _capture_update_config(updates, *, create_backup=True):  # noqa: ARG001
        writes.append(updates)
        return tmp_path / "config.bak"

    monkeypatch.setattr(setup_endpoint.setup_manager, "update_config", _capture_update_config)

    response = setup_client.post(
        "/api/v1/setup/config",
        json={"updates": {"API": {"default_api": "openai"}}},
    )

    assert response.status_code == 200
    assert writes == [{"API": {"default_api": "openai"}}]


def test_setup_complete_route_uses_recovery_write_guard_without_terminal_state_block(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    FirstRunStateStore(state_path).mark_skipped(reason="user_skip")
    complete_calls: list[setup_endpoint.SetupCompleteRequest] = []

    async def _fake_complete_setup_flow(payload, background_tasks):  # noqa: ARG001
        complete_calls.append(payload)
        return {
            "success": True,
            "message": "completed",
            "requires_restart": True,
            "install_plan_submitted": False,
        }

    monkeypatch.setattr(setup_endpoint, "_complete_setup_flow", _fake_complete_setup_flow)

    response = setup_client.post("/api/v1/setup/complete", json={})

    assert response.status_code == 200
    assert len(complete_calls) == 1


def test_setup_config_refreshes_runtime_config_cache_after_write(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    refresh_calls: list[bool] = []

    monkeypatch.setattr(setup_endpoint.setup_manager, "update_config", lambda updates: tmp_path / "config.bak")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.clear_config_cache",
        lambda: refresh_calls.append(True),
        raising=False,
    )

    response = setup_client.post(
        "/api/v1/setup/config",
        json={"updates": {"API": {"default_api": "openai"}}},
    )

    assert response.status_code == 200
    assert response.json()["requires_restart"] is True
    assert refresh_calls == [True]


@pytest.mark.parametrize(
    "updates",
    [
        {"Setup": {"setup_completed": True}},
        {"Setup": {"enable_first_time_setup": False}},
        {"setup": {"SETUP_COMPLETED": "true"}},
    ],
)
def test_setup_config_rejects_lifecycle_flag_updates(
    monkeypatch,
    tmp_path,
    setup_client,
    updates,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "update_config",
        lambda *_args, **_kwargs: pytest.fail("lifecycle flags must not hit update_config"),
    )

    response = setup_client.post("/api/v1/setup/config", json={"updates": updates})

    assert response.status_code == 400
    assert response.json()["detail"] == "setup_lifecycle_flags_not_allowed"
    assert FirstRunStateStore(state_path).load().status == FirstRunStatus.NOT_STARTED


def test_setup_complete_rejects_without_first_chat_and_does_not_mark_legacy_complete(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )

    response = setup_client.post("/api/v1/setup/complete", json={})

    assert response.status_code == 409
    assert response.json()["detail"] == "first_chat_required"
    assert completion_calls == []


def test_setup_complete_marks_legacy_complete_only_after_first_run_completion(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )

    response = setup_client.post("/api/v1/setup/complete", json={})

    assert response.status_code == 200
    assert FirstRunStateStore(state_path).load().status == FirstRunStatus.COMPLETED
    assert completion_calls == [True]


def test_setup_complete_does_not_persist_first_run_completion_when_legacy_write_fails(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )

    def _raise_legacy_completion_failure(completed):  # noqa: ARG001
        raise RuntimeError("raw legacy config path /tmp/secret-config")

    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        _raise_legacy_completion_failure,
    )

    response = setup_client.post("/api/v1/setup/complete", json={})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to persist setup completion."}
    state = FirstRunStateStore(state_path).load()
    assert state.status == FirstRunStatus.FIRST_CHAT_COMPLETE
    assert state.completed_at is None


def test_setup_complete_does_not_mark_completed_when_disable_prompt_write_fails(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []

    def _raise_disable_prompt_write_failure(updates, *, create_backup=True):  # noqa: ARG001
        if updates == {setup_endpoint.setup_manager.SETUP_SECTION: {"enable_first_time_setup": False}}:
            raise RuntimeError("raw disable prompt path /tmp/config.txt")
        return tmp_path / "config.bak"

    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )
    monkeypatch.setattr(setup_endpoint.setup_manager, "update_config", _raise_disable_prompt_write_failure)

    response = setup_client.post(
        "/api/v1/setup/complete",
        json={"disable_first_time_setup": True},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to persist setup completion."}
    assert completion_calls == []
    state = FirstRunStateStore(state_path).load()
    assert state.status == FirstRunStatus.FIRST_CHAT_COMPLETE
    assert state.completed_at is None


def test_setup_complete_does_not_mark_legacy_when_first_run_completion_write_fails(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    _persist_required_first_run_step_data(store)
    store.record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    completion_calls: list[bool] = []
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "mark_setup_completed",
        lambda completed: completion_calls.append(completed),
    )
    original_save_unlocked = FirstRunStateStore._save_unlocked

    def _fail_completed_state_save(self, state):
        if state.status == FirstRunStatus.COMPLETED:
            raise OSError("raw state path /tmp/first-run-state")
        return original_save_unlocked(self, state)

    monkeypatch.setattr(FirstRunStateStore, "_save_unlocked", _fail_completed_state_save)

    response = setup_client.post("/api/v1/setup/complete", json={})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to persist setup completion."}
    assert completion_calls == []
    state = FirstRunStateStore(state_path).load()
    assert state.status == FirstRunStatus.FIRST_CHAT_COMPLETE
    assert state.completed_at is None


def test_legacy_completed_setup_rejects_first_run_writes_without_state_file(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": True,
            "setup_completed": True,
            "completed": True,
            "needs_setup": False,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"


def test_disabled_legacy_completed_setup_rejects_first_run_writes_without_state_file(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": False,
            "setup_completed": True,
            "completed": True,
            "needs_setup": False,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"


def test_disabled_incomplete_setup_rejects_first_run_writes_without_state_file(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": False,
            "setup_completed": False,
            "completed": False,
            "needs_setup": False,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "setup_disabled"


def test_enabled_inconsistent_not_needed_setup_rejects_first_run_writes_without_state_file(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    monkeypatch.setattr(
        setup_endpoint.setup_manager,
        "get_status_snapshot",
        lambda: {
            "enabled": True,
            "setup_completed": False,
            "completed": False,
            "needs_setup": False,
            "auth_mode": "single_user",
            "allow_remote_setup_access": False,
            "remote_access_env_override": False,
            "remote_access_active": False,
        },
    )

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "setup_already_completed"


def test_first_run_state_rejects_unknown_step_with_empty_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "not_real", "data": {}},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    state = FirstRunStateStore(state_path).load()
    assert state.current_step != "not_real"
    assert "not_real" not in state.completed_steps
    assert "not_real" not in state.step_data


def test_first_run_state_rejects_unsupported_public_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "value": "sk-raw",
                "endpoint_config": {"url": "http://localhost:11434"},
                "acknowledged": True,
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    if state_path.exists():
        assert "raw-provider-secret" not in state_path.read_text(encoding="utf-8")
    state_response = setup_client.get("/api/v1/setup/first-run/state")
    assert state_response.status_code == 200
    assert "sk-raw" not in str(state_response.json())


@pytest.mark.parametrize(
    "model_id",
    ["../../Language_Models/Qwen3.8-27B.gguf", "/opt/models/local.gguf", r"C:\models\local.gguf", r"\\server\share\model.gguf", "C:/x", "/x"],
)
@pytest.mark.parametrize("authenticated", [False, True, "unprivileged"])
def test_first_run_provider_model_identifier_roundtrips_path_like_ids(monkeypatch, tmp_path, setup_client, model_id, authenticated):
    """Persist local identifiers while disclosing paths only to configuration administrators."""
    from fastapi import HTTPException
    async def resolve_principal(request):
        if not authenticated:
            raise HTTPException(401, "Not authenticated")
        return SimpleNamespace(permissions=["system.configure"] if authenticated is True else ["notes.read"])
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", resolve_principal)
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {"default_provider": "llamacpp", "default_model": model_id}},
    )

    assert response.status_code == 200
    assert model_id not in response.text
    resumed = setup_client.get("/api/v1/setup/first-run/state")
    assert resumed.json()["step_data"]["providers"].get("default_model") == (model_id if authenticated is True else None)
    assert FirstRunStateStore(state_path).load().step_data["providers"]["default_model"] == model_id

    from tldw_Server_API.app.core.Setup import first_chat_verifier

    async def _fake_call_chat_completion(*, provider, model, prompt):
        assert provider == "llamacpp"
        assert model == model_id
        return {"id": "chatcmpl-local", "choices": [{"message": {"content": "Hello."}}]}

    monkeypatch.setattr(first_chat_verifier, "_call_chat_completion", _fake_call_chat_completion)
    verified = setup_client.post(
        "/api/v1/setup/first-run/first-chat",
        json={"provider": "llamacpp", "model": model_id},
    )
    assert verified.status_code == 200
    assert verified.json()["status"] == "ready"
    assert verified.json()["model"] == model_id
    resumed_chat = setup_client.get("/api/v1/setup/first-run/state").json()["first_chat"]
    assert resumed_chat["completed"] is True
    assert resumed_chat["model"] == (model_id if authenticated is True else None)
    skipped = setup_client.post("/api/v1/setup/first-run/skip", json={"reason": "later"})
    assert skipped.status_code == 200
    assert model_id not in skipped.text


def test_first_run_state_rejects_path_model_for_hosted_provider(monkeypatch, tmp_path, setup_client):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {"default_provider": "openai", "default_model": "/Users/me/.env"}},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL}
    assert "providers" not in FirstRunStateStore(state_path).load().step_data


@pytest.mark.parametrize("model_id", ["/opt/models/sk-secret-model.gguf", "hf_abcdef1234567890"])
def test_first_run_provider_model_identifier_still_rejects_secret_values(monkeypatch, tmp_path, setup_client, model_id):
    """The model-ID path exception must not allow credential-shaped values."""
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {"default_provider": "llamacpp", "default_model": model_id}},
    )

    assert response.status_code == 400
    assert model_id not in str(FirstRunStateStore(state_path).load().step_data)


def test_first_run_state_rejects_secret_like_allowed_public_step_value(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "acknowledged": True,
                "default_provider": "sk-raw",
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    state_response = setup_client.get("/api/v1/setup/first-run/state")
    assert state_response.status_code == 200
    assert "sk-raw" not in str(state_response.json())


def test_first_run_state_rejects_huggingface_token_like_allowed_public_step_value(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "acknowledged": True,
                "default_provider": "hf_abcdef1234567890",
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    state_response = setup_client.get("/api/v1/setup/first-run/state")
    assert state_response.status_code == 200
    assert "hf_abcdef1234567890" not in str(state_response.json())


def test_first_run_state_persists_allowed_public_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "acknowledged": True,
                "default_provider": "openai",
                "default_model": "gpt-4.1-mini",
            },
        },
    )

    assert response.status_code == 200
    providers_data = response.json()["step_data"]["providers"]
    assert providers_data["acknowledged"] is True
    assert providers_data["default_provider"] == "openai"
    assert providers_data["default_model"] == "gpt-4.1-mini"


@pytest.mark.parametrize("model", ["/models/gemma/model.gguf", r"C:\models\gemma.gguf", "llama//models/gemma.gguf"])
def test_first_run_provider_progress_preserves_local_model_identifier(
    monkeypatch, tmp_path, setup_client, model,
):
    async def resolve_principal(request):
        return SimpleNamespace(permissions=["system.configure"])

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", resolve_principal)
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {
            "acknowledged": True, "default_provider": "llamacpp", "default_model": model,
        }},
    )

    assert response.status_code == 200
    assert model not in response.text
    restored = setup_client.get("/api/v1/setup/first-run/state")
    assert restored.json()["step_data"]["providers"]["default_model"] == model


@pytest.mark.parametrize("data", [
    {"default_model": "/models/sk-secret-token/gemma.gguf"},
    {"default_model": "hf_abcdef1234567890"},
    {"default_provider": "/private/provider/config"},
    {"default_model": "/Users/me/.env"},
])
def test_first_run_provider_progress_rejects_secrets_and_other_paths(
    monkeypatch, tmp_path, setup_client, data,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    store = FirstRunStateStore(state_path)
    existing = {"default_provider": "openai", "default_model": "gpt-4.1-mini", "acknowledged": False}
    store.update_step("providers", existing)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {"acknowledged": True, **data}},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": setup_endpoint.UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL}
    assert store.load().step_data["providers"] == existing

@pytest.mark.parametrize("base_url", [None, "http://127.0.0.1:8010/v1", "https://example.invalid/api/v1"])
def test_provider_endpoint_draft_roundtrips_without_acknowledging(monkeypatch, tmp_path, setup_client, base_url):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    data = {
        "acknowledged": False,
        "default_provider": "llamacpp",
        "default_model": "working-model",
        "default_base_url": base_url,
        "default_provider_credential_configured": False,
    }
    response = setup_client.post("/api/v1/setup/first-run/state", json={"step": "providers", "data": data})
    assert response.status_code == 200  # nosec B101 - pytest verifies the public draft write.
    assert response.json()["step_data"]["providers"] == data  # nosec B101 - pytest verifies nonsecret draft data.
    resumed = setup_client.get("/api/v1/setup/first-run/state")
    assert resumed.status_code == 200  # nosec B101 - pytest verifies the resume response.
    assert resumed.json()["step_data"]["providers"] == data  # nosec B101 - pytest verifies the retained endpoint.
    assert "providers" not in resumed.json()["completed_steps"]  # nosec B101 - pytest enforces the acknowledgement gate.


@pytest.mark.parametrize("base_url", [
    "http://user:synthetic-value@localhost:8010/v1",
    "http://localhost:8010/v1?api_key=synthetic-value",
    "http://localhost:8010/v1#synthetic-value",
    "not-a-url", "file:///tmp/provider", "http://localhost:invalid/v1", "http:///v1",
    ["http://localhost:8010/v1"], {"url": "http://localhost:8010/v1"},
])
def test_provider_endpoint_draft_rejects_unsafe_values(monkeypatch, tmp_path, setup_client, base_url):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    response = setup_client.post("/api/v1/setup/first-run/state", json={
        "step": "providers", "data": {"default_provider": "llamacpp", "default_base_url": base_url}
    })
    assert response.status_code == 400  # nosec B101 - pytest checks unsafe metadata rejection.
    assert response.json()["detail"] == "unsupported_first_run_step_data"  # nosec B101 - pytest checks the retained error contract.
    assert "default_base_url" not in FirstRunStateStore(state_path).load().step_data.get("providers", {})  # nosec B101 - pytest verifies no unsafe write.


@pytest.mark.parametrize("base_url", [
    "http://user:synthetic-value@localhost:8010/v1",
    "http://localhost:8010/v1?api_key=synthetic-value",
    "http://localhost:8010/v1#synthetic-value",
    "not-a-url", "file:///tmp/provider", "http://localhost:invalid/v1", "http:///v1",
    ["http://localhost:8010/v1"], {"url": "http://localhost:8010/v1"},
])
def test_provider_endpoint_draft_hides_unsafe_stored_values(monkeypatch, tmp_path, setup_client, base_url):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    FirstRunStateStore(state_path).update_step("providers", {"default_provider": "llamacpp", "default_base_url": base_url})
    response = setup_client.get("/api/v1/setup/first-run/state")
    assert response.status_code == 200  # nosec B101 - pytest verifies public reads remain available.
    assert "default_base_url" not in response.json()["step_data"]["providers"]  # nosec B101 - pytest enforces secret/type filtering on stored data.


def test_first_run_state_persists_provider_credential_configured_marker(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "acknowledged": True,
                "default_provider": "openai",
                "default_model": "gpt-4.1-mini",
                "default_provider_credential_configured": True,
            },
        },
    )

    assert response.status_code == 200
    providers_data = response.json()["step_data"]["providers"]
    assert providers_data["default_provider_credential_configured"] is True

    state_response = setup_client.get("/api/v1/setup/first-run/state")
    assert state_response.status_code == 200
    persisted_provider_data = state_response.json()["step_data"]["providers"]
    assert persisted_provider_data["default_provider_credential_configured"] is True


def test_first_run_state_rejects_real_provider_credential_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={
            "step": "providers",
            "data": {
                "acknowledged": True,
                "default_provider": "openai",
                "provider_credential": "raw-provider-secret",
            },
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unsupported_first_run_step_data"
    if state_path.exists():
        assert "raw-provider-secret" not in state_path.read_text(encoding="utf-8")
    state_response = setup_client.get("/api/v1/setup/first-run/state")
    assert state_response.status_code == 200
    assert "raw-provider-secret" not in str(state_response.json())


def test_first_run_state_get_projects_only_public_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).update_step(
        "providers",
        {
            "acknowledged": True,
            "default_provider": "openai",
            "default_model": "gpt-4.1-mini",
        },
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    payload["step_data"]["providers"].update(
        {
            "api_key": "sk-raw",
            "nested": {"token": "secret-token"},
        }
    )
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    providers_data = body["step_data"]["providers"]
    assert providers_data == {
        "acknowledged": True,
        "default_provider": "openai",
        "default_model": "gpt-4.1-mini",
    }
    rendered_body = str(body)
    assert "sk-raw" not in rendered_body
    assert "secret-token" not in rendered_body


def test_first_run_state_get_filters_secret_like_allowed_public_step_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).update_step(
        "setup_path",
        {
            "acknowledged": True,
            "selected_options": {
                "adapter": "sk-raw",
                "mode": "local",
            },
        },
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    assert body["step_data"]["setup_path"] == {"acknowledged": True}
    assert "sk-raw" not in str(body)


def test_first_run_state_get_filters_huggingface_token_like_allowed_public_step_values(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).update_step(
        "providers",
        {
            "acknowledged": True,
            "default_provider": "hf_abcdef1234567890",
        },
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    assert body["step_data"]["providers"] == {"acknowledged": True}
    assert "hf_abcdef1234567890" not in str(body)


@pytest.mark.parametrize("model", ["/Users/me/.env", "/models/sk-secret-token/gemma.gguf"])
def test_first_run_state_get_filters_unsafe_first_chat_metadata(
    monkeypatch,
    tmp_path,
    setup_client,
    model,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).record_first_chat_success(
        provider="openai",
        model="gpt-4.1-mini",
        response_id="chatcmpl-test",
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    payload["first_chat"].update(
        {
            "provider": "sk-secret-token",
            "model": model,
            "response_id": "hf_abcdef1234567890",
        }
    )
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    assert body["first_chat"]["completed"] is True
    assert body["first_chat"]["provider"] is None
    assert body["first_chat"]["model"] is None
    assert body["first_chat"]["response_id"] is None
    rendered_body = str(body)
    assert "sk-secret-token" not in rendered_body
    assert model not in rendered_body
    assert "hf_abcdef1234567890" not in rendered_body


def test_first_run_state_get_filters_non_public_step_fields(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).update_step(
        "providers",
        {
            "acknowledged": True,
            "default_provider": "openai",
        },
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    payload.update(
        {
            "current_step": "hf_abcdef1234567890",
            "completed_steps": ["providers", "not_real", "hf_abcdef1234567890"],
            "acknowledged_steps": ["providers", "hf_abcdef1234567890"],
            "skipped_steps": ["audio_defaults", "hf_abcdef1234567890"],
        }
    )
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    body = response.json()
    assert body["current_step"] is None
    assert body["completed_steps"] == ["providers"]
    assert body["acknowledged_steps"] == ["providers"]
    assert body["skipped_steps"] == ["audio_defaults"]
    assert "hf_abcdef1234567890" not in str(body)
    assert "not_real" not in str(body)


def test_first_run_state_get_projects_only_public_mcp_tools_step_data(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    state = FirstRunStateStore(state_path).update_step(
        "mcp_tools",
        {
            "acknowledged": True,
            "selected_pack_ids": ["research"],
            "selected_addon_ids": [],
            "confirmed_addon_ids": [],
            "confirmation_version": "2026-07-04.v1",
            "validation_state": "not_run",
            "profile_id": 7,
            "assignment_id": 11,
            "catalog_version": "2026-07-04.v1",
            "effective_tool_count": 3,
            "validated_at": None,
            "validation_message": None,
            "last_validation_run_id": None,
            "sample_tool_name": None,
            "external_status": None,
        },
    )
    payload = setup_endpoint.json.loads(state.model_dump_json())
    payload["step_data"]["mcp_tools"].update(
        {
            "effective_tools": ["notes.delete"],
            "policy_document": {"allowed_tools": ["notes.delete"]},
            "endpoint_config": {"url": "https://example.test"},
        }
    )
    state_path.write_text(setup_endpoint.json.dumps(payload), encoding="utf-8")

    response = setup_client.get("/api/v1/setup/first-run/state")

    assert response.status_code == 200
    mcp_tools = response.json()["step_data"]["mcp_tools"]
    assert set(mcp_tools) == {
        "acknowledged",
        "selected_pack_ids",
        "selected_addon_ids",
        "confirmed_addon_ids",
        "confirmation_version",
        "validation_state",
        "profile_id",
        "assignment_id",
        "catalog_version",
        "effective_tool_count",
        "validated_at",
        "validation_message",
        "last_validation_run_id",
        "sample_tool_name",
        "external_status",
    }
    rendered_body = str(response.json())
    assert "notes.delete" not in rendered_body
    assert "https://example.test" not in rendered_body


def test_skipped_first_run_state_rejected_by_shared_write_guard(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    FirstRunStateStore(state_path).mark_skipped(reason="user_skip")
    monkeypatch.setattr(FirstRunStateStore, "update_step", _fail_if_state_update_reaches_endpoint)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "state_skipped"


def test_blocked_first_run_state_rejected_by_shared_write_guard(
    monkeypatch,
    tmp_path,
    setup_client,
):
    state_path = tmp_path / "first_run_state.json"
    monkeypatch.setattr(setup_endpoint, "FIRST_RUN_STATE_PATH", state_path, raising=False)
    _setup_needs_setup(monkeypatch)
    state_path.write_text("{", encoding="utf-8")
    recovered = FirstRunStateStore(state_path).load()
    assert recovered.status == FirstRunStatus.BLOCKED
    monkeypatch.setattr(FirstRunStateStore, "update_step", _fail_if_state_update_reaches_endpoint)

    response = setup_client.post(
        "/api/v1/setup/first-run/state",
        json={"step": "providers", "data": {}},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "state_blocked"


@pytest.mark.parametrize("model_id", ["org/model", "llama3:8b", "local-model.gguf"])
def test_public_setup_keeps_opaque_model_names(model_id):
    provider = {"default_provider": "llamacpp", "default_model": model_id}
    assert setup_endpoint._public_first_run_step_data("providers", provider)["default_model"] == model_id
    assert setup_endpoint._public_first_chat_payload({"provider": "llamacpp", "model": model_id})["model"] == model_id
