from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.routing import APIRoute

from tldw_Server_API.app.core.AuthNZ.privilege_catalog import PrivilegeCatalog, load_catalog
from tldw_Server_API.app.core.PrivilegeMaps import startup as privilege_startup
from tldw_Server_API.app.core.PrivilegeMaps.introspection import (
    collect_privilege_route_registry,
    serialize_route_registry,
)
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes
from tldw_Server_API.app.main import app as fastapi_app
from tldw_Server_API.tests.helpers.app_main_state import reload_app_main


@pytest.mark.parametrize("quotas_enabled", ["true", "false"])
@pytest.mark.parametrize(
    ("path", "scope", "endpoint_module", "endpoint_name"),
    [
        ("/api/v1/rag/search", "rag.search", "rag_unified", "unified_search_endpoint"),
        ("/api/v1/text2sql/query", "text2sql.query", "text2sql", "query_text2sql"),
    ],
)
def test_served_query_routes_register_quota_dependency_even_when_disabled(
    monkeypatch,
    quotas_enabled,
    path,
    scope,
    endpoint_module,
    endpoint_name,
):
    """Quota enablement changes enforcement, never the served route contract."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", quotas_enabled)
    app = reload_app_main().app
    routes = [
        served
        for served in iter_served_routes(app.routes)
        if isinstance(served.route, APIRoute) and served.path == path and "POST" in served.methods
    ]
    assert len(routes) == 1
    served = routes[0]
    route = served.route
    assert route.endpoint.__module__ == f"tldw_Server_API.app.api.v1.endpoints.{endpoint_module}"
    assert route.endpoint.__name__ == endpoint_name
    quota_dependencies = [
        dependency.call
        for dependency in served.dependant.dependencies
        if getattr(dependency.call, "__module__", None) == "tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps"
    ]
    assert len(quota_dependencies) == 1
    assert quota_dependencies[0].__qualname__ == "require_rag_query_quota.<locals>._check"
    registry = serialize_route_registry(collect_privilege_route_registry(app, load_catalog(), strict=True))
    expected = json.loads(Path("tldw_Server_API/tests/fixtures/privilege_route_registry_snapshot.json").read_text())
    quota_record = {
        "id": "usage_quota_deps._check",
        "type": "dependency",
        "module": "tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps",
    }
    for bucket in ("any", scope):
        live = next(entry for entry in registry[bucket] if entry["path"] == path and entry["methods"] == ["POST"])
        snapshot = next(entry for entry in expected[bucket] if entry["path"] == path and entry["methods"] == ["POST"])
        assert quota_record in live["dependencies"]
        assert snapshot == live


def _build_test_catalog() -> PrivilegeCatalog:
    """Construct a minimal privilege catalog for introspection unit tests."""
    payload: dict[str, object] = {
        "version": "test-1.0",
        "updated_at": datetime(2025, 1, 1, tzinfo=timezone.utc).isoformat(),
        "scopes": [
            {
                "id": "media.ingest",
                "description": "Ingest media assets.",
                "resource_tags": ["media", "ingest"],
                "sensitivity_tier": "high",
                "rate_limit_class": "standard",
                "default_roles": ["admin"],
                "feature_flag_id": None,
                "ownership_predicates": [],
                "doc_url": None,
            }
        ],
        "feature_flags": [],
        "rate_limit_classes": [
            {
                "id": "standard",
                "requests_per_min": 60,
                "burst": 10,
                "notes": "Test tier",
            }
        ],
        "ownership_predicates": [],
    }
    return PrivilegeCatalog.model_validate(payload)


def _make_async_dependency(
    name: str,
    *,
    scope: str | None = None,
    endpoint: str | None = None,
    rate_resource: str | None = None,
    rate_resources: tuple[str, ...] | None = None,
):
    async def _dependency():
        return None

    _dependency.__name__ = name
    _dependency.__qualname__ = name
    if scope:
        _dependency._tldw_scope_name = scope
    if endpoint:
        _dependency._tldw_endpoint_id = endpoint
    if rate_resource:
        _dependency._tldw_rate_limit_resource = rate_resource
    if rate_resources:
        _dependency._tldw_rate_limit_resources = rate_resources
    return _dependency


def test_collect_privilege_route_registry_supports_dynamic_rate_resources():
    catalog = _build_test_catalog()
    app = FastAPI()
    scope_dep = _make_async_dependency("scope", scope="media.ingest")
    rate_dep = _make_async_dependency(
        "dynamic_rate",
        rate_resources=("media.ingest", "rag.search"),
    )

    @app.get("/dynamic", dependencies=[Depends(scope_dep), Depends(rate_dep)])
    async def dynamic_route():
        return {"status": "ok"}

    registry = collect_privilege_route_registry(app, catalog)

    assert registry["media.ingest"][0].rate_limit_resources == (
        "media.ingest",
        "rag.search",
    )


def test_collect_privilege_route_registry_captures_metadata():

    catalog = _build_test_catalog()
    app = FastAPI()
    router = APIRouter()

    scope_dep = _make_async_dependency(
        "media_scope_guard",
        scope="media.ingest",
    )
    rate_dep = _make_async_dependency(
        "media_rate_limiter",
        rate_resource="media.ingest",
    )

    @router.post(
        "/api/v1/media/process",
        tags=["media", "catalog"],
        summary="Process media",
        description="Upload or process media payloads.",
        dependencies=[Depends(scope_dep), Depends(rate_dep)],
    )
    async def media_process():
        return {"status": "ok"}

    app.include_router(router)

    registry = collect_privilege_route_registry(app, catalog, strict=True)

    assert "media.ingest" in registry
    assert len(registry["media.ingest"]) == 1
    metadata = registry["media.ingest"][0]

    assert metadata.path == "/api/v1/media/process"
    assert metadata.methods == ("POST",)
    assert metadata.tags == ("media", "catalog")
    assert metadata.summary == "Process media"
    assert metadata.description == "Upload or process media payloads."
    assert metadata.endpoint.endswith("media_process")

    # Dependencies are sorted alphabetically
    dependency_ids = [dep.id for dep in metadata.dependencies]
    assert dependency_ids == [
        "test_privilege_introspection.media_scope_guard",
        "test_privilege_introspection.media_rate_limiter",
    ]
    assert metadata.rate_limit_resources == ("media.ingest",)
    assert {dep.module for dep in metadata.dependencies} == {
        scope_dep.__module__,
        rate_dep.__module__,
    }
    assert set(metadata.dependency_sources) == {
        f"{scope_dep.__module__}.{scope_dep.__qualname__}",
        f"{rate_dep.__module__}.{rate_dep.__qualname__}",
    }


def test_collect_privilege_route_registry_strict_unknown_scope():

    catalog = _build_test_catalog()
    app = FastAPI()
    router = APIRouter()

    unknown_scope_dep = _make_async_dependency(
        "unknown_scope_guard",
        scope="media.unknown",
    )

    @router.get("/api/v1/claims/debug", dependencies=[Depends(unknown_scope_dep)])
    async def debug_endpoint():
        return {"status": "ok"}

    app.include_router(router)

    with pytest.raises(ValueError) as exc_info:
        collect_privilege_route_registry(app, catalog, strict=True)

    assert "media.unknown" in str(exc_info.value)


def test_validate_privilege_metadata_on_startup_invokes_strict_mode(monkeypatch: pytest.MonkeyPatch):
    app = FastAPI()
    catalog = _build_test_catalog()
    sample_registry: dict[str, list[object]] = {"media.ingest": []}
    calls: dict[str, object] = {}
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "1")

    def fake_load_catalog() -> PrivilegeCatalog:

        calls["load_catalog"] = True
        return catalog

    def fake_collect_registry(
        app_arg: FastAPI,
        catalog_arg: PrivilegeCatalog,
        *,
        strict: bool,
    ):
        calls["collect_called"] = strict
        assert strict is True
        assert app_arg is app
        assert catalog_arg is catalog
        return sample_registry

    monkeypatch.setattr(privilege_startup, "load_catalog", fake_load_catalog)
    monkeypatch.setattr(privilege_startup, "collect_privilege_route_registry", fake_collect_registry)

    registry = privilege_startup.validate_privilege_metadata_on_startup(app)
    assert registry is sample_registry
    assert calls["load_catalog"] is True
    assert calls["collect_called"] is True


def test_serialize_route_registry_outputs_deterministic_structure():

    catalog = _build_test_catalog()
    app = FastAPI()
    router = APIRouter()

    scope_dep = _make_async_dependency(
        "media_scope_guard",
        scope="media.ingest",
    )
    rate_dep = _make_async_dependency(
        "media_rate_limiter",
        rate_resource="media.ingest",
    )

    @router.post(
        "/api/v1/media/process",
        summary="Process media",
        description="Upload media assets.",
        tags=["media", "ingest"],
        dependencies=[Depends(scope_dep), Depends(rate_dep)],
    )
    async def media_process():
        return {"status": "ok"}

    app.include_router(router)

    registry = collect_privilege_route_registry(app, catalog, strict=True)
    serialized_first = serialize_route_registry(registry)
    serialized_second = serialize_route_registry(registry)

    assert serialized_first == serialized_second
    assert list(serialized_first.keys()) == ["media.ingest"]
    entry = serialized_first["media.ingest"][0]
    assert entry["path"] == "/api/v1/media/process"
    assert entry["methods"] == ["POST"]
    assert entry["tags"] == ["media", "ingest"]
    assert entry["name"] == "media_process"
    assert entry["endpoint"].endswith("media_process")
    assert entry["summary"] == "Process media"
    assert entry["description"] == "Upload media assets."
    assert entry["rate_limit_resources"] == ["media.ingest"]
    dependency_ids = {dep["id"] for dep in entry["dependencies"]}
    assert dependency_ids == {
        "test_privilege_introspection.media_scope_guard",
        "test_privilege_introspection.media_rate_limiter",
    }
    for dep in entry["dependencies"]:
        assert dep["type"] == "dependency"
        assert dep["module"].endswith("test_privilege_introspection")


def test_privilege_registry_snapshot_matches_live_app():

    catalog = load_catalog()
    registry = collect_privilege_route_registry(fastapi_app, catalog, strict=True)
    serialized = serialize_route_registry(registry)

    snapshot_path = Path("tldw_Server_API/tests/fixtures/privilege_route_registry_snapshot.json")
    assert snapshot_path.exists(), "Missing privilege registry snapshot fixture."
    expected = json.loads(snapshot_path.read_text(encoding="utf-8"))

    assert serialized == expected, (
        "Privilege route registry snapshot is stale. "
        "Run Helper_Scripts/update_privilege_registry_snapshot.py to regenerate and commit the updated snapshot."
    )


@pytest.mark.parametrize(
    ("path", "endpoint_scope", "other_scope"),
    [
        ("/api/v1/chat/completions", "chat.completions", "media.analysis"),
        ("/api/v1/chat/completions/media/{media_analysis_id:int}", "media.analysis", "chat.completions"),
    ],
)
def test_served_chat_aliases_retain_distinct_scopes_and_shared_admission(path, endpoint_scope, other_scope):
    """Registry regeneration must preserve each alias's actual served guards."""
    from tldw_Server_API.app.api.v1.endpoints import chat

    served = [
        entry
        for entry in iter_served_routes(fastapi_app.routes)
        if isinstance(entry.route, APIRoute) and entry.path == path and "POST" in entry.methods
    ]
    assert len(served) == 1
    route = served[0]
    assert route.endpoint is chat.create_chat_completion
    calls = [dependency.call for dependency in route.dependant.dependencies]
    assert chat.require_expected_user in calls
    assert chat.get_auth_principal in calls
    assert chat.enforce_llm_budget in calls
    scope_guards = [call for call in calls if getattr(call, "_tldw_token_scope", False)]
    assert len(scope_guards) == 1
    guard = scope_guards[0]
    assert (guard._tldw_scope_name, guard._tldw_endpoint_id, guard._tldw_count_as) == ("any", endpoint_scope, "call")
    rate_resources = [getattr(call, "_tldw_rate_limit_resource", None) for call in calls]
    assert rate_resources.count("chat.create") == 1
    billing_guards = [
        call
        for call in calls
        if getattr(call, "__module__", "") == "tldw_Server_API.app.api.v1.API_Deps.billing_deps"
        and getattr(call, "__qualname__", "") == "require_within_limit.<locals>._check_limit"
    ]
    assert len(billing_guards) == 1
    registry = serialize_route_registry(collect_privilege_route_registry(fastapi_app, load_catalog(), strict=True))
    for bucket in ("any", endpoint_scope):
        entries = [entry for entry in registry[bucket] if entry["path"] == path and entry["methods"] == ["POST"]]
        assert len(entries) == 1
        assert entries[0]["rate_limit_resources"] == ["chat.create"]
    assert not any(entry["path"] == path for entry in registry.get(other_scope, []))
