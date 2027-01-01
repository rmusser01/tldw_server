"""Keep optional minimal registration aligned with the full application's lazy routers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI

from tldw_Server_API.app.api.v1.router_groups import conditional, minimal
from tldw_Server_API.app.api.v1.router_registry import register_router_specs

pytestmark = pytest.mark.unit

# Canonical routers whose route policy still gates them in the minimal app; every other one is forced on.
POLICY_GATED = {
    "audio", "audio_jobs", "audio_realtime", "audio_realtime_websocket", "audio_websocket", "realtime_compat",
    "jobs_owned", "media", "media_ingest_jobs", "personal-context", "setup",
    *(f"kanban_{part}" for part in ("boards", "cards", "checklists", "comments", "labels", "links", "lists",
                                    "search", "workflow")),
}


@pytest.fixture
def stub_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each unique module and router attribute a distinct, stable identity."""
    targets: dict[tuple[str, str], APIRouter] = {}

    class Endpoint:
        def __init__(self, module: str) -> None:
            self.module = module

        def __getattr__(self, attr: str) -> APIRouter:
            return targets.setdefault((self.module, attr), APIRouter())

    monkeypatch.setattr(conditional, "importlib", SimpleNamespace(import_module=Endpoint))


@pytest.mark.usefixtures("stub_endpoints")
def test_optional_imports_match_canonical_targets_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare lazy module/attribute identity, prefixes, tags and skip policies."""
    monkeypatch.setenv("MINIMAL_TEST_INCLUDE_AUDIO", "1")
    monkeypatch.setenv("MINIMAL_TEST_INCLUDE_AUDIO_JOBS", "1")
    canonical = (
        *minimal.iter_core_router_specs(),
        *minimal.iter_content_router_specs(),
        *minimal.iter_admin_router_specs(),
    )
    by_router = {id(spec.resolve_router()): spec for spec in canonical if spec.route_key != "evaluations"}
    aliases = {"audio_websocket": ("audio-ws",), "mcp_catalogs": ("mcp-catalogs",)}
    optional = list(minimal.iter_minimal_optional_router_specs())
    names = [spec.name or spec.route_key for spec in optional]
    assert len(names) == len(set(names))
    assert {"storage", "skills", "admin", "audio-websocket", "audio-jobs"} <= set(names)
    assert "admin_byok" not in names
    assert [name for name in names if name.startswith("kanban_")] == [
        spec.name for spec in canonical if spec.route_key == "kanban"
    ]
    for spec in optional:
        if spec.route_key == "evaluations":
            assert spec == next(item for item in canonical if item.route_key == "evaluations")
            continue
        source = by_router[id(spec.resolve_router())]
        assert spec.prefix == source.prefix
        assert spec.tags == aliases.get(source.name, source.tags)
        assert spec.skip_context == "in minimal test app"
        assert (spec.route_key, spec.default_stable) == (source.route_key if source.name in POLICY_GATED else "", True)
        assert spec.skip_exceptions == (
            conditional.OptionalRouterMissingModule,
            conditional.OptionalRouterMissingAttribute,
        )


@pytest.mark.usefixtures("stub_endpoints")
def test_minimal_openapi_follows_canonical_route_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed canonical target must register once under its updated prefix and tags."""
    router = APIRouter()

    @router.get("/probe")
    def probe() -> str:
        return "ok"

    content = [
        replace(spec, router=router, prefix="/changed", tags=("updated",)) if spec.name == "vector_stores" else spec
        for spec in minimal.iter_content_router_specs()
    ]
    monkeypatch.setattr(minimal, "iter_content_router_specs", lambda: content)
    selected = next(spec for spec in minimal.iter_minimal_optional_router_specs() if spec.name == "vector-stores")
    assert selected.route_key == ""
    app = FastAPI()
    assert register_router_specs(app, [selected, selected]) == 1
    schema = app.openapi()
    assert list(schema["paths"]) == ["/changed/probe"]
    assert schema["paths"]["/changed/probe"]["get"]["tags"] == ["updated"]
