from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.router_groups.content import API_V1_PREFIX, iter_content_router_specs
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
from tldw_Server_API.app.core.Research_Workspace.capabilities import build_research_workspace_capabilities

pytestmark = pytest.mark.unit


def _closure_values(callable_obj: Any) -> list[Any]:
    closure = getattr(callable_obj, "__closure__", None) or ()
    return [cell.cell_contents for cell in closure]


def test_content_router_specs_include_research_workspace_capabilities_router():
    specs = list(iter_content_router_specs())

    matching = [spec for spec in specs if spec.route_key == "research-workspace"]

    assert len(matching) == 1
    assert matching[0].prefix == API_V1_PREFIX
    assert matching[0].tags == ("research-workspace",)


def test_research_workspace_capabilities_route_is_permission_gated_and_rate_limited():
    from tldw_Server_API.app.api.v1.endpoints import research_workspace

    route = next(
        route
        for route in research_workspace.router.routes
        if getattr(route, "path", None) == "/research-workspace/capabilities"
    )
    dependency_calls = [dependency.call for dependency in route.dependant.dependencies]

    assert any(
        MEDIA_READ in value
        for call in dependency_calls
        for value in _closure_values(call)
        if isinstance(value, list)
    )
    assert any(
        getattr(call, "_tldw_rate_limit_resource", None)
        == "research_workspace.capabilities"
        for call in dependency_calls
    )


@pytest.mark.asyncio
async def test_research_workspace_capabilities_endpoint_returns_user_scoped_payload(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import research_workspace

    seen: dict[str, Any] = {}

    async def fake_collect_research_workspace_capabilities(*, user_id: int | str | None = None, jobs_worker_enabled: bool):
        seen["user_id"] = user_id
        return build_research_workspace_capabilities(
            aggregate_health={
                "status": "ok",
                "checks": {"database": {"status": "healthy"}, "chacha_notes": {"status": "healthy"}},
            },
            rag_health={"status": "degraded"},
            llm_health={"status": "healthy", "components": {"providers": {"initialized": True, "count": 1}}},
            slides_health={"status": "ok"},
            tts_health={"status": "healthy", "providers": {"available": 1}},
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Research_Workspace.capabilities.collect_research_workspace_capabilities",
        fake_collect_research_workspace_capabilities,
    )

    result = await research_workspace.research_workspace_capabilities(current_user=SimpleNamespace(id=42))

    assert seen == {"user_id": 42}
    assert result.capabilities["chat"].mode == "warn"
    assert result.capabilities["chat"].reason_code == "rag_degraded"
    assert "api_key" not in result.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flag", "sidecar", "running"),
    [
        (None, False, True),
        ("true", False, True),
        ("false", False, False),
        (None, True, False),
        # It has no process of its own to run in, so an explicit true keeps it in this one.
        ("true", True, True),
        ("false", True, False),
    ],
)
async def test_capabilities_report_the_worker_as_startup_decides_it(monkeypatch, flag, sidecar, running):
    """Compared with the spec that startup really uses, so the two cannot drift apart."""
    from tldw_Server_API.app.api.v1.endpoints import research_workspace
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext
    from tldw_Server_API.app.services.startup_content_jobs_pollers import provide_content_jobs_worker_specs

    values = {
        "RESEARCH_WORKSPACE_OUTPUT_JOBS_WORKER_ENABLED": flag,
        "TLDW_WORKERS_SIDECAR_MODE": "1" if sidecar else None,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value) if value else monkeypatch.delenv(name, raising=False)
    context = WorkerLifecycleContext(
        app=None,
        settings={},
        test_mode=False,
        route_enabled=lambda *_args, **_options: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
        sidecar_mode=sidecar,
    )
    spec = next(s for s in provide_content_jobs_worker_specs() if s.name == "research_workspace_output_jobs_task")
    assert spec.enabled(context) is running
    seen: dict[str, Any] = {}

    async def collect(**options: Any):
        seen.update(options)

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Research_Workspace.capabilities.collect_research_workspace_capabilities", collect
    )
    await research_workspace.research_workspace_capabilities(current_user=SimpleNamespace(id=42))
    assert seen["jobs_worker_enabled"] is running


def test_openapi_contains_research_workspace_capabilities_path():
    from tldw_Server_API.app.main import app

    schema = app.openapi()

    assert "/api/v1/research-workspace/capabilities" in schema["paths"]
    assert "/api/v1/research-studio/capabilities" not in schema["paths"]


def test_research_workspace_readme_names_current_collector_function():
    readme = Path("tldw_Server_API/app/core/Research_Workspace/README.md").read_text(
        encoding="utf-8"
    )

    assert "collect_research_workspace_capabilities()" in readme
    assert "collect_research_workspace_health()" not in readme
