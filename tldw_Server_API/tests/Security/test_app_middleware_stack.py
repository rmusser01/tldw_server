"""app.main installs one middleware stack, whatever the import timing (TASK-13950.19)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi import FastAPI

from tldw_Server_API.tests.helpers.app_main_state import app_main_isolated, reload_app_main

pytestmark = pytest.mark.integration


def _stack(app: FastAPI) -> list[str]:
    """Return middleware class names installed on the given FastAPI app."""
    return [m.cls.__name__ for m in app.user_middleware]


def test_the_suite_app_installs_security_headers() -> None:
    """Verify SecurityHeadersMiddleware registration matches app_main._enable_sec_headers."""
    from tldw_Server_API.app import main as app_main

    assert ("SecurityHeadersMiddleware" in _stack(app_main.app)) is bool(app_main._enable_sec_headers)


def test_security_headers_middleware_respects_enable_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ENABLE_SECURITY_HEADERS controls SecurityHeadersMiddleware registration."""
    with app_main_isolated():
        monkeypatch.setenv("ENABLE_SECURITY_HEADERS", "true")
        enabled_stack = _stack(reload_app_main().app)
        monkeypatch.setenv("ENABLE_SECURITY_HEADERS", "false")
        disabled_stack = _stack(reload_app_main().app)

    assert "SecurityHeadersMiddleware" in enabled_stack
    assert "SecurityHeadersMiddleware" not in disabled_stack


def test_middleware_stack_does_not_depend_on_import_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify app.main installs the same middleware stack at collection time and test time."""
    with app_main_isolated():
        monkeypatch.setenv("ENABLE_SECURITY_HEADERS", "true")
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        collection_time = _stack(reload_app_main().app)
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/x.py::test_y (call)")
        test_time = _stack(reload_app_main().app)
    assert collection_time == test_time
    assert {"SecurityHeadersMiddleware", "HTTPMetricsMiddleware", "UsageLoggingMiddleware"} <= set(test_time)


@pytest.mark.parametrize("governed_ingress", [False, True])
def test_workspace_preview_stays_unmounted_in_the_assembled_stack(monkeypatch, governed_ingress) -> None:
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import (
        serve_workspace_tool_preview,
        serve_workspace_tool_preview_ingress,
    )
    from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

    monkeypatch.setenv("RG_ENABLED", "1" if governed_ingress else "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_ENABLE", "workspaces")
    with app_main_isolated():
        app = reload_app_main().app
        assert not getattr(app.state, "_tldw_bearer_only_ingress_path", None)
        stack = _stack(app)
        assert stack.index("RequestIDMiddleware") < stack.index("DrainGateMiddleware")
        assert stack.index("DrainGateMiddleware") < stack.index("ChaChaOperationMiddleware")
        assert stack.index("ChaChaOperationMiddleware") < stack.index("CSRFProtectionMiddleware")
        assert stack.index("CSRFProtectionMiddleware") < stack.index("LLMBudgetMiddleware")
        if governed_ingress:
            assert stack.index("LLMBudgetMiddleware") < stack.index("RGSimpleMiddleware")
        else:
            assert "RGSimpleMiddleware" not in stack
        routes = tuple(iter_served_routes(app.routes))
        assert any(route.path == "/api/v1/workspaces/" for route in routes)
        handlers = (serve_workspace_tool_preview, serve_workspace_tool_preview_ingress)
        assert all(route.endpoint not in handlers for route in routes)


def test_workspace_preview_is_not_referenced_by_router_code() -> None:
    app_dir = Path(__file__).resolve().parents[2] / "app"
    adapter_ref = re.compile(r"\b(?:workspace_tool_preview|serve_workspace_tool_preview(?:_ingress)?)\b")
    adapter_path = app_dir / "api/v1/API_Deps/workspace_tool_preview.py"
    sources = (app_dir / "main.py", *(app_dir / "api").rglob("*.py"))
    assert not [path for path in sources if path != adapter_path and adapter_ref.search(path.read_text(encoding="utf-8"))]
