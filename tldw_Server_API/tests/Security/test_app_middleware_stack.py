"""app.main installs one middleware stack, whatever the import timing (TASK-13950.19)."""

from __future__ import annotations

from fastapi import FastAPI
import pytest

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
