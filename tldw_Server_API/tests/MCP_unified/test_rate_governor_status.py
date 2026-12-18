"""Production MCP rate controls, exercised with an in-process policy loader."""

import json

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
from tldw_Server_API.app.core.MCP_unified import config
from tldw_Server_API.app.core.MCP_unified.auth import rate_limiter as rate
from tldw_Server_API.app.core.MCP_unified.server import MCPServer
from tldw_Server_API.app.core.MCP_unified.tests.test_rate_limit_categories import (
    _assert_expected_failure,
    _prepare_admission_call,
)
from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(autouse=True)
def isolated_governor(monkeypatch):
    monkeypatch.setenv("MCP_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RG_ENABLED", "true")
    monkeypatch.setenv("RG_BACKEND", "memory")
    monkeypatch.setattr(rate, "_rg_mcp_loader", None)
    monkeypatch.setattr(rate, "_rg_mcp_governor", None)
    monkeypatch.setattr(rate, "_rg_mcp_fallback_logged", False)
    monkeypatch.setattr(rate, "_rate_limiter", None)
    monkeypatch.setattr(config, "_CONFIG_WARNINGS", [])
    monkeypatch.setattr(config.MCPConfig, "configure_logging", lambda self: None)
    config.get_config.cache_clear()
    yield
    config.get_config.cache_clear()


async def _status(limiter):
    server = MCPServer()
    server.initialized = True
    server.rate_limiter = limiter
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.enforce_http_security] = lambda: None
    app.dependency_overrides[endpoint.get_mcp_auth_context] = lambda: None
    app.dependency_overrides[endpoint.get_mcp_server_dep] = lambda: server
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/mcp/status")
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    "name", ["MCP_RATE_LIMIT_RPM", "MCP_RATE_LIMIT_BURST", "MCP_RATE_LIMIT_RPM_READ", "MCP_RATE_LIMIT_BURST_INGESTION"]
)
@pytest.mark.parametrize("value", ["777", "legacy-test-marker"])
async def test_numeric_settings_are_deprecated_in_status(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    limiter = rate.RateLimiter()
    status = await _status(limiter)
    warning = next(w for w in status["config_warnings"] if w["code"] == "deprecated_mcp_rate_limits")
    assert "mcp.default" in warning["next_action"]
    assert value not in json.dumps(warning)
    assert "rate_limit_requests_per_minute" not in limiter.config.model_dump()
    assert "rate_limit_burst_size" not in limiter.config.model_dump()


@pytest.mark.parametrize("rpm", [1, 3])
async def test_real_governor_policy_precedence_and_refill(monkeypatch, tmp_path, rpm):
    now = 1234.0
    monkeypatch.setenv("MCP_RATE_LIMIT_RPM_READ", "100")
    policies = {
        "mcp.default": {"requests": {"rpm": 2, "burst": 1}, "scopes": ["user"]},
        "mcp.read": {"requests": {"rpm": rpm, "burst": 1}, "scopes": ["user"]},
    }
    path = tmp_path / "policies.yaml"
    path.write_text(json.dumps({"version": 1, "policies": policies}))
    loader = PolicyLoader(path)
    monkeypatch.setattr(rate, "default_policy_loader", lambda: loader)
    monkeypatch.setattr(
        rate, "MemoryResourceGovernor", lambda **kw: MemoryResourceGovernor(time_source=lambda: now, **kw)
    )
    limiter = rate.RateLimiter()
    for category, capacity in [("read", rpm), ("unmapped", 2)]:
        for _ in range(capacity):
            await limiter.check_rate_limit("user:12", category=category)
        with pytest.raises(rate.RateLimitExceeded):
            await limiter.check_rate_limit("user:12", category=category)
    now += 60
    await limiter.check_rate_limit("user:12", category="read")
    report = (await _status(limiter))["rate_limit"]
    assert report["source"] == "resource_governor"
    assert report["state"] == "ready"


@pytest.mark.parametrize("switch", ["MCP_RATE_LIMIT_ENABLED", "RG_ENABLED"])
async def test_effective_rate_disabled_has_precedence(monkeypatch, switch):
    monkeypatch.setenv(switch, "false")
    monkeypatch.setattr(rate, "default_policy_loader", lambda: pytest.fail("disabled governor initialized"))
    limiter = rate.RateLimiter()
    await limiter.check_rate_limit("user:12")
    assert (await _status(limiter))["rate_limit"]["state"] == "disabled"


async def test_effective_rate_status_unavailable_then_recovers(monkeypatch):
    async def unavailable():
        return None

    limiter = rate.RateLimiter()
    assert (await _status(limiter))["rate_limit"]["state"] == "not_started"
    with monkeypatch.context() as patch:
        patch.setattr(rate, "_get_mcp_rg_governor", unavailable)
        await limiter.check_rate_limit("user:12")
        report = (await _status(limiter))["rate_limit"]
        assert report["state"] == "unavailable"
        assert "rpm" not in report and "burst" not in report
    monkeypatch.setattr(rate, "_rg_mcp_governor", MemoryResourceGovernor())
    await limiter.check_rate_limit("user:12")
    assert (await _status(limiter))["rate_limit"]["state"] == "ready"


async def test_deprecated_category_in_dotenv_reports_warning(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MCP_RATE_LIMIT_RPM_READ=777\n")
    config.get_config()
    assert any(w["code"] == "deprecated_mcp_rate_limits" for w in config.get_config_warnings())


async def test_unreadable_governor_switch_reports_unavailable(monkeypatch):
    def broken_switch(_default):
        raise RuntimeError("configuration unavailable")

    monkeypatch.setattr(rate, "rg_enabled", broken_switch)
    limiter = rate.RateLimiter()
    assert limiter.status()["state"] == "unavailable"
    assert await limiter.check_rate_limit("user:12") == "unavailable"


@pytest.mark.parametrize("fail_closed", [True, False])
async def test_governor_outage_uses_tool_admission_policy(monkeypatch, fail_closed):
    async def unavailable():
        return None

    protocol, module, prepared = await _prepare_admission_call(monkeypatch, fail_closed=fail_closed)
    monkeypatch.setattr(rate, "_get_mcp_rg_governor", unavailable)
    monkeypatch.setattr(rate, "_rg_mcp_enabled", lambda: True)
    monkeypatch.setattr(rate, "_rg_mcp_fallback_logged", False)
    limiter = rate.RateLimiter()
    monkeypatch.setattr(limiter.config, "rate_limit_enabled", True)
    protocol.rate_limiter = limiter
    payload = await protocol.execute_prepared_tool_call(prepared)
    if fail_closed:
        _assert_expected_failure(
            payload,
            reason="rate_limit_unavailable",
            message="Rate-limit admission is temporarily unavailable.",
        )
        assert module.execute_count == 0
    else:
        assert payload.get("isError") is not True
        assert module.execute_count == 1
