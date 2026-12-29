"""Offline command checks for the deployment selected by the operator."""

import asyncio
import json
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from fastapi import HTTPException

from tldw_Server_API.app.core.Audit import unified_audit_service
from tldw_Server_API.app.core.Evaluations import connection_pool, metrics, user_rate_limiter, webhook_manager
from tldw_Server_API.app.services import admin_llm_providers_service as providers
from tldw_Server_API.cli.commands import health, testing

pytestmark = pytest.mark.unit


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    db_path = tmp_path / "selected.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE evaluations (id INTEGER)")
        db.execute("CREATE TABLE evaluation_runs (id INTEGER)")
    db.close()
    config = {
        "database": {"path": str(db_path)},
        "monitoring": {"health_checks": {"timeout_seconds": 0.5}},
    }
    ctx = SimpleNamespace(config=config, load_config=Mock())
    probe = AsyncMock(return_value=SimpleNamespace(status="valid"))
    monkeypatch.setattr(providers, "test_provider", probe)
    monkeypatch.setattr(connection_pool, "get_connection_health", lambda: {"status": "ok"})
    monkeypatch.setattr(
        metrics, "get_metrics", lambda: SimpleNamespace(get_health_metrics=lambda: {"metrics_enabled": False})
    )
    limiter = Mock(get_usage_summary=AsyncMock(return_value={"usage": {"today": {}}}))
    limiter_factory = Mock(return_value=limiter)
    monkeypatch.setattr(user_rate_limiter, "UserRateLimiter", limiter_factory)
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda uid: limiter)
    webhook = SimpleNamespace(get_webhook_status=AsyncMock(return_value=[]), db_adapter=Mock())
    webhook_factory = Mock(return_value=webhook)
    monkeypatch.setattr(webhook_manager, "WebhookManager", webhook_factory)
    audit = SimpleNamespace(initialize=AsyncMock(), query_events=AsyncMock(return_value=[]), stop=AsyncMock())
    monkeypatch.setattr(unified_audit_service, "UnifiedAuditService", Mock(return_value=audit))

    def invoke(group, *args):
        result = CliRunner().invoke(group, args, obj={"cli_context": ctx})
        if result.exception and not isinstance(result.exception, SystemExit):
            raise result.exception
        return result

    return SimpleNamespace(
        config=config,
        probe=probe,
        invoke=invoke,
        db_path=db_path,
        audit=audit,
        webhook=webhook,
        webhook_factory=webhook_factory,
        limiter=limiter,
        limiter_factory=limiter_factory,
    )


@pytest.mark.parametrize("success", [True, False])
def test_selected_provider_uses_bounded_probe_and_its_result(deployment, success):
    d = deployment
    if not success:
        d.probe.side_effect = ConnectionError("offline: do not reproduce private provider details")
    result = d.invoke(testing.test_group, "providers", "--provider", "anthropic")
    d.probe.assert_awaited_once()
    assert d.probe.await_args.args[0].provider == "anthropic"
    assert d.probe.await_args.kwargs["timeout_seconds"] == 0.5
    assert result.exit_code == (0 if success else 1)
    assert ("OK" if success else "FAILED") in result.output
    assert "private provider" not in result.output


def test_all_providers_report_unconfigured_and_retain_failures(deployment):
    d = deployment
    missing = HTTPException(400, detail="Provider credentials are not configured")
    d.probe.side_effect = [SimpleNamespace(status="invalid"), missing] + [SimpleNamespace(status="valid")] * 3
    result = d.invoke(testing.test_group, "providers", "--all")
    assert d.probe.await_count == 5
    assert result.exit_code == 1
    assert "FAILED" in result.output
    assert "UNCONFIGURED" in result.output


def test_unconfigured_provider_cannot_satisfy_explicit_check(deployment):
    d = deployment
    d.probe.side_effect = HTTPException(400, detail="Provider credentials are not configured")
    result = d.invoke(testing.test_group, "providers", "--provider", "openai")
    assert result.exit_code == 1
    assert "UNCONFIGURED" in result.output


def test_provider_timeout_cancels_call(deployment):
    d = deployment
    cancelled = threading.Event()

    async def stall(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    d.probe.side_effect = stall
    d.config["monitoring"]["health_checks"]["timeout_seconds"] = 0.05
    start = time.monotonic()
    result = d.invoke(testing.test_group, "providers")
    assert time.monotonic() - start < 1.0
    assert result.exit_code == 1
    assert "TIMEOUT" in result.output
    assert cancelled.wait(1)


def test_health_uses_selected_database_and_reports_untested_components(deployment):
    d = deployment
    result = d.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["status"] == "healthy"
    assert report["components"]["webhooks"]["status"] == "not_configured"
    assert report["components"]["metrics"]["status"] == "not_configured"
    d.webhook_factory.assert_called_once_with(db_path=str(d.db_path))
    d.webhook.get_webhook_status.assert_awaited_once()
    d.webhook.db_adapter.close.assert_called_once_with()
    d.limiter_factory.assert_called_once_with(db_path=str(d.db_path))
    d.limiter.get_usage_summary.assert_awaited_once()
    d.audit.query_events.assert_awaited_once_with(limit=1)
    d.audit.stop.assert_awaited_once()


def test_health_missing_database_never_creates_a_replacement(deployment):
    d = deployment
    d.db_path.unlink()
    result = d.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 1
    assert json.loads(result.output)["status"] == "unhealthy"
    assert not d.db_path.exists()
    d.webhook_factory.assert_not_called()
    d.limiter_factory.assert_not_called()


@pytest.mark.parametrize("target", ["webhooks", "audit_logging", "rate_limiting"])
def test_unavailable_required_storage_fails_command(deployment, target):
    d = deployment
    probes = {
        "webhooks": d.webhook.get_webhook_status,
        "audit_logging": d.audit.query_events,
        "rate_limiting": d.limiter.get_usage_summary,
    }
    probes[target].side_effect = RuntimeError("storage unavailable")
    result = d.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["status"] == "unhealthy"
    assert report["components"][target]["status"] == "error"
    d.webhook.db_adapter.close.assert_called_once_with()
    d.audit.stop.assert_awaited_once()


def test_secondary_failure_cannot_downgrade_unhealthy_database(deployment, monkeypatch):
    monkeypatch.setattr(connection_pool, "get_connection_health", lambda: {"status": "unhealthy"})
    monkeypatch.setattr(metrics, "get_metrics", Mock(side_effect=RuntimeError("collector down")))
    result = health._perform_health_check({})
    assert result["components"]["database"]["status"] == "unhealthy"
    assert result["status"] == "unhealthy"


def test_blocking_database_probe_cannot_hang_cli(deployment, monkeypatch):
    resume = threading.Event()
    monkeypatch.setattr(connection_pool, "get_connection_health", lambda: resume.wait(2))
    start = time.monotonic()
    try:
        report = health._perform_health_check({"monitoring": {"health_checks": {"timeout_seconds": 0.05}}})
        assert time.monotonic() - start < 1.0
        assert report["components"]["database"]["status"] == "timeout"
        assert report["status"] == "unhealthy"
    finally:
        resume.set()


def test_unrelated_sqlite_file_is_unhealthy_and_untouched(deployment):
    d = deployment
    with sqlite3.connect(d.db_path) as db:
        db.execute("DROP TABLE evaluation_runs")
    db.close()
    result = d.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 1
    assert json.loads(result.output)["components"]["database"]["status"] == "unhealthy"
    d.webhook_factory.assert_not_called()
    d.limiter_factory.assert_not_called()


def test_registered_command_selects_database_override_and_honors_disabled_services(deployment, tmp_path):
    from tldw_Server_API.cli.evals_cli import main

    d = deployment
    config = tmp_path / "checks.yaml"
    config.write_text("database:\n  path: ignored.db\nwebhooks:\n  enabled: false\nrate_limiting:\n  enabled: false\n")
    result = CliRunner().invoke(
        main, ["--config", str(config), "--db-path", str(d.db_path), "health", "check", "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    components = json.loads(result.stdout)["components"]
    assert components["database"]["database_path"] == str(d.db_path.resolve())
    assert components["webhooks"]["status"] == "not_configured"
    d.webhook_factory.assert_not_called()
    d.limiter_factory.assert_not_called()


def test_webhook_probe_distinguishes_readability_from_delivery(deployment):
    d = deployment
    d.webhook.get_webhook_status.return_value = [{"url": "private-destination"}]
    result = d.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 0
    hook = json.loads(result.output)["components"]["webhooks"]
    assert hook["status"] == "ok" and hook["registrations"] == 1
    assert "private-destination" not in result.output


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), "abc"])
def test_invalid_timeout_rejected_before_contact(deployment, timeout):
    d = deployment
    d.config["monitoring"]["health_checks"]["timeout_seconds"] = timeout
    result = d.invoke(testing.test_group, "providers")
    assert result.exit_code == 1
    d.probe.assert_not_called()


def test_real_local_stores_can_be_probed_without_delivery(tmp_path, monkeypatch):
    path = tmp_path / "local.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE evaluations (id INTEGER)")
        db.execute("CREATE TABLE evaluation_runs (id INTEGER)")
    db.close()
    monkeypatch.setattr(user_rate_limiter, "user_quota", AsyncMock(return_value=None))
    report = health._perform_health_check(
        {
            "database": {"path": str(path)},
            "monitoring": {"metrics": {"enabled": False}},
            "security": {"audit": {"enabled": False}},
        }
    )
    assert report["components"]["webhooks"]["status"] == "not_configured", report
    assert report["components"]["rate_limiting"]["status"] == "ok", report


def test_metrics_alone_degrades_without_failing_command(deployment, monkeypatch):
    monkeypatch.setattr(metrics, "get_metrics", Mock(side_effect=RuntimeError("collector down")))
    result = deployment.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 0
    assert json.loads(result.output)["status"] == "degraded"


@pytest.mark.parametrize("configured", [True, False])
def test_all_providers_requires_some_success(deployment, configured):
    missing = HTTPException(400, detail="Provider credentials are not configured")
    deployment.probe.side_effect = [SimpleNamespace(status="valid") if configured else missing] + [missing] * 4
    result = deployment.invoke(testing.test_group, "providers", "--all")
    assert result.exit_code == (0 if configured else 1)
    assert "UNCONFIGURED" in result.output


def test_timed_out_audit_stops_before_reporting_failure(deployment):
    async def stalled(**kwargs):
        await asyncio.Event().wait()

    deployment.config["monitoring"]["health_checks"]["timeout_seconds"] = 0.05
    deployment.audit.query_events.side_effect = stalled
    result = deployment.invoke(health.health_group, "check", "--format", "json")
    assert result.exit_code == 1
    assert json.loads(result.output)["components"]["audit_logging"]["status"] == "timeout"
    deployment.audit.stop.assert_awaited_once()
