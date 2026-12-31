"""Unit tests for the Evaluations CLI health command audit service lifecycle."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.cli.commands import health as health_cmd

pytestmark = pytest.mark.unit


def _stub_non_audit_health_deps(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stub unrelated health-check components so audit probe behavior is isolated."""
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.connection_pool.get_connection_health",
        lambda: {"status": "ok"},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.config_manager.validate_config",
        lambda: [],
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.DatabasePaths.get_single_user_id",
        lambda: 1,
    )
    rate_limit_stub = SimpleNamespace(
        side_effect=None,
        calls=[],
    )

    def _fake_rate_limit_status(db_path: Path) -> dict[str, Any]:
        rate_limit_stub.calls.append(db_path)
        if rate_limit_stub.side_effect is not None:
            raise rate_limit_stub.side_effect
        return {"status": "ok", "configured_users": 0, "message": "Rate limit storage readable"}

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance.evaluation_rate_limit_status",
        _fake_rate_limit_status,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance.evaluation_webhook_status",
        lambda _path: {
            "status": "not_configured",
            "registrations": 0,
            "message": "Registration storage readable. Delivery not tested.",
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.metrics.get_metrics",
        lambda: SimpleNamespace(get_health_metrics=lambda: {"metrics_enabled": False}),
    )
    return rate_limit_stub


def test_health_check_uses_inline_io_and_stops_audit_service_on_same_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify health check creates UnifiedAuditService(inline_io=True) and runs init/query/stop on one loop."""
    rate_limit_probe = _stub_non_audit_health_deps(monkeypatch)
    events: list[tuple[str, Any]] = []
    loops: list[asyncio.AbstractEventLoop] = []

    class _FakeAuditService:
        def __init__(self, **kwargs: Any) -> None:
            events.append(("init_kwargs", kwargs))

        async def initialize(self) -> None:
            loops.append(asyncio.get_running_loop())
            events.append(("initialize", None))

        async def query_events(self, *, limit: int = 1) -> list[dict[str, Any]]:
            loops.append(asyncio.get_running_loop())
            events.append(("query_events", limit))
            return [{"id": "evt-1"}]

        async def stop(self) -> None:
            loops.append(asyncio.get_running_loop())
            events.append(("stop", None))

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audit.unified_audit_service.UnifiedAuditService",
        _FakeAuditService,
    )

    result = health_cmd._perform_health_check({})

    assert len(rate_limit_probe.calls) == 1
    assert result["components"]["rate_limiting"]["status"] == "ok"
    assert result["components"]["audit_logging"]["status"] == "ok"
    assert result["components"]["audit_logging"]["recent_events"] == 1
    assert events == [
        ("init_kwargs", {"inline_io": True}),
        ("initialize", None),
        ("query_events", 1),
        ("stop", None),
    ]
    assert len(loops) == 3
    assert loops[0] is loops[1] is loops[2]


def test_health_check_always_stops_audit_service_when_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UnifiedAuditService.stop() still runs when query_events raises an error."""
    rate_limit_probe = _stub_non_audit_health_deps(monkeypatch)
    rate_limit_probe.side_effect = sqlite3.OperationalError("accounting busy")
    events: list[str] = []

    class _FailingAuditService:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs == {"inline_io": True}
            events.append("construct")

        async def initialize(self) -> None:
            events.append("initialize")

        async def query_events(self, *, limit: int = 1) -> list[dict[str, Any]]:
            del limit
            events.append("query_events")
            raise RuntimeError("audit db locked")

        async def stop(self) -> None:
            events.append("stop")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audit.unified_audit_service.UnifiedAuditService",
        _FailingAuditService,
    )

    result = health_cmd._perform_health_check({})

    assert result["components"]["rate_limiting"] == {"status": "error", "error": "accounting busy"}
    assert result["components"]["audit_logging"]["status"] == "error"
    assert "audit db locked" in result["components"]["audit_logging"]["error"]
    assert events == ["construct", "initialize", "query_events", "stop"]


def test_health_does_not_enroll_a_user_in_accounting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import has_evaluation_accounting
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter as accounting

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.connection_pool.get_connection_health",
        lambda: {"status": "ok"},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.config_manager.validate_config",
        lambda: [],
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.DatabasePaths.get_single_user_id",
        lambda: 1,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.metrics.get_metrics",
        lambda: SimpleNamespace(get_health_metrics=lambda: {"metrics_enabled": False}),
    )
    path = tmp_path / "evaluations.db"
    limiter = accounting.UserRateLimiter(str(path))
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "false")
    monkeypatch.setattr(health_cmd, "_resolve_evaluations_db_path", lambda _p: path)
    audit = SimpleNamespace(initialize=AsyncMock(), query_events=AsyncMock(return_value=[]), stop=AsyncMock())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audit.unified_audit_service.UnifiedAuditService", lambda **kwargs: audit
    )
    assert not has_evaluation_accounting(path, "1")
    result = health_cmd._perform_health_check({})
    assert result["components"]["rate_limiting"]["status"] == "ok"
    assert not has_evaluation_accounting(path, "1")

    # The health read must not leave a synthetic free grant in the live limiter cache.
    asyncio.run(limiter.get_usage_summary("1"))
    assert has_evaluation_accounting(path, "1")
