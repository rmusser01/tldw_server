"""Unit tests for the Evaluations CLI health command audit service lifecycle."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.cli.commands import health as health_cmd

pytestmark = pytest.mark.unit


def _stub_non_audit_health_deps(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance.evaluation_rate_limit_status",
        lambda _path: {"status": "ok", "configured_users": 0, "message": "Rate limit storage readable"},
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


def test_health_check_uses_inline_io_and_stops_audit_service_on_same_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify health check creates UnifiedAuditService(inline_io=True) and runs init/query/stop on one loop."""
    _stub_non_audit_health_deps(monkeypatch)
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
    _stub_non_audit_health_deps(monkeypatch)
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

    assert result["components"]["audit_logging"]["status"] == "error"
    assert "audit db locked" in result["components"]["audit_logging"]["error"]
    assert events == ["construct", "initialize", "query_events", "stop"]
