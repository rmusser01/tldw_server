"""Exercise the provider catalog and non-worker setup through the app lifespan."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient


@pytest.mark.integration
def test_lifespan_publishes_active_pollers_before_environment_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the real startup sequence, replacing only the connector polling loop."""
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.services import (
        connectors_worker,
        startup_environment_reporting,
        startup_infra_services,
        startup_worker_groups,
    )

    stop_events: list[asyncio.Event] = []

    async def wait_for_stop(stop_event: asyncio.Event) -> None:
        stop_events.append(stop_event)
        await stop_event.wait()

    monkeypatch.setenv("CONNECTORS_WORKER_ENABLED", "1")
    monkeypatch.setenv("REMINDER_JOBS_WORKER_ENABLED", "0")
    monkeypatch.setattr(connectors_worker, "run_connectors_worker", wait_for_stop)
    collect = Mock(wraps=startup_worker_groups.collect_startup_worker_specs)
    setup = AsyncMock(wraps=startup_infra_services.run_startup_infra_non_worker_setup)
    report = startup_environment_reporting.report_startup_environment
    reported_pollers: list[list[str]] = []

    async def record_report(**kwargs: Any) -> None:
        assert kwargs["app"] is app
        setup.assert_awaited_once()
        inventory = app.state._tldw_shutdown_job_poller_inventory
        reported_pollers.append([item["name"] for item in inventory])
        await report(**kwargs)

    monkeypatch.setattr(startup_worker_groups, "collect_startup_worker_specs", collect)
    monkeypatch.setattr(startup_infra_services, "run_startup_infra_non_worker_setup", setup)
    monkeypatch.setattr(startup_environment_reporting, "report_startup_environment", record_report)
    monkeypatch.delattr(app.state, "_tldw_shutdown_job_poller_inventory", raising=False)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        collect.assert_called_once()
        assert len(stop_events) == 1
        assert not stop_events[0].is_set()
        workers = app.state._tldw_shutdown_worker_inventory
        assert "tts_history_cleanup_task" in {item["name"] for item in workers}
        pollers = [item["name"] for item in workers if item["shutdown_phase"] == "job_poller_quiesce"]
        assert pollers.count("connectors_jobs_task") == 1
        assert "reminder_jobs_task" not in pollers
        assert reported_pollers == [pollers]

    assert stop_events[0].is_set()
