"""Verify service lifecycle hooks when routers are mounted under FastAPI."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.mark.unit
def test_service_routers_start_and_stop_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The nested router lifespans must own startup and shutdown exactly once."""
    from tldw_Server_API.app.api.v1.endpoints import sandbox
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_monitoring

    service = Mock()
    repo = AsyncMock()
    monkeypatch.setattr(sandbox._sandbox_default, "sandbox_service", service)
    monkeypatch.setattr(admin_monitoring, "_get_monitoring_repo", AsyncMock(return_value=repo))
    app = FastAPI()
    app.include_router(admin_monitoring.router)
    app.include_router(sandbox.router)
    with TestClient(app):
        repo.ensure_schema_ready_once.assert_awaited_once_with()
        service.start_background_tasks.assert_called_once_with()
        service.shutdown.assert_not_called()
    service.shutdown.assert_called_once_with()
