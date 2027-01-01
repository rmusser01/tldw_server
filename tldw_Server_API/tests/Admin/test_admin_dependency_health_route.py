"""Aggregate dependency health and cancellation through the mounted admin route."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps
from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
from tldw_Server_API.app.core import Embeddings
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Embeddings import async_embeddings, engine_execution
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Workflows.engine import WorkflowScheduler
from tldw_Server_API.app.services import admin_system_ops_service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
PATH = "/api/v1/admin/dependencies"


@pytest.fixture
async def dependency_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store_path = tmp_path / "admin-ops.json"
    monkeypatch.setattr(admin_system_ops_service, "_STORE_PATH", store_path)
    health_check = AsyncMock(return_value={"status": "healthy", "type": "sqlite"})
    pool = SimpleNamespace(health_check=health_check)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_health_snapshot", lambda: {"status": "healthy"})
    monkeypatch.setattr(WorkflowScheduler, "instance", lambda: SimpleNamespace(queue_depth=lambda: 0))
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", object)

    app = FastAPI()
    app.include_router(admin_ops.router, prefix="/api/v1/admin")
    admin = AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True)
    app.dependency_overrides[admin_ops.get_auth_principal] = lambda: admin
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, health_check, store_path


@pytest.mark.parametrize(
    ("engine_available", "database_fails"),
    [(True, False), (False, False), (None, False), (True, True)],
    ids=["healthy", "engine-unavailable", "engine-import-missing", "sibling-import-fails"],
)
async def test_dependency_results_and_history_survive_probe_failure(
    dependency_route, monkeypatch: pytest.MonkeyPatch, engine_available: bool | None, database_fails: bool
) -> None:
    client, db_health, store_path = dependency_route
    if engine_available is None:
        monkeypatch.delattr(Embeddings, "engine_execution")
        monkeypatch.setitem(sys.modules, engine_execution.__name__, None)
    else:
        monkeypatch.setattr(engine_execution, "EMBEDDINGS_AVAILABLE", engine_available)
    if database_fails:
        db_health.side_effect = ImportError("optional database driver is missing")

    # The availability check works without initializing providers or asking for credentials.
    def reject_provider_startup() -> None:
        pytest.fail("dependency probes must never initialize an embedding provider")

    loop = asyncio.get_running_loop()
    previous = async_embeddings._async_services.get(loop)
    monkeypatch.setattr(async_embeddings, "get_async_embedding_service", reject_provider_startup)

    response = await client.get(PATH)
    assert response.status_code == 200
    expected = {
        "AuthNZ Database": "degraded" if database_fails else "healthy",
        "ChaChaNotes": "healthy",
        "Workflows Engine": "healthy",
        "Embeddings Service": "healthy" if engine_available else "degraded",
        "Metrics Registry": "healthy",
    }
    items = response.json()["items"]
    assert len(items) == len(expected)
    assert {item["name"]: item["status"] for item in items} == expected
    history = json.loads(store_path.read_text())["dependency_health_history"]
    assert len(history) == len(expected)
    assert {sample["dependency_name"]: sample["status"] for sample in history} == expected
    assert async_embeddings._async_services.get(loop) is previous


async def test_cancelling_the_request_cancels_the_probe_without_recording_partial_history(dependency_route) -> None:
    client, db_health, store_path = dependency_route
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def pending_health_check() -> None:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    db_health.side_effect = pending_health_check
    request = asyncio.create_task(client.get(PATH))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert cancelled.is_set()
    assert not store_path.exists()
