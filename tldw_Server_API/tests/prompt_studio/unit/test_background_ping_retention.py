"""Prompt Studio diagnostic pings have a bounded, worker-local lifetime."""

import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_evaluations as evaluations,
)


@pytest.mark.asyncio
async def test_late_completion_cannot_resurrect_an_evicted_ping(monkeypatch):
    registry = evaluations._new_ping_registry()
    monkeypatch.setattr(evaluations, "_BG_PINGS", registry)
    oldest = await evaluations.background_ping(BackgroundTasks())
    for _ in range(1200):
        recent = await evaluations.background_ping(BackgroundTasks())
    assert len(registry) == 1024
    await evaluations._complete_ping(oldest["id"])
    assert oldest["id"] not in registry
    assert (await evaluations.get_ping_status(recent["id"]))["status"] == "processing"


@pytest.mark.asyncio
async def test_expiry_runs_from_completion_and_polling_does_not_extend_it(monkeypatch):
    now = 0.0
    registry = evaluations._new_ping_registry(timer=lambda: now)
    monkeypatch.setattr(evaluations, "_BG_PINGS", registry)
    pending = BackgroundTasks()
    created = await evaluations.background_ping(pending)
    now = 10.0
    await pending()
    now = 309.99
    assert (await evaluations.get_ping_status(created["id"]))["status"] == "completed"
    now = 310.0
    with pytest.raises(HTTPException) as missing:
        await evaluations.get_ping_status(created["id"])
    assert missing.value.status_code == 404
    assert not registry


def test_ping_http_contract_across_two_worker_registries(monkeypatch):
    app = FastAPI()
    app.include_router(evaluations.router)
    app.dependency_overrides[evaluations.get_prompt_studio_user] = lambda: {"id": 1}
    origin = evaluations._new_ping_registry()
    peer = evaluations._new_ping_registry()
    monkeypatch.setattr(evaluations, "_BG_PINGS", origin)
    with TestClient(app) as client:
        base = "/api/v1/prompt-studio/background"
        response = client.post(f"{base}/ping")
        assert response.status_code == 200
        created = response.json()
        assert set(created) == {"id", "status", "created_at"}
        assert created["status"] == "processing"
        path = f"{base}/pings/{created['id']}"
        monkeypatch.setattr(evaluations, "_BG_PINGS", peer)
        assert client.get(path).status_code == 404
        monkeypatch.setattr(evaluations, "_BG_PINGS", origin)
        completed = client.get(path).json()
        assert completed == {**created, "status": "completed", "completed_at": completed["completed_at"]}


@pytest.mark.asyncio
async def test_expired_processing_ping_is_not_recreated_on_failure(monkeypatch):
    now = 0.0
    registry = evaluations._new_ping_registry(timer=lambda: now)
    monkeypatch.setattr(evaluations, "_BG_PINGS", registry)

    async def fail(_delay: float) -> None:
        raise RuntimeError("diagnostic failed")

    old = await evaluations.background_ping(BackgroundTasks())
    now = 299.0
    live = await evaluations.background_ping(BackgroundTasks())
    now = 301.0
    with monkeypatch.context() as patch:
        patch.setattr(evaluations.asyncio, "sleep", fail)
        await evaluations._complete_ping(old["id"])
        await evaluations._complete_ping(live["id"])
    assert old["id"] not in registry
    assert (await evaluations.get_ping_status(live["id"]))["status"] == "failed"
