"""Public RAG batch submissions must be visible through the protected management API."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import rag_health, rag_unified
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.RAG.rag_service import batch_activity
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.checkpoint import CheckpointManager
from tldw_Server_API.app.core.Utils.app_services import app_services

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

_BATCH = "/api/v1/rag/batch"
_JOBS = f"{_BATCH}/jobs"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    """Use real route permissions and checkpoint writes with isolated local resources."""
    monkeypatch.setattr(app_services(), "rag_batch_activity", batch_activity.BatchActivity())
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    monkeypatch.setattr(CheckpointManager, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    app = FastAPI()
    app.include_router(rag_unified.router)
    app.include_router(rag_health.router)
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, permissions=["media.read", "system.logs"], is_admin=True
    )
    app.dependency_overrides[rag_unified.get_request_user] = lambda: User(id=1, username="test", email=None)
    for dependency in (
        auth_deps.check_rate_limit,
        rag_unified.get_media_db_for_user,
        rag_unified.get_chacha_db_for_user,
        rag_unified.get_prompts_db_for_user,
    ):
        app.dependency_overrides[dependency] = lambda: None
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """Drive several overlapping HTTP requests on the same event loop."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Keep real batch scheduling and callback fan-out, replacing only individual searches."""
    started, release = asyncio.Event(), asyncio.Event()

    async def run(rcfg: up.RagRunConfig) -> up.UnifiedSearchResult:
        query = rcfg.request.query
        if query == "pause":
            started.set()
            await release.wait()
        if query == "raise":
            raise RuntimeError("private query error")
        if query == "abort":
            raise up.ChatAPIError("private provider detail")
        return up.UnifiedSearchResult(documents=[], query=query, errors=["private detail"] if query == "bad" else [])

    monkeypatch.setattr(up, "run_rag_pipeline", run)
    return started, release


async def _snapshot(client: httpx.AsyncClient) -> dict[str, Any]:
    response = await client.get(_JOBS)
    assert response.status_code == 200, response.text
    return response.json()


async def _running(client: httpx.AsyncClient, completed: int) -> dict[str, Any]:
    """Wait until the pipeline has dispatched progress for completed original indices."""
    for _ in range(50):
        snapshot = await _snapshot(client)
        if snapshot["jobs"] and snapshot["jobs"][0]["completed_queries"] == completed:
            return snapshot
        await asyncio.sleep(0)
    pytest.fail(f"Expected {completed} completed queries, got {snapshot}")


@pytest.mark.parametrize("resume", [False, True])
async def test_live_progress_through_completion(
    client: httpx.AsyncClient, gate: tuple[asyncio.Event, asyncio.Event], resume: bool
) -> None:
    """Resume counts only outstanding work. Reused queries still count their original positions."""
    started, release = gate
    queries = ["private question", "private question", "pause"]
    if resume:
        manager = CheckpointManager()
        checkpoint = manager.create(
            "rag_batch", total_items=4, config={"queries": ["done", *queries], "max_concurrent": 2}
        )
        manager.save_progress(checkpoint, {"query_index": 0, "query": "done", "status": "ok"})
        request = client.post(f"{_BATCH}/resume/{checkpoint.checkpoint_id}")
    else:
        request = client.post(_BATCH, json={"queries": queries, "enable_generation": False})
    task = asyncio.create_task(request)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        snapshot = await _running(client, 2)
        (job,) = snapshot["jobs"]
        assert snapshot["scope"] == "process"
        assert snapshot["worker_id"]
        assert snapshot["active_jobs"] == [job["id"]]
        assert job["status"] == "running"
        assert job["resumed"] is resume
        assert job["total_queries"] == 3
        assert job["progress"] == pytest.approx(200 / 3)
        assert "private" not in str(snapshot)
        health = (await client.get("/api/v1/rag/health")).json()["components"]["batch_processor"]
        assert health["active_jobs"] == 1
        assert health["worker_id"] == snapshot["worker_id"]
    finally:
        release.set()
        response = await task
    assert response.status_code == 200, response.text
    assert response.headers["X-RAG-Batch-ID"] == job["id"]
    terminal = await _snapshot(client)
    assert not terminal["active_jobs"]
    (row,) = terminal["jobs"]
    assert row["id"] == job["id"]
    assert row["status"] == "completed"
    assert row["progress"] == 100
    assert row["completed_queries"] == 3
    assert row["success_rate"] == 1
    if resume:
        assert manager.load_by_id(checkpoint.checkpoint_id).completed_items == 4
        done = await client.post(f"{_BATCH}/resume/{checkpoint.checkpoint_id}")
        assert done.status_code == 200
        assert "X-RAG-Batch-ID" not in done.headers
        assert (await _snapshot(client))["total_jobs"] == 1


@pytest.mark.parametrize(
    ("queries", "status", "completed", "success_rate"),
    [(["bad"], "failed", 1, 0), (["ok", "bad"], "partial", 2, 0.5), (["abort"], "failed", 0, 0)],
)
async def test_batch_failures(
    client: httpx.AsyncClient,
    gate: tuple[asyncio.Event, asyncio.Event],
    queries: list[str],
    status: str,
    completed: int,
    success_rate: float,
) -> None:
    """Distinguish aborted requests from per-query failure without retaining payloads."""
    response = await client.post(_BATCH, json={"queries": queries, "enable_checkpoint": True})
    assert (response.status_code >= 400) == ("abort" in queries)
    snapshot = await _snapshot(client)
    assert not snapshot["active_jobs"]
    (job,) = snapshot["jobs"]
    assert job["status"] == status
    assert job["completed_queries"] == completed
    assert job["success_rate"] == success_rate
    assert "private" not in str(snapshot)


async def test_other_batches_and_cancellation(
    client: httpx.AsyncClient, gate: tuple[asyncio.Event, asyncio.Event]
) -> None:
    """Active jobs survive history eviction and cancellation retires only the cancelled attempt."""
    started, release = gate
    task = asyncio.create_task(client.post(_BATCH, json={"queries": ["pause"]}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        initial = await _running(client, 0)
        (active,) = initial["active_jobs"]
        ids = []
        for index in range(22):
            response = await client.post(_BATCH, json={"queries": [f"quick {index}"]})
            assert response.status_code == 200, response.text
            ids.append(response.headers["X-RAG-Batch-ID"])
        snapshot = await _snapshot(client)
        assert snapshot["active_jobs"] == [active]
        assert snapshot["total_jobs"] == 23
        assert [row["id"] for row in snapshot["jobs"]] == list(reversed(ids[-20:]))
    finally:
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not (await _snapshot(client))["active_jobs"]


async def test_cancellation_visible(client: httpx.AsyncClient, gate: tuple[asyncio.Event, asyncio.Event]) -> None:
    started, _ = gate
    task = asyncio.create_task(client.post(_BATCH, json={"queries": ["pause"]}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    snapshot = await _snapshot(client)
    assert not snapshot["active_jobs"]
    assert snapshot["jobs"][0]["status"] == "cancelled"


async def test_media_permission_alone_cannot_read_jobs(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, permissions=["media.read"], is_admin=False
    )
    assert (await client.get(_JOBS)).status_code == 403


async def test_ordinary_query_exception_counts_before_the_batch_finishes(
    client: httpx.AsyncClient, gate: tuple[asyncio.Event, asyncio.Event]
) -> None:
    """The actual executor reports a raised item through the callback and a synthetic error row."""
    started, release = gate
    task = asyncio.create_task(client.post(_BATCH, json={"queries": ["raise", "pause"], "enable_checkpoint": False}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        snapshot = await _running(client, 1)
        (running,) = snapshot["jobs"]
        assert running["progress"] == 50
        assert running["success_rate"] == 0
        assert "private query error" not in str(snapshot)
    finally:
        release.set()
        response = await task
    assert response.status_code == 200, response.text
    assert response.json()["failed"] == 1
    (finished,) = (await _snapshot(client))["jobs"]
    assert finished["id"] == running["id"]
    assert finished["status"] == "partial"
    assert finished["completed_queries"] == 2
    assert finished["success_rate"] == 0.5


@pytest.mark.parametrize("resume", [False, True])
async def test_provider_abort_identifies_only_the_failed_attempt(
    client: httpx.AsyncClient, gate: tuple[asyncio.Event, asyncio.Event], resume: bool
) -> None:
    """Two simultaneous failures must be distinguishable without exposing query text."""
    requests = []
    for _ in range(2):
        if resume:
            checkpoint = CheckpointManager().create(
                "rag_batch", total_items=1, config={"queries": ["abort"], "max_concurrent": 1}
            )
            requests.append(client.post(f"{_BATCH}/resume/{checkpoint.checkpoint_id}"))
        else:
            requests.append(client.post(_BATCH, json={"queries": ["abort"], "enable_checkpoint": False}))

    responses = await asyncio.gather(*requests)
    snapshot = await _snapshot(client)
    assert all(response.is_error and "private provider detail" not in response.text for response in responses)
    assert [job["status"] for job in snapshot["jobs"]] == ["failed", "failed"]
    assert {response.headers.get("X-RAG-Batch-ID") for response in responses} == {
        job["id"] for job in snapshot["jobs"]
    }


async def test_missing_checkpoint_has_no_execution_id(client: httpx.AsyncClient) -> None:
    """A resume that fails before dispatch does not create an execution."""
    response = await client.post(f"{_BATCH}/resume/unknown")
    assert response.is_error
    assert "X-RAG-Batch-ID" not in response.headers
    assert (await _snapshot(client))["total_jobs"] == 0
