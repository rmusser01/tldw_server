"""HTTP concurrency and cancellation contracts for synchronous Sandbox boundaries."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from anyio import CapacityLimiter, fail_after
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import sandbox as api
from tldw_Server_API.app.api.v1.endpoints import sandbox_workspace_diagnostics as diagnostics
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Sandbox import default_service, streams
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus, RuntimeType, Session
from tldw_Server_API.app.core.Sandbox.service import SandboxService
from tldw_Server_API.tests.sandbox.test_execution_concurrency_cap import (
    _configure_sqlite_store,
    _force_docker_preflight_available,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_RUN = {"command": ["echo", "ready"], "base_image": "python:3.11-slim", "runtime": "docker"}


@pytest.fixture
def sandbox_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Mount the actual routes on one loop with an authenticated test caller."""
    app = FastAPI()
    app.include_router(api.router)
    app.include_router(diagnostics.router)
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True)

    async def user() -> SimpleNamespace:
        return SimpleNamespace(id=1, is_admin=True)

    app.dependency_overrides[api.get_request_user] = user
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal
    app.dependency_overrides[api.get_audit_service_for_user] = lambda: AsyncMock()
    service = default_service.sandbox_service
    monkeypatch.setattr(service._orch, "get_run_owner", lambda _: "1")
    monkeypatch.setattr(service._orch, "get_session_owner", lambda _: "1")
    monkeypatch.setattr(service, "cancel_run", lambda _: True)
    monkeypatch.setattr(service._orch, "list_runs", lambda **kw: [])
    monkeypatch.setattr(service._orch, "count_runs", lambda **kw: 0)
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "false")
    return app


@pytest.fixture
async def client(sandbox_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """Drive the Sandbox app over an in-process transport."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=sandbox_app), base_url="http://test/sandbox/"
    ) as http:
        yield http


class _Barrier:
    """Block worker threads until the independent HTTP request has finished."""

    def __init__(self, result: Any) -> None:
        self.loop = asyncio.get_running_loop()
        self.loop_thread = threading.get_ident()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.result = result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.loop.call_soon_threadsafe(self.started.set)
        # On the loop thread the test itself cannot release us. Return early so
        # the ordering assertion catches the regression without a timeout.
        if threading.get_ident() != self.loop_thread and not self.release.wait(5):
            raise TimeoutError("Independent request failed to release the Sandbox worker")
        self.finished.set()
        return self.result


@pytest.mark.parametrize(
    ("operation", "method", "path", "payload", "result"),
    [
        ("start_run_scaffold", "POST", "runs", _RUN, RunStatus("r", RunPhase.completed, exit_code=0)),
        ("feature_discovery", "GET", "runtimes", None, []),
        ("create_session", "POST", "sessions", {}, Session("s", RuntimeType.docker, None, None)),
        ("destroy_session", "DELETE", "sessions/s", None, True),
        (
            "create_snapshot",
            "POST",
            "sessions/s/snapshot",
            None,
            {"snapshot_id": "snap", "created_at": "now", "size_bytes": 1},
        ),
        ("restore_snapshot", "POST", "sessions/s/restore", {"snapshot_id": "snap"}, True),
        ("clone_session", "POST", "sessions/s/clone", {}, SimpleNamespace(id="clone")),
        ("list_snapshots", "GET", "sessions/s/snapshots", None, []),
        ("delete_snapshot", "DELETE", "sessions/s/snapshots/snap", None, True),
        ("runtime_diagnostics_summary", "GET", "workspaces/w/diagnostics", None, {}),
        ("get_run", "GET", "runs/r", None, RunStatus("r", RunPhase.completed, exit_code=0)),
        ("cancel_run", "POST", "runs/r/cancel", None, True),
        ("get_session_owner", "GET", "sessions/s/snapshots", None, "1"),
        ("list_runs", "GET", "admin/runs", None, []),
        ("count_runs", "GET", "admin/runs", None, 0),
        ("list_idempotency", "GET", "admin/idempotency", None, []),
        ("count_idempotency", "GET", "admin/idempotency", None, 0),
        ("list_usage", "GET", "admin/usage", None, []),
        ("count_usage", "GET", "admin/usage", None, 0),
        ("ping_redis", "GET", "health", None, {"ms": 42, "ok": True}),
        ("ping_redis", "GET", "health/public", None, {"ms": 42, "ok": True}),
        ("probe_store", "GET", "health", None, 0),
        ("probe_store", "GET", "health/public", None, 0),
    ],
)
async def test_control_request_while_busy(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    result: Any,
) -> None:
    """A delayed service call, storage read or probe cannot stall cancellation."""
    barrier = _Barrier(result)
    service = default_service.sandbox_service
    if operation == "ping_redis":
        hub = SimpleNamespace(get_redis_status=lambda: {"enabled": True, "connected": True}, ping_redis=barrier)
        monkeypatch.setattr(streams, "get_hub", lambda: hub)
    elif operation == "probe_store":
        monkeypatch.setattr(service._orch, "_store", SimpleNamespace(mode="cluster", check_health=barrier))
    elif operation in {"list_runs", "count_runs", "get_session_owner"}:
        monkeypatch.setattr(service._orch, operation, barrier)
        if operation == "get_session_owner":
            monkeypatch.setattr(service, "list_snapshots", lambda _: [])
    elif path.startswith("admin/"):
        monkeypatch.setattr(service._orch._store, "list_idempotency", lambda **kw: [])
        monkeypatch.setattr(service._orch._store, "count_idempotency", lambda **kw: 0)
        monkeypatch.setattr(service._orch._store, "list_usage", lambda **kw: [])
        monkeypatch.setattr(service._orch._store, "count_usage", lambda **kw: 0)
        monkeypatch.setattr(service._orch._store, operation, barrier)
    else:
        monkeypatch.setattr(service, operation, barrier)

    pending = asyncio.create_task(client.request(method, path, json=payload))
    try:
        await asyncio.wait_for(barrier.started.wait(), timeout=3)
        if operation == "cancel_run":
            health = await asyncio.wait_for(client.get("health/public"), timeout=3)
            assert health.status_code == 200
        else:
            cancel = await asyncio.wait_for(client.post("runs/other/cancel"), timeout=3)
            assert cancel.status_code == 200 and cancel.json()["cancelled"] is True
        assert not barrier.finished.is_set()
        assert not pending.done()
    finally:
        barrier.release.set()
        response = await pending
    assert response.status_code == 200, response.text
    if operation == "start_run_scaffold":
        assert response.json()["phase"] == "completed"
    elif operation in {"create_snapshot", "restore_snapshot", "delete_snapshot"}:
        assert response.json()["snapshot_id"] == "snap"
    elif operation == "ping_redis":
        assert response.json()["timings"]["redis_ping_ms"] == 42
        assert response.json()["redis"]["ping_ok"] is True
    elif operation == "probe_store":
        assert response.json()["store"] == {"mode": "cluster", "healthy": True}
        assert "store_ms" in response.json()["timings"]


async def test_cancelled_request_drains_owned_run(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling HTTP transport must not abandon an admitted foreground run."""
    barrier = _Barrier(RunStatus("r", RunPhase.completed, exit_code=0))
    monkeypatch.setattr(default_service.sandbox_service, "start_run_scaffold", barrier)
    pending = asyncio.create_task(client.post("runs", json=_RUN))
    try:
        await asyncio.wait_for(barrier.started.wait(), timeout=3)
        pending.cancel()
        await asyncio.sleep(0)
        pending.cancel()
        assert (await client.post("runs/r/cancel")).status_code == 200
        assert not pending.done()
    finally:
        barrier.release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert barrier.finished.is_set()


async def test_cancel_while_waiting_for_capacity_skips_write(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A waiting mutation cannot run after cancellation or consume control capacity."""
    limiter = CapacityLimiter(1)
    token = api._operation_limit.set(limiter)
    writes: list[str] = []
    monkeypatch.setattr(default_service.sandbox_service, "delete_snapshot", lambda _, sid: writes.append(sid))
    try:
        async with limiter:
            pending = asyncio.create_task(client.delete("sessions/s/snapshots/snap"))
            with fail_after(3):
                while not limiter.statistics().tasks_waiting:
                    await asyncio.sleep(0)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert (await client.post("runs/r/cancel")).status_code == 200
        assert writes == []
    finally:
        api._operation_limit.reset(token)


async def test_background_replay_submits_only_once(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """HTTP retries share the service's durable queued run before worker execution."""
    _configure_sqlite_store(monkeypatch, tmp_path)
    _force_docker_preflight_available(monkeypatch)
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "true")
    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "true")
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", "0")
    service = SandboxService()
    submitted: list[Callable[[], None]] = []
    monkeypatch.setattr(default_service, "sandbox_service", service)
    monkeypatch.setattr(service, "_submit_background_worker", submitted.append)
    headers = {"Idempotency-Key": "same-run"}
    first = await client.post("runs", json=_RUN, headers=headers)
    second = await client.post("runs", json=_RUN, headers=headers)
    assert first.status_code == second.status_code == 200
    assert first.json()["phase"] == second.json()["phase"] == "queued"
    assert first.json()["id"] == second.json()["id"]
    assert len(submitted) == 1
