"""Run the registered ACP handler through leased native Scheduler queues."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPProtocolClient, ACPResponseError
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.Scheduler.backends.factory import create_backend
from tldw_Server_API.app.core.Scheduler.base import Task, TaskStatus
from tldw_Server_API.app.core.Scheduler.base.registry import get_registry
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.core.improved_worker_pool import ImprovedWorker
from tldw_Server_API.app.core.Scheduler.core.worker_pool import Worker
from tldw_Server_API.app.core.Scheduler.handlers import acp  # noqa: F401 - register the built-in handler

pytestmark = pytest.mark.usefixtures("isolated_session_capacity")


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def queue_config(request, tmp_path):
    url = request.getfixturevalue("pg_temp_db")["dsn"] if request.param == "postgres" else f"sqlite:///{tmp_path}/q.db"
    return SchedulerConfig(database_url="memory://" if request.param == "memory" else url, base_path=tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_class", [Worker, ImprovedWorker])
@pytest.mark.parametrize(
    "scenario",
    [
        "outage",
        "recovery",
        "invalid",
        "bad_payload",
        "permanent",
        "internal",
        "transport",
        "blocked",
        "refusal",
        "cancelled",
    ],
)
async def test_registered_acp_disposition(queue_config, monkeypatch, worker_class, scenario):
    backend = create_backend(queue_config)
    await backend.connect()
    try:
        registry = get_registry()
        monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=scenario == "blocked"))
        runner = AsyncMock()
        runner.create_session.side_effect = ["session-1", "session-2"]
        runner.prompt.side_effect = {
            "outage": [ConnectionError("runner unavailable"), ConnectionError("runner unavailable")],
            "recovery": [ConnectionError("runner unavailable"), {"content": "done", "usage": {"tokens": 2}}],
            "permanent": [ACPResponseError("invalid params", code=-32602)],
            "refusal": [{"stopReason": "refusal"}],
            "cancelled": [{"stopReason": "cancelled"}],
        }.get(scenario, [])
        if scenario == "internal":
            runner.create_session.side_effect = TypeError("unavailable internal argument")
        if scenario == "transport":
            client = ACPProtocolClient()
            client._init_protocol()
            await client._end_connection("closed")

            async def disconnected(*args):
                await client.call("session/prompt", {})

            runner.prompt.side_effect = disconnected
        get_runner = AsyncMock(return_value=runner)
        monkeypatch.setattr(runner_client, "get_runner_client", get_runner)

        meta = registry.get_metadata("acp_run")
        assert meta["max_retries"] == 1
        task = Task(
            handler="acp_run",
            queue_name=meta["queue"],
            payload={"prompt": "Summarize the agenda"},
            max_retries=meta["max_retries"],
            retry_delay=0,
        )
        if scenario != "invalid":
            task.payload["user_id"] = 7
        if scenario == "bad_payload":
            task.payload = ["unexpected"]
        await backend.enqueue(task)
        worker = worker_class("acp-worker", backend, registry, queue_config, queue_name="acp")
        process = worker._process_task if worker_class is Worker else worker._process_task_safely
        count = 2 if scenario in ("outage", "recovery", "transport") else 1
        for attempt in range(count):
            claimed = await backend.dequeue_atomic("acp", worker.worker_id)
            assert claimed is not None
            accepted = await process(claimed)
            assert accepted is (
                scenario in ("blocked", "refusal", "cancelled") or (scenario == "recovery" and attempt == 1)
            )
        assert await backend.dequeue_atomic("acp", worker.worker_id) is None
        stored = await backend.get_task(task.id)
        if scenario == "blocked":
            get_runner.assert_not_awaited()
            assert stored.result == {"status": "skipped", "reason": blocked_owners.OWNER_BLOCKED_REASON}
        elif scenario in ("refusal", "cancelled"):
            assert stored.status == TaskStatus.COMPLETED
            assert stored.result["result"] == {"stopReason": scenario}
        elif scenario == "recovery":
            assert stored.result["error"] is None
            assert stored.result["usage"] == {"tokens": 2}
            assert stored.result["session_id"] == "session-2"
        else:
            assert stored.status == TaskStatus.FAILED and stored.error and stored.result is None
        assert runner.close_session.await_count == (
            0 if scenario in ("invalid", "bad_payload", "blocked", "internal") else count
        )
        if scenario == "internal":
            runner.create_session.assert_awaited_once()
    finally:
        await backend.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries", [0, 2])
async def test_native_queue_retry_limit(queue_config, max_retries):
    """An initial claim is always available, followed by exactly the configured number of retries."""
    backend = create_backend(queue_config)
    await backend.connect()
    try:
        task = Task(handler="record", max_retries=max_retries, retry_delay=0)
        await backend.enqueue(task)
        for _ in range(1 + max_retries):
            claimed = await backend.dequeue_atomic(task.queue_name, "worker")
            assert claimed is not None
            assert await backend.nack(task.id, "unavailable", lease_id=claimed.lease_id, worker_id="worker")
        assert await backend.dequeue_atomic(task.queue_name, "worker") is None
        assert (await backend.get_task(task.id)).status == TaskStatus.FAILED
    finally:
        await backend.disconnect()
