from __future__ import annotations

import asyncio
import importlib
import sys

import pytest

pytestmark = pytest.mark.unit


def _import_shutdown_media_ingest_jobs_workers():
    sys.modules.pop("tldw_Server_API.app.services.shutdown_media_ingest_jobs_workers", None)
    return importlib.import_module("tldw_Server_API.app.services.shutdown_media_ingest_jobs_workers")


class _FakeStopEvent:
    def __init__(self) -> None:
        self.is_set = False

    def set(self) -> None:
        self.is_set = True


@pytest.mark.asyncio
async def test_vector_consumer_withdraws_before_ordinary_ingest_finishes_draining(monkeypatch):
    """The embedded stop signal withdraws presence even while the SDK is busy."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    modules = "tldw_Server_API.app.core.Workspaces."
    monkeypatch.setitem(sys.modules, modules + "vector_policy", SimpleNamespace(vector_deployment_id=lambda: "a" * 64))
    monkeypatch.setitem(sys.modules, modules + "vector_execution", SimpleNamespace(execute_vector_attempt=AsyncMock()))
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "default,workspace-vector-v1-default")
    stop = asyncio.Event()
    withdrawn = asyncio.Event()
    loop = asyncio.get_running_loop()
    manager = Mock()
    manager.withdraw_vector_worker.side_effect = lambda **kw: loop.call_soon_threadsafe(withdrawn.set)
    manager.acquire_vector_reconciliation.return_value = None

    def idle_claim(**kwargs):
        loop.call_soon_threadsafe(stop.set)
        return None

    manager.acquire_vector_job.side_effect = idle_claim
    monkeypatch.setattr(worker, "_jobs_manager", lambda: manager)
    run_sdk = worker.WorkerSDK.run

    async def normal(self, **kwargs):
        if self.cfg.queue != "default":
            return await run_sdk(self, **kwargs)
        await asyncio.wait_for(withdrawn.wait(), timeout=2)

    monkeypatch.setattr(worker.WorkerSDK, "run", normal)
    await worker.run_media_ingest_jobs_worker(stop)
    registered = manager.register_vector_worker.call_args.kwargs
    assert registered["queue"] == "workspace-vector-v1-default"
    manager.acquire_vector_reconciliation.assert_called_once()
    manager.acquire_vector_job.assert_called_once()
    manager.acquire_next_job.assert_not_called()
    manager.withdraw_vector_worker.assert_called_once_with(worker_id=registered["worker_id"], queue=registered["queue"])


class _FakeTask:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_initial_load", [False, True])
async def test_standalone_vector_consumer_requires_fresh_override_store(monkeypatch, fail_initial_load):
    """A previous healthy snapshot cannot authorize startup or continued advertising."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as store
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    events = []
    loop = asyncio.get_running_loop()
    registered = asyncio.Event()
    withdrawn = asyncio.Event()
    manager = Mock()
    manager.acquire_vector_reconciliation.return_value = None
    manager.acquire_vector_job.return_value = None
    manager.register_vector_worker.side_effect = lambda **kw: loop.call_soon_threadsafe(registered.set)
    manager.withdraw_vector_worker.side_effect = lambda **kw: loop.call_soon_threadsafe(withdrawn.set)
    monkeypatch.setattr(worker, "_jobs_manager", lambda: manager)
    monkeypatch.setattr(worker.workspace_vector_worker, "_HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "default,workspace-vector-v1-default")
    monkeypatch.setattr(store, "get_db_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr("tldw_Server_API.app.core.Moderation.gateway_hooks.register_moderation_gateway_hooks", Mock())
    monkeypatch.setattr("tldw_Server_API.app.services.shutdown_post_worker_services.shutdown_owned_ocr", AsyncMock())

    async def load(repo):
        events.append("load")
        if fail_initial_load or registered.is_set():
            raise RuntimeError("unavailable")
        return []

    def preflight():
        status = store.llm_provider_overrides_status()
        events.append(status)
        if status != "healthy":
            raise RuntimeError("vector_policy_unavailable")
        return "a" * 64

    run_sdk = worker.WorkerSDK.run

    async def normal(self, **kwargs):
        if self.cfg.queue != "default":
            return await run_sdk(self, **kwargs)
        await asyncio.wait_for(registered.wait(), timeout=2)
        with pytest.raises(store.LLMProviderOverridesRefreshError):
            await store.refresh_llm_provider_overrides(force=True)
        await asyncio.wait_for(withdrawn.wait(), timeout=2)
        events.append("normal still running")

    monkeypatch.setattr(store.AuthnzLLMProviderOverridesRepo, "list_overrides", load)
    monkeypatch.setattr(worker.WorkerSDK, "run", normal)
    modules = "tldw_Server_API.app.core.Workspaces."
    monkeypatch.setitem(sys.modules, modules + "vector_policy", SimpleNamespace(vector_deployment_id=preflight))
    monkeypatch.setitem(sys.modules, modules + "vector_execution", SimpleNamespace(execute_vector_attempt=AsyncMock()))
    store.set_llm_provider_overrides_cache_for_tests({}, healthy=fail_initial_load)
    try:
        if fail_initial_load:
            with pytest.raises(store.LLMProviderOverridesRefreshError):
                await worker.main()
            assert events == ["load"]
            assert store.llm_provider_overrides_status() == "unavailable"
            manager.register_vector_worker.assert_not_called()
        else:
            await worker.main()
            assert events[:2] == ["load", "healthy"]
            assert events[-2:] == ["unavailable", "normal still running"]
    finally:
        store.set_llm_provider_overrides_cache_for_tests({})


@pytest.mark.asyncio
async def test_shutdown_media_ingest_jobs_workers_runs_helpers_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_workers = _import_shutdown_media_ingest_jobs_workers()
    calls: list[str] = []

    async def _record_media(**kwargs):
        del kwargs
        calls.append("media")

    async def _record_media_heavy(**kwargs):
        del kwargs
        calls.append("media-heavy")

    monkeypatch.setattr(shutdown_workers, "_shutdown_media_ingest_jobs_worker", _record_media)
    monkeypatch.setattr(shutdown_workers, "_shutdown_media_ingest_heavy_jobs_worker", _record_media_heavy)

    handles = await shutdown_workers.shutdown_media_ingest_jobs_workers(
        media_ingest_jobs_task="media-task",
        media_ingest_jobs_stop_event="media-stop",
        media_ingest_heavy_jobs_task="media-heavy-task",
        media_ingest_heavy_jobs_stop_event="media-heavy-stop",
        should_run_late_stop=lambda *args, **kwargs: True,
        guard_exceptions=(RuntimeError,),
    )

    assert calls == ["media", "media-heavy"]
    assert handles.media_ingest_jobs_task == "media-task"
    assert handles.media_ingest_jobs_stop_event == "media-stop"
    assert handles.media_ingest_heavy_jobs_task == "media-heavy-task"
    assert handles.media_ingest_heavy_jobs_stop_event == "media-heavy-stop"


@pytest.mark.asyncio
async def test_shutdown_media_ingest_jobs_worker_stops_via_stop_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_workers = _import_shutdown_media_ingest_jobs_workers()
    waits: list[tuple[object, float]] = []
    task = _FakeTask()
    stop_event = _FakeStopEvent()

    async def _fake_wait(task_obj, *, timeout):
        waits.append((task_obj, timeout))

    monkeypatch.setattr(shutdown_workers, "_wait_for_task", _fake_wait)

    await shutdown_workers._shutdown_media_ingest_jobs_worker(
        task=task,
        stop_event=stop_event,
        should_run_late_stop=lambda name, current_task: (name, current_task) == ("media_ingest_jobs_task", task),
        guard_exceptions=(RuntimeError,),
    )

    assert stop_event.is_set is True
    assert waits == [(task, 5.0)]
    assert task.cancelled is False


@pytest.mark.asyncio
async def test_shutdown_media_ingest_heavy_jobs_worker_skips_when_late_stop_says_false() -> None:
    shutdown_workers = _import_shutdown_media_ingest_jobs_workers()
    task = _FakeTask()
    stop_event = _FakeStopEvent()

    await shutdown_workers._shutdown_media_ingest_heavy_jobs_worker(
        task=task,
        stop_event=stop_event,
        should_run_late_stop=lambda name, current_task: False,
        guard_exceptions=(RuntimeError,),
    )

    assert stop_event.is_set is False
    assert task.cancelled is False


@pytest.mark.asyncio
async def test_shutdown_media_ingest_heavy_jobs_worker_cancels_on_guard_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_workers = _import_shutdown_media_ingest_jobs_workers()
    task = _FakeTask()
    stop_event = _FakeStopEvent()

    async def _failing_wait(_task, *, timeout):
        del timeout
        raise RuntimeError("boom")

    monkeypatch.setattr(shutdown_workers, "_wait_for_task", _failing_wait)

    await shutdown_workers._shutdown_media_ingest_heavy_jobs_worker(
        task=task,
        stop_event=stop_event,
        should_run_late_stop=lambda name, current_task: (
            name,
            current_task,
        ) == ("media_ingest_heavy_jobs_task", task),
        guard_exceptions=(RuntimeError,),
    )

    assert stop_event.is_set is True
    assert task.cancelled is True


@pytest.mark.asyncio
async def test_shutdown_media_ingest_jobs_worker_cancels_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_workers = _import_shutdown_media_ingest_jobs_workers()
    task = _FakeTask()
    stop_event = _FakeStopEvent()

    async def _timeout_wait(_task, *, timeout):
        del timeout
        raise asyncio.TimeoutError()

    monkeypatch.setattr(shutdown_workers, "_wait_for_task", _timeout_wait)

    await shutdown_workers._shutdown_media_ingest_jobs_worker(
        task=task,
        stop_event=stop_event,
        should_run_late_stop=lambda name, current_task: (
            name,
            current_task,
        ) == ("media_ingest_jobs_task", task),
        guard_exceptions=(RuntimeError,),
    )

    assert stop_event.is_set is True
    assert task.cancelled is True
