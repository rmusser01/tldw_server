from __future__ import annotations

import asyncio

import pytest

from tldw_Server_API.app.services.lifecycle_worker_startup_adapters import (
    run_started_task_until_stop,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_run_started_task_until_stop_bounds_hung_stopper_and_cancels_task() -> None:
    stop_event = asyncio.Event()
    stop_event.set()
    worker_never_stops = asyncio.Event()
    task = asyncio.create_task(worker_never_stops.wait())
    stopper_started = asyncio.Event()

    async def _starter():
        return task

    async def _hung_stopper(_task):
        stopper_started.set()
        await asyncio.Event().wait()

    await run_started_task_until_stop(
        stop_event,
        starter=_starter,
        stopper=_hung_stopper,
        timeout_sec=0.01,
    )

    assert stopper_started.is_set()
    assert task.done()


@pytest.mark.asyncio
async def test_run_start_stop_service_until_stop_bounds_hung_stopper() -> None:
    from tldw_Server_API.app.services.lifecycle_worker_startup_adapters import (
        run_start_stop_service_until_stop,
    )

    stop_event = asyncio.Event()
    stop_event.set()
    calls: list[str] = []

    async def _starter() -> None:
        calls.append("start")

    async def _hung_stopper() -> None:
        calls.append("stop")
        await asyncio.Event().wait()

    await run_start_stop_service_until_stop(
        stop_event,
        starter=_starter,
        stopper=_hung_stopper,
        timeout_sec=0.01,
    )

    assert calls == ["start", "stop"]


@pytest.mark.parametrize(
    ("module", "starter", "name", "flag"),
    [
        (
            "startup_maintenance_schedulers",
            "_start_quality_eval_scheduler_service",
            "quality_eval_task",
            "RAG_QUALITY_EVAL_ENABLED",
        ),
        (
            "startup_auxiliary_services",
            "_start_claims_alerts_scheduler_service",
            "claims_alerts_task",
            "CLAIMS_ALERTS_SCHEDULER_ENABLED",
        ),
        (
            "startup_infra_services",
            "_start_connectors_worker_service",
            "connectors_jobs_task",
            "CONNECTORS_WORKER_ENABLED",
        ),
        (
            "startup_compactor_websub_workers",
            "_run_websub_renewal_loop",
            "websub_renewal_task",
            "WEBSUB_RENEWAL_WORKER_ENABLED",
        ),
        (
            "startup_notifications_abtest_workers",
            "_start_jobs_notifications_service",
            "jobs_notifications_bridge_task",
            "JOBS_NOTIFICATIONS_BRIDGE_ENABLED",
        ),
    ],
    ids=["maintenance", "claims", "connectors", "websub", "notifications"],
)
@pytest.mark.parametrize("fails", [False, True], ids=["returned", "failed"])
@pytest.mark.asyncio
async def test_lifecycle_handle_finishes_with_child_before_stop(
    monkeypatch: pytest.MonkeyPatch,
    module: str,
    starter: str,
    name: str,
    flag: str,
    fails: bool,
) -> None:
    import importlib

    from fastapi import FastAPI

    from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext
    from tldw_Server_API.app.services.startup_worker_groups import collect_startup_worker_specs

    release = asyncio.Event()
    failure = RuntimeError("worker failed")

    async def worker() -> None:
        await release.wait()
        if fails:
            raise failure

    async def start(*, stop_event: asyncio.Event | None = None) -> asyncio.Task[None]:
        return asyncio.create_task(worker())

    services = importlib.import_module(f"tldw_Server_API.app.services.{module}")
    monkeypatch.setenv(flag, "true")
    monkeypatch.setenv("WEBSUB_CALLBACK_BASE_URL", "https://callback.test")
    monkeypatch.delenv("JOBS_NOTIFICATIONS_BRIDGE_DISABLED", raising=False)
    monkeypatch.setattr(services, starter, worker if name == "websub_renewal_task" else start)
    context = WorkerLifecycleContext(
        app=FastAPI(),
        settings={},
        test_mode=True,
        route_enabled=lambda *_args: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )
    spec = next(spec for spec in collect_startup_worker_specs(context) if spec.name == name)
    engine = LifecycleWorkerEngine()
    session = await engine.start(context, [spec])
    try:
        handle = session.handles_by_name[name]
        assert handle.task is not None and not handle.task.done()  # nosec B101
        release.set()
        done, _ = await asyncio.wait({handle.task}, timeout=1)
        assert handle.task in done  # nosec B101
        assert handle.stop_event is not None and not handle.stop_event.is_set()  # nosec B101
        assert handle.task.exception() is (failure if fails else None)  # nosec B101
    finally:
        await engine.stop_phase(session, spec.phase)


@pytest.mark.asyncio
async def test_simultaneous_stop_and_child_failure_runs_stopper_once_and_keeps_failure() -> None:
    stop = asyncio.Event()
    stopped: list[asyncio.Task[None]] = []

    async def worker() -> None:
        stop.set()
        raise RuntimeError("failure at stop")

    child = asyncio.create_task(worker())

    async def start() -> asyncio.Task[None]:
        return child

    async def cleanup(task: asyncio.Task[None]) -> None:
        stopped.append(task)

    with pytest.raises(RuntimeError, match="failure at stop"):
        await run_started_task_until_stop(stop, starter=start, stopper=cleanup)
    assert stopped == [child]  # nosec B101


@pytest.mark.asyncio
async def test_non_task_handle_waits_for_stop_before_cleanup() -> None:
    stop = asyncio.Event()
    started = asyncio.Event()
    service = object()
    stopped: list[object] = []

    async def start() -> object:
        started.set()
        return service

    async def cleanup(handle: object) -> None:
        stopped.append(handle)

    owner = asyncio.create_task(run_started_task_until_stop(stop, starter=start, stopper=cleanup))
    await asyncio.wait_for(started.wait(), timeout=1)
    assert not owner.done() and not stopped  # nosec B101
    stop.set()
    await asyncio.wait_for(owner, timeout=1)
    assert stopped == [service]  # nosec B101


@pytest.mark.asyncio
async def test_already_requested_stop_cancels_new_child_before_it_does_work() -> None:
    stop = asyncio.Event()
    stop.set()
    worked = asyncio.Event()

    async def worker() -> None:
        worked.set()

    async def start() -> asyncio.Task[None]:
        return asyncio.create_task(worker())

    await run_started_task_until_stop(stop, starter=start)
    assert not worked.is_set()  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_child", [False, True], ids=["owner", "child"])
async def test_cancellation_finishes_both_tasks_and_releases_stop_waiter(cancel_child: bool) -> None:
    waiting = asyncio.Event()
    released = asyncio.Event()

    class StopSignal(asyncio.Event):
        async def wait(self) -> bool:
            waiting.set()
            try:
                return await super().wait()
            finally:
                released.set()

    stop = StopSignal()
    child = asyncio.create_task(asyncio.Event().wait())

    async def start() -> asyncio.Task[bool]:
        return child

    owner = asyncio.create_task(run_started_task_until_stop(stop, starter=start))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
        (child if cancel_child else owner).cancel()
        done, _ = await asyncio.wait({owner}, timeout=1)
        assert owner in done and owner.cancelled()  # nosec B101
        assert child.cancelled() and released.is_set()  # nosec B101
        assert not stop.is_set()  # nosec B101
    finally:
        stop.set()
        child.cancel()
        await asyncio.gather(owner, child, return_exceptions=True)
