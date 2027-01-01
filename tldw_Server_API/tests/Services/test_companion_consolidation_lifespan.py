"""The active FastAPI worker lifespan owns the periodic Companion refresh."""

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from anyio.to_thread import current_default_thread_limiter
from fastapi import FastAPI, Request

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app import main
from tldw_Server_API.app.main import app
from tldw_Server_API.app.services import (
    admin_personalization_service,
    lifespan_shutdown_sequence,
    lifespan_startup_sequence,
    personalization_consolidation,
    shutdown_executor_resources,
    startup_auxiliary_services,
    startup_worker_bootstrap,
    startup_worker_groups,
)
from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase


def test_consolidation_keeps_working_after_default_executor_shutdown(monkeypatch):
    """Use real loop shutdown, with no app startup or database side effects."""
    service = personalization_consolidation.PersonalizationConsolidationService()
    target = personalization_consolidation.ConsolidationTarget("1", "owned-1")
    monkeypatch.setattr(service, "_enumerate_user_targets", lambda: [target])
    calls = []

    async def tick():
        loop = asyncio.get_running_loop()
        completed = asyncio.Event()

        def consolidate(user_id, **kwargs):
            calls.append((user_id, kwargs))
            loop.call_soon_threadsafe(completed.set)

        monkeypatch.setattr(service, "_consolidate_user", consolidate)
        await service.start()
        try:
            await asyncio.wait_for(completed.wait(), timeout=3)
        finally:
            await service.stop()

    with asyncio.Runner() as runner:
        runner.run(tick())
        runner.run(runner.get_loop().shutdown_default_executor())
        runner.run(tick())
        assert runner.run(service.trigger_consolidation("2"))

    assert calls == [
        ("1", {"storage_user_id": "owned-1", "require_opt_in": True}),
        ("1", {"storage_user_id": "owned-1", "require_opt_in": True}),
        ("2", {}),
    ]


@pytest.mark.asyncio
async def test_consolidation_stop_cancels_work_queued_for_thread_capacity(monkeypatch):
    service = personalization_consolidation.PersonalizationConsolidationService()
    calls = []
    monkeypatch.setattr(service, "_enumerate_user_targets", lambda: calls.append("scan") or [])
    limiter = current_default_thread_limiter()
    previous_tokens = limiter.total_tokens
    limiter.total_tokens = 1
    try:
        async with limiter:
            await service.start()
            async with asyncio.timeout(3):
                while not limiter.statistics().tasks_waiting:
                    await asyncio.sleep(0)
                await service.stop()
    finally:
        limiter.total_tokens = previous_tokens
        await service.stop()

    assert calls == []
    assert service._task is not None and service._task.done()
    assert not service.get_status()["running"]
    assert service._shutdown.is_set()
    assert limiter.statistics().tasks_waiting == 0


@pytest.mark.asyncio
async def test_consolidation_stop_drains_dispatched_work(monkeypatch):
    service = personalization_consolidation.PersonalizationConsolidationService()
    target = personalization_consolidation.ConsolidationTarget("1", "owned-1")
    monkeypatch.setattr(service, "_enumerate_user_targets", lambda: [target])
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    completed = []

    def consolidate(user_id, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        if release.wait(3):
            completed.append((user_id, kwargs))

    monkeypatch.setattr(service, "_consolidate_user", consolidate)
    await service.start()
    stop = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        stop = asyncio.create_task(service.stop())
        await asyncio.wait_for(service._shutdown.wait(), timeout=3)
        assert not stop.done()
    finally:
        release.set()
        if stop is not None:
            await asyncio.wait_for(stop, timeout=3)
        else:
            await service.stop()

    assert completed == [("1", {"storage_user_id": "owned-1", "require_opt_in": True})]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_cleanup", [False, True])
async def test_lifespan_finishes_other_cleanup_before_joining_its_consolidation(
    monkeypatch, held_consolidation, cancel_cleanup,
):
    from tldw_Server_API.app.core.Usage import llm_accounting, llm_roots
    from tldw_Server_API.app.core.Utils import app_services
    from tldw_Server_API.app.services import startup_auth

    entered, release, events = held_consolidation
    server = FastAPI(openapi_url=None)
    engine = LifecycleWorkerEngine()
    cleaned = asyncio.Event()
    original_default_shutdown = shutdown_executor_resources._shutdown_default_executor

    async def record_default_shutdown(**kwargs):
        events.append("default executor shutdown")
        await original_default_shutdown(**kwargs)

    async def record_registered_shutdown(**_kwargs):
        events.append("registered executor shutdown")

    async def start_owned_worker(*, worker_runtime, **_kwargs):
        context = WorkerLifecycleContext(
            app=server, settings={}, test_mode=True, route_enabled=lambda *_: True,
            logger=main.logger, startup_guard_exceptions=(RuntimeError,), import_exceptions=(ImportError,),
            consolidation_lifespan=worker_runtime.consolidation_lifespan,
        )
        worker_runtime.worker_lifecycle_session = await engine.start(context, _consolidation_only())
        return SimpleNamespace(heavy_startup_handles=None)

    async def run_remaining_cleanup(*, worker_runtime, **_kwargs):
        await engine.stop_phase(worker_runtime.worker_lifecycle_session, ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN)
        await shutdown_executor_resources.shutdown_executor_resources(
            startup_guard_exceptions=(RuntimeError,), import_exceptions=(ImportError,),
        )
        cleaned.set()

    monkeypatch.setattr(llm_accounting, "set_accounting_loop", lambda _loop: None)
    monkeypatch.setattr(llm_roots, "ensure_llm_state_executor", lambda _loop: None)
    monkeypatch.setattr(app_services, "app_services", lambda: SimpleNamespace(db_pool=None, session_manager=None))
    monkeypatch.setattr(main, "_run_startup_config_validation", lambda: None)
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock())
    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", start_owned_worker)
    monkeypatch.setattr(lifespan_shutdown_sequence, "run_lifespan_shutdown_sequence", run_remaining_cleanup)
    monkeypatch.setattr(shutdown_executor_resources, "_shutdown_registered_executors_service", record_registered_shutdown)
    monkeypatch.setattr(shutdown_executor_resources, "_shutdown_default_executor", record_default_shutdown)

    async def cycle():
        async with main.lifespan(server):
            await asyncio.wait_for(entered.wait(), timeout=3)

    cleanup = asyncio.create_task(cycle())
    try:
        await asyncio.wait_for(cleaned.wait(), timeout=3)
        await asyncio.sleep(0)
        assert events == ["registered executor shutdown", "default executor shutdown"]
        assert not cleanup.done()
        if cancel_cleanup:
            cleanup.cancel()
            await asyncio.sleep(0)
            assert not cleanup.done()
    finally:
        release.set()
        if cancel_cleanup and cleanup.cancelling():
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(cleanup, timeout=3)
        else:
            await asyncio.wait_for(cleanup, timeout=3)
    assert events[-1] == "write finished"


@pytest_asyncio.fixture
async def held_consolidation(monkeypatch):
    service = personalization_consolidation.PersonalizationConsolidationService()
    target = personalization_consolidation.ConsolidationTarget("1", "owned-1")
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    events = []

    def write(_user_id, **_kwargs):
        loop.call_soon_threadsafe(entered.set)
        if release.wait(5):
            events.append("write finished")

    monkeypatch.setattr(personalization_consolidation, "_singleton", service)
    monkeypatch.setattr(service, "_enumerate_user_targets", lambda: [target])
    monkeypatch.setattr(service, "_consolidate_user", write)
    return entered, release, events


def _consolidation_only():
    (spec,) = tuple(
        spec for spec in startup_auxiliary_services.provide_auxiliary_worker_specs()
        if spec.name == "personalization_consolidation"
    )
    return (replace(spec, enabled=lambda _context: True, timeout_sec=0.01),)


def _bootstrap_consolidation():
    return startup_worker_bootstrap.initialize_startup_worker_bootstrap(
        app=FastAPI(), test_mode=True, route_enabled=lambda *_: True,
        run_pg_rls_auto_ensure=lambda *_: None, register_owned_job_poller=lambda *_: None,
        replace_owned_job_poller_inventory=lambda *_: None, logger=main.logger,
        startup_api_key_log_value=None, shared_is_truthy=bool,
        startup_guard_exceptions=(RuntimeError,), import_exceptions=(ImportError,),
    )


@pytest.mark.asyncio
async def test_startup_failure_does_not_admit_periodic_consolidation(monkeypatch, held_consolidation):
    entered, release, events = held_consolidation
    observed = []

    async def fail_tail(**_kwargs):
        await asyncio.sleep(0)
        observed.append(personalization_consolidation.get_consolidation_service().get_status()["running"])
        raise RuntimeError("fixture startup failure")

    monkeypatch.setattr(startup_worker_bootstrap, "_collect_startup_worker_specs", lambda _context: _consolidation_only())
    monkeypatch.setattr(startup_worker_bootstrap, "_run_startup_non_worker_tail", fail_tail)
    try:
        with pytest.raises(RuntimeError, match="fixture startup failure"):
            await asyncio.wait_for(_bootstrap_consolidation(), timeout=3)
    finally:
        release.set()
    assert observed == [False]
    assert not entered.is_set() and events == []


@pytest.mark.asyncio
async def test_partial_worker_startup_cancellation_releases_the_start_gate(monkeypatch, held_consolidation):
    entered, release, events = held_consolidation
    paused = asyncio.Event()
    worker = None

    async def pause_before_returning_session(context, specs):
        nonlocal worker
        worker = asyncio.create_task(specs[0].factory(context, asyncio.Event()))
        await asyncio.sleep(0)
        paused.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(startup_worker_bootstrap, "_collect_startup_worker_specs", lambda _context: _consolidation_only())
    monkeypatch.setattr(startup_worker_bootstrap, "_start_lifecycle_workers", pause_before_returning_session)
    startup = asyncio.create_task(_bootstrap_consolidation())
    try:
        await asyncio.wait_for(paused.wait(), timeout=3)
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(startup, timeout=3)
        await asyncio.wait_for(worker, timeout=3)
    finally:
        release.set()
        await asyncio.gather(startup, return_exceptions=True)
        await personalization_consolidation.get_consolidation_service().stop()
    assert not entered.is_set() and events == []


async def _let_cancellation_settle(task):
    """AnyIO before 4.17 ends the cancelled task here; later versions keep it until its thread returns.

    So only an older AnyIO exercises the service's separate wait for a thread that outlives its task.
    """
    await asyncio.wait({task}, timeout=0.2)


@pytest.mark.asyncio
async def test_cancelled_manual_route_write_is_owned_even_without_a_periodic_worker(held_consolidation):
    from tldw_Server_API.app.api.v1.endpoints.admin.admin_personalization import trigger_personalization_consolidation

    entered, release, events = held_consolidation
    server = FastAPI()
    owner = personalization_consolidation.ConsolidationLifespan()
    owner.activate()
    server.state.personalization_consolidation_lifespan = owner
    request = Request({"type": "http", "app": server})
    trigger = asyncio.create_task(trigger_personalization_consolidation(request, "1"))
    stop = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        trigger.cancel()
        await _let_cancellation_settle(trigger)
        owner.close()
        stop = asyncio.create_task(owner.drain_manual())
        await asyncio.sleep(0)
        assert not stop.done()
        assert await trigger_personalization_consolidation(request, "1") == {"status": "error", "user_id": "1"}
    finally:
        release.set()
        await asyncio.gather(trigger, return_exceptions=True)
        if stop is not None:
            await asyncio.wait_for(stop, timeout=3)
    assert trigger.cancelled()
    assert events == ["write finished"]


@pytest.mark.asyncio
async def test_stop_joins_admitted_work_even_if_its_periodic_task_is_cancelled(held_consolidation):
    entered, release, events = held_consolidation
    service = personalization_consolidation.get_consolidation_service()
    periodic = await service.start()
    stop = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        periodic.cancel()
        await _let_cancellation_settle(periodic)
        stop = asyncio.create_task(service.stop())
        await asyncio.wait_for(service._shutdown.wait(), timeout=3)
        assert not stop.done()
        with pytest.raises(RuntimeError, match="already has a worker"):
            await asyncio.wait_for(service.start(exclusive=True), timeout=0.1)
    finally:
        release.set()
        if stop is not None:
            await asyncio.wait_for(stop, timeout=3)
    assert periodic.cancelled()
    assert events == ["write finished"]


@pytest.mark.asyncio
async def test_retiring_lifespan_never_stops_a_replacement_on_its_loop(monkeypatch):
    service = personalization_consolidation.PersonalizationConsolidationService()
    monkeypatch.setattr(personalization_consolidation, "_singleton", service)
    monkeypatch.setattr(service, "_enumerate_user_targets", lambda: [])
    stop_event, entered, proceed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    real_stop = service.stop

    async def delayed_stop(*args, **kwargs):
        entered.set()
        await proceed.wait()
        await real_stop(*args, **kwargs)

    monkeypatch.setattr(service, "stop", delayed_stop)
    owner = asyncio.create_task(startup_auxiliary_services._run_personalization_consolidation(None, stop_event))
    replacement = None
    try:
        stop_event.set()
        await asyncio.wait_for(entered.wait(), timeout=3)
        outdated = service._task
        await asyncio.wait_for(real_stop(), timeout=3)
        replacement = await service.start()
        assert replacement is not outdated
        proceed.set()
        await asyncio.wait_for(owner, timeout=3)
        assert not replacement.done()
    finally:
        proceed.set()
        await asyncio.wait_for(asyncio.gather(owner, return_exceptions=True), timeout=3)
        if replacement is not None and not replacement.done():
            await asyncio.wait_for(real_stop(), timeout=3)


@pytest.mark.parametrize(
    ("enabled", "disabled", "expected", "same_loop"),
    [
        (True, "0", True, True),
        (True, "0", True, False),
        (False, "0", False, False),
        (True, "1", False, False),
        (False, "1", False, False),
    ],
)
def test_active_lifespan_runs_periodic_ticks_and_stops_once_per_enabled_session(
    tmp_path, monkeypatch, enabled, disabled, expected, same_loop
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(settings, "PERSONALIZATION_ENABLED", enabled, raising=False)
    monkeypatch.setenv("DISABLE_PERSONALIZATION_CONSOLIDATION", disabled)
    db = PersonalizationDB.for_user("1")
    db.update_profile("1", enabled=1)
    db.create_companion_goal(user_id="1", title="Lifespan goal", description=None, goal_type="manual", config={})
    service = personalization_consolidation.PersonalizationConsolidationService(
        personalization_consolidation.ConsolidationConfig(interval_seconds=0.04)
    )
    monkeypatch.setattr(personalization_consolidation, "_singleton", service)
    start, stop = AsyncMock(wraps=service.start), AsyncMock(wraps=service.stop)
    monkeypatch.setattr(service, "start", start)
    monkeypatch.setattr(service, "stop", stop)
    # Run the real bootstrap, catalog and shutdown sequence, isolating other worker families.
    providers = startup_worker_groups.startup_worker_spec_providers()
    monkeypatch.setattr(
        startup_worker_groups,
        "startup_worker_spec_providers",
        lambda: tuple(
            provider for provider in providers if provider.__module__.endswith(".startup_auxiliary_services")
        ),
    )

    async def next_tick(previous):
        async with asyncio.timeout(3):
            while True:
                tick = (await admin_personalization_service.get_status())["last_ticks"].get("1")
                if tick and tick != previous:
                    return tick
                await asyncio.sleep(0.01)

    async def cycle(pass_number):
        previous = service.get_status()["last_ticks"].get("1")
        async with app.router.lifespan_context(app):
            if expected:
                first = await next_tick(previous)
                await next_tick(first)
                assert service.get_status()["running"]  # nosec B101
                assert db.list_companion_knowledge_cards("1")[0]["card_type"] == "active_goal_signal"  # nosec B101
            assert start.await_count == (pass_number if expected else 0)  # nosec B101
            if pass_number == 2:
                assert await admin_personalization_service.trigger_consolidation("1") == {
                    "status": "ok",
                    "user_id": "1",
                }  # nosec B101
        assert stop.await_count == (pass_number if expected else 0)  # nosec B101
        assert not service.get_status()["running"]  # nosec B101

    if same_loop:
        # The host keeps this loop alive. Process teardown normally shuts down its default executor.
        from tldw_Server_API.app.services import shutdown_executor_resources

        monkeypatch.setattr(shutdown_executor_resources, "_shutdown_default_executor", AsyncMock())
        with asyncio.Runner() as runner:
            runner.run(cycle(1))
            runner.run(cycle(2))
    else:
        asyncio.run(cycle(1))
        asyncio.run(cycle(2))
