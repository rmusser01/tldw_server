"""Standalone owners finalize resources on their live loop, never borrowed ones."""

import asyncio
import contextvars
import importlib
import os
import runpy
import sys

import pytest

from tldw_Server_API.app.core.AuthNZ import database, initialize
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.UserProfiles.pipeline import composition
from tldw_Server_API.app.core.Utils.app_services import AppServices, app_services

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def runtime():
    return importlib.import_module("tldw_Server_API.app.services.standalone_profile_runtime")


async def test_cold_owner_and_nested_borrower_drain_real_periodic_and_demand_work(fresh_services, monkeypatch):
    entered = asyncio.Event()
    drained = asyncio.Event()
    async with runtime().standalone_profile_runtime() as root:
        pool = app_services().db_pool
        periodic = overrides._OVERRIDE_REFRESH_SERVICE_TASK
        assert periodic is not None and not periodic.done()
        assert composition.require_initialized_profile_pipeline(pool) is root

        async def recovery_rows(self):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()

        monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", recovery_rows)
        monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
        monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
        with pytest.raises(ByokResolutionError):
            overrides.get_llm_provider_overrides_snapshot()
        await entered.wait()
        recovery = overrides._OVERRIDE_RECOVERY_TASK
        async with runtime().standalone_profile_runtime() as borrowed:
            assert borrowed is root
        assert pool._initialized and root.ready
        assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is periodic
        assert overrides._OVERRIDE_RECOVERY_TASK is recovery
    assert periodic.done() and recovery.done() and drained.is_set()
    assert not pool._initialized and not root.ready
    assert app_services().db_pool is None


@pytest.mark.parametrize("phase", ["pool", "schema", "provider", "profile", "body"])
async def test_partial_start_and_body_failure_close_only_created_resources(fresh_services, monkeypatch, phase):
    pools = []
    tasks = []
    original_initialize = database.DatabasePool.initialize
    original_start = overrides.start_llm_provider_override_refresh_service
    original_startup = runtime().init_auth_services

    async def initialize_pool(pool):
        pools.append(pool)
        await original_initialize(pool)
        if phase == "pool":
            raise RuntimeError("injected pool publication failure")

    async def fail(*args, **kwargs):
        raise RuntimeError("injected readiness failure")

    def start():
        original_start()
        tasks.append(overrides._OVERRIDE_REFRESH_SERVICE_TASK)

    async def startup():
        await original_startup()
        raise RuntimeError("injected failure after provider startup")

    monkeypatch.setattr(database.DatabasePool, "initialize", initialize_pool)
    monkeypatch.setattr(overrides, "start_llm_provider_override_refresh_service", start)
    if phase == "schema":
        monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", fail)
    if phase == "profile":
        monkeypatch.setattr(composition.ProfilePipelineComposition, "verify_ready", fail)
    if phase == "provider":
        monkeypatch.setattr(runtime(), "init_auth_services", startup)
    with pytest.raises(RuntimeError):
        async with runtime().standalone_profile_runtime():
            if phase == "body":
                raise RuntimeError("injected body failure")
            pytest.fail("Failed startup yielded readiness")
    assert pools and all(not pool._initialized for pool in pools)
    assert all(task.done() for task in tasks)
    assert app_services().db_pool is None


async def test_existing_unready_owner_fails_without_getter_self_heal(fresh_services, monkeypatch):
    pool = await database.get_db_pool()

    async def forbidden():
        pytest.fail("Borrower called the cold getter")

    monkeypatch.setattr(database, "get_db_pool", forbidden)
    with pytest.raises(composition.ProfileCompositionNotReady):
        async with runtime().standalone_profile_runtime():
            pytest.fail("Adopted an unready pool")
    assert app_services().db_pool is pool and pool._initialized


@pytest.mark.parametrize("replace_container", [False, True])
async def test_stale_owner_preserves_replacement_pool_container_task_and_epoch(
    fresh_services, monkeypatch, replace_container
):
    services_module = importlib.import_module("tldw_Server_API.app.core.Utils.app_services")
    original_services = app_services()
    recovery_entered = asyncio.Event()
    async with runtime().standalone_profile_runtime() as old:
        old_pool = old._pool
        old_task = overrides._OVERRIDE_REFRESH_SERVICE_TASK

        async def rows(self):
            recovery_entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", rows)
        monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
        monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
        with pytest.raises(ByokResolutionError):
            overrides.get_llm_provider_overrides_snapshot()
        await recovery_entered.wait()
        old_recovery = overrides._OVERRIDE_RECOVERY_TASK
        if replace_container:
            replacement = AppServices()
            monkeypatch.setattr(services_module, "_SERVICES", replacement)
        else:
            replacement = original_services
            replacement.db_pool = None
        # A distinct creation scope is a new owner, even on the same loop/epoch.
        context = contextvars.Context()
        new_pool = await asyncio.create_task(database.get_db_pool(), context=context)
        overrides._OVERRIDE_REFRESH_SERVICE_TASK = None
        context.run(overrides.start_llm_provider_override_refresh_service)
        new_task = overrides._OVERRIDE_REFRESH_SERVICE_TASK
        epoch = overrides._OVERRIDE_TASK_EPOCH
        cache_state = (
            overrides._OVERRIDE_CACHE_HEALTHY,
            overrides._OVERRIDE_COMPLETED_GENERATION,
            overrides._OVERRIDE_RECOVERY_FAILURES,
            overrides._OVERRIDE_RECOVERY_NEXT_RETRY_AT,
        )
    try:
        assert old_task.done() and old_recovery.done() and not old_pool._initialized and not old.ready
        expected_pool = None if replace_container else new_pool
        assert original_services.db_pool is expected_pool
        assert app_services() is replacement and replacement.db_pool is new_pool
        assert new_pool._initialized and not new_task.done()
        assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is new_task
        assert epoch == overrides._OVERRIDE_TASK_EPOCH
        assert cache_state == (
            overrides._OVERRIDE_CACHE_HEALTHY,
            overrides._OVERRIDE_COMPLETED_GENERATION,
            overrides._OVERRIDE_RECOVERY_FAILURES,
            overrides._OVERRIDE_RECOVERY_NEXT_RETRY_AT,
        )
    finally:
        await context.run(asyncio.create_task, overrides.shutdown_llm_provider_override_recovery())
        await new_pool.close()
        replacement.db_pool = None


@pytest.mark.parametrize("phase", ["startup", "body"])
async def test_cancellation_and_second_cancel_finish_live_loop_cleanup(fresh_services, monkeypatch, phase):
    owner_context = runtime().standalone_profile_runtime
    entered = asyncio.Event()
    draining = asyncio.Event()
    release = asyncio.Event()
    pools = []
    tasks = []

    async def rows(self):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await release.wait()

    async def work():
        async with owner_context() as root:
            pools.append(root._pool)
            tasks.append(overrides._OVERRIDE_REFRESH_SERVICE_TASK)
            monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", rows)
            monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
            monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
            with pytest.raises(ByokResolutionError):
                overrides.get_llm_provider_overrides_snapshot()
            tasks.append(overrides._OVERRIDE_RECOVERY_TASK)
            await asyncio.Event().wait()

    if phase == "startup":
        original = initialize.ensure_authnz_schema_ready_once

        async def schema():
            pool = app_services().db_pool
            pools.append(pool)
            await original()
            await rows(None)

        monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", schema)
    task = asyncio.create_task(work())
    await entered.wait()
    task.cancel()
    await draining.wait()
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pools and all(not pool._initialized for pool in pools)
    assert all(provider_task.done() for provider_task in tasks)
    assert app_services().db_pool is None


@pytest.mark.parametrize("exit_kind", ["success", "failure", "cancellation"])
async def test_borrowed_ready_owner_does_no_startup_or_cleanup(fresh_services, monkeypatch, exit_kind):
    async with runtime().standalone_profile_runtime() as root:
        pool = root._pool
        periodic = overrides._OVERRIDE_REFRESH_SERVICE_TASK
        with monkeypatch.context() as patch:

            async def forbidden(*args, **kwargs):
                pytest.fail("Borrower performed startup or cleanup")

            patch.setattr(database, "get_db_pool", forbidden)
            patch.setattr(runtime(), "init_auth_services", forbidden)
            patch.setattr(runtime(), "initialize_profile_pipeline", forbidden)
            patch.setattr(overrides, "_drain_owned_provider_tasks", forbidden)
            patch.setattr(pool, "close", forbidden)
            patch.setattr(runtime(), "_close_owned_db_pool", forbidden)

            async def borrow():
                async with runtime().standalone_profile_runtime() as borrowed:
                    assert borrowed is root
                    if exit_kind == "failure":
                        raise RuntimeError("Borrower failed")
                    if exit_kind == "cancellation":
                        raise asyncio.CancelledError()

            if exit_kind == "success":
                await borrow()
            else:
                expected_error = RuntimeError if exit_kind == "failure" else asyncio.CancelledError
                with pytest.raises(expected_error):
                    await borrow()
            assert app_services().db_pool is pool and pool._initialized and root.ready
            assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is periodic and not periodic.done()


@pytest.mark.parametrize("state", ["missing", "revoked", "mismatched", "foreign_loop"])
@pytest.mark.parametrize("poller", ["core", "sdk"])
async def test_actual_pollers_reject_unready_without_constructing_job_manager(
    fresh_services, monkeypatch, state, poller
):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
    from tldw_Server_API.app.services import core_jobs_worker

    async with runtime().standalone_profile_runtime() as root:
        pool = root._pool
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                pytest.fail("Job manager constructed before readiness")

            async def cold_getter():
                pytest.fail("Poller used getter self-heal")

            patch.setattr(database, "get_db_pool", cold_getter)
            patch.setattr(core_jobs_worker, "JobManager", forbidden)
            patch.setattr(jobs_worker, "_jobs_manager", forbidden)
            if state == "missing":
                patch.setattr(app_services(), "db_pool", None)
            elif state == "revoked":
                patch.setattr(root, "ready", False)
            elif state == "mismatched":
                patch.setattr(root, "_pool", object())
            else:
                patch.setattr(pool, "pool", object())
                patch.setattr(pool, "_loop", object())
            call = (
                core_jobs_worker.run_chatbooks_core_jobs_worker()
                if poller == "core"
                else jobs_worker._run_chatbooks_jobs_worker()
            )
            with pytest.raises(composition.ProfileCompositionNotReady):
                await call
            if state != "missing":
                with pytest.raises(composition.ProfileCompositionNotReady):
                    async with runtime().standalone_profile_runtime():
                        pytest.fail("Borrower adopted stale readiness")


@pytest.mark.parametrize("entrypoint", ["core", "sdk", "legacy"])
async def test_real_process_entrypoints_hold_owner_through_actual_poller(fresh_services, monkeypatch, entrypoint):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
    from tldw_Server_API.app.services import chatbooks_jobs_worker, core_jobs_worker

    evidence = []

    class StopPolling(BaseException):
        pass

    class Manager:
        def __init__(self, *args, **kwargs):
            pool = app_services().db_pool
            evidence.append(
                (pool, composition.require_initialized_profile_pipeline(pool), overrides._OVERRIDE_REFRESH_SERVICE_TASK)
            )

        def acquire_next_job(self, **kwargs):
            raise StopPolling()

        def should_enforce_leases(self):
            return False

    monkeypatch.setattr(core_jobs_worker, "JobManager", Manager)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", Manager)

    def exec_module(executable, argv):
        assert executable == sys.executable
        assert argv == [executable, "-m", chatbooks_jobs_worker.__name__]
        runpy.run_path(chatbooks_jobs_worker.__file__, run_name="__main__")

    with pytest.raises(StopPolling):
        if entrypoint == "legacy":
            monkeypatch.setattr(os, "execv", exec_module)
            # The replacement entrypoint must open and close its own event loop.
            await asyncio.to_thread(runpy.run_path, jobs_worker.__file__, run_name="__main__")
        else:
            await (core_jobs_worker.main() if entrypoint == "core" else chatbooks_jobs_worker.main())
    assert len(evidence) == 1
    pool, root, task = evidence[0]
    assert task is not None and task.done() and not pool._initialized and not root.ready
    assert app_services().db_pool is None


async def test_failed_provider_drain_retains_dependency_and_tracker(fresh_services, monkeypatch):
    entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def rows(self):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await release.wait()

    with pytest.raises(RuntimeError, match="Timed out draining owned"):
        async with runtime().standalone_profile_runtime() as root:
            pool = root._pool
            owner = overrides._PROVIDER_TASK_OWNERSHIP.get()
            monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", rows)
            monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
            monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
            with pytest.raises(ByokResolutionError):
                overrides.get_llm_provider_overrides_snapshot()
            await entered.wait()
            task = overrides._OVERRIDE_RECOVERY_TASK
            monkeypatch.setattr(overrides, "_OVERRIDE_REFRESH_TIMEOUT_SECONDS", 0.01)
    try:
        assert draining.is_set() and not task.done()
        assert task in overrides._OVERRIDE_RETIRED_TASKS
        assert pool._initialized and app_services().db_pool is pool
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await overrides._drain_owned_provider_tasks(owner)
        composition.invalidate_profile_pipeline(pool)
        await pool.close()
        app_services().db_pool = None


async def test_owned_native_pool_close_uses_existing_budget_and_reports_failure(monkeypatch):
    from types import SimpleNamespace

    terminated = []

    class NativePool:
        async def close(self):
            await asyncio.Event().wait()

        def terminate(self):
            terminated.append(self)

    native = NativePool()
    pool = SimpleNamespace(pool=native, _openai_credential_lock_pool=None, _initialized=True)
    with pytest.raises(TimeoutError):
        await database._close_owned_db_pool(pool, timeout=0.01)
    assert terminated == [native]
    assert pool.pool is native  # Failure evidence is not cleared by a timed-out close.


async def test_real_periodic_refresh_runs_and_finishes_before_owner_exit(fresh_services, monkeypatch):
    refreshed = asyncio.Event()
    calls = []
    original = overrides.AuthnzLLMProviderOverridesRepo.list_overrides

    async def observe(repo):
        result = await original(repo)
        calls.append(repo)
        if len(calls) > 1:
            refreshed.set()
        return result

    monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", observe)
    monkeypatch.setattr(overrides, "_OVERRIDE_REFRESH_INTERVAL_SECONDS", 0.01)
    async with runtime().standalone_profile_runtime() as root:
        task = overrides._OVERRIDE_REFRESH_SERVICE_TASK
        await refreshed.wait()
        assert root.ready and root._pool._initialized and len(calls) > 1
        assert not task.done()
    assert task.done() and not root._pool._initialized


async def test_ambiguous_existing_provider_is_not_adopted_or_stopped(fresh_services):
    overrides.start_llm_provider_override_refresh_service()
    task = overrides._OVERRIDE_REFRESH_SERVICE_TASK
    try:
        with pytest.raises(RuntimeError, match="already has an owner"):
            async with runtime().standalone_profile_runtime():
                pytest.fail("Cold owner adopted shared provider work")
        assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is task and not task.done()
        assert app_services().db_pool is None
    finally:
        await overrides.shutdown_llm_provider_override_recovery()


@pytest.mark.parametrize("failure", ["error", "cancel", "cancel_during_error_cleanup"])
@pytest.mark.parametrize("termination_fails", [False, True])
async def test_actual_partial_native_initialize_reaches_bounded_owner_cleanup(
    fresh_services, monkeypatch, failure, termination_fails
):
    from tldw_Server_API.tests.AuthNZ.unit.test_database_openai_credential_lock_pool import _postgres_settings

    second_create = asyncio.Event()
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    receipts = []
    close_calls = []
    terminations = []

    class NativePool:
        async def close(self):
            close_calls.append(self)
            close_started.set()
            await release_close.wait()

        def terminate(self):
            terminations.append(self)
            if termination_fails:
                raise RuntimeError("injected native termination failure")

    native = NativePool()

    async def create_pool(*args, **kwargs):
        if not receipts:
            receipts.append(database._DB_POOL_OWNERSHIP.get())
            return native
        second_create.set()
        if failure == "cancel":
            await asyncio.Event().wait()
        raise RuntimeError("injected second-driver creation failure")

    async def start():
        async with runtime().standalone_profile_runtime():
            pytest.fail("Partial native initialization published readiness")

    monkeypatch.setattr(database, "get_settings", _postgres_settings)
    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)
    monkeypatch.setattr(overrides, "_OVERRIDE_REFRESH_TIMEOUT_SECONDS", 0.02)
    task = asyncio.create_task(start())
    try:
        await asyncio.wait_for(second_create.wait(), timeout=1)
        if failure == "cancel":
            task.cancel()
        await asyncio.wait_for(close_started.wait(), timeout=1)
        if failure != "error":
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
        done, _ = await asyncio.wait((task,), timeout=0.2)
        assert task in done, "Actual initialize must reach bounded owned cleanup"
        expected = RuntimeError if termination_fails else TimeoutError
        if failure == "error":
            with pytest.raises(expected) as caught:
                await task
            cleanup_failure = caught.value
        else:
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            cleanup_failure = caught.value.__cause__
            assert isinstance(cleanup_failure, expected)
        owner = receipts[0]
        pool = owner.pools[0]
        assert close_calls == [native] and terminations == [native]
        assert owner.close_failures[pool] is cleanup_failure
        assert pool.pool is native and not pool._initialized
        assert app_services().db_pool is None
    finally:
        release_close.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("operation", ["reset", "configuration"])
async def test_actual_owned_reset_and_getter_do_not_swallow_failed_driver_close(fresh_services, monkeypatch, operation):
    close_started, release_close = asyncio.Event(), asyncio.Event()
    close_calls, terminations = [], []
    task = None
    pool = None

    class NativePool:
        async def close(self):
            close_calls.append(self)
            close_started.set()
            await release_close.wait()

        def terminate(self):
            terminations.append(self)

    native = NativePool()
    try:
        with pytest.raises(TimeoutError):
            async with runtime().standalone_profile_runtime() as root:
                pool = root._pool
                owner = database._DB_POOL_OWNERSHIP.get()
                # Fault the driver's close, not the owner/getter/close/reset route.
                pool.pool = native
                pool._loop = asyncio.get_running_loop()
                monkeypatch.setattr(overrides, "_OVERRIDE_REFRESH_TIMEOUT_SECONDS", 0.02)
                if operation == "configuration":
                    changed = pool.settings.model_copy(update={"DATABASE_URL": "sqlite:///:memory:"})
                    monkeypatch.setattr(database, "get_settings", lambda: changed)
                call = database.reset_db_pool() if operation == "reset" else database.get_db_pool()
                task = asyncio.create_task(call)
                await asyncio.wait_for(close_started.wait(), timeout=1)
                done, _ = await asyncio.wait((task,), timeout=0.2)
                assert task in done, "Owned lifecycle close must use the existing bound"
                with pytest.raises(TimeoutError) as caught:
                    await task
                assert owner.close_failures[pool] is caught.value
                assert app_services().db_pool is pool and pool.pool is native
                with pytest.raises(database.DatabaseError, match="cleanup failed"):
                    await database.get_db_pool()
        assert close_calls == [native] and terminations == [native]
        assert pool.pool is native and app_services().db_pool is pool
        assert not root.ready
    finally:
        release_close.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        if pool is not None:
            await pool.close()
            if app_services().db_pool is pool:
                app_services().db_pool = None


async def test_foreign_periodic_start_interleaved_with_real_startup_fails_before_yield(fresh_services, monkeypatch):
    original_refresh = overrides.refresh_llm_provider_overrides
    foreign_context = contextvars.Context()
    foreign_tasks, pools, states = [], [], []

    def state():
        return (
            overrides._OVERRIDE_TASK_EPOCH,
            overrides._OVERRIDE_REFRESH_GENERATION,
            overrides._OVERRIDE_COMPLETED_GENERATION,
            overrides._OVERRIDE_CACHE_HEALTHY,
            overrides._OVERRIDE_CACHE_REFRESHED_AT,
            overrides._OVERRIDE_RECOVERY_FAILURES,
            overrides._OVERRIDE_RECOVERY_NEXT_RETRY_AT,
        )

    async def refresh(*args, **kwargs):
        result = await original_refresh(*args, **kwargs)
        foreign_context.run(overrides.start_llm_provider_override_refresh_service)
        foreign_tasks.append(overrides._OVERRIDE_REFRESH_SERVICE_TASK)
        pools.extend(database._DB_POOL_OWNERSHIP.get().pools)
        states.append(state())
        return result

    monkeypatch.setattr(overrides, "refresh_llm_provider_overrides", refresh)
    try:
        with pytest.raises(RuntimeError, match="Provider override work.*owner"):
            async with runtime().standalone_profile_runtime():
                pytest.fail("Startup adopted the interleaved foreign periodic task")
        assert pools and all(not pool._initialized for pool in pools)
        assert app_services().db_pool is None
        assert len(foreign_tasks) == 1 and not foreign_tasks[0].done()
        assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is foreign_tasks[0]
        assert states == [state()]
    finally:
        for task in foreign_tasks:
            task.cancel()
        await asyncio.gather(*foreign_tasks, return_exceptions=True)


async def test_real_seed_reset_cannot_hide_owned_native_close_failure(fresh_services, monkeypatch):
    close_started, release_close = asyncio.Event(), asyncio.Event()
    close_calls, terminations, pools, receipts = [], [], [], []
    original_seed = initialize.ensure_single_user_rbac_seed_if_needed

    class NativePool:
        async def close(self):
            close_calls.append(self)
            close_started.set()
            await release_close.wait()

        def terminate(self):
            terminations.append(self)

    native = NativePool()

    async def seed():
        pool = app_services().db_pool
        pools.append(pool)
        receipts.append(database._DB_POOL_OWNERSHIP.get())
        pool.pool = native
        pool._loop = asyncio.get_running_loop()
        # The actual seed catches reset errors; the receipt must stay failed.
        await original_seed()

    async def start():
        async with runtime().standalone_profile_runtime():
            pytest.fail("Seed swallowed failed cleanup and published readiness")

    monkeypatch.setattr(initialize, "ensure_single_user_rbac_seed_if_needed", seed)
    monkeypatch.setattr(overrides, "_OVERRIDE_REFRESH_TIMEOUT_SECONDS", 0.02)
    task = asyncio.create_task(start())
    try:
        await asyncio.wait_for(close_started.wait(), timeout=1)
        done, _ = await asyncio.wait((task,), timeout=0.2)
        assert task in done, "Seed-time close must reach bounded owned termination"
        with pytest.raises(TimeoutError) as caught:
            await task
        pool = pools[0]
        assert receipts[0].close_failures[pool] is caught.value
        assert close_calls == [native] and terminations == [native]
        assert pool.pool is native and app_services().db_pool is pool
        assert getattr(pool, "_profile_pipeline_root", None) is None
    finally:
        release_close.set()
        await asyncio.gather(task, return_exceptions=True)
        for pool in pools:
            await pool.close()
            if app_services().db_pool is pool:
                app_services().db_pool = None


def demand(monkeypatch):
    """Trigger the real demand scheduler without waiting for cache expiry."""
    monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
    monkeypatch.setattr(overrides, "_OVERRIDE_RECOVERY_NEXT_RETRY_AT", 0.0)
    with pytest.raises(ByokResolutionError):
        overrides.get_llm_provider_overrides_snapshot()
    return overrides._OVERRIDE_RECOVERY_TASK


@pytest.mark.parametrize("load_fails", [False, True])
async def test_consumed_demand_receipts_release_during_owner_lifetime(fresh_services, monkeypatch, load_fails):
    async with runtime().standalone_profile_runtime() as root:
        owner = overrides._PROVIDER_TASK_OWNERSHIP.get()
        periodic = overrides._OVERRIDE_REFRESH_SERVICE_TASK

        async def rows(repo):
            if load_fails:
                raise RuntimeError("handled load failure")
            return []

        monkeypatch.setattr(overrides.AuthnzLLMProviderOverridesRepo, "list_overrides", rows)
        for _ in range(3):
            task = demand(monkeypatch)
            await task
            # The task's completion callbacks run before this awaiting caller.
            assert task not in owner.tasks
            assert root.ready and owner.tasks == {periodic}
            owner.require_current()
        if load_fails:
            assert overrides._OVERRIDE_RECOVERY_FAILURES == 3
            assert overrides._OVERRIDE_RECOVERY_NEXT_RETRY_AT > 0
    assert periodic.done()


@pytest.mark.parametrize("failure", ["cancel", "escaped"])
async def test_pending_and_unconsumed_failed_receipts_survive(fresh_services, monkeypatch, failure):
    entered, release = asyncio.Event(), asyncio.Event()

    class UnconsumedFailure(BaseException):
        """An escaped task failure must remain observable to the owner."""

    async with runtime().standalone_profile_runtime():
        owner = overrides._PROVIDER_TASK_OWNERSHIP.get()

        async def refresh(**kwargs):
            entered.set()
            await release.wait()
            raise UnconsumedFailure()

        monkeypatch.setattr(overrides, "refresh_llm_provider_overrides", refresh)
        task = demand(monkeypatch)
        await entered.wait()
        assert task in owner.tasks and not task.done()
        if failure == "cancel":
            task.cancel()
            expected = asyncio.CancelledError
        else:
            release.set()
            expected = UnconsumedFailure
        with pytest.raises(expected):
            await task
        assert task in owner.tasks
        if failure == "escaped":
            assert isinstance(task.exception(), UnconsumedFailure)
        owner.require_current()
    assert task.done() and task in owner.tasks
