"""Coordinator-only real PostgreSQL standalone ownership qualification.

Write/compile-only for the source implementer. Execute serially with the
official test_db_pool fixture and require-PG/no-Docker review namespace.
No database provisioning or fixture-drain replacement lives in this module.
"""

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.UserProfiles.pipeline import composition
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services.standalone_profile_runtime import standalone_profile_runtime
from tldw_Server_API.tests._plugins.app_services_fixtures import fresh_app_services

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.asyncio]


async def test_real_pg_cold_nested_borrow_and_live_loop_owned_cleanup(test_db_pool, monkeypatch):
    outer = app_services()
    monkeypatch.setattr(outer, "db_pool", test_db_pool)
    async with fresh_app_services() as services:
        async with standalone_profile_runtime() as root:
            owned = services.db_pool
            task = overrides._OVERRIDE_REFRESH_SERVICE_TASK
            native = owned.pool
            assert owned is not test_db_pool and native is not None
            assert owned._loop is asyncio.get_running_loop()
            assert root._pool is owned and composition.require_initialized_profile_pipeline(owned) is root
            assert task is not None and task.get_loop() is asyncio.get_running_loop() and not task.done()
            async with standalone_profile_runtime() as borrowed:
                assert borrowed is root
            assert owned.pool is native and owned._initialized and not task.done()
            assert await owned.fetchval("SELECT 1") == 1
        assert task.done() and not root.ready and not owned._initialized and owned.pool is None
        assert services.db_pool is None
    assert app_services() is outer and outer.db_pool is test_db_pool and test_db_pool._initialized
    assert await test_db_pool.fetchval("SELECT 1") == 1


async def test_real_pg_partial_start_after_provider_keeps_fixture_owner(test_db_pool, monkeypatch):
    outer = app_services()
    monkeypatch.setattr(outer, "db_pool", test_db_pool)
    pools, tasks = [], []
    initialize = database.DatabasePool.initialize

    async def observe(pool):
        pools.append(pool)
        await initialize(pool)

    async def fail_readiness(root):
        tasks.append(overrides._OVERRIDE_REFRESH_SERVICE_TASK)
        raise composition.ProfileCompositionNotReady()

    async with fresh_app_services() as services:
        with monkeypatch.context() as patch:
            patch.setattr(database.DatabasePool, "initialize", observe)
            patch.setattr(composition.ProfilePipelineComposition, "verify_ready", fail_readiness)
            with pytest.raises(RuntimeError, match="PROFILE_PIPELINE_STARTUP_FAILED"):
                async with standalone_profile_runtime():
                    pytest.fail("Partially started owner published readiness")
        assert pools and all(pool is not test_db_pool and not pool._initialized and pool.pool is None for pool in pools)
        assert tasks and all(task is not None and task.done() for task in tasks)
        assert services.db_pool is None
    assert app_services() is outer and outer.db_pool is test_db_pool and test_db_pool._initialized
    assert await test_db_pool.fetchval("SELECT 1") == 1


async def test_real_pg_foreign_loop_borrow_fails_without_recreation(test_db_pool, monkeypatch):
    outer = app_services()
    monkeypatch.setattr(outer, "db_pool", test_db_pool)
    async with fresh_app_services():
        async with standalone_profile_runtime() as root:
            pool, native = root._pool, root._pool.pool
            task = overrides._OVERRIDE_REFRESH_SERVICE_TASK

            async def forbidden():
                pytest.fail("Foreign-loop borrower invoked getter self-heal")

            async def borrow_on_another_loop():
                with pytest.raises(composition.ProfileCompositionNotReady):
                    async with standalone_profile_runtime():
                        pytest.fail("Foreign-loop pool was adopted")

            with monkeypatch.context() as patch:
                patch.setattr(database, "get_db_pool", forbidden)
                await asyncio.to_thread(lambda: asyncio.run(borrow_on_another_loop()))
            assert app_services().db_pool is pool and pool.pool is native and pool._initialized
            assert task is overrides._OVERRIDE_REFRESH_SERVICE_TASK and not task.done()
            assert composition.require_initialized_profile_pipeline(pool) is root
    assert outer.db_pool is test_db_pool and await test_db_pool.fetchval("SELECT 1") == 1
