"""Pool-bound capability publication and actual startup/standalone controls."""

import asyncio
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.core.UserProfiles.pipeline import composition
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers

stage2_storage = helpers.stage2_storage

pytestmark = pytest.mark.unit


@pytest.fixture
def legacy_evaluations_store(tmp_path, monkeypatch):
    """A native v5 store, never opened by a generation-aware store owner."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.migrations_v5_unified_evaluations import (
        migrate_to_unified_evaluations,
    )

    base = tmp_path / "user-stores"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    path = base / "42" / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
    path.parent.mkdir(parents=True)
    assert migrate_to_unified_evaluations(str(path))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""INSERT INTO user_rate_limits
            (user_id, tier, evaluations_per_minute, batch_evaluations_per_minute,
             evaluations_per_day, total_tokens_per_day, burst_size, max_cost_per_day,
             max_cost_per_month, custom_limits, expires_at, notes)
            VALUES ('42', 'premium', 73, 9, 5432, 876543, 19, 31.5, 456.0,
                    '{"retained": true}', '2099-01-01T00:00:00Z', 'existing config')""")
        conn.execute("""INSERT INTO evaluations_unified
            (id, evaluation_id, name, evaluation_type, eval_spec, results, user_id)
            VALUES ('old-eval', 'old-eval', 'stored evaluation', 'geval', '{}', '{"score": 7}', '42')""")
        config = conn.execute("SELECT * FROM user_rate_limits").fetchall()
        data = conn.execute("SELECT * FROM evaluations_unified").fetchall()
        assert not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='user_rate_limit_config_generations'"
        ).fetchall()
    # One known user directory without a store, and one wholly absent user.
    (base / "43").mkdir()
    yield path
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM user_rate_limits").fetchall() == config
        assert conn.execute("SELECT * FROM evaluations_unified").fetchall() == data
        assert conn.execute("SELECT * FROM user_rate_limit_config_generations").fetchall() == [("42", 0, 0)]
    assert list((base / "43").iterdir()) == []
    assert not (base / "44").exists()


def test_actual_cold_app_upgrades_nondefault_evaluations_before_readiness(legacy_evaluations_store):
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.main import app

    with TestClient(app):
        root = app.state.profile_pipeline
        assert root.ready and root._pool is app_services().db_pool
        with closing(sqlite3.connect(legacy_evaluations_store)) as conn:
            assert conn.execute("SELECT * FROM user_rate_limit_config_generations").fetchall() == [("42", 0, 0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["core", "sdk"])
async def test_actual_cold_worker_upgrades_nondefault_evaluations_before_polling(
    fresh_services, legacy_evaluations_store, monkeypatch, entrypoint
):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services import chatbooks_jobs_worker, core_jobs_worker

    roots = []

    class StopPolling(BaseException):
        pass

    class Manager:
        def __init__(self, *args, **kwargs):
            roots.append(composition.require_initialized_profile_pipeline(app_services().db_pool))
            with closing(sqlite3.connect(legacy_evaluations_store)) as conn:
                assert conn.execute("SELECT * FROM user_rate_limit_config_generations").fetchall() == [("42", 0, 0)]

        def acquire_next_job(self, **kwargs):
            raise StopPolling()

        def should_enforce_leases(self):
            return False

    monkeypatch.setattr(core_jobs_worker, "JobManager", Manager)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", Manager)
    with pytest.raises(StopPolling):
        await (core_jobs_worker.main() if entrypoint == "core" else chatbooks_jobs_worker.main())
    assert len(roots) == 1 and not roots[0].ready and not roots[0]._pool._initialized
    assert app_services().db_pool is None


@pytest.mark.asyncio
async def test_auth_owner_returns_canonical_pool_after_rbac_seed():
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.services.startup_auth import init_auth_services

    returned = await init_auth_services()
    assert returned is await get_db_pool()


@pytest.mark.asyncio
async def test_auth_owner_ensures_real_lockout_schema_before_readonly_verification(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
    from tldw_Server_API.app.services.startup_auth import init_auth_services

    ensured = []
    original = AuthnzRateLimitsRepo.ensure_schema

    async def observe(repo):
        await original(repo)
        ensured.append(repo.db_pool)

    monkeypatch.setattr(AuthnzRateLimitsRepo, "ensure_schema", observe)
    for _ in range(2):
        pool = await init_auth_services()
        assert ensured and ensured[-1] is pool
        root = await composition.initialize_profile_pipeline(pool)
        assert root.ready and root._pool is pool


@pytest.mark.asyncio
async def test_auth_owner_reacquire_failure_is_sanitized(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import database, initialize
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
    from tldw_Server_API.app.services import startup_auth

    pool, _ = stage2_storage
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(side_effect=[pool, DatabaseError("private owner failure")]))
    monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", AsyncMock())
    monkeypatch.setattr(initialize, "ensure_single_user_rbac_seed_if_needed", AsyncMock())
    monkeypatch.setattr(startup_auth, "_ensure_pg_extras", AsyncMock())
    with pytest.raises(startup_auth.AuthStartupError, match="^AUTHNZ_DB_POOL_STARTUP_FAILED$"):
        await startup_auth.init_auth_services()


@pytest.mark.asyncio
async def test_verified_root_published_once_same_pool_read_only_accessor(stage2_storage, monkeypatch):
    pool, _ = stage2_storage
    roots = []
    compose = composition.compose_profile_pipeline

    def observe(p):
        root = compose(p)
        assert not root.ready
        assert getattr(p, "_profile_pipeline_root", None) is None
        roots.append(root)
        return root

    monkeypatch.setattr(composition, "compose_profile_pipeline", observe)
    initialize = composition.initialize_profile_pipeline
    first, second = await asyncio.gather(initialize(pool), initialize(pool))
    assert first is second is roots[0]
    monkeypatch.setattr(pool, "acquire", lambda: pytest.fail("Accessor acquired"))
    monkeypatch.setattr(pool, "transaction", lambda: pytest.fail("Accessor opened transaction"))
    assert composition.get_initialized_profile_service(pool) is first.service
    other = SimpleNamespace(_initialized=True, _profile_pipeline_root=first)
    with pytest.raises(composition.ProfileCompositionNotReady):
        composition.get_initialized_profile_service(other)
    await pool.close()
    with pytest.raises(composition.ProfileCompositionNotReady):
        composition.get_initialized_profile_service(pool)
    with pytest.raises(composition.ProfileCompositionNotReady):
        await first.service.apply(None)


@pytest.mark.asyncio
async def test_absent_unready_workers_and_failed_verification_never_publish(stage2_storage, monkeypatch):
    pool, _ = stage2_storage
    with pytest.raises(composition.ProfileCompositionNotReady):
        composition.get_initialized_profile_service(pool)
    monkeypatch.setattr(composition, "workers_ready", lambda: False)
    with pytest.raises(composition.ProfileCompositionNotReady):
        await composition.initialize_profile_pipeline(pool)
    assert getattr(pool, "_profile_pipeline_root", None) is None


@pytest.mark.asyncio
async def test_construction_failure_is_sanitized_without_publication(stage2_storage, monkeypatch):
    pool, _ = stage2_storage

    def fail(_):
        raise ValueError("private construction values")

    monkeypatch.setattr(composition, "compose_profile_pipeline", fail)
    with pytest.raises(composition.ProfileCompositionNotReady, match="^Profile pipeline is not ready$"):
        await composition.initialize_profile_pipeline(pool)
    assert getattr(pool, "_profile_pipeline_root", None) is None


@pytest.mark.asyncio
async def test_standalone_borrower_rejects_revoked_root_without_reverification(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services.standalone_profile_runtime import standalone_profile_runtime

    pool, _ = stage2_storage
    root = await composition.initialize_profile_pipeline(pool)
    composition.invalidate_profile_pipeline(pool)
    monkeypatch.setattr(app_services(), "db_pool", pool)
    with pytest.raises(composition.ProfileCompositionNotReady):
        async with standalone_profile_runtime():
            pytest.fail("Borrower repaired a revoked owner")
    assert not root.ready and pool._initialized


@pytest.mark.asyncio
async def test_chatbooks_real_restore_rolls_back_and_cancellation_stays_cancellation(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
    from tldw_Server_API.app.core.Chatbooks.exceptions import ValidationError
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
    from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway

    pool, (_, target, _, _) = stage2_storage
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    root = await composition.initialize_profile_pipeline(pool)
    before = await ProfileVersionGateway(pool).read(target)
    service = SimpleNamespace(user_id_int=target)
    upsert = UserProfileOverridesRepo.upsert_override_on_connection
    writes = []

    async def fail_after_write(repo, conn, **values):
        await upsert(repo, conn, **values)
        writes.append((values["user_id"], values["key"]))
        raise RuntimeError("injected failure after restoring an override")

    # Upstream intentionally ignores archive profile email. Fault the real settings writer instead.
    with monkeypatch.context() as fault:
        fault.setattr(UserProfileOverridesRepo, "upsert_override_on_connection", fail_after_write)
        with pytest.raises(
            ValidationError, match="^Destination rejected one or more account profile/settings values$"
        ):
            await ChatbookService._restore_account_state_payloads(
                service,
                {
                    "account_profile": {"profile": {"identity.email": "private-invalid"}},
                    "account_settings": {"overrides": {"preferences.ui.theme": "private-theme"}},
                },
            )
    assert writes == [(target, "preferences.ui.theme")]
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
    assert await ProfileVersionGateway(pool).read(target) == before
    monkeypatch.setattr(root.service, "apply", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await ChatbookService._restore_account_state_payloads(
            service, {"account_settings": {"overrides": {"preferences.ui.theme": "paper"}}}
        )


@pytest.mark.asyncio
async def test_api_startup_retains_same_verified_root_and_shutdown_invalidates(stage2_storage, monkeypatch):
    from tldw_Server_API.app.services import startup_auth_runtime as runtime
    from tldw_Server_API.app.services.shutdown_auth_db_pool import shutdown_auth_db_pool

    pool, _ = stage2_storage
    monkeypatch.setattr(runtime, "_init_auth_services", AsyncMock(return_value=pool))
    monkeypatch.setattr(runtime, "_init_resource_governor", AsyncMock())
    monkeypatch.setattr(runtime, "_warn_if_plan_limits_unenforced", AsyncMock())
    monkeypatch.setattr(runtime, "_warn_if_llm_quotas_defeated", lambda: None)
    monkeypatch.setattr(runtime, "_validate_auth_rg_startup_guards", lambda _: None)
    monkeypatch.setattr(runtime, "_get_session_manager", AsyncMock())
    monkeypatch.setattr(
        runtime,
        "_get_security_alert_dispatcher",
        lambda: SimpleNamespace(enabled=False, validate_configuration=lambda: None),
    )
    app = FastAPI()
    await runtime.initialize_auth_runtime_services(app=app, logger=logger, startup_guard_exceptions=(RuntimeError,))
    root = app.state.profile_pipeline
    assert root.ready and root._pool is pool
    await shutdown_auth_db_pool(db_pool=pool, in_pytest_for_db_pool_shutdown=True, guard_exceptions=(RuntimeError,))
    assert pool._initialized and not root.ready
    with pytest.raises(composition.ProfileCompositionNotReady):
        composition.get_initialized_profile_service(pool)
    await runtime.initialize_auth_runtime_services(app=app, logger=logger, startup_guard_exceptions=(RuntimeError,))
    assert app.state.profile_pipeline is root and root.ready


@pytest.mark.asyncio
async def test_api_startup_pipeline_failure_is_fatal_not_optional(stage2_storage, monkeypatch):
    from tldw_Server_API.app.services import startup_auth_runtime as runtime

    pool, _ = stage2_storage
    monkeypatch.setattr(runtime, "_init_auth_services", AsyncMock(return_value=pool))
    monkeypatch.setattr(composition, "workers_ready", lambda: False)
    app = FastAPI()
    with pytest.raises(runtime.AuthStartupError, match="PROFILE_PIPELINE_STARTUP_FAILED"):
        await runtime.initialize_auth_runtime_services(app=app, logger=logger, startup_guard_exceptions=(RuntimeError,))
    assert not hasattr(app.state, "profile_pipeline")


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["core", "sdk"])
@pytest.mark.parametrize("failure", [False, True])
async def test_standalone_workers_verify_before_polling(stage2_storage, monkeypatch, entrypoint, failure):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services import core_jobs_worker

    pool, _ = stage2_storage
    monkeypatch.setattr(app_services(), "db_pool", pool)
    root = await composition.initialize_profile_pipeline(pool)
    if failure:
        monkeypatch.setattr(composition, "workers_ready", lambda: False)
    polled = []
    stop = asyncio.Event()

    class Manager:
        def __init__(self, *args, **kwargs):
            pass

        def acquire_next_job(self, **kwargs):
            stop.set()
            polled.append(composition.get_initialized_profile_service(pool))

    async def run_sdk(self, **kwargs):
        polled.append(composition.get_initialized_profile_service(pool))

    monkeypatch.setattr(core_jobs_worker, "JobManager", Manager)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", Manager)
    monkeypatch.setattr(jobs_worker.WorkerSDK, "run", run_sdk)
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0")
    call = (
        core_jobs_worker.run_chatbooks_core_jobs_worker(stop)
        if entrypoint == "core"
        else jobs_worker._run_chatbooks_jobs_worker()
    )
    if failure:
        with pytest.raises(composition.ProfileCompositionNotReady):
            await call
        assert not polled
    else:
        await call
        assert polled == [root.service]


def test_actual_api_owner_publishes_verified_same_pool(auth_headers):
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        root = app.state.profile_pipeline
        assert root.ready
        assert root._pool is app.state.services.db_pool is app_services().db_pool
        assert composition.get_initialized_profile_service(root._pool) is root.service
        response = client.patch(
            "/api/v2/users/me/profile",
            headers=auth_headers,
            json={"updates": [{"key": "preferences.ui.theme", "value": "paper"}]},
        )
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_readiness_rejects_missing_or_mismatched_capability_without_body_drift(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.services.readiness_service import collect_readiness_snapshot

    pool, _ = stage2_storage
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    app = FastAPI()
    missing = await collect_readiness_snapshot(app)
    assert not missing.ready and missing.reason == "dependency_check_failed"
    root = await composition.initialize_profile_pipeline(pool)
    app.state.profile_pipeline = root
    ready = await collect_readiness_snapshot(app)
    assert ready.ready and "profile_pipeline" not in ready.details
    app.state.profile_pipeline = object()
    assert not (await collect_readiness_snapshot(app)).ready
