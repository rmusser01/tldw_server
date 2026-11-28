"""Transaction-owning service behavior over real managed SQLite storage."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseLockError
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.transaction_policy import AuthnzTransactionPolicy
from tldw_Server_API.app.core.exceptions import RollbackSignal
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    InvalidateStorageQuotaCache,
    LockoutConfiguration,
    ProfileCommandResult,
    ProfileUpdateCommand,
    SetEvaluationLimits,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.effects import ProfileEffectDispatcher
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode, ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import MutationExecutorRegistry, ProfileExecutionError
from tldw_Server_API.app.core.UserProfiles.pipeline.planner import ProfileUpdatePlanner
from tldw_Server_API.app.core.UserProfiles.transaction_gateway import ProfileTransactionGateway
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile._stage2_adapter_helpers import stub_profile_audit_sink

TIME = helpers.TIME
stage2_storage = helpers.stage2_storage
pytestmark = pytest.mark.unit


def command(ids, updates=(("preferences.ui.theme", "paper"),), **kwargs):
    return ProfileUpdateCommand(
        actor_user_id=ids[0],
        target_user_id=ids[1],
        roles=("platform_admin", "org_admin", "team_admin", "user"),
        updates=updates,
        **kwargs,
    )


def service(pool, **kwargs):
    defaults = {
        "transactions": ProfileTransactionGateway(pool),
        "versions": ProfileVersionGateway(pool),
        "planner": ProfileUpdatePlanner(
            catalog=load_user_profile_catalog().entries, memberships=AuthnzOrgsTeamsRepo(pool)
        ),
        "executors": MutationExecutorRegistry.for_pool(pool),
        "effects": ProfileEffectDispatcher(handlers=((InvalidateStorageQuotaCache, AsyncMock()),)),
        "clock": lambda: TIME,
        "lockout": LockoutConfiguration(lockout_threshold=8, lockout_duration_minutes=19),
        "retry_after_seconds": 1,
    }
    defaults.update(kwargs)
    return ProfileCommandService(**defaults)


def test_busy_result_preserves_central_retry_86401():
    result = ProfileCommandResult(
        outcome=ProfileOutcome.DATABASE_BUSY, failure_code=ProfileFailureCode.DATABASE_BUSY, retry_after_seconds=86401
    )
    assert result.retry_after_seconds == 86401


@pytest.mark.asyncio
async def test_stale_precedes_rejection_and_opens_no_transaction(stage2_storage):
    pool, ids = stage2_storage
    transactions, planner = AsyncMock(), AsyncMock()
    before = await ProfileVersionGateway(pool).read(ids[1])
    result = await service(pool, transactions=transactions, planner=planner).apply(
        command(ids, (("private.unknown", "secret"),), expected_version=before - timedelta(microseconds=1))
    )
    assert result.outcome is ProfileOutcome.VERSION_CONFLICT
    assert result.profile_version == before
    assert planner.plan.await_count == transactions.run.await_count == 0


@pytest.mark.asyncio
async def test_rejected_plan_does_not_open_write_transaction(stage2_storage):
    pool, ids = stage2_storage
    transactions = AsyncMock()
    events = []
    result = await service(pool, transactions=transactions, observe=lambda n, labels: events.append((n, labels))).apply(
        command(ids, (("private.unknown", "secret"),))
    )
    assert result.outcome is ProfileOutcome.PLAN_REJECTED
    assert result.applied_keys == ()
    assert transactions.run.await_count == 0
    assert events == [("profile_planner_rejection_total", {"code": "profile_update_unknown_key"})]


@pytest.mark.asyncio
async def test_dry_run_reads_version_after_planning_only_without_expected(stage2_storage):
    pool, ids = stage2_storage
    order = []
    versions = ProfileVersionGateway(pool)
    original_read = versions.read
    planner = service(pool)._planner
    original_plan = planner.plan

    async def read(user_id):
        order.append("read")
        return await original_read(user_id)

    async def plan(*args, **kwargs):
        order.append("plan")
        return await original_plan(*args, **kwargs)

    versions.read, planner.plan = read, plan
    transactions = AsyncMock()
    subject = service(pool, versions=versions, planner=planner, transactions=transactions)
    result = await subject.apply(command(ids, dry_run=True))
    assert order == ["plan", "read"]
    assert result.outcome is ProfileOutcome.DRY_RUN_ACCEPTED
    assert result.accepted_keys == ("preferences.ui.theme",) and result.applied_keys == ()
    order.clear()
    await subject.apply(command(ids, dry_run=True, expected_version=result.profile_version))
    assert order == ["read", "plan"]
    assert transactions.run.await_count == 0


@pytest.mark.asyncio
async def test_apply_one_clock_exact_late_touch_and_postcommit_only(stage2_storage, monkeypatch):
    pool, ids = stage2_storage
    versions = ProfileVersionGateway(pool)
    future = TIME + timedelta(days=2)
    repo = UserProfileOverridesRepo(pool)
    async with pool.transaction() as conn:
        await repo.upsert_override_on_connection(
            conn, user_id=ids[1], key="preferences.ui.theme", value="old", updated_by=ids[0], operation_time=future
        )
    touches, clocks, events = [], [], []
    registry = MutationExecutorRegistry.for_pool(pool)
    original_touch = registry.execute_touch

    async def touch(conn, marker, value, **kwargs):
        touches.append(value)
        await original_touch(conn, marker, value, **kwargs)

    async def invalidate(effect):
        # A new reader sees committed results, not merely in-transaction DML.
        events.append(await versions.read(effect.user_id))

    registry.execute_touch = touch
    monkeypatch.setattr(VersionedUserWriteGateway, "final_touch", AsyncMock(side_effect=AssertionError("early touch")))
    subject = service(
        pool,
        executors=registry,
        clock=lambda: clocks.append(TIME) or TIME,
        effects=ProfileEffectDispatcher(handlers=((InvalidateStorageQuotaCache, invalidate),)),
    )
    result = await subject.apply(command(ids, (("preferences.ui.theme", None), ("identity.is_locked", True))))
    expected = future + timedelta(microseconds=1)
    assert result.outcome is ProfileOutcome.SUCCESS
    assert touches == [expected] and clocks == [TIME]
    assert result.profile_version == expected and events == [expected]
    assert result.applied_keys == ("preferences.ui.theme", "identity.is_locked")
    row = await pool.fetchone("SELECT locked_until FROM account_lockouts")
    assert row["locked_until"] == (TIME + timedelta(minutes=19)).isoformat()


@pytest.mark.asyncio
async def test_empty_preserves_version_and_noop_nonempty_advances(stage2_storage):
    pool, ids = stage2_storage
    before = await ProfileVersionGateway(pool).read(ids[1])
    assert (await service(pool).apply(command(ids, ()))).profile_version == before
    one = await service(pool).apply(command(ids))
    two = await service(pool).apply(command(ids))
    assert two.profile_version == one.profile_version + timedelta(microseconds=1)


@pytest.mark.asyncio
async def test_known_body_failure_rollback_exits_before_mapping(stage2_storage):
    pool, ids = stage2_storage
    original = pool.transaction
    exited = []

    @asynccontextmanager
    async def transaction(**kwargs):
        try:
            async with original(**kwargs) as conn:
                yield conn
        except RollbackSignal:
            exited.append("rolled_back")
            raise

    pool.transaction = transaction
    registry = MutationExecutorRegistry.for_pool(pool)
    execute = registry.execute_non_touch

    async def fail(conn, plan, **kwargs):
        await execute(conn, plan, **kwargs)
        raise ProfileExecutionError(ProfileFailureCode.CONCURRENCY_CONFLICT)

    registry.execute_non_touch = fail
    events = []
    result = await service(pool, executors=registry, observe=lambda n, labels: events.append((n, labels))).apply(
        command(ids)
    )
    assert exited == ["rolled_back"]
    assert result.outcome is ProfileOutcome.CONCURRENCY_CONFLICT and result.applied_keys == ()
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
    assert ("profile_rollback_total", {"code": "profile_update_concurrency_conflict"}) in events


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_version", [False, True])
@pytest.mark.parametrize("fault", ["postgres_busy", "sqlite_busy", "sqlite_locked", "cancel", "control"])
async def test_early_membership_lock_failure_preserves_mapping_and_rollback(
    stage2_storage, monkeypatch, caplog, expected_version, fault
):
    import sqlite3
    import traceback

    import aiosqlite
    import asyncpg
    from fastapi import HTTPException, Request
    from loguru import logger

    from tldw_Server_API.app.api.v1.endpoints.admin import admin_profiles
    from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileUpdateRequest
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.UserProfiles.pipeline.composition import initialize_profile_pipeline
    from tldw_Server_API.app.services import admin_profiles_service as admin

    class OwnerControl(BaseException):
        """A non-cancellation control signal must also cross rollback unchanged."""

    pool, ids = stage2_storage
    actor, target, org, _ = ids
    assert actor < target
    before = await ProfileVersionGateway(pool).read(target)
    monkeypatch.setenv("AUTHNZ_SQLITE_LOCK_RETRY_AFTER_SECONDS", "86401")
    root = await initialize_profile_pipeline(pool)
    subject = root.service
    private = "nb1-identity@example.test /private/nb1-store.db credential-NB1-private"
    if fault == "postgres_busy":
        error = asyncpg.LockNotAvailableError(private)
    elif fault.startswith("sqlite_"):
        error = sqlite3.OperationalError(private)
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY if fault == "sqlite_busy" else sqlite3.SQLITE_LOCKED
    else:
        error = asyncio.CancelledError(private) if fault == "cancel" else OwnerControl(private)
    late, hits, lifecycle, results, observations, logs = [], [], [], [], [], []
    subject._observe = lambda name, labels: observations.append((name, labels))
    for owner, name in (
        (subject._versions, "read_in_transaction"),
        (subject._executors, "prepare_memberships"),
        (subject._executors, "execute_non_touch"),
        (subject._executors, "execute_touch"),
        (subject._effects, "run_required"),
        (subject._effects, "run_best_effort"),
    ):

        async def forbidden(*args, _boundary=name, **kwargs):
            late.append(_boundary)
            pytest.fail("Continued after failed early membership lock")

        monkeypatch.setattr(owner, name, forbidden)

    original_apply = subject.apply

    async def applying(cmd):
        result = await original_apply(cmd)
        results.append(result)
        return result

    monkeypatch.setattr(subject, "apply", applying)
    monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=AuthnzUsersRepo(pool)))
    monkeypatch.setattr(admin.admin_scope_service, "enforce_admin_user_scope", AsyncMock())
    audit = AsyncMock()
    audit_factory = stub_profile_audit_sink(monkeypatch, audit)
    request = Request({"type": "http", "method": "PATCH", "path": f"/api/v1/admin/users/{target}/profile", "headers": []})
    payload = UserProfileUpdateRequest(
        updates=[
            {"key": "preferences.ui.theme", "value": private},
            {"key": "memberships.orgs.role", "value": {"org_id": org, "role": "admin"}},
        ],
        profile_version=before if expected_version else None,
    )
    principal = AuthPrincipal(kind="user", user_id=actor, roles=["admin", "user"], active_org_id=org)
    execute = aiosqlite.Connection._execute

    async def native_execute(conn, fn, *args, **kwargs):
        if fn.__name__ in {"rollback", "commit", "close"}:
            lifecycle.append(fn.__name__)
        if args and args[0] == "SELECT id, is_active, is_superuser, role FROM main.users WHERE id = ?":
            assert args[1] == (actor,)
            hits.append(actor)
            raise error
        return await execute(conn, fn, *args, **kwargs)

    def capture(message):
        record = message.record
        logs.append(str(message) + repr(record["extra"]))
        if record["exception"] is not None:
            logs.extend(traceback.format_exception(record["exception"].value))

    sink = logger.add(capture, diagnose=False)
    try:
        with monkeypatch.context() as native:
            native.setattr(aiosqlite.Connection, "_execute", native_execute)
            if isinstance(error, Exception):
                with pytest.raises(HTTPException) as caught:
                    await admin_profiles.admin_update_user_profile(target, payload, request, principal)
                assert caught.value.status_code == 503
                assert caught.value.detail == "Authentication database is busy. Please retry shortly."
                assert caught.value.headers == {"Retry-After": "86401"}
                assert len(results) == 1
                result = results[0]
                assert result.outcome is ProfileOutcome.DATABASE_BUSY
                assert result.failure_code is ProfileFailureCode.DATABASE_BUSY
                assert result.applied_keys == () and result.retry_after_seconds == 86401
                assert observations == [
                    ("profile_rollback_total", {"code": "database_busy"}),
                    ("profile_database_busy_total", {"phase": "body"}),
                    ("profile_transaction_failure_total", {"phase": "body", "code": "database_busy"}),
                ]
            else:
                with pytest.raises(type(error)) as caught:
                    await admin_profiles.admin_update_user_profile(target, payload, request, principal)
                assert caught.value is error
                assert results == observations == []
    finally:
        logger.remove(sink)
    assert hits == [actor] and late == []
    assert lifecycle.count("rollback") == 1 and "commit" not in lifecycle and "close" in lifecycle
    audit_factory.assert_not_awaited()
    audit.assert_not_awaited()
    exposed = repr(results) + repr(observations) + "".join(logs) + caplog.text
    if isinstance(error, Exception):
        exposed += str((caught.value.detail, caught.value.headers))
    assert all(value not in exposed for value in ("nb1-identity", "/private/nb1-store.db", "credential-NB1-private"))
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
    assert (await AuthnzOrgsTeamsRepo(pool).get_org_member(org, target))["role"] == "member"
    assert await ProfileVersionGateway(pool).read(target) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["entry", "commit"])
async def test_database_busy_preserves_central_retry_and_phase(stage2_storage, phase):
    pool, ids = stage2_storage
    original = pool.transaction
    events = []

    @asynccontextmanager
    async def transaction(**kwargs):
        if phase == "entry":
            raise DatabaseLockError()
        async with original(**kwargs) as conn:
            yield conn
            raise DatabaseLockError()

    pool.transaction = transaction
    policy = AuthnzTransactionPolicy(sqlite_lock_max_retries=0, busy_retry_after_seconds=86401)
    result = await service(
        pool,
        transactions=ProfileTransactionGateway(pool, policy=policy),
        retry_after_seconds=86401,
        observe=lambda n, labels: events.append((n, labels)),
    ).apply(command(ids))
    assert result.outcome is ProfileOutcome.DATABASE_BUSY and result.retry_after_seconds == 86401
    assert ("profile_database_busy_total", {"phase": phase}) in events
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
async def test_commit_failure_has_no_applied_keys_or_invalidation(stage2_storage):
    pool, ids = stage2_storage
    original = pool.transaction
    invalidation, events = AsyncMock(), []

    @asynccontextmanager
    async def transaction(**kwargs):
        async with original(**kwargs) as conn:
            yield conn
            raise RuntimeError("secret /private/database")

    pool.transaction = transaction
    result = await service(
        pool,
        effects=ProfileEffectDispatcher(handlers=((InvalidateStorageQuotaCache, invalidation),)),
        observe=lambda n, labels: events.append((n, labels)),
    ).apply(command(ids, (("limits.storage_quota_mb", 23),)))
    assert result.outcome is ProfileOutcome.EXECUTION_FAILED and result.applied_keys == ()
    assert invalidation.await_count == 0
    assert ("profile_commit_failure_total", {"code": "profile_update_execution_failed"}) in events
    assert "secret" not in repr(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary", ["plan", "lock_users", "prepare", "read", "execute", "touch", "required", "commit", "postcommit"]
)
async def test_cancellation_propagates_and_rolls_back_uncommitted_work(stage2_storage, boundary):
    pool, ids = stage2_storage
    subject = service(pool)
    cancelled = AsyncMock(side_effect=asyncio.CancelledError)
    if boundary == "plan":
        subject._planner.plan = cancelled
    elif boundary == "lock_users":
        subject._executors.lock_membership_users = cancelled
    elif boundary == "prepare":
        subject._executors.prepare_memberships = cancelled
    elif boundary == "read":
        subject._versions.read_in_transaction = cancelled
    elif boundary == "execute":
        subject._executors.execute_non_touch = cancelled
    elif boundary == "touch":
        subject._executors.execute_touch = cancelled
    elif boundary == "required":
        subject._effects.run_required = cancelled
    elif boundary == "postcommit":
        subject._effects.run_best_effort = cancelled
    else:
        original = pool.transaction

        @asynccontextmanager
        async def transaction(**kwargs):
            async with original(**kwargs) as conn:
                yield conn
                raise asyncio.CancelledError

        pool.transaction = transaction
    with pytest.raises(asyncio.CancelledError):
        await subject.apply(command(ids))
    rows = await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1])
    assert len(rows) == (1 if boundary == "postcommit" else 0)


@pytest.mark.asyncio
async def test_missing_handler_fails_before_write_transaction(stage2_storage):
    from tldw_Server_API.app.core.UserProfiles.pipeline.effects import EffectRegistryConfigurationError

    pool, ids = stage2_storage
    transactions = AsyncMock()
    with pytest.raises(EffectRegistryConfigurationError):
        await service(pool, transactions=transactions, effects=ProfileEffectDispatcher(handlers=())).apply(
            command(ids, (("limits.storage_quota_mb", 25),))
        )
    assert transactions.run.await_count == 0


@pytest.mark.asyncio
async def test_required_failure_rolls_back_and_counts_bounded_code(stage2_storage):
    from dataclasses import replace

    from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import EvaluationLimitChange

    pool, ids = stage2_storage
    subject = service(pool)
    original = subject._planner.plan

    async def plan(*args, **kwargs):
        planned = await original(*args, **kwargs)
        return replace(
            planned,
            effects=(
                SetEvaluationLimits(user_id=ids[1], changes=(EvaluationLimitChange(field="burst_size", value=2),)),
                InvalidateStorageQuotaCache(user_id=ids[1]),
            ),
        )

    events, best = [], AsyncMock()
    subject._planner.plan = plan
    subject._observe = lambda n, labels: events.append((n, labels))
    subject._effects = ProfileEffectDispatcher(
        handlers=(
            (SetEvaluationLimits, AsyncMock(return_value=False)),
            (InvalidateStorageQuotaCache, best),
        )
    )
    result = await subject.apply(command(ids))
    assert result.outcome is ProfileOutcome.REQUIRED_EFFECT_FAILED and result.applied_keys == ()
    assert best.await_count == 0
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
    assert ("profile_required_effect_failure_total", {"effect": "set_evaluation_limits"}) in events


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["entry", "commit"])
async def test_gateway_concurrency_conflict_is_distinct_and_never_retried(stage2_storage, phase):
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseConcurrencyConflict

    pool, ids = stage2_storage
    original = pool.transaction
    entries, events = [], []

    @asynccontextmanager
    async def transaction(**kwargs):
        entries.append(True)
        if phase == "entry":
            raise DatabaseConcurrencyConflict()
        try:
            async with original(**kwargs) as conn:
                yield conn
                raise RollbackSignal()
        except RollbackSignal:
            # Simulate the gateway-facing translated exit error after real rollback.
            raise DatabaseConcurrencyConflict() from None

    pool.transaction = transaction
    result = await service(pool, observe=lambda n, labels: events.append((n, labels))).apply(command(ids))
    assert result.outcome is ProfileOutcome.CONCURRENCY_CONFLICT and result.applied_keys == ()
    assert entries == [True]
    assert ("profile_concurrency_conflict_total", {"phase": phase}) in events
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
async def test_failure_logs_metrics_and_result_do_not_expose_submitted_or_backend_data(stage2_storage):
    from loguru import logger

    pool, ids = stage2_storage
    secret = "private-marker@example.com /private/profile.db token-VERY-PRIVATE"
    subject = service(pool)
    subject._executors.execute_non_touch = AsyncMock(side_effect=RuntimeError(secret))
    events, logs = [], []
    subject._observe = lambda name, labels: events.append((name, labels))
    sink = logger.add(lambda message: logs.append(str(message)))
    try:
        result = await subject.apply(command(ids, (("identity.email", "private-marker@example.com"),)))
    finally:
        logger.remove(sink)
    assert result.outcome is ProfileOutcome.EXECUTION_FAILED
    exposed = repr(result) + repr(events) + "".join(logs)
    assert all(value not in exposed for value in ("private-marker", "/private/profile.db", "token-VERY-PRIVATE"))
    assert {value for _, labels in events for value in labels.values()} <= {"body", "profile_update_execution_failed"}


@pytest.mark.asyncio
async def test_profile_limit_override_and_null_delete_never_invoke_evaluations_or_storage_column(stage2_storage):
    pool, ids = stage2_storage
    evaluation_handler, invalidate = AsyncMock(return_value=True), AsyncMock()
    subject = service(
        pool,
        effects=ProfileEffectDispatcher(
            handlers=(
                (SetEvaluationLimits, evaluation_handler),
                (InvalidateStorageQuotaCache, invalidate),
            )
        ),
    )
    before = await pool.fetchone("SELECT storage_quota_mb FROM users WHERE id=?", (ids[1],))
    for value in (23, None):
        result = await subject.apply(command(ids, (("limits.storage_quota_mb", value),)))
        assert result.outcome is ProfileOutcome.SUCCESS
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
    assert await pool.fetchone("SELECT storage_quota_mb FROM users WHERE id=?", (ids[1],)) == before
    assert evaluation_handler.await_count == 0 and invalidate.await_count == 2


@pytest.mark.asyncio
async def test_request_order_duplicates_and_deleted_inherited_floor_at_service_boundary(stage2_storage, monkeypatch):
    import sqlite3
    from dataclasses import replace

    from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo

    pool, ids = stage2_storage
    future = TIME + timedelta(days=3)
    await TeamProfileOverridesRepo(pool).ensure_tables()
    await TeamProfileOverridesRepo(pool).upsert_override(
        team_id=ids[3], key="preferences.ui.theme", value="dark", updated_by=ids[0]
    )
    # Future inherited timestamps are a supported candidate, not a new clock.
    with sqlite3.connect(pool._sqlite_fs_path) as conn:
        conn.execute("UPDATE team_config_overrides SET updated_at=?", (future.isoformat(),))
    subject = service(pool)
    order = []
    registry = subject._executors
    for kind, original in tuple(registry._handlers.items()):
        if kind.__name__ == "TouchUserVersionMutation":
            continue

        async def handler(conn, mutation, _original=original, **kwargs):
            order.append(mutation.key)
            assert kwargs["operation_time"] == TIME
            return await _original(conn, mutation, **kwargs)

        monkeypatch.setitem(registry._handlers, kind, handler)
    updates = (
        ("preferences.ui.theme", "first"),
        ("memberships.teams.member", {"team_id": ids[3], "action": "remove"}),
        ("preferences.ui.theme", "second"),
    )
    result = await subject.apply(replace(command(ids, updates), roles=("user", "org_admin", "team_admin")))
    assert result.outcome is ProfileOutcome.SUCCESS
    assert order == [key for key, _ in updates] and result.applied_keys == tuple(order)
    assert result.profile_version == future + timedelta(microseconds=1)
    rows = await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1])
    assert rows[0]["value"] == "second"


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", ["adjacent", "override-only", "retained"])
async def test_service_exact_transient_inherited_floor_one_clock_one_touch(stage2_storage, sequence):
    import sqlite3
    from dataclasses import replace

    from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo

    pool, ids = stage2_storage
    team = await AuthnzOrgsTeamsRepo(pool).create_team(org_id=ids[2], name="unjoined-future-team")
    team_id = int(team["id"])
    future = TIME + timedelta(days=3)
    await TeamProfileOverridesRepo(pool).upsert_override(
        team_id=team_id, key="preferences.ui.theme", value="dark", updated_by=ids[0]
    )
    with sqlite3.connect(pool._sqlite_fs_path) as conn:
        conn.execute("UPDATE team_config_overrides SET updated_at=? WHERE team_id=?", (future.isoformat(), team_id))
    updates = [("memberships.teams.member", {"team_id": team_id, "action": "add"})]
    if sequence == "override-only":
        updates.extend((("preferences.ui.theme", "paper"), ("preferences.ui.theme", None)))
    if sequence != "retained":
        updates.append(("memberships.teams.member", {"team_id": team_id, "action": "remove"}))
    clocks, touches = [], []
    subject = service(pool, clock=lambda: clocks.append(TIME) or TIME)
    original_touch = subject._executors.execute_touch

    async def touch(conn, marker, value, **kwargs):
        touches.append(value)
        return await original_touch(conn, marker, value, **kwargs)

    subject._executors.execute_touch = touch
    assert await ProfileVersionGateway(pool).read(ids[1]) < TIME
    result = await subject.apply(replace(command(ids, tuple(updates)), roles=("user", "org_admin", "team_admin")))
    expected = future + timedelta(microseconds=1)
    assert result.outcome is ProfileOutcome.SUCCESS
    assert result.applied_keys == tuple(key for key, _ in updates)
    assert clocks == [TIME]
    assert any(
        row["team_id"] == team_id for row in await AuthnzOrgsTeamsRepo(pool).list_memberships_for_user(ids[1])
    ) == (sequence == "retained")
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
    assert touches == [expected]
    assert result.profile_version == expected
    assert await ProfileVersionGateway(pool).read(ids[1]) == expected
