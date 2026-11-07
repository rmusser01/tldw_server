"""The admin lock write joins the typed command-owned PostgreSQL transaction."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import pytest

from tldw_Server_API.app.core.AuthNZ.rate_limiter import RateLimiter
from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import initialize_profile_pipeline
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileCommandResult, ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode, ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import MutationExecutorRegistry
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.postgres


async def _seed_user(pool) -> tuple[int, str]:
    username = f"lock-{uuid.uuid4().hex[:8]}"
    user_id = await ensure_test_user(pool, username, f"{username}@example.test", role="admin")
    return user_id, username


async def _apply_lock(service: ProfileCommandService, user_id: int, *, locked: bool) -> ProfileCommandResult:
    return await service.apply(
        ProfileUpdateCommand(
            actor_user_id=user_id,
            target_user_id=user_id,
            updates=(("identity.is_locked", locked),),
            roles=("admin",),
            dry_run=False,
        ),
    )


@pytest.mark.asyncio
async def test_lock_commits_with_the_request_and_rolls_back_with_it(
    test_db_pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    limiter = RateLimiter(db_pool=test_db_pool)
    await limiter.initialize()
    user_id, username = await _seed_user(test_db_pool)
    root = await initialize_profile_pipeline(test_db_pool)
    versions = ProfileVersionGateway(test_db_pool)
    before = await versions.read(user_id)
    transaction = test_db_pool.transaction
    write_lock = AuthnzRateLimitsRepo.set_profile_account_lock
    execute_touch = MutationExecutorRegistry.execute_touch
    request_connections, lock_connections, touch_connections = [], [], []
    locked_before_failure = []
    fail_after_lock = True
    marker = "private failure after the real lock write"

    @asynccontextmanager
    async def observe_transaction(*, acquire_timeout_seconds=None):
        async with transaction(acquire_timeout_seconds=acquire_timeout_seconds) as conn:
            request_connections.append(conn)
            yield conn

    async def observe_lock(repo, conn, **kwargs):
        await write_lock(repo, conn, **kwargs)
        lock_connections.append(conn)

    async def observe_touch(registry, conn, *args, **kwargs):
        touch_connections.append(conn)
        if fail_after_lock:
            locked_before_failure.append(
                await conn.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM account_lockouts "
                    "WHERE identifier = $1 AND attempt_type = 'login' AND locked_until > NOW())",
                    username,
                )
            )
            raise RuntimeError(marker)
        await execute_touch(registry, conn, *args, **kwargs)

    monkeypatch.setattr(test_db_pool, "transaction", observe_transaction)
    monkeypatch.setattr(AuthnzRateLimitsRepo, "set_profile_account_lock", observe_lock)
    monkeypatch.setattr(MutationExecutorRegistry, "execute_touch", observe_touch)

    # The command owns rollback and returns a sanitized domain failure, not an outer exception.
    failed = await _apply_lock(root.service, user_id, locked=True)
    assert failed.outcome is ProfileOutcome.EXECUTION_FAILED
    assert failed.failure_code is ProfileFailureCode.EXECUTION_FAILED
    assert failed.applied_keys == () and failed.profile_version is None
    assert marker not in repr(failed)
    assert locked_before_failure == [True]
    assert await versions.read(user_id) == before
    assert (await limiter.check_lockout(username, attempt_type="login"))[0] is False

    fail_after_lock = False
    committed = await _apply_lock(root.service, user_id, locked=True)
    assert committed.outcome is ProfileOutcome.SUCCESS
    assert committed.applied_keys == ("identity.is_locked",)
    assert committed.profile_version == await versions.read(user_id)
    assert committed.profile_version > before
    assert (await limiter.check_lockout(username, attempt_type="login"))[0] is True

    unlocked = await _apply_lock(root.service, user_id, locked=False)
    assert unlocked.outcome is ProfileOutcome.SUCCESS
    assert unlocked.applied_keys == ("identity.is_locked",)
    assert unlocked.profile_version == await versions.read(user_id)
    assert unlocked.profile_version > committed.profile_version
    assert (await limiter.check_lockout(username, attempt_type="login"))[0] is False
    assert len(request_connections) == len(lock_connections) == len(touch_connections) == 3
    assert all(
        request_conn is lock_conn is touch_conn
        for request_conn, lock_conn, touch_conn in zip(
            request_connections, lock_connections, touch_connections, strict=True
        )
    )
