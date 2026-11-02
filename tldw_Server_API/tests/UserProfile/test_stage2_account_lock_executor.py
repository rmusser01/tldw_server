"""Exact account-lock state on the command's transaction and clock."""

from datetime import timedelta

import pytest

from tldw_Server_API.app.core.exceptions import RollbackSignal
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    AccountLockStateMutation,
    ExecutionContext,
    PlanAccepted,
    TouchUserVersionMutation,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import MutationExecutorRegistry
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers

TIME = helpers.TIME
stage2_storage = helpers.stage2_storage


def lock_plan(ids, locked):
    return PlanAccepted(
        context=ExecutionContext(actor_user_id=ids[0], target_user_id=ids[1]),
        accepted_keys=("identity.is_locked",),
        mutations=(
            AccountLockStateMutation(
                key="identity.is_locked",
                ordinal=0,
                locked=locked,
                failed_attempts=8 if locked else 0,
                locked_until=TIME + timedelta(minutes=19) if locked else None,
            ),
            TouchUserVersionMutation(),
        ),
    )


@pytest.mark.asyncio
async def test_exact_lock_repeat_idempotence_and_unlock_both_records(stage2_storage):
    pool, ids = stage2_storage
    registry = MutationExecutorRegistry.for_pool(pool)
    for _ in range(2):
        async with pool.transaction() as conn:
            await registry.execute_non_touch(conn, lock_plan(ids, True), operation_time=TIME, memberships=None)
    rows = await pool.fetchall("SELECT attempt_count, window_start FROM failed_attempts")
    assert [dict(row) for row in rows] == [{"attempt_count": 8, "window_start": TIME.isoformat()}]
    row = await pool.fetchone("SELECT locked_until FROM account_lockouts")
    assert row["locked_until"] == (TIME + timedelta(minutes=19)).isoformat()
    async with pool.transaction() as conn:
        await registry.execute_non_touch(conn, lock_plan(ids, False), operation_time=TIME, memberships=None)
    assert await pool.fetchall("SELECT * FROM failed_attempts") == []
    assert await pool.fetchall("SELECT * FROM account_lockouts") == []


@pytest.mark.asyncio
async def test_lock_set_rolls_back_with_owning_transaction(stage2_storage):
    pool, ids = stage2_storage
    registry = MutationExecutorRegistry.for_pool(pool)
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            await registry.execute_non_touch(conn, lock_plan(ids, True), operation_time=TIME, memberships=None)
            raise RollbackSignal()
    assert await pool.fetchall("SELECT * FROM failed_attempts") == []
    assert await pool.fetchall("SELECT * FROM account_lockouts") == []
