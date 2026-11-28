"""Supplied-connection execution cannot consume a second pool slot."""

import pytest

from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import MutationExecutorRegistry
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile.test_stage2_mutation_executors import make_plan

TIME = helpers.TIME
stage2_storage = helpers.stage2_storage


@pytest.mark.asyncio
async def test_profile_executor_persists_on_supplied_transaction_without_pool_fallback(stage2_storage, monkeypatch):
    pool, ids = stage2_storage
    plan = await make_plan(pool, ids, (("preferences.ui.theme", "paper"),))
    executor = MutationExecutorRegistry.for_pool(pool)

    def forbidden(*args, **kwargs):
        pytest.fail("Connection-aware executor acquired a second connection")

    async with pool.transaction() as conn:
        with monkeypatch.context() as patch:
            patch.setattr(pool, "acquire", forbidden)
            patch.setattr(pool, "transaction", forbidden)
            await executor.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)
            async with await conn.execute(
                "SELECT value_json FROM user_config_overrides WHERE user_id=? AND key=?",
                (ids[1], "preferences.ui.theme"),
            ) as cursor:
                assert (await cursor.fetchone())[0] == '"paper"'
    rows = await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1])
    assert [(row["key"], row["value"]) for row in rows] == [("preferences.ui.theme", "paper")]
