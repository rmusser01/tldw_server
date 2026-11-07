"""Unique optional-actor controls ported from the removed flat command."""

from dataclasses import replace
from datetime import timedelta

import pytest

from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import command, service

stage2_storage = helpers.stage2_storage


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_after_lock", [False, True])
async def test_optional_actor_checks_locked_target_and_preserves_attribution(stage2_storage, stale_after_lock):
    pool, ids = stage2_storage
    versions = ProfileVersionGateway(pool)
    before = await versions.read(ids[1])
    original = versions.read_in_transaction
    locked = []

    async def read(conn, user_id, *, lock_user):
        value = await original(conn, user_id, lock_user=lock_user)
        if lock_user:
            locked.append(user_id)
            if stale_after_lock:
                return value + timedelta(microseconds=1)
        return value

    versions.read_in_transaction = read
    result = await service(pool, versions=versions).apply(
        replace(command(ids, expected_version=before), actor_user_id=None)
    )
    assert locked == [ids[1]]
    rows = await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1])
    if stale_after_lock:
        assert result.outcome is ProfileOutcome.VERSION_CONFLICT
        assert rows == []
        assert await ProfileVersionGateway(pool).read(ids[1]) == before
    else:
        assert result.outcome is ProfileOutcome.SUCCESS
        assert result.applied_keys == ("preferences.ui.theme",)
        assert result.profile_version > before
        assert [(row["key"], row["value"], row["updated_by"]) for row in rows] == [
            ("preferences.ui.theme", "paper", None)
        ]
