"""Verify the same organization membership contract on PostgreSQL."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.tests.helpers import organization_membership

pytestmark = [pytest.mark.asyncio, pytest.mark.integration, pytest.mark.postgres]


class TestPostgresMembership(organization_membership.TestOrganizationMembership):
    @pytest.fixture
    async def membership_pool(self, test_db_pool) -> DatabasePool:
        return test_db_pool

    async def test_suspended_memberships_remain_visible_to_individual_lookups(self, memberships) -> None:
        m = memberships
        async with m.repo.db_pool.transaction() as conn:
            await _execute_membership_scope_sql(
                conn, "UPDATE public.team_members SET status='suspended' WHERE team_id=$1 AND user_id=$2",
                m.first, m.user, backend="postgres",
            )
            await _execute_membership_scope_sql(
                conn, "UPDATE public.org_members SET status='suspended' WHERE org_id=$1 AND user_id=$2",
                m.org, m.user, backend="postgres",
            )
        assert (await m.repo.get_org_member(m.org, m.user))["status"] == "suspended"
        assert (await m.repo.get_team_member(m.first, m.user))["status"] == "suspended"
