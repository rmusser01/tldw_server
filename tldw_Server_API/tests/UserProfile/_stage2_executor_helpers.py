"""Managed AuthNZ setup shared by SQLite and coordinator-only PG controls."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

TIME = datetime(2030, 8, 8, 1, 2, 3, 456789, tzinfo=timezone.utc)


async def seed_accounts(pool):
    """Seed users/scopes only through managed helpers and the existing writer."""
    prefix = "stage2_" + uuid4().hex[:10]
    actor = await ensure_test_user(pool, prefix + "_actor")
    target = await ensure_test_user(pool, prefix + "_target")
    repo = AuthnzOrgsTeamsRepo(pool)
    context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    org = await repo.create_organization_with_owner_membership(
        name=prefix,
        owner_user_id=actor,
        context=context,
    )
    org_id = int(org["id"])
    await repo.add_org_member(org_id=org_id, user_id=target, role="member", context=context)
    team = await repo.create_team(org_id=org_id, name=prefix + "_team")
    team_id = int(team["id"])
    await repo.add_team_member(team_id=team_id, user_id=target, role="member", context=context)
    await AuthnzRateLimitsRepo(pool).ensure_schema()
    return actor, target, org_id, team_id


@pytest_asyncio.fixture
async def stage2_storage(tmp_path):
    """Use the real guarded SQLite pool/bootstrap, never hand-made tables."""
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{tmp_path / 'stage2.db'}"))
    await pool.initialize()
    try:
        yield pool, await seed_accounts(pool)
    finally:
        await pool.close()
