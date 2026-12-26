"""An invite must be consumed in the same transaction as membership."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import AuthnzOrgInvitesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services.org_invite_service import OrgInviteService
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_stale_validation_cannot_grant_membership(tmp_path, request, backend):
    """Simulate two requests that already read the last seat before one commits."""
    settings = Settings(
        AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'claims.db'}", JWT_SECRET_KEY="x" * 32
    )
    if backend == "postgres":
        settings = settings.model_copy(update={"DATABASE_URL": request.getfixturevalue("pg_temp_db")["dsn"]})
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        if backend == "postgres":
            await ensure_authnz_core_tables_pg(pool)
        owner = await ensure_test_user(pool, "organizer")
        first = await ensure_test_user(pool, "first_member")
        second = await ensure_test_user(pool, "second_member")
        orgs = AuthnzOrgsTeamsRepo(db_pool=pool)
        invites = AuthnzOrgInvitesRepo(db_pool=pool)
        service = OrgInviteService(db_pool=pool, invites_repo=invites, orgs_repo=orgs)
        org = await orgs.create_organization(name="Invite test", slug="invite-test")
        org_id = org["id"]
        invite = await service.create_invite(org_id=org_id, created_by=owner, max_uses=1)
        validated = await service.validate_invite(invite["code"])
        assert validated.is_valid
        service.validate_invite = AsyncMock(return_value=validated)
        accepted = await service.redeem_invite(code=invite["code"], user_id=first)
        assert accepted.success
        declined = await service.redeem_invite(code=invite["code"], user_id=second)
        assert not declined.success
        assert not await orgs.get_org_member(org_id, second)
        assert not await invites.has_user_redeemed(invite["id"], second)
        assert (await invites.get_invite_by_id(invite["id"]))["uses_count"] == 1

        service = OrgInviteService(db_pool=pool, invites_repo=invites, orgs_repo=orgs)
        restricted = await service.create_invite(org_id=org_id, created_by=owner, allowed_email_domain="example.com")
        refused = await service.redeem_invite(
            code=restricted["code"], user_id=second, user_email="second_member@example.com"
        )
        assert not refused.success
        assert not await orgs.get_org_member(org_id, second)

        pending = await service.create_invite(org_id=org_id, created_by=owner)
        failed_writer = AsyncMock()
        failed_writer.get_org_member.return_value = None
        failed_writer.provision_org_membership_on_connection.side_effect = RuntimeError("interrupted")
        interrupted = OrgInviteService(db_pool=pool, invites_repo=invites, orgs_repo=failed_writer)
        assert not (await interrupted.redeem_invite(code=pending["code"], user_id=second)).success
        assert (await invites.get_invite_by_id(pending["id"]))["uses_count"] == 0
        assert not await invites.has_user_redeemed(pending["id"], second)
    finally:
        await pool.close()
