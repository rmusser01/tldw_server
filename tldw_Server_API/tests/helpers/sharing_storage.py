"""Shared real-backend tests for the workspace and configuration keys."""

from __future__ import annotations

import asyncio

from tldw_Server_API.app.api.v1.endpoints.sharing import _is_duplicate_share_error
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.app.core.Sharing.share_token_service import ShareTokenService
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


class TestSharingStorage:
    """Run the same repository operations against real migrated databases."""

    async def test_concurrent_regrant_preserves_revocation_and_audit(self, sharing_pool: DatabasePool) -> None:
        owner = await ensure_test_user(sharing_pool, "sharing-owner")
        repo = SharedWorkspaceRepo(sharing_pool)
        await repo.ensure_tables()
        members = AuthnzOrgsTeamsRepo(sharing_pool)
        context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
        org = await members.create_organization_with_owner_membership(
            name="Workspace grants", owner_user_id=owner, context=context
        )
        team = await members.create_team(org_id=org["id"], name="Team")
        reader = await ensure_test_user(sharing_pool, "sharing-reader")
        await members.add_org_member(org_id=org["id"], user_id=reader, context=context)
        await members.add_team_member(team_id=team["id"], user_id=reader, context=context)
        key = {"workspace_id": "history", "owner_user_id": owner, "share_scope_type": "team", "share_scope_id": team["id"]}
        prior = await repo.create_share(**key, created_by=owner, access_level="full_edit", allow_clone=True)
        assert await repo.get_active_share_for_user(prior["id"], reader) == prior
        assert await repo.revoke_share(prior["id"])
        await repo.log_audit_event(
            event_type="share.revoked", resource_type="workspace", resource_id="history",
            owner_user_id=owner, actor_user_id=owner, share_id=prior["id"],
        )
        results = await asyncio.gather(*(
            repo.create_share(**key, created_by=owner, access_level="view_chat", allow_clone=False)
            for _ in range(2)
        ), return_exceptions=True)
        assert len([row for row in results if isinstance(row, dict)]) == 1
        duplicate, = [error for error in results if isinstance(error, BaseException)]
        assert _is_duplicate_share_error(duplicate)
        current, = await repo.list_shares_for_workspace("history", owner)
        assert current in results and current["id"] != prior["id"]
        assert current["access_level"] == "view_chat" and not current["allow_clone"]
        revoked = await repo.get_share(prior["id"])
        assert revoked["is_revoked"] and revoked["access_level"] == "full_edit"
        event, = await repo.list_audit_events(owner_user_id=owner)
        assert (event["share_id"], event["actor_user_id"]) == (revoked["id"], owner)
        assert await repo.get_active_share_for_user(prior["id"], reader) is None
        assert await repo.list_active_shares_for_user(reader) == [current]
        assert {row["id"] for row in await repo.list_shares_for_workspace("history", owner, include_revoked=True)} == {
            prior["id"], current["id"]
        }

    async def test_global_settings_are_unique_across_writers_and_scopes(self, sharing_pool: DatabasePool) -> None:
        repo = SharedWorkspaceRepo(sharing_pool)
        await asyncio.gather(*(repo.set_config("enabled", str(n)) for n in range(4)))
        await repo.set_config("enabled", "last")
        await repo.set_config("quota", "10")
        for scope in ("team", "org"):
            await repo.set_config("enabled", scope, scope_type=scope, scope_id=7)
        # SQLite opens a fresh connection per statement.
        if sharing_pool.pool is not None:
            await sharing_pool.pool.expire_connections()
        reopened = SharedWorkspaceRepo(sharing_pool)
        assert await reopened.get_config() == {"enabled": "last", "quota": "10"}
        for scope in ("team", "org"):
            assert await reopened.get_config(scope, 7) == {"enabled": scope}
        assert await sharing_pool.fetchone("SELECT COUNT(*) AS n FROM sharing_config") == {"n": 4}

    async def test_revoked_token_handle_stays_revoked_for_another_recipient(self, sharing_pool: DatabasePool) -> None:
        repo = SharedWorkspaceRepo(sharing_pool)
        owner, first, second = [
            await ensure_test_user(sharing_pool, f"token-{name}") for name in ("owner", "first", "second")
        ]
        token = await ShareTokenService(repo).generate_token(
            resource_type="workspace", resource_id="token-source", owner_user_id=owner,
        )
        assert await repo.redeem_library_token(token["id"], first) == "created"
        handle, = await repo.list_active_shares_for_user(first)
        assert await repo.revoke_share(handle["id"])
        assert await repo.redeem_library_token(token["id"], second) == "created"
        assert await repo.list_active_shares_for_user(second) == []
        assert await repo.count_all_shares(include_revoked=True) == 1
