"""Verify direct org claims on a real login and a protected, metadata-only key listing."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.api.v1.endpoints.auth import _build_scope_claims
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import AuthnzOrgProviderSecretsRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login
from tldw_Server_API.tests.helpers import provider_membership as keys

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestSQLiteProviderMembership(keys.TestProviderMembership):
    @pytest.fixture
    async def provider_pool(self, two_user_client, monkeypatch) -> DatabasePool:
        keys.enable_keys(monkeypatch)
        return await get_db_pool()

    @pytest.mark.parametrize("team_state", ["left", "suspended"])
    async def test_login_and_protected_listing_without_an_active_team(
        self, provider_pool: DatabasePool, two_user_client, team_state: str
    ) -> None:
        ctx = two_user_client
        pool = provider_pool
        repo = AuthnzOrgsTeamsRepo(pool)
        org, team = await keys.enroll(pool, ctx.alice_id, ctx.bob_id, "Member access")
        org_value = await keys.store_key(pool, "org", org)
        await keys.store_key(pool, "team", team)
        prior = login(ctx.client, "bob", ctx.password)
        if team_state == "left":
            await repo.remove_team_member(team_id=team, user_id=ctx.bob_id, context=keys.BOOTSTRAP)
        else:
            async with pool.transaction() as conn:
                await _execute_membership_scope_sql(
                    conn, "UPDATE main.team_members SET status='suspended' WHERE team_id=? AND user_id=?",
                    (team, ctx.bob_id), backend="sqlite",
                )

        tokens = login(ctx.client, "bob", ctx.password)
        claims = get_jwt_service().decode_access_token(tokens["access_token"])
        assert claims.get("org_ids") == [org] and claims.get("active_org_id") == org
        assert not claims.get("team_ids") and not claims.get("active_team_id")
        assert [m["org_id"] for m in await repo.list_org_memberships_for_user(ctx.bob_id)] == [org]
        assert ctx.client.get("/api/v1/users/keys", headers=bearer(prior)).status_code == 403
        headers = bearer(tokens)
        listing = ctx.client.get("/api/v1/users/keys", headers=headers)
        assert listing.status_code == 200
        item, = [row for row in listing.json()["items"] if row["provider"] == keys.PROVIDER]
        assert item["source"] == "org" and not item["has_key"] and not item.get("key_hint")
        assert org_value not in listing.text and "encrypted_blob" not in listing.text
        assert ctx.client.get(f"/api/v1/orgs/{org}/keys/shared", headers=headers).status_code == 403
        assert await AuthnzOrgProviderSecretsRepo(pool).delete_secret("org", org, keys.PROVIDER)
        listing = ctx.client.get("/api/v1/users/keys", headers=headers)
        assert listing.status_code == 200
        assert next(row for row in listing.json()["items"] if row["provider"] == keys.PROVIDER)["source"] == "none"
        await repo.remove_org_member(org_id=org, user_id=ctx.bob_id, context=keys.BOOTSTRAP)
        assert ctx.client.get("/api/v1/users/keys", headers=headers).status_code == 403

    async def test_legacy_org_only_and_orphan_team_rows(self, provider_pool: DatabasePool, two_user_client) -> None:
        ctx = two_user_client
        pool = provider_pool
        repo = AuthnzOrgsTeamsRepo(pool)
        org = await repo.create_organization_with_owner_membership(
            name="Legacy", owner_user_id=ctx.alice_id, context=keys.BOOTSTRAP
        )
        org_id = org["id"]
        team = await repo.create_team(org_id=org_id, name="Legacy child")
        await keys.store_key(pool, "org", org_id)
        await keys.store_key(pool, "team", team["id"])
        # Fabricate pre-default-team data without changing the normal writer.
        async with pool.transaction() as conn:
            await _execute_membership_scope_sql(
                conn, "INSERT INTO main.org_members (org_id, user_id, role) VALUES (?, ?, 'member')",
                (org_id, ctx.bob_id), backend="sqlite",
            )
        assert await _build_scope_claims(ctx.bob_id) == {"org_ids": [org_id], "active_org_id": org_id}
        assert (await keys.resolve_byok_credentials(keys.PROVIDER, user_id=ctx.bob_id)).source == "org"
        await repo.remove_org_member(org_id=org_id, user_id=ctx.bob_id, context=keys.BOOTSTRAP)
        async with pool.transaction() as conn:
            await _execute_membership_scope_sql(
                conn, "INSERT INTO main.team_members (team_id, user_id, role) VALUES (?, ?, 'member')",
                (team["id"], ctx.bob_id), backend="sqlite",
            )
        assert await _build_scope_claims(ctx.bob_id) == {}
        assert (await keys.resolve_byok_credentials(keys.PROVIDER, user_id=ctx.bob_id)).source not in {"org", "team"}
