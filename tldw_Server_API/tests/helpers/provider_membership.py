"""Direct organization membership and shared provider resolution on migrated stores."""

from __future__ import annotations

import base64
import secrets
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError, resolve_byok_credentials
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import AuthnzOrgProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import (
    build_secret_payload,
    dumps_envelope,
    encrypt_byok_payload,
)
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
PROVIDER = "anthropic"


def enable_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable encrypted local storage without making a provider request."""
    settings = get_settings()
    monkeypatch.setattr(settings, "BYOK_ENABLED", True)
    monkeypatch.setattr(settings, "BYOK_ENCRYPTION_KEY", base64.b64encode(secrets.token_bytes(32)).decode("ascii"))
    monkeypatch.setattr(settings, "BYOK_ALLOWED_PROVIDERS", [PROVIDER])


async def store_key(pool: DatabasePool, scope: str, scope_id: int) -> str:
    """Store a synthetic credential through the same repository as management requests."""
    value = secrets.token_urlsafe(32)
    fields = {
        "encrypted_blob": dumps_envelope(encrypt_byok_payload(build_secret_payload(value))),
        "key_hint": value[-4:], "provider": PROVIDER, "metadata": None, "updated_at": datetime.now(timezone.utc),
    }
    if scope == "user":
        await AuthnzUserProviderSecretsRepo(pool).upsert_secret(user_id=scope_id, **fields)
    else:
        await AuthnzOrgProviderSecretsRepo(pool).upsert_secret(scope_type=scope, scope_id=scope_id, **fields)
    return value


async def enroll(pool: DatabasePool, owner: int, user: int, name: str) -> tuple[int, int]:
    """Create one organization with the member enrolled in its automatic team."""
    repo = AuthnzOrgsTeamsRepo(pool)
    org = await repo.create_organization_with_owner_membership(name=name, owner_user_id=owner, context=BOOTSTRAP)
    await repo.add_org_member(org_id=org["id"], user_id=user, context=BOOTSTRAP)
    memberships = await repo.list_active_team_memberships_for_user(user)
    team, = [m["team_id"] for m in memberships if m["org_id"] == org["id"]]
    return org["id"], team


class TestProviderMembership:
    """Use the same runtime and encrypted local credentials on both databases."""

    async def test_direct_org_and_credential_precedence(self, provider_pool: DatabasePool) -> None:
        pool = provider_pool
        owner = await ensure_test_user(pool, "key-owner")
        user = await ensure_test_user(pool, "key-member")
        org, team = await enroll(pool, owner, user, "Direct scope")
        org_value = await store_key(pool, "org", org)
        team_value = await store_key(pool, "team", team)
        repo = AuthnzOrgsTeamsRepo(pool)
        resolved = await resolve_byok_credentials(PROVIDER, user_id=user)
        assert (resolved.source, resolved.api_key) == ("team", team_value)
        await repo.remove_team_member(team_id=team, user_id=user, context=BOOTSTRAP)
        resolved = await resolve_byok_credentials(PROVIDER, user_id=user)
        assert (resolved.source, resolved.api_key) == ("org", org_value)
        restricted = await resolve_byok_credentials(PROVIDER, user_id=user, team_ids=[], org_ids=[])
        assert restricted.source not in {"team", "org"}
        assert await AuthnzOrgProviderSecretsRepo(pool).delete_secret("org", org, PROVIDER)
        with pytest.raises(ByokResolutionError) as revoked:
            await resolve_byok_credentials(PROVIDER, user_id=user)
        assert revoked.value.code == "invalid_provider_credentials"
        await store_key(pool, "org", org)
        await repo.add_team_member(team_id=team, user_id=user, context=BOOTSTRAP)
        user_value = await store_key(pool, "user", user)
        resolved = await resolve_byok_credentials(PROVIDER, user_id=user)
        assert (resolved.source, resolved.api_key) == ("user", user_value)

    async def test_multiple_orgs_require_selection_and_membership(self, provider_pool: DatabasePool) -> None:
        pool = provider_pool
        owner = await ensure_test_user(pool, "other-owner")
        user = await ensure_test_user(pool, "other-member")
        repo = AuthnzOrgsTeamsRepo(pool)
        assert (await resolve_byok_credentials(PROVIDER, user_id=user)).source not in {"org", "team"}
        for name in ("First", "Second"):
            org, team = await enroll(pool, owner, user, name)
            await repo.remove_team_member(team_id=team, user_id=user, context=BOOTSTRAP)
            value = await store_key(pool, "org", org)
        assert (await resolve_byok_credentials(PROVIDER, user_id=user)).source not in {"org", "team"}
        request = SimpleNamespace(state=SimpleNamespace(org_ids=[org], active_org_id=org, team_ids=[]))
        selected = await resolve_byok_credentials(PROVIDER, user_id=user, request=request)
        assert (selected.source, selected.api_key) == ("org", value)
        await repo.remove_org_member(org_id=org, user_id=user, context=BOOTSTRAP)
        assert (await resolve_byok_credentials(PROVIDER, user_id=user, request=request)).source not in {"team", "org"}
