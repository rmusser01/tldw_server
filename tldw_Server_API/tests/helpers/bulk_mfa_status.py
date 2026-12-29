"""Shared mounted bulk MFA status checks for the AuthNZ database fixtures."""

import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_sessions_mfa
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


async def exercise_bulk_mfa_status(pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scoped partial success, bounded work and actual read failures."""
    actor = await ensure_test_user(pool, "mfa-reader")
    enabled = await ensure_test_user(pool, "mfa-enabled")
    disabled = await ensure_test_user(pool, "mfa-disabled")
    outside = await ensure_test_user(pool, "mfa-outside")
    repo = AuthnzOrgsTeamsRepo(pool)
    context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    org = await repo.create_organization(name="MFA readers")
    for user_id in (actor, enabled, disabled):
        await repo.add_org_member(org_id=org["id"], user_id=user_id, context=context)
    await AuthnzMfaRepo(pool).set_mfa_config(
        user_id=enabled,
        encrypted_secret=secrets.token_hex(16),
        backup_codes_json="[]",
        updated_at=datetime.now(timezone.utc),
    )

    app = FastAPI()
    app.include_router(admin_sessions_mfa.router, prefix="/admin")
    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"])
    app.dependency_overrides[admin_sessions_mfa.get_auth_principal] = lambda: principal
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))

    # Count actual connection use as well as the statements and target bind values.
    original = pool.acquire
    checkouts = 0

    @asynccontextmanager
    async def counted():
        nonlocal checkouts
        checkouts += 1
        async with original() as conn:
            yield conn

    monkeypatch.setattr(pool, "acquire", counted)
    fetch = AsyncMock(wraps=pool.fetchall)
    monkeypatch.setattr(pool, "fetchall", fetch)
    route = "/admin/users/mfa/bulk"
    missing = max(actor, enabled, disabled, outside) + 1_000_000
    ids = [enabled, outside, disabled, missing] * 50
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(route, params={"ids": ",".join(map(str, ids))})
        assert response.status_code == 200
        assert checkouts == 1
        fetch.assert_awaited_once()
        assert fetch.await_args is not None
        assert fetch.await_args.args[1:].count(enabled) == 1
        assert response.json() == {
            "mfa_status": {str(enabled): True, str(disabled): False},
            "failed_user_ids": [outside, missing],
        }

        principal = AuthPrincipal(kind="service", user_id=None)
        denied = await client.get(route, params={"ids": str(enabled)})
        assert denied.json() == {"mfa_status": {}, "failed_user_ids": [enabled]}
        assert checkouts == 1

        principal = AuthPrincipal(kind="user", user_id=actor, roles=["admin"])
        result = await client.get(route, params={"ids": f"{outside},{missing},{enabled},{2**64}"})
        assert result.json() == {
            "mfa_status": {str(outside): False, str(enabled): True},
            "failed_user_ids": [missing, 2**64],
        }

        assert checkouts == 2
        fetch.side_effect = RuntimeError("fixture backend unavailable")
        failed = await client.get(route, params={"ids": f"{enabled},{disabled},{enabled}"})
        assert failed.status_code == 200
        assert failed.json() == {"mfa_status": {}, "failed_user_ids": [enabled, disabled]}
