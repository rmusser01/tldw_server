"""MFA at password, SSO and link sign-in over HTTP (TASK-15900, TASK-15901)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo

pytestmark = pytest.mark.asyncio


async def test_a_failed_mfa_lookup_on_password_sign_in_fails_closed(two_user_client, monkeypatch):
    ctx = two_user_client
    before = len(await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id))

    async def _down(self, user_id):
        raise OSError("database is down")

    monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", _down)
    r = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert (r.status_code, r.json()) == (503, {"detail": "Sign-in is temporarily unavailable"})
    after = len(await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id))
    assert after == before
