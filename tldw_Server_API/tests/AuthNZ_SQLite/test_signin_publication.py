"""Only completed sign-ins may consume a live session slot."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from jose import jwt

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import login, session_id_of

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("failure", ["sign", "store"])
async def test_failed_sign_in_preserves_all_slots_after_reopen(two_user_client, monkeypatch, failure):
    ctx = two_user_client
    original = {session_id_of(login(ctx.client, "alice", ctx.password)) for _ in range(4)}

    def fail(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        if failure == "sign":
            patch.setattr(JWTService, "create_refresh_token", fail)
        else:
            patch.setattr(AuthnzSessionsRepo, "update_session_tokens_after_creation", fail)
        response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
        assert response.status_code == 500

    await reset_db_pool()
    repo = AuthnzSessionsRepo(await get_db_pool())
    assert {row["id"] for row in await repo.get_active_sessions_for_user(ctx.alice_id)} == original
    tokens = login(ctx.client, "alice", ctx.password)
    new_id = session_id_of(tokens)
    repo = AuthnzSessionsRepo(await get_db_pool())
    assert jwt.get_unverified_claims(tokens["refresh_token"])["session_id"] == new_id
    row = await repo.fetch_session_for_validation_by_id(new_id)
    expiration = row["expires_at"]
    if isinstance(expiration, str):
        expiration = datetime.fromisoformat(expiration)
    if expiration.tzinfo is None:
        expiration = expiration.replace(tzinfo=timezone.utc)
    assert int(expiration.timestamp()) == jwt.get_unverified_claims(tokens["access_token"])["exp"]
    active = await repo.get_active_sessions_for_user(ctx.alice_id)
    assert len(active) == 4
    assert new_id in {row["id"] for row in active}
