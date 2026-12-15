"""``revoke_all_user_tokens`` tells its caller when it failed, and a password reset whose sign-out fails is undone
(TASK-15682)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError, TokenRevocationError
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_enforcement_sqlite import DEAD_TOKEN, _reset, _reset_token

pytestmark = pytest.mark.asyncio


async def _fails(*_args, **_kwargs):
    raise DatabaseError("boom")


async def test_revoke_all_user_tokens_raises_when_the_sessions_cannot_be_marked(two_user_client, monkeypatch) -> None:
    ctx = two_user_client
    login(ctx.client, "alice", ctx.password)
    monkeypatch.setattr(AuthnzSessionsRepo, "mark_sessions_revoked_for_user_with_audit", _fails)
    with pytest.raises(TokenRevocationError):
        await get_token_blacklist().revoke_all_user_tokens(ctx.alice_id, "test")


async def test_revoke_all_user_tokens_raises_when_a_token_cannot_be_listed(two_user_client, monkeypatch) -> None:
    ctx = two_user_client
    login(ctx.client, "alice", ctx.password)
    monkeypatch.setattr(AuthnzTokenBlacklistRepo, "insert_blacklisted_token", _fails)
    with pytest.raises(TokenRevocationError) as raised:
        await get_token_blacklist().revoke_all_user_tokens(ctx.alice_id, "test")
    assert (raised.value.revoked, raised.value.failed) == (0, 2)


async def test_password_reset_is_undone_when_sessions_cannot_be_signed_out(two_user_client, monkeypatch) -> None:
    """The reset and the sign-out are one transaction: the old password stays, and the reset token still works."""
    ctx = two_user_client
    signed_in = login(ctx.client, "alice", ctx.password)
    token = await _reset_token(ctx.alice_id, "alice@example.com")
    with monkeypatch.context() as patched:
        patched.setattr(AuthnzTokenBlacklistRepo, "insert_blacklisted_token", _fails)
        refused = _reset(ctx.client, token)
    assert (refused.status_code, refused.json()) == (500, {"detail": "Failed to reset password"})
    assert login(ctx.client, "alice", ctx.password)["access_token"]
    # The failed attempt left the session's tokens in this worker's in-process cache; another worker has none.
    _forget_in_process_revocations()
    assert ctx.client.get("/api/v1/auth/sessions", headers=bearer(signed_in)).status_code == 200
    reset = _reset(ctx.client, token)
    assert reset.status_code == 200, reset.text
    _forget_in_process_revocations()
    old = ctx.client.get("/api/v1/auth/sessions", headers=bearer(signed_in))
    assert (old.status_code, old.json()) == (401, DEAD_TOKEN)


def _forget_in_process_revocations() -> None:
    get_token_blacklist()._local_cache.clear()
