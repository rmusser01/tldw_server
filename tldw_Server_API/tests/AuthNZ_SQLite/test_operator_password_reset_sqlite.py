"""The console reset uses the same transactional sign-out as the HTTP reset."""

from __future__ import annotations

import pytest
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
from tldw_Server_API.app.core.AuthNZ.reset_admin_password import reset_user_password
from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist, reset_token_blacklist
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import (
    bearer,
    login,
    revoke_reason_of,
    session_id_of,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_password_reset_sqlite import NEW_PASSWORD

pytestmark = pytest.mark.asyncio


async def test_operator_reset_revokes_only_the_named_users_sessions(two_user_client, capsys):
    """Check access and refresh separately, with no in-memory blacklist hints."""
    ctx = two_user_client
    client = ctx.client
    first = login(client, "alice", ctx.password, device="first")
    second = login(client, "alice", ctx.password, device="second")
    other = login(client, "bob", ctx.password)
    client.portal.call(reset_token_blacklist)  # a standalone CLI starts with a cold blacklist

    assert client.portal.call(reset_user_password, "alice", NEW_PASSWORD)
    output = capsys.readouterr()
    assert NEW_PASSWORD not in output.out + output.err
    assert "Password updated" in output.out
    get_token_blacklist()._local_cache.clear()

    for old in (first, second):
        assert client.get("/api/v1/auth/sessions", headers=bearer(old)).status_code == 401
        assert client.post("/api/v1/auth/refresh", json={"refresh_token": old["refresh_token"]}).status_code == 401
    assert client.get("/api/v1/auth/sessions", headers=bearer(other)).status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": other["refresh_token"]}).status_code == 200
    assert login(client, "alice", NEW_PASSWORD)["access_token"]


async def test_operator_reset_rolls_back_on_invalidation_failure_and_retries(two_user_client, monkeypatch, capsys):
    """A blacklist failure after marking sessions leaves the old password in place."""
    ctx = two_user_client
    client = ctx.client
    signed_in = login(client, "alice", ctx.password)
    session_id = session_id_of(signed_in)
    log_messages = []

    async def unavailable(*_args, **_kwargs):
        raise DatabaseError(f"storage failure {NEW_PASSWORD}")

    sink = logger.add(log_messages.append, format="{message}")
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(AuthnzTokenBlacklistRepo, "insert_blacklisted_token", unavailable)
            assert not client.portal.call(reset_user_password, "alice", NEW_PASSWORD)
    finally:
        logger.remove(sink)
    output = capsys.readouterr()
    assert NEW_PASSWORD not in output.out + output.err + "".join(log_messages)
    assert "Password updated" not in output.out
    assert "retry" in output.out.lower()
    # Check the durable row because conservative blacklist cache hints can survive rollback.
    assert client.portal.call(revoke_reason_of, session_id) is None
    assert login(client, "alice", ctx.password)["access_token"]
    assert client.portal.call(reset_user_password, "alice", NEW_PASSWORD)
    assert client.portal.call(revoke_reason_of, session_id) == "Password reset"
    get_token_blacklist()._local_cache.clear()
    assert client.get("/api/v1/auth/sessions", headers=bearer(signed_in)).status_code == 401
    assert login(client, "alice", NEW_PASSWORD)["access_token"]


async def test_operator_reset_missing_username_does_not_revoke_existing_sessions(two_user_client, capsys):
    ctx = two_user_client
    signed_in = login(ctx.client, "alice", ctx.password)
    assert not ctx.client.portal.call(reset_user_password, "unknown-account", NEW_PASSWORD)
    output = capsys.readouterr()
    assert "not found" in output.out
    assert NEW_PASSWORD not in output.out + output.err
    assert ctx.client.get("/api/v1/auth/sessions", headers=bearer(signed_in)).status_code == 200
