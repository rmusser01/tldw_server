"""Sign out everywhere still answers when the blacklist fails: the session rows are the authority (TASK-15682).

Apart from the revocation-failure tests so that it imports nothing TASK-15682 added: it passes before and after.
"""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.token_blacklist import TokenBlacklist
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio

DEAD_TOKEN = {"detail": "Could not validate credentials"}


async def test_sign_out_everywhere_still_answers_when_the_blacklist_fails(two_user_client, monkeypatch) -> None:
    ctx = two_user_client
    here = bearer(login(ctx.client, "alice", ctx.password))
    other = bearer(login(ctx.client, "alice", ctx.password))

    async def _fails(*_args, **_kwargs):
        raise DatabaseError("boom")

    monkeypatch.setattr(TokenBlacklist, "revoke_all_user_tokens", _fails)
    response = ctx.client.post("/api/v1/auth/sessions/revoke-all", params={"keep_current": "true"}, headers=here)
    assert (response.status_code, response.json()["message"]) == (200, "Successfully revoked 1 sessions")
    refused = ctx.client.get("/api/v1/auth/sessions", headers=other)
    assert (refused.status_code, refused.json()) == (401, DEAD_TOKEN)
