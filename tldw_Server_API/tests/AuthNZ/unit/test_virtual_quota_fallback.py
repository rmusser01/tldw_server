"""Virtual-key guard behavior when the shared counter cannot be charged."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException, WebSocketException
from fastapi.security import HTTPAuthorizationCredentials

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.Audio import streaming_service
from tldw_Server_API.app.core.AuthNZ import database, jwt_service, quotas, session_manager
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.config_sections.auth import virtual_key_usage_ttl_seconds

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _isolated_usage(monkeypatch):
    monkeypatch.setattr(quotas, "_LOCAL_USAGE", {})


class _Unavailable:
    """Inject an error below both repository dialect paths."""

    def __init__(self, postgres: bool):
        self.pool = object() if postgres else None
        self.writes: list[str] = []

    @asynccontextmanager
    async def transaction(self):
        yield self

    async def execute(self, *args):
        self.writes.append("execute")
        raise OSError("temporary SQLite write failure")

    async def fetchval(self, *args):
        self.writes.append("fetchval")
        raise OSError("temporary PostgreSQL write failure")


@pytest.mark.parametrize("postgres", [False, True])
@pytest.mark.parametrize("kind", ["jwt", "api_key"])
@pytest.mark.parametrize("limit", [0, 1, 3, None])
async def test_scoped_credentials_use_local_quota_on_write_error(monkeypatch, postgres, kind, limit):
    pool = _Unavailable(postgres)
    identifier = uuid4().int % 2**31
    claims = {"jti": str(identifier), "scope": "any", "max_calls": limit}
    service = SimpleNamespace(decode_access_token=lambda _: claims)
    manager = SimpleNamespace(is_token_blacklisted=AsyncMock(return_value=False))
    monkeypatch.setattr(session_manager, "get_session_manager", AsyncMock(return_value=manager))
    info = {"id": identifier, "user_id": 99, "scope": "read", "metadata": {"max_calls": limit}}
    keys = SimpleNamespace(validate_api_key=AsyncMock(return_value=info))
    monkeypatch.setattr(auth_deps, "get_api_key_manager", AsyncMock(return_value=keys))
    guard = auth_deps.require_token_scope("any", count_as="call", allow_admin_bypass=False)
    value = "header.payload.signature" if kind == "jwt" else "tldw_example.key"
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=value)

    async def consume():
        request = SimpleNamespace(
            method="GET",
            headers={},
            url=SimpleNamespace(path="/protected"),
            scope={"path": "/protected"},
            client=SimpleNamespace(host="127.0.0.1"),
            state=SimpleNamespace(),
        )
        await guard(request=request, credentials=credentials, jwt_service=service, db_pool=pool)

    for _ in range(3 if limit is None else limit):
        await consume()
    if limit is None:
        assert not pool.writes
        return
    for _ in range(2):
        with pytest.raises(HTTPException) as caught:
            await consume()
        assert (caught.value.status_code, caught.value.detail) == (403, "Forbidden: token quota exceeded")
    assert pool.writes == ["fetchval" if postgres else "execute"] * (limit + 2)


async def test_deferred_and_immediate_charges_share_the_same_local_counter():
    identifier = str(uuid4().int % 2**31)
    pool = _Unavailable(False)
    plan = {"kind": "api_key", "identifier": identifier, "counter_type": "run", "limit": 1}
    request = SimpleNamespace(state=SimpleNamespace(_auth_deferred_token_quota=plan))
    await auth_deps.consume_deferred_token_quota(request, db_pool=pool)
    await auth_deps.consume_deferred_token_quota(request, db_pool=pool)
    assert pool.writes == ["execute"]
    with pytest.raises(HTTPException) as caught:
        await auth_deps._consume_token_quota_plan(plan, db_pool=pool)
    assert caught.value.status_code == 403
    await auth_deps._consume_token_quota_plan(dict(plan, kind="jwt"), db_pool=pool)
    await auth_deps._consume_token_quota_plan(dict(plan, counter_type="call"), db_pool=pool)


async def test_daily_buckets_and_unmetered_credentials_remain_distinct():
    pool = _Unavailable(True)
    jti = uuid4().hex
    consume = quotas.increment_and_check_jwt_quota
    assert await consume(pool, jti, "call", None) == (True, -1)
    assert await consume(pool, "", "call", 0) == (True, -1)
    assert await quotas.increment_and_check_api_key_quota(pool, 42, "call", None) == (True, -1)
    assert not pool.writes
    assert await consume(pool, jti, "call", 1, "2030-01-01") == (True, 1)
    assert not (await consume(pool, jti, "call", 1, "2030-01-01"))[0]
    assert await consume(pool, jti, "call", 1, "2030-01-02") == (True, 1)


async def test_explicit_failure_uses_the_same_fallback_and_honors_ttl(monkeypatch):
    pool = _Unavailable(False)
    plan = {"kind": "api_key", "identifier": str(uuid4().int % 2**31), "counter_type": "run", "limit": 1}
    monkeypatch.setenv("VK_USAGE_TTL_SECONDS", "90")
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(quotas, "time", clock)
    await auth_deps._consume_token_quota_plan(plan, db_pool=pool)
    monkeypatch.setattr(quotas, "increment_and_check_api_key_quota", AsyncMock(side_effect=OSError()))
    clock.monotonic = lambda: 189.0
    with pytest.raises(HTTPException) as caught:
        await auth_deps._consume_token_quota_plan(plan, db_pool=pool)
    assert caught.value.status_code == 403
    clock.monotonic = lambda: 190.0
    await auth_deps._consume_token_quota_plan(plan, db_pool=pool)


@pytest.mark.parametrize("configured, expected", [("0", 60), ("bad", 3600), ("181", 181)])
async def test_configured_counter_lifetime(configured, expected):
    assert virtual_key_usage_ttl_seconds({"VK_USAGE_TTL_SECONDS": configured}) == expected


async def test_audio_uses_the_same_scoped_call_counter_as_http(monkeypatch):
    pool = _Unavailable(True)
    jti = uuid4().hex
    claims = {"jti": jti, "max_calls": 1}
    principal = AuthPrincipal(kind="user", user_id=17, token_type="access")  # nosec B106 - JWT type, no secret
    socket = SimpleNamespace(state=SimpleNamespace(ws_credential_headers={}))
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: SimpleNamespace(decode_access_token=lambda _: claims))
    await auth_deps._consume_token_quota_plan(
        {"kind": "jwt", "identifier": jti, "counter_type": "call", "limit": 1},
        db_pool=pool,
    )
    with pytest.raises(WebSocketException) as caught:
        await streaming_service._enforce_scoped_credential_limits(
            socket,
            principal,
            endpoint_id="audio.stream",
            ws_path="/audio/stream",
        )
    assert caught.value.reason == "Credential quota exceeded"
