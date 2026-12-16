"""Prompt-library policy and personal databases use the same authenticated user."""

from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps as db_deps
from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as auth
from tldw_Server_API.app.core.AuthNZ import settings as auth_settings
from tldw_Server_API.app.core.config import settings

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
SINGLE_KEY = "synthetic-prompt-single-key"
LIBRARY = "/api/v1/prompts"


@pytest_asyncio.fixture(params=["single_user", "multi_user"])
async def route(request, monkeypatch, tmp_path):
    """Keep get_request_user and DB selection real. Stub only the credential backends."""
    mode = request.param
    canonical = SimpleNamespace(AUTH_MODE=mode, SINGLE_USER_FIXED_ID=2)
    monkeypatch.setattr(auth_settings, "get_settings", lambda: canonical)
    monkeypatch.setattr(auth, "get_settings", lambda: canonical)
    monkeypatch.setitem(settings, "SINGLE_USER_MODE", mode != "single_user")
    monkeypatch.setitem(settings, "SINGLE_USER_API_KEY", SINGLE_KEY)
    monkeypatch.delenv("PROMPTS_REQUIRE_ADMIN", raising=False)
    monkeypatch.setattr(
        db_deps, "_get_prompts_db_path_for_user", lambda user_id, salt=None: tmp_path / f"{user_id}-{salt}.sqlite"
    )
    calls = []
    alice = auth.User(id=2, username="alice", roles=["user"], permissions=["prompts.read"])
    users = {
        SINGLE_KEY: alice,
        "alice": alice,
        "alice.test.jwt": alice,
        "bob": auth.User(id=3, username="bob", roles=["user"]),
    }

    async def resolve(kind, credential):
        calls.append((kind, credential))
        if credential not in users:
            raise HTTPException(401, "Invalid synthetic credential")
        return users[credential]

    async def api_key(request, credential):
        return await resolve("key", credential)

    async def jwt(request, credential):
        return await resolve("jwt", credential)

    monkeypatch.setattr(auth, "authenticate_api_key_user", api_key)
    monkeypatch.setattr(auth, "verify_jwt_and_fetch_user", jwt)
    app = FastAPI()
    app.include_router(prompts.router, prefix=LIBRARY)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, mode, calls, users
    await db_deps.close_all_cached_prompts_db_instances()
    await db_deps.stop_prompts_pending_close_worker()


async def test_collections_remain_owner_scoped(route):
    client, _, calls, _ = route
    alice = {"Authorization": "Bearer alice"}
    created = await client.post(
        LIBRARY + "/collections/create", headers=alice, json={"name": "Alice private collection"}
    )
    assert created.status_code == 200, created.text
    own = await client.get(LIBRARY + "/collections", headers={"Token": SINGLE_KEY})
    foreign = await client.get(LIBRARY + "/collections", headers={"X-API-KEY": "bob"})
    assert own.status_code == foreign.status_code == 200
    assert [item["name"] for item in own.json()["collections"]] == ["Alice private collection"]
    assert foreign.json()["collections"] == []
    assert calls == [("key", "alice"), ("key", SINGLE_KEY), ("key", "bob")]


@pytest.mark.parametrize(
    "header,prefix",
    [
        ("Authorization", "Bearer "),
        ("X-API-KEY", ""),
        ("Token", ""),
        ("Token", "Bearer "),
    ],
)
async def test_verified_claims_and_revocation_apply_to_library_and_sync_log(route, monkeypatch, header, prefix):
    client, _, calls, users = route
    headers = {header: prefix + SINGLE_KEY}
    monkeypatch.setenv("PROMPTS_REQUIRE_ADMIN", "true")
    for path in ("/collections", "/sync-log"):
        assert (await client.get(LIBRARY + path, headers=headers)).status_code == 403
    users[SINGLE_KEY].roles = ["admin"]
    for path in ("/collections", "/sync-log"):
        assert (await client.get(LIBRARY + path, headers=headers)).status_code == 200
    del users[SINGLE_KEY]
    for path in ("/collections", "/sync-log"):
        response = await client.get(LIBRARY + path, headers=headers)
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid authentication token"}
    assert calls == [("key", SINGLE_KEY)] * 6


@pytest.mark.parametrize("header", ["Authorization", "Token"])
async def test_bearer_routing_uses_canonical_mode(route, header):
    client, mode, calls, _ = route
    response = await client.get(LIBRARY + "/collections", headers={header: "Bearer alice.test.jwt"})
    assert response.status_code == 200
    assert calls == [("jwt" if mode == "multi_user" else "key", "alice.test.jwt")]


async def test_sync_log_is_admin_only_even_when_library_is_open(route):
    client, _, calls, _ = route
    headers = {"X-API-KEY": SINGLE_KEY}
    assert (await client.get(LIBRARY + "/collections", headers=headers)).status_code == 200
    assert (await client.get(LIBRARY + "/sync-log", headers=headers)).status_code == 403
    assert calls == [("key", SINGLE_KEY)] * 2


async def test_canonical_failure_cannot_authorize_legacy_single_admin(route, monkeypatch):
    client, _, _, _ = route

    async def fail_auth(*args, **kwargs):
        raise HTTPException(500, "Invalid canonical settings")

    monkeypatch.setattr(auth, "authenticate_api_key_user", fail_auth)
    response = await client.get(LIBRARY + "/sync-log", headers={"Token": SINGLE_KEY})
    assert response.status_code == 500


@pytest.mark.parametrize("header", ["Authorization", "X-API-KEY"])
@pytest.mark.parametrize("identity,expected", [("bob", 200), ("invalid", 401)])
async def test_standard_header_takes_precedence_over_legacy_token(route, header, identity, expected):
    client, _, calls, _ = route
    value = f"Bearer {identity}" if header == "Authorization" else identity
    response = await client.get(LIBRARY + "/collections", headers={header: value, "Token": f"Bearer {SINGLE_KEY}"})
    assert response.status_code == expected
    assert calls == [("key", identity)]


async def test_prompt_library_preserves_bearer_discovery():
    app = FastAPI()
    app.include_router(prompts.router, prefix=LIBRARY)
    schema = app.openapi()
    for path in ("/collections", "/sync-log"):
        operation = schema["paths"][LIBRARY + path]["get"]
        assert {"OAuth2PasswordBearer": []} in operation.get("security", [])
