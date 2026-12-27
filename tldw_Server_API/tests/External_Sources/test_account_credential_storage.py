"""Cross-backend tests for connector account storage transitions."""

from __future__ import annotations

import base64
import json
from secrets import token_bytes, token_urlsafe
from types import SimpleNamespace

import aiosqlite
import asyncpg
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core import External_Sources
from tldw_Server_API.app.core.exceptions import ConnectorServiceError
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
OWNER = 42


def _new_key() -> str:
    return base64.b64encode(token_bytes(32)).decode("ascii")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def account_db(request, monkeypatch, tmp_path):
    """Start each case in development mode with legacy storage permitted."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    for key in ("CONNECTORS_REQUIRE_TOKEN_ENCRYPTION", "WORKFLOWS_ARTIFACT_ENC_KEY", "JOBS_CRYPTO_SECONDARY_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(svc, "is_production_like_env", lambda: False)
    if request.param == "postgres":
        db = await asyncpg.connect(str(request.getfixturevalue("pg_temp_db")["dsn"]))
    else:
        db = await aiosqlite.connect(tmp_path / "accounts.db")
        db.row_factory = aiosqlite.Row
    try:
        yield db
    finally:
        await db.close()


async def _create(db, **values) -> int:
    account = await svc.create_account(
        db, OWNER, "notion", "Fixture", None, {"access_token": token_urlsafe(20), **values}
    )
    return account["id"]


async def _stored(db, account_id: int):
    sql = "SELECT access_token, refresh_token FROM external_accounts WHERE id = $1"
    if isinstance(db, aiosqlite.Connection):
        return await (await db.execute(sql.replace("$1", "?"), (account_id,))).fetchone()
    return await db.fetchrow(sql, account_id)


@pytest.mark.parametrize("rotate", [False, True])
async def test_migration_clears_plaintext_and_preserves_offline_access(account_db, monkeypatch, rotate):
    refresh = token_urlsafe(20)
    aid = await _create(account_db, refresh_token=refresh, workspace_id="office", scope="read")
    assert (await svc.get_account_tokens(account_db, OWNER, aid))["refresh_token"] == refresh
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", _new_key())
    renewed = {"access_token": token_urlsafe(20), "workspace_name": "Library", "scope": None}
    if rotate:
        renewed["refresh_token"] = token_urlsafe(20)
    else:
        renewed["refresh_token"] = None
    assert await svc.update_account_tokens(account_db, OWNER, aid, renewed)
    wrapped, raw_refresh = await _stored(account_db, aid)
    assert json.loads(wrapped)["_enc"] == "aesgcm:v1"
    assert raw_refresh is None
    tokens = await svc.get_account_tokens(account_db, OWNER, aid)
    assert tokens["refresh_token"] == (renewed["refresh_token"] if rotate else refresh)
    assert tokens["access_token"] == renewed["access_token"]
    assert tokens["scope"] == "read"
    assert tokens["workspace_id"] == "office"
    assert tokens["workspace_name"] == "Library"


async def test_encrypted_envelope_without_access_token_remains_readable_and_refreshable(account_db, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", _new_key())
    refresh = token_urlsafe(20)
    account = await svc.create_account(account_db, OWNER, "notion", "Fixture", None, {"refresh_token": refresh})
    aid = account["id"]
    tokens = await svc.get_account_tokens(account_db, OWNER, aid)
    assert tokens == {"access_token": "", "refresh_token": refresh}
    new_access = token_urlsafe(20)
    assert await svc.update_account_tokens(account_db, OWNER, aid, {"access_token": new_access})
    refreshed = await svc.get_account_tokens(account_db, OWNER, aid)
    assert refreshed == {"access_token": new_access, "refresh_token": refresh}


async def test_missing_primary_cannot_downgrade_encrypted_account(account_db, monkeypatch):
    key = _new_key()
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key)
    aid = await _create(account_db, refresh_token=token_urlsafe(20))
    before = await _stored(account_db, aid)
    monkeypatch.setenv("JOBS_CRYPTO_SECONDARY_KEY", key)
    monkeypatch.delenv("WORKFLOWS_ARTIFACT_ENC_KEY")
    with pytest.raises(ConnectorServiceError):
        await svc.update_account_tokens(account_db, OWNER, aid, {"access_token": token_urlsafe(20)})
    assert await _stored(account_db, aid) == before


async def test_unreadable_account_cannot_be_refreshed(account_db, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", _new_key())
    aid = await _create(account_db)
    before = await _stored(account_db, aid)
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", _new_key())
    with pytest.raises(ConnectorServiceError):
        await svc.update_account_tokens(account_db, OWNER, aid, {"access_token": token_urlsafe(20)})
    assert await _stored(account_db, aid) == before


@pytest.fixture
async def client(account_db, monkeypatch):
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_login_db_connection] = lambda: account_db
    app.dependency_overrides[api.get_auth_principal] = lambda: SimpleNamespace(user_id=OWNER, roles=["admin"])
    app.dependency_overrides[api.get_org_policy_from_principal] = lambda: {"enabled_providers": ["notion"]}
    monkeypatch.setenv("CONNECTOR_REDIRECT_BASE_URL", "https://example.test")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://example.test") as http:
        yield http


async def test_browse_stops_before_provider_on_unreadable_envelope(account_db, client, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", _new_key())
    aid = await _create(account_db)
    monkeypatch.delenv("WORKFLOWS_ARTIFACT_ENC_KEY")
    contacted = []

    async def list_sources(*args, **kwargs):
        contacted.append(True)
        return [], None

    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _: SimpleNamespace(list_sources=list_sources))
    result = await client.get("/connectors/providers/notion/sources/browse", params={"account_id": aid})
    assert not contacted
    assert result.status_code == 503
    assert result.json()["detail"] == "Connector credentials unavailable"


async def test_callback_rejects_failed_configured_encryption(account_db, client, monkeypatch):
    state = token_urlsafe(20)
    await svc.create_oauth_state(account_db, OWNER, "notion", state)
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(15)).decode("ascii"))

    async def exchange_code(*args):
        return {"access_token": token_urlsafe(20), "refresh_token": token_urlsafe(20)}

    monkeypatch.setattr(
        External_Sources, "get_connector_by_name", lambda _: SimpleNamespace(exchange_code=exchange_code)
    )
    result = await client.get(
        "/connectors/providers/notion/callback", params={"state": state, "code": token_urlsafe(20)}
    )
    assert result.status_code == 503
    assert result.json()["detail"] == "Connector credential storage unavailable"
    assert await svc.list_accounts(account_db, OWNER) == []


async def test_plaintext_partial_refresh_preserves_access_and_scope(account_db):
    original = token_urlsafe(20)
    aid = await _create(account_db, access_token=original, scope="read")
    refresh = token_urlsafe(20)
    assert await svc.update_account_tokens(account_db, OWNER, aid, {"refresh_token": refresh})
    loaded = await svc.get_account_tokens(account_db, OWNER, aid)
    assert (loaded["access_token"], loaded["refresh_token"]) == (original, refresh)
    assert loaded["scope"] == "read"
