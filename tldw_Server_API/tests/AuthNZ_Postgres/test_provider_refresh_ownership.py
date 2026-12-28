"""Concurrency contracts for OpenAI refresh publication in a real PostgreSQL store."""

from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import user_keys
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.Provider_Credentials import byok_runtime
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import (
    AuthnzUserProviderSecretsRepo,
)
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import (
    decrypt_byok_payload,
    dumps_envelope,
    encrypt_byok_payload,
    loads_envelope,
)
from tldw_Server_API.tests.AuthNZ_Postgres.test_byok_oauth_endpoints_pg import (
    _b64_key,
    _create_postgres_runtime_scope,
    _insert_postgres_user_payload,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration, pytest.mark.concurrent]


@pytest.fixture
async def expired_account(test_db_pool, monkeypatch):
    """Seed both sources and replace only the provider exchange and pool locator."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("BYOK_ENABLED", "1")
    monkeypatch.setenv("BYOK_ENCRYPTION_KEY", _b64_key(b"k"))
    monkeypatch.setenv("OPENAI_OAUTH_ENABLED", "1")
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_ID", "fixture-client")
    monkeypatch.setenv("OPENAI_OAUTH_CLIENT_SECRET", secrets.token_hex(16))
    monkeypatch.setenv("OPENAI_OAUTH_AUTH_URL", "https://provider.invalid/authorize")
    monkeypatch.setenv("OPENAI_OAUTH_REDIRECT_URI", "https://app.invalid/return")
    monkeypatch.setenv("OPENAI_OAUTH_TOKEN_URL", "https://provider.invalid/token")
    monkeypatch.setenv("OPENAI_OAUTH_REFRESH_LOCK_BACKEND", "db")
    reset_settings()
    monkeypatch.setattr(byok_runtime, "get_db_pool", AsyncMock(return_value=test_db_pool))
    user_id, _, _ = await _create_postgres_runtime_scope(test_db_pool)
    payload = {
        "credential_version": 2,
        "active_auth_source": "oauth",
        "credentials": {
            "api_key": {"api_key": secrets.token_hex(16)},
            "oauth": {
                "access_token": secrets.token_hex(16),
                "refresh_token": secrets.token_hex(16),
                "expires_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
            },
        },
    }
    await _insert_postgres_user_payload(test_db_pool, user_id=user_id, provider="openai", payload=payload)
    try:
        yield user_id, payload
    finally:
        reset_settings()


async def _resolve(user_id: int):
    """Invoke the public resolver with no configured fallback."""
    return await byok_runtime.resolve_byok_credentials(
        "openai", user_id=user_id, team_ids=[], org_ids=[], server_config_snapshot={}
    )


@pytest.mark.parametrize("backend", ["db", "redis"])
async def test_overlapping_resolvers_use_one_published_rotation(
    expired_account, test_db_pool, monkeypatch, backend: str
) -> None:
    """Both resolutions must read stale state before the first owner publishes."""
    user_id, payload = expired_account
    monkeypatch.setenv("OPENAI_OAUTH_REFRESH_LOCK_BACKEND", backend)
    monkeypatch.setattr(byok_runtime, "_get_openai_refresh_lock", Mock(side_effect=AssertionError))
    owners = {}

    class RedisClient:
        """Model shared lease ownership with independent clients."""

        async def set(self, key, owner, *, nx, ex):
            assert nx and ex > 0
            return owners.setdefault(key, owner) == owner

        async def eval(self, _script, _count, key, owner, *renewal):
            if owners.get(key) != owner:
                return 0
            if not renewal:
                del owners[key]
            return 1

        async def aclose(self):
            pass

    clients = Mock(side_effect=RedisClient)
    monkeypatch.setattr(byok_runtime, "_openai_oauth_redis_client", clients)
    both_read = asyncio.Barrier(2)
    original_lock = byok_runtime.openai_credential_mutation_lock

    @asynccontextmanager
    async def contend(**kwargs):
        await both_read.wait()
        async with original_lock(**kwargs) as repo:
            yield repo

    monkeypatch.setattr(byok_runtime, "openai_credential_mutation_lock", contend)
    rotated = {"access_token": secrets.token_hex(16), "refresh_token": secrets.token_hex(16), "expires_in": 7200}
    exchange = AsyncMock(return_value=rotated)
    monkeypatch.setattr(byok_runtime, "_openai_oauth_token_refresh", exchange)
    async with asyncio.timeout(15):
        first, second = await asyncio.gather(_resolve(user_id), _resolve(user_id))

    assert first.api_key == second.api_key == rotated["access_token"]
    exchange.assert_awaited_once()
    assert exchange.await_args.kwargs["refresh_token"] == payload["credentials"]["oauth"]["refresh_token"]
    assert clients.call_count == (2 if backend == "redis" else 0)
    assert not owners
    row = await AuthnzUserProviderSecretsRepo(test_db_pool).fetch_secret_for_user(user_id, "openai")
    stored = decrypt_byok_payload(loads_envelope(row["encrypted_blob"]))
    assert stored["active_auth_source"] == "oauth"
    assert stored["credentials"]["oauth"]["refresh_token"] == rotated["refresh_token"]
    assert stored["credentials"]["api_key"] == payload["credentials"]["api_key"]


@pytest.mark.parametrize("source", ["runtime", "manual"])
@pytest.mark.parametrize("edit", ["disconnect", "switch", "replace"])
async def test_inflight_refresh_cannot_replace_an_independent_edit(
    expired_account, test_db_pool, monkeypatch, edit: str, source: str
) -> None:
    """A separately committed envelope must win even if a writer uses a different lock."""
    user_id, payload = expired_account
    writer = AuthnzUserProviderSecretsRepo(test_db_pool)
    replacement = {"api_key": secrets.token_hex(16)}
    if edit != "replace":
        payload["active_auth_source"] = "api_key"
        if edit == "disconnect":
            del payload["credentials"]["oauth"]
        replacement = payload

    async def exchange(**_kwargs):
        # Commit through an independent handle between the owner's read and CAS.
        await writer.upsert_secret(
            user_id=user_id,
            provider="openai",
            encrypted_blob=dumps_envelope(encrypt_byok_payload(replacement)),
            key_hint=None,
            metadata=None,
            updated_at=datetime.now(timezone.utc),
            updated_by=user_id,
            created_by=user_id,
        )
        return {"access_token": secrets.token_hex(16), "refresh_token": secrets.token_hex(16), "expires_in": 7200}

    request = AsyncMock(side_effect=exchange)
    async with asyncio.timeout(15):
        if source == "runtime":
            monkeypatch.setattr(byok_runtime, "_openai_oauth_token_refresh", request)
            with pytest.raises(byok_runtime.ByokResolutionError) as error:
                await _resolve(user_id)
            assert error.value.code == "invalid_provider_credentials"
        else:
            app = FastAPI()
            app.include_router(user_keys.router, prefix="/api/v1")
            app.dependency_overrides[user_keys.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=user_id)
            monkeypatch.setattr(
                user_keys, "_get_user_repo", AsyncMock(return_value=AuthnzUserProviderSecretsRepo(test_db_pool))
            )
            monkeypatch.setattr(user_keys, "_openai_oauth_token_exchange", request)
            monkeypatch.setattr(user_keys, "_emit_openai_oauth_audit_event", AsyncMock())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                result = await client.post("/api/v1/users/keys/openai/oauth/refresh")
            if edit == "switch":
                assert result.status_code == 409
                assert result.json() == {"detail": "OAuth credential changed during refresh"}
            else:
                assert result.status_code == 404
                assert result.json() == {"detail": "OAuth credential not found"}
    request.assert_awaited_once()
    row = await writer.fetch_secret_for_user(user_id, "openai")
    assert decrypt_byok_payload(loads_envelope(row["encrypted_blob"])) == replacement
    resolved = await _resolve(user_id)
    assert resolved.api_key == (
        replacement["api_key"] if edit == "replace" else payload["credentials"]["api_key"]["api_key"]
    )
