"""Messages routes with real BYOK storage, credential lifecycle and provider adapters."""

from __future__ import annotations

import base64
import json
import secrets
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from tldw_Server_API.app.api.v1.endpoints import messages
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.LLM_Calls.providers import openai_adapter
from tldw_Server_API.app.core.Provider_Credentials import (
    byok_runtime,
    provider_credential_runtime,
    user_provider_secrets,
)
from tldw_Server_API.app.core.Provider_Credentials import (
    llm_provider_overrides as overrides,
)
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import AuthnzOrgProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import (
    AuthnzUserProviderSecretsRepo,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_provider_scope_resolution_sqlite import seed_scope_state
from tldw_Server_API.tests.Chat.unit.test_messages_native_usage_recording import NATIVE_RESPONSE, STREAM_FRAMES
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

ALIASES = ("/api/v1/messages", "/v1/messages")
MODELS = {"anthropic": "claude-3-sonnet-20240229", "openai": "gpt-4o-mini"}
INPUT = [{"role": "user", "content": "hi"}]


class Provider:
    """Serve both provider wire formats beneath the real HTTP clients."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.reject = False

    def reply(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.reject:
            return httpx.Response(403, json={"error": "provider rejected request"})
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 3})
        native = request.url.path.endswith("/messages")
        if json.loads(request.content).get("stream"):
            text = "".join(STREAM_FRAMES) if native else (
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=NATIVE_RESPONSE if native else {
            "id": "chatcmpl-1",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Provider:
    """Keep model discovery and both generation transports local."""
    server = Provider()
    transport = httpx.MockTransport(server.reply)

    def async_client(**_: object) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport)

    def sync_client(**_: object) -> httpx.Client:
        return httpx.Client(transport=transport)

    monkeypatch.setattr(http_client, "create_async_client", async_client)
    monkeypatch.setattr(openai_adapter, "http_client_factory", sync_client)
    monkeypatch.setenv("LLM_ADAPTERS_NATIVE_HTTP_OPENAI", "1")

    def discover(*args, **kwargs):
        return SimpleNamespace(status="ready", models=tuple(MODELS.values()))

    monkeypatch.setattr(chat_service, "discover_provider_models", discover)
    monkeypatch.setattr(gateway, "discover_provider_models", discover)
    monkeypatch.setattr(provider_credential_runtime, "load_server_config_snapshot", dict)
    return server


@pytest.fixture
async def account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SimpleNamespace]:
    """Record repository calls while exercising the actual encrypted SQLite rows."""
    settings = Settings(
        AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'messages.db'}",
        BYOK_ENCRYPTION_KEY=base64.b64encode(secrets.token_bytes(32)).decode(),
    )
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        user_id = await ensure_test_user(pool, "messages-key-owner")
        repo = AuthnzUserProviderSecretsRepo(pool)
        lookup = AsyncMock(return_value=repo)
        refresh = AsyncMock()
        write = AsyncMock(wraps=repo.touch_last_used)
        monkeypatch.setattr(repo, "touch_last_used", write)
        monkeypatch.setattr(user_provider_secrets, "get_settings", lambda: settings)
        monkeypatch.setattr(byok_runtime, "is_byok_enabled", lambda: True)
        monkeypatch.setattr(byok_runtime, "_get_user_repo", lookup)
        monkeypatch.setattr(byok_runtime, "_openai_oauth_token_refresh", refresh)
        monkeypatch.setenv("BYOK_LAST_USED_THROTTLE_SECONDS", "600")
        yield SimpleNamespace(user_id=user_id, repo=repo, lookup=lookup, refresh=refresh, write=write)
    finally:
        await pool.close()


async def _install_key(account: SimpleNamespace, provider: str) -> str:
    key = secrets.token_hex(20)
    payload = user_provider_secrets.build_secret_payload(key)
    envelope = user_provider_secrets.encrypt_byok_payload(payload)
    await account.repo.upsert_secret(
        user_id=account.user_id, provider=provider, encrypted_blob=user_provider_secrets.dumps_envelope(envelope),
        key_hint=key[-4:], metadata=None, updated_at=datetime.now(timezone.utc),
    )
    return key


@pytest.fixture
def app(account: SimpleNamespace) -> FastAPI:
    """Mount both aliases with an authenticated user and a local transport."""
    app = FastAPI()
    app.include_router(messages.router, prefix="/api/v1")
    app.include_router(messages.public_router)
    app.dependency_overrides[messages.get_request_user] = lambda: SimpleNamespace(id=account.user_id)
    app.dependency_overrides[messages.check_rate_limit] = lambda: None
    return app


@pytest.fixture
async def client(app: FastAPI, provider: Provider) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.mark.parametrize("path", ALIASES)
@pytest.mark.parametrize("has_key", [False, True])
async def test_unsupported_count_skips_credentials(client, provider, account, path, has_key):
    if has_key:
        await _install_key(account, "openai")
    response = await client.post(
        path + "/count_tokens", json={"model": "openai/gpt-4o-mini", "messages": INPUT},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "count_tokens is only supported for Anthropic-compatible providers."
    account.lookup.assert_not_awaited()
    account.refresh.assert_not_awaited()
    account.write.assert_not_awaited()
    assert provider.requests == []


@pytest.mark.parametrize("path", ALIASES)
@pytest.mark.parametrize("reason", ["provider_disabled", "model_denied"])
async def test_count_still_checks_policy_before_capability(client, provider, account, path, reason):
    policy = overrides.LLMProviderOverride(
        provider="openai", is_enabled=reason != "provider_disabled", denied_models=["gpt-4o-mini"],
    )
    overrides.set_llm_provider_overrides_cache_for_tests({"openai": policy})
    response = await client.post(path + "/count_tokens", json={"model": "openai/gpt-4o-mini", "messages": INPUT})
    assert response.status_code == 403
    assert response.json()["detail"]["error_code"] == reason
    account.lookup.assert_not_awaited()
    assert provider.requests == []


@pytest.mark.parametrize("path", ALIASES)
async def test_supported_count_requires_credentials(client, provider, account, path):
    response = await client.post(
        path + "/count_tokens", json={"model": "anthropic/" + MODELS["anthropic"], "messages": INPUT},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "missing_provider_credentials"
    account.write.assert_not_awaited()
    assert provider.requests == []


@pytest.mark.parametrize("dependency,status", [(messages.get_request_user, 401), (messages.check_rate_limit, 429)])
async def test_unsupported_count_keeps_route_guards(client, app, account, dependency, status):
    def refuse():
        raise HTTPException(status_code=status, detail="route denied")

    app.dependency_overrides[dependency] = refuse
    for alias in ALIASES:
        response = await client.post(alias + "/count_tokens", json={"model": "openai/gpt-4o-mini", "messages": INPUT})
        assert response.status_code == status
        assert response.json()["detail"] == "route denied"
    account.lookup.assert_not_awaited()


SURFACES = [
    ("anthropic", False, "/count_tokens"),
    ("anthropic", False, ""),
    ("anthropic", True, ""),
    ("openai", False, ""),
    ("openai", True, ""),
]


async def _request(client: httpx.AsyncClient, alias: str, name: str, stream: bool, suffix: str) -> httpx.Response:
    payload = {"model": f"{name}/{MODELS[name]}", "messages": INPUT}
    if stream:
        payload["stream"] = True
    return await client.post(alias + suffix, json=payload)


def _assert_success(response: httpx.Response, stream: bool, suffix: str) -> None:
    assert response.status_code == 200, response.text
    if stream:
        assert response.text.count("event: message_stop") == 1
        assert "event: error" not in response.text
    elif suffix:
        assert response.json() == {"input_tokens": 3}
    else:
        assert response.json()["type"] == "message"


@pytest.mark.parametrize("name,stream,suffix", SURFACES)
async def test_each_success_uses_selected_key_once_and_throttles_across_aliases(
    client, provider, account, name, stream, suffix,
):
    key = await _install_key(account, name)
    for index, alias in enumerate(ALIASES, start=1):
        response = await _request(client, alias, name, stream, suffix)
        _assert_success(response, stream, suffix)
        assert len(provider.requests) == index
        headers = provider.requests[-1].headers
        if name == "openai":
            assert headers["authorization"] == "Bearer " + key
        else:
            assert headers["x-api-key"] == key
        row = await account.repo.fetch_secret_for_user(account.user_id, name)
        assert row["last_used_at"] is not None
        account.write.assert_awaited_once()


@pytest.mark.parametrize("name,stream,suffix", SURFACES)
async def test_usage_store_failure_keeps_success_without_resending(client, provider, account, name, stream, suffix):
    await _install_key(account, name)
    account.write.side_effect = OSError("usage write unavailable")
    response = await _request(client, ALIASES[1], name, stream, suffix)
    _assert_success(response, stream, suffix)
    assert len(provider.requests) == 1
    # The runtime allows one retry of a failed metadata update.
    assert account.write.await_count == 2


@pytest.mark.parametrize("name,stream,suffix", SURFACES)
async def test_rejected_provider_result_does_not_mark_key(client, provider, account, name, stream, suffix):
    await _install_key(account, name)
    provider.reject = True
    response = await _request(client, ALIASES[0], name, stream, suffix)
    if stream and name == "openai":
        assert "event: error" in response.text
        assert "event: message_stop" not in response.text
    else:
        assert response.status_code == 502
    assert len(provider.requests) == 1
    account.write.assert_not_awaited()


@pytest.mark.parametrize("name,stream,suffix", SURFACES)
async def test_server_key_never_updates_user_usage(client, provider, account, monkeypatch, name, stream, suffix):
    monkeypatch.setattr(byok_runtime, "is_byok_enabled", lambda: False)
    overrides.set_llm_provider_overrides_cache_for_tests({
        name: overrides.LLMProviderOverride(provider=name, api_key=secrets.token_hex(20)),
    })
    response = await _request(client, ALIASES[0], name, stream, suffix)
    _assert_success(response, stream, suffix)
    assert len(provider.requests) == 1
    account.lookup.assert_not_awaited()
    account.write.assert_not_awaited()


@pytest.mark.parametrize("scope,name", [("org", "openai"), ("team", "anthropic")])
async def test_stream_updates_only_the_active_shared_credential(client, app, account, monkeypatch, scope, name):
    state = await seed_scope_state(account.repo.db_pool)
    shared = AuthnzOrgProviderSecretsRepo(account.repo.db_pool)
    monkeypatch.setattr(byok_runtime, "_get_org_repo", AsyncMock(return_value=shared))

    async def active_member(request: Request) -> SimpleNamespace:
        request.state.org_ids = [state["org"]]
        request.state.active_org_id = state["org"]
        if scope == "team":
            request.state.team_ids = [state["team"]]
            request.state.active_team_id = state["team"]
        return SimpleNamespace(id=state["user"])

    app.dependency_overrides[messages.get_request_user] = active_member
    for kind in ("org", "team"):
        payload = user_provider_secrets.build_secret_payload(secrets.token_hex(20))
        envelope = user_provider_secrets.encrypt_byok_payload(payload)
        await shared.upsert_secret(
            scope_type=kind, scope_id=state[kind], provider=name,
            encrypted_blob=user_provider_secrets.dumps_envelope(envelope),
            key_hint=None, metadata=None, updated_at=datetime.now(timezone.utc),
        )

    response = await _request(client, ALIASES[1], name, True, "")
    _assert_success(response, True, "")
    for kind in ("org", "team"):
        row = await shared.fetch_secret(kind, state[kind], name)
        assert (row["last_used_at"] is not None) == (kind == scope)
    account.write.assert_not_awaited()
