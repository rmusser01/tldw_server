"""Exercise live governor snapshots through ingress and both chat limiters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import yaml
from fastapi import FastAPI, HTTPException, Request
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.Character_Chat import character_rate_limiter as character
from tldw_Server_API.app.core.Chat import rate_limiter as chat
from tldw_Server_API.app.core.Resource_Governance import authnz_policy_store
from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware
from tldw_Server_API.app.core.Resource_Governance.seed_helpers import seed_rg_policies_postgres
from tldw_Server_API.app.services.startup_resource_governor import init_resource_governor

pytestmark = [pytest.mark.asyncio, pytest.mark.rate_limit, pytest.mark.integration]

_CHAT = "/api/v1/chat/completions"
_SHARED = "/api/v1/chat/shared"
_CHARACTER = "/api/v1/chat/character"
_SAME = "/api/v1/characters/create"


def _policies(limit: int) -> dict:
    return {
        "chat.default": {"requests": {"rpm": 120}, "tokens": {"per_min": limit}},
        "character_chat.default": {"requests": {"rpm": limit}},
    }


def _write(path: Path, limit: int) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "policies": _policies(limit),
                "route_map": {"by_path": {"/api/v1/chat/*": "chat.default", _SAME: "character_chat.default"}},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def policy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "policy.yaml"
    _write(path, 20)
    monkeypatch.setenv("RG_POLICY_PATH", str(path))
    monkeypatch.setenv("RG_POLICY_STORE", "file")
    monkeypatch.setenv("RG_BACKEND", "memory")
    monkeypatch.setenv("RG_ENABLED", "1")
    monkeypatch.setenv("RG_POLICY_RELOAD_ENABLED", "0")
    monkeypatch.setenv("RG_CHARACTER_CHAT_ENFORCE_REQUESTS", "1")
    monkeypatch.delenv("RG_CHARACTER_CHAT_POLICY_ID", raising=False)
    monkeypatch.delenv("RG_CHAT_POLICY_ID", raising=False)
    monkeypatch.setattr(RGSimpleMiddleware, "_principal_entity", AsyncMock(return_value="user:42"))
    monkeypatch.setattr(chat, "_rg_chat_governor", None)
    monkeypatch.setattr(character, "_rg_char_governor", None)
    return path


async def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)
    limiter = chat.ConversationRateLimiter(chat.RateLimitConfig())
    char_limiter = character.CharacterRateLimiter()

    @app.post(_SHARED)
    async def shared() -> bool:
        allowed, _ = await limiter.check_rate_limit("42", estimated_tokens=5)
        if not allowed:
            raise HTTPException(status_code=429)
        return True

    @app.post(_CHAT)
    async def completion(request: Request) -> bool:
        from tldw_Server_API.app.core.Chat.completion_admission import _admit_chat_rate_limits

        request.state.user_id = 42
        state = SimpleNamespace(
            request=request,
            request_data=SimpleNamespace(max_completion_tokens=2),
            request_id=str(uuid4()),
            _estimated_request_tokens=3,
        )
        await _admit_chat_rate_limits(state, resolve_rate_limit_user_id=lambda: "42")
        await app.state.rg_governor.commit(state._rg_handle_id, actuals={"tokens": 5})
        return True

    @app.post(_SAME)
    @app.post(_CHARACTER)
    async def send(user_id: int = 42) -> dict:
        await char_limiter.check_message_send_rate(user_id)
        return await char_limiter.get_usage_stats(user_id)

    await init_resource_governor(app)
    return app


def _client(app: FastAPI) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("route", [_SHARED, _CHAT])
async def test_chat_file_reload_and_single_charge(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    app = await _app()
    gov = app.state.rg_governor
    reserve = AsyncMock(wraps=gov.reserve)
    monkeypatch.setattr(gov, "reserve", reserve)
    async with _client(app) as client:
        assert (await client.post(route)).status_code == 200
        _write(policy_path, 5)
        await app.state.rg_policy_loader.load_once()
        assert (await client.post(route)).status_code == 200
        assert (await client.post(route)).status_code == 429
        _write(policy_path, 20)
        await app.state.rg_policy_loader.load_once()
        assert (await client.post(route)).status_code == 200
    assert [call.args[0].categories for call in reserve.await_args_list] == [
        {"requests": {"units": 1}},
        {"tokens": {"units": 5}},
    ] * 4


async def test_character_reload_and_stats_follow_application(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = await _app()
    async with _client(app) as client:
        assert (await client.post(_CHARACTER)).json()["requests"]["remaining"] == 19
        _write(policy_path, 1)
        await app.state.rg_policy_loader.load_once()
        assert (await client.post(_CHARACTER)).json()["requests"]["remaining"] == 0
        denied = await client.post(_CHARACTER)
        assert denied.status_code == 429
        assert int(denied.headers["Retry-After"]) > 0
        monkeypatch.setenv("RG_CHARACTER_CHAT_ENFORCE_REQUESTS", "0")
        assert (await client.post(_CHARACTER)).status_code == 200


@pytest.mark.parametrize(("user_id", "charges"), [(42, ["user:42"]), (43, ["user:42", "user:43"])])
async def test_only_exact_character_ingress_charge_is_reused(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch, user_id: int, charges: list[str]
) -> None:
    _write(policy_path, 1)
    app = await _app()
    gov = app.state.rg_governor
    reserve = AsyncMock(wraps=gov.reserve)
    monkeypatch.setattr(gov, "reserve", reserve)
    async with _client(app) as client:
        response = await client.post(_SAME, params={"user_id": user_id})
    assert response.status_code == 200
    assert [call.args[0].entity for call in reserve.await_args_list] == charges
    assert response.json()["requests"]["remaining"] == 0


@pytest.mark.postgres
async def test_db_reload_preserves_startup_loader_and_both_limits(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch, test_db_pool: DatabasePool
) -> None:
    monkeypatch.setenv("RG_POLICY_STORE", "db")
    monkeypatch.setattr(authnz_policy_store, "get_db_pool", AsyncMock(return_value=test_db_pool))

    async def publish(limit: int) -> None:
        await seed_rg_policies_postgres(
            test_db_pool, [{"id": pid, "payload": payload} for pid, payload in _policies(limit).items()]
        )

    await publish(20)
    app = await _app()
    loader = app.state.rg_policy_loader
    async with _client(app) as client:
        assert (await client.post(_SHARED)).status_code == 200
        assert (await client.post(_CHARACTER)).status_code == 200
        await publish(1)
        await loader.load_once()
        assert app.state.rg_policy_loader is loader
        assert app.state.rg_policy_store == "db"
        # The governor clamps an oversized request to a full bucket. Both chat
        # paths must observe the same spent token after that first request.
        assert (await client.post(_SHARED)).status_code == 200
        assert (await client.post(_SHARED)).status_code == 429
        assert (await client.post(_CHAT)).status_code == 429
        assert (await client.post(_CHARACTER)).status_code == 200
        assert (await client.post(_CHARACTER)).status_code == 429


async def test_relative_path_does_not_detach_file_loader(policy_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core import config

    monkeypatch.setattr(config, "rg_repo_root", lambda: policy_path.parent)
    monkeypatch.setenv("RG_POLICY_PATH", policy_path.name)
    monkeypatch.chdir(policy_path.parent)
    app = await _app()
    initial = app.state.rg_policy_loader
    async with _client(app) as client:
        assert (await client.post(_SHARED)).status_code == 200
        assert app.state.rg_policy_loader is initial
        _write(policy_path, 5)
        await app.state.rg_policy_loader.load_once()
        assert (await client.post(_SHARED)).status_code == 200
        assert (await client.post(_SHARED)).status_code == 429


async def test_failed_request_restores_standalone_governor(policy_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = await _app()
    outside = object()
    monkeypatch.setattr(chat, "_rg_chat_governor", outside)
    monkeypatch.setattr(character, "_rg_char_governor", outside)

    @app.post("/api/v1/chat/fail")
    async def fail() -> None:
        assert await chat._get_chat_rg_governor() is app.state.rg_governor
        assert await character._get_character_rg_governor() is app.state.rg_governor
        raise RuntimeError("handler failed")

    async with _client(app) as client:
        with pytest.raises(RuntimeError, match="handler failed"):
            await client.post("/api/v1/chat/fail")
    assert await chat._get_chat_rg_governor() is outside
    assert await character._get_character_rg_governor() is outside


async def test_nested_app_restores_outer_request_budget(policy_path: Path) -> None:
    _write(policy_path, 5)
    outer = await _app()
    inner = await _app()
    limiter = chat.ConversationRateLimiter(chat.RateLimitConfig())

    @outer.post("/api/v1/chat/nested")
    async def nested() -> bool:
        async with _client(inner) as client:
            assert (await client.post(_SHARED)).status_code == 200
        allowed, _ = await limiter.check_rate_limit("42", estimated_tokens=5)
        return allowed

    async with _client(outer) as client:
        assert (await client.post("/api/v1/chat/nested")).json() is True
        assert (await client.post(_SHARED)).status_code == 429


async def test_disabled_governor_never_initializes_private_limits(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RG_ENABLED", "0")
    monkeypatch.setattr(chat, "is_test_mode", lambda: False)
    _write(policy_path, 1)
    app = await _app()
    async with _client(app) as client:
        for _ in range(2):
            assert (await client.post(_SHARED)).status_code == 200
            response = await client.post(_CHARACTER)
            assert response.json()["rate_limit_source"] == "disabled"
    assert app.state.rg_governor is None
    assert chat._rg_chat_governor is None
    assert character._rg_char_governor is None
