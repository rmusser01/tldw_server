"""Middleware and guard share one decision only within its original request."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services
from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.Usage.llm_budget_guard import enforce_llm_budget
from tldw_Server_API.app.core.Usage.llm_budget_middleware import LLMBudgetMiddleware
from tldw_Server_API.tests.AuthNZ_SQLite.test_llm_budget_402_sqlite import _record_budget_reads
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_CHAT = "/api/v1/chat/completions"


@pytest.fixture
async def budget_key(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-budget-request-decision-12345678901234567890")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("VIRTUAL_KEYS_ENABLED", "true")
    monkeypatch.setenv("LLM_BUDGET_ENFORCE", "true")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    user_id = await ensure_test_user(pool, "budget_decision")
    manager = APIKeyManager(pool)
    await manager.initialize()
    key = await manager.create_virtual_key(
        user_id=user_id,
        name="budget",
        allowed_endpoints=["chat.completions"],
        allowed_models=["test-model"],
        budget_day_tokens=100,
    )
    try:
        yield manager, user_id, key
    finally:
        await shutdown_all_audit_services()
        reset_settings()


def _app(*, middleware=True, before_guard=None):
    app = FastAPI()
    if middleware:
        app.add_middleware(LLMBudgetMiddleware)
    guards = [Depends(before_guard)] if before_guard else []
    guards.append(Depends(enforce_llm_budget))

    @app.post(_CHAT, dependencies=guards)
    async def chat(request: Request):
        return {"id": getattr(request.state, "api_key_id", None)}

    return app


async def _post(app, key):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(_CHAT, headers={"X-API-KEY": key["key"]}, json={"model": "test-model"})


def _one_decision(key):
    return [
        ("fetch_key_limits", key["id"]),
        ("summarize_key_day", key["id"]),
        ("summarize_key_rolling_window", key["id"]),
    ]


@pytest.mark.parametrize("middleware", [True, False])
async def test_each_request_reads_current_limits_once(budget_key, monkeypatch, middleware):
    manager, _, key = budget_key
    reads = _record_budget_reads(monkeypatch)
    app = _app(middleware=middleware)
    response = await _post(app, key)
    assert response.status_code == 200 and response.json() == {"id": key["id"]}
    assert reads == _one_decision(key)

    await manager.db_pool.execute("UPDATE api_keys SET llm_budget_day_tokens = 0 WHERE id = ?", key["id"])
    denied = await _post(app, key)
    assert denied.status_code == 402
    body = denied.json() if middleware else denied.json()["detail"]
    assert body["error"] == "budget_exceeded"
    assert body["details"]["reasons"] == ["day_tokens_exceeded:0/0"]
    assert reads == _one_decision(key) * 2


async def test_disabled_and_nonvirtual_requests_skip_usage_reads(budget_key, monkeypatch):
    manager, user_id, key = budget_key
    regular = await manager.create_api_key(user_id=user_id)
    reads = _record_budget_reads(monkeypatch)
    response = await _post(_app(), regular)
    assert response.status_code == 200
    assert reads == [("fetch_key_limits", regular["id"])]

    monkeypatch.setattr(get_settings(), "LLM_BUDGET_ENFORCE", False)
    response = await _post(_app(), key)
    assert response.status_code == 200 and response.json() == {"id": None}
    assert reads == [("fetch_key_limits", regular["id"])]


@pytest.mark.parametrize("change", ["key", "owner", "principal", "subject", "scope", "path", "method"])
async def test_guard_rechecks_after_identity_or_route_changes(budget_key, monkeypatch, change):
    manager, user_id, key = budget_key
    alternate = await manager.create_virtual_key(user_id=user_id, name="other", budget_day_tokens=0)
    reads = _record_budget_reads(monkeypatch)

    async def change_binding(request: Request):
        await manager.db_pool.execute("UPDATE api_keys SET llm_budget_day_tokens = 0 WHERE id = ?", key["id"])
        if change == "key":
            request.state.api_key_id = alternate["id"]
        elif change == "owner":
            request.state.user_id = user_id + 1
        elif change == "principal":
            request.state.auth = AuthContext(
                principal=AuthPrincipal(kind="api_key", api_key_id=key["id"], user_id=user_id + 1)
            )
        elif change == "subject":
            request.state.auth = AuthContext(
                principal=AuthPrincipal(kind="api_key", api_key_id=key["id"], user_id=user_id, subject="other")
            )
        elif change == "scope":
            request.scope = dict(request.scope)
        elif change == "path":
            request.scope["path"] = "/api/v1/embeddings"
        else:
            request.scope["method"] = "PUT"

    denied = await _post(_app(before_guard=change_binding), key)
    assert denied.status_code == 402
    assert reads == _one_decision(key) + _one_decision(alternate if change == "key" else key)


@pytest.mark.parametrize("fail_open", [True, False])
async def test_usage_failure_respects_configured_mode_once(budget_key, monkeypatch, fail_open):
    from tldw_Server_API.app.core.AuthNZ import virtual_keys

    _, _, key = budget_key
    calls = []

    async def unavailable(key_id):
        calls.append(key_id)
        raise RuntimeError("synthetic outage")

    monkeypatch.setenv("AUTH_BUDGET_FAIL_OPEN", str(int(fail_open)))
    monkeypatch.setattr(virtual_keys, "summarize_usage_for_key_day", unavailable)
    response = await _post(_app(), key)
    assert response.status_code == (200 if fail_open else 402)
    if not fail_open:
        assert response.json()["details"]["error"] == "budget_check_failed"
    assert calls == [key["id"]]


async def test_model_body_replayed_and_response_delivered_incrementally(budget_key, monkeypatch):
    _, _, key = budget_key
    reads = _record_budget_reads(monkeypatch)
    app = FastAPI()
    app.add_middleware(LLMBudgetMiddleware)
    first_sent = asyncio.Event()
    chunks = []

    @app.post(_CHAT, dependencies=[Depends(enforce_llm_budget)])
    async def chat(request: Request):
        payload = await request.body()

        async def stream():
            yield payload
            await first_sent.wait()
            yield b"done"

        return StreamingResponse(stream())

    body = [b'{"model":', b'"test-model"}']

    async def receive():
        if body:
            chunk = body.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(body)}
        await asyncio.Event().wait()

    async def send(message):
        if message.get("body"):
            chunks.append(message["body"])
            first_sent.set()

    scope = {
        "type": "http",
        "path": _CHAT,
        "method": "POST",
        "query_string": b"",
        "headers": [(b"x-api-key", key["key"].encode()), (b"content-type", b"application/json")],
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert chunks == [b'{"model":"test-model"}', b"done"]
    assert reads == _one_decision(key)


async def test_foreign_limits_cannot_authorize_another_key():
    from tldw_Server_API.app.core.AuthNZ.virtual_keys import is_key_over_budget

    with pytest.raises(ValueError, match="limits do not match"):
        await is_key_over_budget(1, limits={"id": 2, "is_virtual": False})
