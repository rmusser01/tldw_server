from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user
from tldw_Server_API.tests.helpers.provider_keys import api_keys_source


def _chat_stub_response():
    return {
        "id": "chatcmpl-budget",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _override_chat_deps(app, monkeypatch, chacha_db_path: Path):
    import tldw_Server_API.app.api.v1.endpoints.chat as chat_endpoint
    from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as chacha_deps
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    monkeypatch.setattr('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', lambda **kwargs: _chat_stub_response())
    monkeypatch.setattr(config_llm_providers, "get_api_keys", api_keys_source({"openai": "test"}))

    async def _override_chacha_db_for_user(current_user=None):
        return CharactersRAGDB(db_path=chacha_db_path, client_id="test-llm-budget")

    app.dependency_overrides[chacha_deps.get_chacha_db_for_user] = _override_chacha_db_for_user


@pytest.mark.asyncio
async def test_llm_budget_middleware_returns_402_on_overage(tmp_path, monkeypatch, fresh_services):
    # Configure SQLite for AuthNZ
    monkeypatch.setenv('AUTH_MODE', 'multi_user')
    monkeypatch.setenv('JWT_SECRET_KEY', 'test-secret-key-for-budget-402-12345678901234567890')
    db_path = tmp_path / 'users.db'
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_path}')

    # Reset singletons and ensure schema
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    # Create a user through the guarded write path.
    user_id = await create_authnz_test_user(
        pool, username="budgetuser", email="budgetuser@example.com"
    )

    # Create a virtual key with small daily token budget and allow chat.completions
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()
    vk = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-budget",
        allowed_endpoints=["chat.completions"],
        budget_day_tokens=100,
    )
    key_id = vk['id']
    vkey = vk['key']

    # Insert usage that exceeds the daily token budget (150 >= 100)
    async with pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO llm_usage_log (
                ts, user_id, key_id, endpoint, operation, provider, model, status, latency_ms,
                prompt_tokens, completion_tokens, total_tokens,
                prompt_cost_usd, completion_cost_usd, total_cost_usd, currency, estimated
            ) VALUES (
                CURRENT_TIMESTAMP, ?, ?, 'api', 'chat', 'openai', 'gpt-4o-mini', 200, 100,
                50, 100, 150,
                0.02, 0.04, 0.06, 'USD', 0
            )
            """,
            (user_id, key_id),
        )

    # Prepare TestClient and disable CSRF for this test
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    app_settings['CSRF_ENABLED'] = False

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat/completions",
            headers={"X-API-KEY": vkey, "Content-Type": "application/json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert r.status_code == 402, r.text
        body = r.json()
        assert body.get("error") == "budget_exceeded"
        principal = (body.get("details") or {}).get("principal") or {}
        assert principal.get("api_key_id") == key_id
        assert principal.get("user_id") == user_id


def _record_budget_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Count the real repository calls without replacing queries or their results."""
    from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
    from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

    reads = []

    def track(repo, name):
        original = getattr(repo, name)

        async def counted(self, *args, **kwargs):
            reads.append((name, args[0] if args else kwargs["key_id"]))
            return await original(self, *args, **kwargs)

        monkeypatch.setattr(repo, name, counted)

    track(AuthnzApiKeysRepo, "fetch_key_limits")
    track(AuthnzUsageRepo, "summarize_key_day")
    track(AuthnzUsageRepo, "summarize_key_rolling_window")
    return reads


@pytest.mark.asyncio
async def test_llm_budget_allows_under_budget_chat_sqlite(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-for-budget-200-12345678901234567890")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users_under_budget.db'}")
    monkeypatch.setenv("VIRTUAL_KEYS_ENABLED", "true")
    monkeypatch.setenv("LLM_BUDGET_ENFORCE", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    user_id = await create_authnz_test_user(
        pool, username="budget_ok_user", email="budget_ok@example.com"
    )

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()
    vk = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-budget-ok",
        allowed_endpoints=["chat.completions"],
        budget_day_tokens=1000,
    )
    vkey = vk["key"]

    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as chacha_deps

    app_settings["CSRF_ENABLED"] = False
    _override_chat_deps(app, monkeypatch, tmp_path / "chacha_under_budget.db")
    reads = _record_budget_reads(monkeypatch)

    try:
        with TestClient(app) as client:
            r = client.post(
                "/api/v1/chat/completions",
                headers={"X-API-KEY": vkey, "Content-Type": "application/json"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200, r.text
            assert r.json().get("choices")
            assert reads == [
                ("fetch_key_limits", vk["id"]),
                ("summarize_key_day", vk["id"]),
                ("summarize_key_rolling_window", vk["id"]),
            ]
    finally:
        app.dependency_overrides.pop(chacha_deps.get_chacha_db_for_user, None)


@pytest.mark.asyncio
async def test_llm_budget_middleware_blocks_disallowed_endpoint_sqlite(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv('AUTH_MODE', 'multi_user')
    monkeypatch.setenv('JWT_SECRET_KEY', 'test-secret-key-for-endpoint-403-12345678901234567890')
    db_path = tmp_path / 'users_endpoint.db'
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_path}')

    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    user_id = await create_authnz_test_user(
        pool, username="endpointuser", email="endpointuser@example.com"
    )

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()
    vk = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-endpoint",
        allowed_endpoints=["chat.completions"],
        budget_day_tokens=1000,
    )
    vkey = vk['key']

    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    app_settings['CSRF_ENABLED'] = False

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/embeddings",
            headers={"X-API-KEY": vkey, "Content-Type": "application/json"},
            json={"model": "text-embedding-3-small", "input": "hello"},
        )
        assert r.status_code == 403, r.text
        assert "Endpoint 'embeddings' not allowed" in r.text


@pytest.mark.asyncio
async def test_llm_budget_middleware_enforces_usd_budgets_sqlite(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv('AUTH_MODE', 'multi_user')
    monkeypatch.setenv('JWT_SECRET_KEY', 'test-secret-key-for-usd-402-12345678901234567890')
    db_path = tmp_path / 'users_usd.db'
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_path}')

    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    # Create a user through the guarded write path.
    user_id = await create_authnz_test_user(
        pool, username="usduser", email="usduser@example.com"
    )

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()

    # Daily USD budget scenario
    vk_day = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-usd-day",
        allowed_endpoints=["chat.completions"],
        budget_day_usd=0.05,
    )
    key_day = vk_day['key']
    key_day_id = vk_day['id']

    async with pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO llm_usage_log (
                ts, user_id, key_id, endpoint, operation, provider, model, status, latency_ms,
                prompt_tokens, completion_tokens, total_tokens,
                prompt_cost_usd, completion_cost_usd, total_cost_usd, currency, estimated
            ) VALUES (
                CURRENT_TIMESTAMP, ?, ?, 'api', 'chat', 'openai', 'gpt-4o-mini', 200, 120,
                50, 50, 100,
                0.03, 0.04, 0.07, 'USD', 0
            )
            """,
            (user_id, key_day_id),
        )

    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    app_settings['CSRF_ENABLED'] = False

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat/completions",
            headers={"X-API-KEY": key_day, "Content-Type": "application/json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 402, r.text
        assert "budget_exceeded" in r.text

    # Monthly USD budget scenario (no daily limit set)
    vk_month = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-usd-month",
        allowed_endpoints=["chat.completions"],
        budget_month_usd=0.10,
    )
    key_month = vk_month['key']
    key_month_id = vk_month['id']

    month_ts = datetime.utcnow().replace(microsecond=0) - timedelta(days=2)
    async with pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO llm_usage_log (
                ts, user_id, key_id, endpoint, operation, provider, model, status, latency_ms,
                prompt_tokens, completion_tokens, total_tokens,
                prompt_cost_usd, completion_cost_usd, total_cost_usd, currency, estimated
            ) VALUES (
                ?, ?, ?, 'api', 'chat', 'openai', 'gpt-4o-mini', 200, 90,
                30, 30, 60,
                0.02, 0.10, 0.12, 'USD', 0
            )
            """,
            (month_ts.isoformat(), user_id, key_month_id),
        )

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat/completions",
            headers={"X-API-KEY": key_month, "Content-Type": "application/json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert r.status_code == 402, r.text
        assert "budget_exceeded" in r.text


@pytest.mark.asyncio
async def test_llm_budget_middleware_enforces_month_tokens_sqlite(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-for-month-tokens-12345678901234567890")
    db_path = tmp_path / "users_month_tokens.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    user_id = await create_authnz_test_user(
        pool, username="monthtok_user", email="monthtok@example.com"
    )

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()
    vk = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-month-tokens",
        allowed_endpoints=["chat.completions"],
        budget_month_tokens=50,
    )
    key_id = vk["id"]
    vkey = vk["key"]

    month_ts = datetime.utcnow().replace(microsecond=0) - timedelta(days=2)
    async with pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO llm_usage_log (
                ts, user_id, key_id, endpoint, operation, provider, model, status, latency_ms,
                prompt_tokens, completion_tokens, total_tokens,
                prompt_cost_usd, completion_cost_usd, total_cost_usd, currency, estimated
            ) VALUES (
                ?, ?, ?, 'api', 'chat', 'openai', 'gpt-4o-mini', 200, 90,
                20, 40, 60,
                0.01, 0.02, 0.03, 'USD', 0
            )
            """,
            (month_ts.isoformat(), user_id, key_id),
        )

    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    app_settings["CSRF_ENABLED"] = False

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/chat/completions",
            headers={"X-API-KEY": vkey, "Content-Type": "application/json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 402, r.text
        assert "budget_exceeded" in r.text


@pytest.mark.asyncio
async def test_llm_budget_middleware_returns_402_on_embeddings_overage(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv('AUTH_MODE', 'multi_user')
    monkeypatch.setenv('JWT_SECRET_KEY', 'test-secret-key-for-embeddings-402-12345678901234567890')
    db_path = tmp_path / 'users_embeddings.db'
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_path}')

    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))

    user_id = await create_authnz_test_user(
        pool, username="embeduser", email="embeduser@example.com"
    )

    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    mgr = APIKeyManager()
    await mgr.initialize()
    vk = await mgr.create_virtual_key(
        user_id=user_id,
        name="vk-embed-budget",
        allowed_endpoints=["embeddings"],
        budget_day_tokens=50,
    )
    key_id = vk['id']
    vkey = vk['key']

    async with pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO llm_usage_log (
                ts, user_id, key_id, endpoint, operation, provider, model, status, latency_ms,
                prompt_tokens, completion_tokens, total_tokens,
                prompt_cost_usd, completion_cost_usd, total_cost_usd, currency, estimated
            ) VALUES (
                CURRENT_TIMESTAMP, ?, ?, 'api', 'embeddings', 'openai', 'text-embedding-3-small', 200, 80,
                30, 30, 60,
                0.01, 0.02, 0.03, 'USD', 0
            )
            """,
            (user_id, key_id),
        )

    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.config import settings as app_settings
    app_settings['CSRF_ENABLED'] = False

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/embeddings",
            headers={"X-API-KEY": vkey, "Content-Type": "application/json"},
            json={"model": "text-embedding-3-small", "input": "hello world"},
        )
        assert r.status_code == 402, r.text
        body = r.json()
        assert body.get("error") == "budget_exceeded"
        details = body.get("details") or {}
        principal = details.get("principal") or {}
        assert principal.get("api_key_id") == key_id
        assert principal.get("user_id") == user_id
        day = details.get("day") or {}
        assert day.get("tokens") in (60, "60", 60.0)
        assert day.get("usd") in (0.03, "0.03", 0.03)
