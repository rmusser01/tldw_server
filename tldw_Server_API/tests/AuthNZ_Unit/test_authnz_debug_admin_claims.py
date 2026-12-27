from typing import Optional

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import authnz_debug as debug_mod
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal


def _build_app_with_overrides(
    principal: Optional[AuthPrincipal],
    *,
    fail_with_401: bool = False,
) -> FastAPI:
    app = FastAPI()
    app.include_router(debug_mod.router, prefix="/api/v1")

    async def _fake_get_auth_principal(request: Request) -> AuthPrincipal:  # type: ignore[override]
        if fail_with_401:
            raise HTTPException(
                status_code=401,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        assert principal is not None
        return principal

    app.dependency_overrides[auth_deps.get_auth_principal] = _fake_get_auth_principal
    return app


def _make_principal(
    *,
    is_admin: bool,
    roles: Optional[list[str]] = None,
    subject: Optional[str] = None,
) -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        subject=subject,
        token_type="access",
        jti=None,
        roles=roles or [],
        permissions=[],
        is_admin=is_admin,
        org_ids=[],
        team_ids=[],
    )


class _LoggerStub:
    def __init__(self) -> None:
        self.debugs: list[str] = []

    def debug(self, message: str, *args, **kwargs) -> None:
        if args or kwargs:
            message = message.format(*args, **kwargs)
        self.debugs.append(message)


class _BrokenAuthState:
    @property
    def auth(self):
        raise TypeError("auth context exploded at /private/authnz-debug.db")


@pytest.mark.asyncio
async def test_resolve_api_key_id_principal_fallback_log_is_sanitized(monkeypatch):
    request = type(
        "_Request",
        (),
        {
            "state": _BrokenAuthState(),
            "headers": {},
        },
    )()
    logger_stub = _LoggerStub()
    monkeypatch.setattr(debug_mod, "logger", logger_stub)

    resolved = await debug_mod._resolve_api_key_id(request, None)

    assert resolved == {"api_key_id": None, "user_id": None}
    assert logger_stub.debugs == [
        "_resolve_api_key_id: principal-first resolution failed, falling back",
    ]
    assert "auth context exploded" not in str(logger_stub.debugs)
    assert "/private/authnz-debug.db" not in str(logger_stub.debugs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/api/v1/authnz/debug/api-key-id", "/api/v1/authnz/debug/budget-summary"],
)
async def test_authnz_debug_401_when_principal_missing(path: str):
    app = _build_app_with_overrides(principal=None, fail_with_401=True)

    with TestClient(app) as client:
        resp = client.get(path)

    assert resp.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/api/v1/authnz/debug/api-key-id", "/api/v1/authnz/debug/budget-summary"],
)
async def test_authnz_debug_403_when_plain_admin(path: str):
    principal = _make_principal(is_admin=True, roles=["admin"])
    app = _build_app_with_overrides(principal=principal)

    with TestClient(app) as client:
        resp = client.get(path)

    assert resp.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/api/v1/authnz/debug/api-key-id", "/api/v1/authnz/debug/budget-summary"],
)
async def test_authnz_debug_403_when_not_admin(path: str):
    principal = _make_principal(is_admin=False, roles=["user"])
    app = _build_app_with_overrides(principal=principal)

    with TestClient(app) as client:
        resp = client.get(path)

    assert resp.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/api/v1/authnz/debug/api-key-id", "/api/v1/authnz/debug/budget-summary"],
)
async def test_authnz_debug_200_for_single_user_admin(path: str):
    principal = _make_principal(
        is_admin=True,
        roles=["admin"],
        subject="single_user",
    )
    app = _build_app_with_overrides(principal=principal)

    with TestClient(app) as client:
        resp = client.get(path)

    assert resp.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/api/v1/authnz/debug/api-key-id", "/api/v1/authnz/debug/budget-summary"],
)
@pytest.mark.parametrize("roles", [["super_admin"], ["owner"]])
async def test_authnz_debug_200_for_super_admin_or_owner(path: str, roles: list[str]):
    principal = _make_principal(is_admin=True, roles=roles)
    app = _build_app_with_overrides(principal=principal)

    with TestClient(app) as client:
        resp = client.get(path)

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_debug_key_targets_use_owned_records_and_measured_budgets(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from tldw_Server_API.app.core.AuthNZ import database, virtual_keys
    from tldw_Server_API.app.core.AuthNZ.repos import usage_repo
    from httpx import ASGITransport, AsyncClient
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    recorded = datetime.now(timezone.utc).replace(microsecond=150000)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return recorded.replace(microsecond=750000).astimezone(tz)

    monkeypatch.setattr(usage_repo, "datetime", FixedClock)
    path = tmp_path / "targets.db"
    settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{path}", JWT_SECRET_KEY="fixture-only-" * 4)
    pool = DatabasePool(settings)
    await pool.initialize()
    ensure_authnz_tables(path)
    async def get_pool():
        return pool

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    monkeypatch.setattr(virtual_keys, "get_db_pool", get_pool)
    try:
        user = await ensure_test_user(pool, 'debug-subject', 'debug-subject@example.test')
        for key, name, tokens in [(801, 'fixture alpha', 7), (802, 'fixture beta', 19)]:
            await pool.execute("INSERT INTO api_keys (id,user_id,key_hash,name,scope,key_prefix,is_virtual,llm_budget_day_tokens) VALUES (?,?,?,?,?,?,1,15)", key, user, f'fixture-hash-{key}', name, 'read', f'fixture-{key}')
            await pool.execute("INSERT INTO llm_usage_log (ts,user_id,key_id,endpoint,total_tokens,total_cost_usd) VALUES (?,?,?,?,?,?)", recorded.isoformat(), user, key, 'fixture', tokens, 0.025)
        target = f'/api/v1/authnz/debug/users/{user}/keys/'
        for role in ['owner', 'admin']:
            app = _build_app_with_overrides(_make_principal(is_admin=True, roles=[role]))
            async with AsyncClient(transport=ASGITransport(app), base_url='http://test') as client:
                first = await client.get(target + '801/budget')
                if role == 'admin':
                    assert first.status_code == 403
                    continue
                second = await client.get(target + '802/budget')
                assert (first.status_code, second.status_code) == (200, 200)
                assert (first.json()['name'], first.json()['day']['tokens'], first.json()['over_budget']) == ('fixture alpha', 7, False)
                assert (second.json()['name'], second.json()['month']['tokens'], second.json()['over_budget']) == ('fixture beta', 19, True)
                assert 'fixture-hash' not in first.text and 'key_hash' not in second.text
                assert (await client.get(target + '999/budget')).status_code == 404
                assert (await client.get('/api/v1/authnz/debug/users/9999/keys/801/budget')).status_code == 404
    finally:
        await pool.close()


@pytest.mark.parametrize(
    ("key_id", "limits", "reasons"),
    [
        (None, None, []),
        (7, None, []),
        (7, {"is_virtual": False, "llm_budget_day_tokens": 1}, []),
        (7, {"is_virtual": True, "llm_budget_day_tokens": 11, "llm_budget_month_usd": 2.1}, []),
        (
            7,
            {
                "is_virtual": True,
                "llm_budget_day_tokens": 10,
                "llm_budget_day_usd": 1.0,
                "llm_budget_month_tokens": 20,
                "llm_budget_month_usd": 2.0,
            },
            [
                "day_tokens_exceeded:10/10",
                "day_usd_exceeded:1.0/1.0",
                "month_tokens_exceeded:20/20",
                "month_usd_exceeded:2.0/2.0",
            ],
        ),
    ],
)
def test_budget_summary_uses_the_displayed_usage_once(monkeypatch, key_id, limits, reasons):
    """A subsequent read crosses the limit and must not influence the current response."""
    from unittest.mock import AsyncMock

    app = _build_app_with_overrides(_make_principal(is_admin=True, roles=["owner"]))
    monkeypatch.setattr(debug_mod, "_resolve_api_key_id", AsyncMock(return_value={"api_key_id": key_id}))
    day = {"tokens": 10, "usd": 1.0}
    month = {"tokens": 20, "usd": 2.0}
    newer = {"tokens": 50, "usd": 5.0}
    reads = {
        "get_key_limits": AsyncMock(return_value=limits),
        "summarize_usage_for_key_day": AsyncMock(side_effect=[day, newer]),
        "summarize_usage_for_key_month": AsyncMock(side_effect=[month, newer]),
    }
    for name, read in reads.items():
        monkeypatch.setattr(debug_mod._virtual_keys, name, read)
    with TestClient(app) as client:
        response = client.get("/api/v1/authnz/debug/budget-summary")
    assert response.status_code == 200  # nosec B101
    if key_id is None:
        assert response.json() == {"status": "ok", "api_key_id": None, "message": "no api key resolved"}  # nosec B101
        for read in reads.values():
            read.assert_not_awaited()
        return
    assert response.json() == {  # nosec B101
        "status": "ok",
        "api_key_id": key_id,
        "limits": limits,
        "day": day,
        "month": month,
        "over_budget": bool(reasons),
        "reasons": reasons,
    }
    for read in reads.values():
        read.assert_awaited_once_with(key_id)
