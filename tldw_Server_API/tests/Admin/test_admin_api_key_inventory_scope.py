"""Exercise the mounted inventory, its role guard and per-page attribution on both stores."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI, Request

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.orgs_teams import add_org_member, create_organization_with_owner_membership
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_api_keys_tables_pg, ensure_usage_tables_pg
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.app.core.AuthNZ.repos import api_key_inventory_repo
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import fetch_value
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.AuthNZ.usage_logging_middleware import UsageLoggingMiddleware
from tldw_Server_API.app.services import admin_system_ops_service as ops
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
INVENTORY = "/api/v1/admin/api-keys/inventory"
RANKING = "/api/v1/admin/api-keys/usage/top"
SINGLE_KEY = "/api/v1/admin/api-keys/{}/usage"
EMBEDDED_IDS = ("a00000000001", "000000001234", "c00000000003", "d00000000004")


@pytest.fixture(params=["sqlite", "postgres"])
async def directory(request, tmp_path, monkeypatch, fresh_services):
    """Provide two organizations and an operator active in one and suspended in the other."""
    postgres = request.param == "postgres"
    url = request.getfixturevalue("pg_temp_db")["dsn"] if postgres else f"sqlite:///{tmp_path / 'auth.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "usage.json")
    reset_settings()
    pool = await get_db_pool()
    if postgres:
        assert await ensure_api_keys_tables_pg(pool)
        assert await ensure_usage_tables_pg(pool)
    else:
        ensure_authnz_tables(Path(pool.db_path))

    owner_a, owner_b, actor = [
        await create_authnz_test_user(pool, username=name, email=f"{name}@example.test")
        for name in ("owner-a", "owner-b", "operator")
    ]
    bootstrap = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    org_a, org_b = [
        (await create_organization_with_owner_membership(name=name, owner_user_id=owner, context=bootstrap))["id"]
        for name, owner in (("org-a", owner_a), ("org-b", owner_b))
    ]
    await add_org_member(org_id=org_a, user_id=actor, context=bootstrap)
    await add_org_member(org_id=org_b, user_id=actor, context=bootstrap)
    await add_org_member(org_id=org_a, user_id=owner_b, context=bootstrap)
    async with pool.transaction() as conn:
        # Simulate suspended historic memberships for both the operator and an otherwise active owner.
        for org, user in [(org_b, actor), (org_a, owner_b)]:
            if postgres:
                await _execute_membership_scope_sql(
                    conn, "UPDATE public.org_members SET status='suspended' WHERE org_id=$1 AND user_id=$2",
                    org, user, backend="postgres",
                )
            else:
                await _execute_membership_scope_sql(
                    conn, "UPDATE main.org_members SET status='suspended' WHERE org_id=? AND user_id=?",
                    (org, user), backend="sqlite",
                )
        keys = [
            await fetch_value(conn, postgres, """INSERT INTO api_keys(user_id,key_hash,key_prefix,key_id,scope,status)
                VALUES (?, ?, ?, ?, 'read', 'active') RETURNING id""",
                              [owner, f"fixture-hash-{i}", f"prefix-{i}", EMBEDDED_IDS[i]])
            for i, owner in enumerate([owner_a, owner_a, owner_a, owner_b])
        ]
    ledger = AuthnzUsageRepo(pool)
    for key, owner, tokens, cost in [(keys[0], owner_a, 7, 0.12), (keys[1], owner_a, 0, 0.0), (keys[3], owner_b, 999, 9.99)]:
        await ledger.insert_llm_usage_log(
            user_id=owner, key_id=key, endpoint="/api/v1/chat/completions",
            operation="chat", provider="test", model="fixture", status=200, latency_ms=5,
            prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens,
            prompt_cost_usd=cost, completion_cost_usd=0.0, total_cost_usd=cost,
        )
        # Stale file counters must have no influence on the retained ledger.
        ops.record_api_key_usage(str(key), prompt_tokens=tokens + 1, cost_usd=cost)
    app = FastAPI()
    app.include_router(admin.router, prefix="/api/v1")
    principal = AuthPrincipal(kind="user", user_id=actor, roles=["admin"])
    app.dependency_overrides[get_auth_principal] = lambda: principal
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, principal, (org_a, org_b), list(map(str, keys)), pool


async def test_selected_organization_usage_covers_only_authorized_page_keys(directory):
    client, principal, (org_a, org_b), keys, _ = directory
    for auth in ("jwt", "single_user"):
        if auth == "single_user":
            principal.kind, principal.subject = "api_key", "single_user"
        response = await client.get(INVENTORY, params={"org_id": org_a, "include_usage": True, "limit": 2})
        assert response.status_code == 200, response.text
        first = response.json()
        assert first["total"] == first["summary"]["active"] == 3
        assert [str(row["id"]) for row in first["items"]] == [keys[2], keys[1]]
        assert first["usage"] == {keys[1]: {"total_tokens": 0, "estimated_cost_usd": 0.0}}
        second = await client.get(INVENTORY, params={"org_id": org_a, "include_usage": True, "limit": 2, "page": 2})
        assert second.json()["usage"] == {keys[0]: {"total_tokens": 7, "estimated_cost_usd": 0.12}}
        other = await client.get(INVENTORY, params={"org_id": org_b, "include_usage": True})
        assert other.json()["usage"] == {keys[3]: {"total_tokens": 999, "estimated_cost_usd": 9.99}}


async def test_inventory_filters_use_the_real_authorized_scope_on_both_stores(directory):
    client, _, (org_a, org_b), keys, _ = directory
    for filters in ({"org_id": org_a, "q": "prefix-0", "status": "active"}, {"org_id": org_a, "q": keys[0]}):
        page = (await client.get(INVENTORY, params={"include_usage": True, **filters})).json()
        assert set(page["usage"]).issubset({str(row["id"]) for row in page["items"]})
        assert keys[0] in page["usage"]
    for filters in ({"q": "prefix-3"}, {"created_before": "2000-01-01"}, {"status": "revoked"}):
        page = (await client.get(INVENTORY, params={"org_id": org_a, "include_usage": True, **filters})).json()
        assert page["total"] == 0 and page["items"] == [] and page["usage"] == {}
        assert page["summary"]["active"] == 3
    assert (await client.get(INVENTORY, params={"org_id": org_b})).json()["usage"] is None
    global_ranking = await client.get(RANKING, params={"limit": 1})
    assert global_ranking.status_code == 200
    assert [row["key_id"] for row in global_ranking.json()["items"]] == [keys[3]]


async def test_mounted_admin_guard_denies_inventory_and_global_usage_to_unprivileged_user(directory):
    client, principal, (org_a, _), _, _ = directory
    principal.roles = ["user"]
    for url in (INVENTORY, RANKING):
        response = await client.get(url, params={"org_id": org_a, "include_usage": True})
        assert response.status_code == 403
        assert set(response.json()) == {"detail"}


async def test_scope_limited_actor_needs_active_membership_for_inventory_and_usage(directory):
    client, principal, (org_a, org_b), keys, _ = directory
    # A permission-bearing principal passes the mounted admin role guard but has no platform role.
    principal.roles, principal.permissions = ["user"], ["*"]
    denied = await client.get(INVENTORY, params={"org_id": org_b, "include_usage": True})
    assert denied.status_code == 200
    assert denied.json()["total"] == denied.json()["summary"]["examined"] == 0
    assert denied.json()["items"] == [] and denied.json()["usage"] == {}
    for params in ({"org_id": org_a}, {}):
        allowed = await client.get(INVENTORY, params={"include_usage": True, **params})
        assert allowed.status_code == 200
        assert set(allowed.json()["usage"]) == set(keys[:2])
        assert allowed.json()["total"] == 3
    assert (await client.get(RANKING)).status_code == 403


async def test_incomplete_attribution_keeps_the_authorized_inventory_usable(directory, monkeypatch):
    client, _, (org_a, _), _, _ = directory
    fetch_all = api_key_inventory_repo.fetch_all

    async def fetch_without_usage_table(conn, is_postgres, sql, args, columns):
        return await fetch_all(conn, is_postgres, sql.replace("FROM llm_usage_log", "FROM missing_usage_log"), args, columns)

    monkeypatch.setattr(api_key_inventory_repo, "fetch_all", fetch_without_usage_table)
    response = await client.get(INVENTORY, params={"org_id": org_a, "include_usage": True})
    assert response.status_code == 200
    assert response.json()["total"] == len(response.json()["items"]) == 3
    assert response.json()["usage"] is None


async def test_governor_counts_the_visible_users_retained_usage(directory, monkeypatch):
    from tldw_Server_API.app.services import governor_audiences

    _, principal, (org_a, _), _, pool = directory
    async with pool.transaction(read_only=True) as conn:
        rows = await governor_audiences.estimate_audiences(conn, principal, [("org", str(org_a))])

    assert rows == [{"scope": "org", "scope_id": str(org_a), "users": 2, "requests_24h": 2, "includes_user": None}]
    fetch_rows = governor_audiences.repository._rows

    async def fetch_without_roles(conn, postgres, sql, values=None):
        return await fetch_rows(conn, postgres, sql.replace("FROM user_roles", "FROM missing_user_roles"), values)

    monkeypatch.setattr(governor_audiences.repository, "_rows", fetch_without_roles)
    async with pool.transaction(read_only=True) as conn:
        estimates = await governor_audiences.estimate_audiences(conn, principal, [("role", "owner"), ("org", str(org_a))])

    assert estimates[0]["users"] is None
    assert estimates[1:] == rows


async def test_single_key_usage_preserves_platform_and_empty_key_reads(directory):
    client, principal, _, keys, _ = directory
    for kind, subject in [("user", None), ("api_key", "single_user")]:
        principal.kind, principal.subject = kind, subject
        response = await client.get(SINGLE_KEY.format(keys[3]))
        assert response.status_code == 200
        assert response.json()["total_tokens"] == 999
        assert response.json()["daily_snapshots"][0]["requests"] == 0
        unused = await client.get(SINGLE_KEY.format(keys[2]))
        assert unused.status_code == 200
        assert unused.json()["request_count"] == 0 and unused.json()["daily_snapshots"] == []
        unknown = await client.get(SINGLE_KEY.format("absent"))
        assert unknown.status_code == 404 and unknown.json() == {"detail": "API key not found"}


async def test_single_key_usage_requires_active_shared_membership_before_reading(directory, monkeypatch):
    client, principal, _, keys, _ = directory
    principal.roles, principal.permissions = ["user"], ["*"]
    for embedded_id in EMBEDDED_IDS[:2]:
        ops.record_api_key_usage(embedded_id, prompt_tokens=12)
    for identifier, expected in [(keys[0], 7), (EMBEDDED_IDS[0], 7), (EMBEDDED_IDS[1], 0)]:
        allowed = await client.get(SINGLE_KEY.format(identifier))
        assert allowed.status_code == 200
        assert allowed.json()["key_id"] == identifier and allowed.json()["total_tokens"] == expected

    # Historical counters alone cannot establish a registered key or an authorized owner.
    ops.record_api_key_usage("detached", prompt_tokens=1000)
    reader = AsyncMock(wraps=api_key_inventory_repo.key_usage)
    monkeypatch.setattr(api_key_inventory_repo, "key_usage", reader)
    for identifier in (keys[3], EMBEDDED_IDS[3], "detached", "999999999999999999999", "unknown"):
        denied = await client.get(SINGLE_KEY.format(identifier))
        assert denied.status_code == 404 and denied.json() == {"detail": "API key not found"}
    principal.permissions = []
    assert (await client.get(SINGLE_KEY.format(keys[0]))).status_code == 403
    reader.assert_not_called()


async def test_single_key_usage_rejects_an_ambiguous_legacy_identifier(directory, monkeypatch):
    client, principal, _, keys, _ = directory
    pool = await get_db_pool()
    await pool.execute("UPDATE api_keys SET key_id = ? WHERE id = ?", keys[0], int(keys[3]))
    principal.roles, principal.permissions = ["user"], ["*"]
    reader = AsyncMock(wraps=api_key_inventory_repo.key_usage)
    monkeypatch.setattr(api_key_inventory_repo, "key_usage", reader)
    ambiguous = await client.get(SINGLE_KEY.format(keys[0]))
    assert ambiguous.status_code == 404 and ambiguous.json() == {"detail": "API key not found"}
    reader.assert_not_called()


async def test_usage_logs_survive_restart_and_keep_requests_separate_from_model_calls(directory, monkeypatch):
    """Two requests and three model calls must never multiply each other's totals."""
    client, _, _, keys, pool = directory
    key = int(keys[0])
    owner = await pool.fetchval("SELECT user_id FROM api_keys WHERE id = ?", key)
    other = await pool.fetchval("SELECT user_id FROM api_keys WHERE id = ?", int(keys[3]))
    monkeypatch.setenv("USAGE_LOG_ENABLED", "true")
    reset_settings()
    traffic = FastAPI()
    traffic.add_middleware(UsageLoggingMiddleware)

    @traffic.post("/api/v1/chat/completions")
    async def account(request: Request, user_id: int, key_id: int | None = None):
        request.state.auth = AuthContext(principal=AuthPrincipal(
            kind="api_key" if key_id else "user", user_id=user_id, api_key_id=key_id,
        ))
        for _ in range(2 if key_id == key and user_id == owner else 1):
            await AuthnzUsageRepo(pool).insert_llm_usage_log(
                user_id=user_id, key_id=key_id, endpoint=request.url.path, operation="chat",
                provider="fixture", model="model", status=200, latency_ms=3,
                prompt_tokens=2, completion_tokens=3, total_tokens=5,
                prompt_cost_usd=0.01, completion_cost_usd=0.03, total_cost_usd=0.04,
            )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=traffic), base_url="http://test") as api:
        for params in ({"user_id": owner, "key_id": key}, {"user_id": owner}, {"user_id": other, "key_id": key}):
            response = await api.post("/api/v1/chat/completions", params=params)
            assert response.status_code == 200
    await AuthnzUsageRepo(pool).insert_usage_log(
        user_id=owner, key_id=key, endpoint="GET:/api/v1/media", status=200, latency_ms=2,
        bytes_out=None, bytes_in=None, meta="{}", request_id=None,
    )
    await reset_db_pool()
    data = (await client.get(SINGLE_KEY.format(EMBEDDED_IDS[0]))).json()
    assert data["request_count"] == 2
    assert (data["total_tokens"], data["prompt_tokens"], data["completion_tokens"]) == (17, 11, 6)
    assert data["estimated_cost_usd"] == pytest.approx(0.20)
    assert datetime.fromisoformat(data["last_used_at"]).utcoffset() == timedelta(0)
    assert sum(day["requests"] for day in data["daily_snapshots"]) == 2
    assert sum(day["tokens"] for day in data["daily_snapshots"]) == 17
    assert sum(day["cost_usd"] for day in data["daily_snapshots"]) == pytest.approx(0.20)
    top = (await client.get(RANKING, params={"limit": 2})).json()["items"]
    assert [row["key_id"] for row in top] == [keys[3], keys[0]]
    assert top[1] == {**{name: data[name] for name in top[1]}, "key_id": keys[0]}


async def test_request_only_key_and_unpriced_model_are_distinct_on_tied_ranking(directory):
    client, _, _, keys, pool = directory
    key = int(keys[2])
    owner = await pool.fetchval("SELECT user_id FROM api_keys WHERE id = ?", key)
    await AuthnzUsageRepo(pool).insert_usage_log(
        user_id=owner, key_id=key, endpoint="GET:/api/v1/media", status=200, latency_ms=2,
        bytes_out=None, bytes_in=None, meta="{}", request_id=None,
    )
    await pool.execute("UPDATE llm_usage_log SET total_cost_usd = NULL WHERE key_id = ?", int(keys[1]))
    rows = (await client.get(RANKING)).json()["items"]
    assert [row["key_id"] for row in rows] == [keys[3], keys[0], keys[1], keys[2]]
    assert rows[2]["estimated_cost_usd"] is None
    assert rows[3]["estimated_cost_usd"] == 0.0 and rows[3]["request_count"] == 1
    data = (await client.get(SINGLE_KEY.format(keys[1]))).json()
    assert data["estimated_cost_usd"] is None and data["daily_snapshots"][0]["cost_usd"] is None


async def test_summary_is_bounded_to_latest_90_active_dates_without_truncating_totals(directory, monkeypatch):
    client, _, _, keys, pool = directory
    key = int(keys[2])
    owner = await pool.fetchval("SELECT user_id FROM api_keys WHERE id = ?", key)
    start = datetime(2025, 1, 1, 13)
    async with pool.transaction() as conn:
        for day in range(95):
            stamp = start + timedelta(days=day * 2)
            await fetch_value(
                conn, bool(pool.pool),
                "INSERT INTO usage_log(ts, user_id, key_id) VALUES (?, ?, ?) RETURNING id",
                [stamp if pool.pool else stamp.isoformat(" "), owner, key],
            )
    sizes = []
    fetch = api_key_inventory_repo.fetch_all

    async def measured(*args, **kwargs):
        rows = await fetch(*args, **kwargs)
        sizes.append(len(rows))
        return rows

    monkeypatch.setattr(api_key_inventory_repo, "fetch_all", measured)
    data = (await client.get(SINGLE_KEY.format(keys[2]))).json()
    assert data["request_count"] == 95 and data["total_tokens"] == 0
    assert [day["date"] for day in data["daily_snapshots"]] == [
        (start + timedelta(days=i * 2)).date().isoformat() for i in range(5, 95)
    ]
    assert data["last_used_at"] == (start + timedelta(days=188)).replace(tzinfo=timezone.utc).isoformat()
    assert sizes == [1, 90]
    sizes.clear()
    assert (await client.get(RANKING, params={"limit": 2})).status_code == 200
    assert sizes == [2]


async def test_missing_accounting_table_is_unavailable_even_with_legacy_counters(directory, monkeypatch):
    """Storage failures must never be rendered as unused keys or historical file totals."""
    client, _, _, keys, _ = directory
    fetch = api_key_inventory_repo.fetch_all

    async def missing_table(conn, is_postgres, sql, args, columns):
        return await fetch(conn, is_postgres, sql.replace("FROM usage_log", "FROM missing_usage_log"), args, columns)

    monkeypatch.setattr(api_key_inventory_repo, "fetch_all", missing_table)
    for url in (SINGLE_KEY.format(keys[0]), RANKING):
        response = await client.get(url)
        assert response.status_code == 503
        assert response.json() == {"detail": "API key usage unavailable"}
