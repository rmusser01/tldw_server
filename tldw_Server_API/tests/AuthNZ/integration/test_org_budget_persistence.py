"""Organization budget behavior on the native request transactions."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints.admin import admin_budgets
from tldw_Server_API.app.core.AuthNZ import migrations
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.billing_repo import AuthnzBillingRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Billing import subscription_service
from tldw_Server_API.app.core.Billing.plan_limits import get_plan_limits
from tldw_Server_API.app.services import admin_budgets_service as budgets

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path):
    path = tmp_path / "budget.sqlite"
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{path}"))
    await pool.initialize()
    try:
        with sqlite3.connect(path) as conn:
            migrations.migration_016_create_orgs_teams(conn)
            migrations.migration_042_create_org_budgets(conn)
        yield pool
    finally:
        await pool.close()


async def _org(pool, name):
    await pool.execute("INSERT INTO organizations (name, slug) VALUES (?, ?)", name, name.lower())
    return await pool.fetchval("SELECT id FROM organizations WHERE name = ?", name)


@asynccontextmanager
async def _admin_client(pool, monkeypatch):
    app = FastAPI()
    app.include_router(admin_budgets.router, prefix="/api/v1/admin")
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"]
    )
    monkeypatch.setattr(auth_deps, "get_db_pool", AsyncMock(return_value=pool))
    audit = AsyncMock()
    monkeypatch.setattr(budgets, "_emit_budget_audit_event", audit)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, audit


async def test_sqlite_budget_routes_commit_and_clear_named_rows(sqlite_pool, monkeypatch):
    pool = sqlite_pool
    org_id = await _org(pool, "SelfHost")
    url = f"/api/v1/admin/budgets/{org_id}"
    async with _admin_client(pool, monkeypatch) as (client, audit):
        response = await client.get("/api/v1/admin/budgets", params={"org_id": org_id})
        read = response.json()["items"][0]
        assert read["updated_at"] is None
        assert read["effective_limits"] == get_plan_limits("free")
        assert (await client.put(url, json={})).status_code == 200
        assert await pool.fetchval("SELECT COUNT(*) FROM org_budgets") == 0
        create = await client.post("/api/v1/admin/budgets", json={"org_id": org_id, "budgets": {"budget_month_usd": 8}})
        assert create.status_code == 200, create.text
        assert create.json()["updated_at"]
        change = await client.put(url, json={"budgets": {"budget_day_usd": 2}})
        assert change.status_code == 200, change.text
        val = json.loads(await pool.fetchval("SELECT budgets_json FROM org_budgets WHERE org_id = ?", org_id))
        assert val == {"budget_month_usd": 8, "budget_day_usd": 2}
        clear = await client.put(url, json={"clear_budgets": True})
        assert clear.status_code == 200
        assert clear.json()["updated_at"]
        assert audit.await_args.kwargs["audit_changes"][0]["old_value"] == val
        assert (
            await pool.fetchval("SELECT COUNT(*) FROM org_budgets WHERE org_id = ? AND budgets_json IS NULL", org_id)
            == 1
        )
        missing = await client.put("/api/v1/admin/budgets/987654", json={"budgets": {"budget_day_usd": 1}})
        assert missing.status_code == 404
        audit.side_effect = RuntimeError("audit unavailable")
        failed = await client.put(url, json={"budgets": {"budget_day_usd": 99}})
        assert failed.status_code == 500
        assert await pool.fetchval("SELECT budgets_json FROM org_budgets WHERE org_id = ?", org_id) is None


async def test_provider_budget_routes_round_trip_and_remove_only_named_caps(sqlite_pool, monkeypatch):
    """Read, validate and remove provider caps without changing another organization."""
    first = await _org(sqlite_pool, "First")
    other = await _org(sqlite_pool, "Other")
    url = "/api/v1/admin/budgets"
    providers = {
        "alpha": {"month_usd": 19.25, "day_usd": 2},
        "beta": {"month_usd": 30, "day_usd": 6},
    }
    async with _admin_client(sqlite_pool, monkeypatch) as (client, _audit):
        for org_id in (first, other):
            response = await client.put(
                f"{url}/{org_id}", json={"budgets": {"budget_month_tokens": 41, "provider_budgets": providers}}
            )
            assert response.status_code == 200, response.text
            assert response.json()["budgets"]["provider_budgets"] == providers
        invalid = await client.put(
            f"{url}/{first}", json={"budgets": {"provider_budgets": {"alpha": {"day_usd": -1}}}}
        )
        assert invalid.status_code == 422
        for name, remaining in (("alpha", {"beta": providers["beta"]}), ("beta", None)):
            update = await client.put(
                f"{url}/{first}", json={"budgets": {"provider_budgets": {name: None}}}
            )
            assert update.status_code == 200, update.text
            read = (await client.get(url, params={"org_id": first})).json()["items"][0]["budgets"]
            assert read["provider_budgets"] == remaining
            assert read["budget_month_tokens"] == 41
        other_read = (await client.get(url, params={"org_id": other})).json()["items"][0]["budgets"]
        assert other_read["provider_budgets"] == providers


async def _seed_billing(pool):
    if pool.pool is None:
        await pool.execute(
            """CREATE TABLE subscription_plans (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE, display_name TEXT, description TEXT,
                stripe_product_id TEXT, stripe_price_id TEXT, stripe_price_id_yearly TEXT,
                price_usd_monthly REAL, price_usd_yearly REAL, limits_json TEXT,
                is_active INTEGER, is_public INTEGER, sort_order INTEGER, created_at TEXT
            )"""
        )
        await pool.execute(
            """CREATE TABLE org_subscriptions (
                id INTEGER PRIMARY KEY, org_id INTEGER UNIQUE, plan_id INTEGER,
                stripe_customer_id TEXT, stripe_subscription_id TEXT, stripe_subscription_status TEXT,
                billing_cycle TEXT, current_period_start TEXT, current_period_end TEXT, status TEXT,
                trial_end TEXT, cancel_at_period_end INTEGER, custom_limits_json TEXT, created_at TEXT
            )"""
        )
    for name, label, limits in [
        ("free", "Community", {"api_calls_day": 13}),
        ("research", "Research", {"storage_gb": 2, "api_calls_day": 1000}),
    ]:
        await pool.execute(
            """INSERT INTO subscription_plans (name, display_name, limits_json) VALUES (?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET display_name=excluded.display_name, limits_json=excluded.limits_json""",
            name,
            label,
            json.dumps(limits),
        )
    ids = [await _org(pool, name) for name in ["BudgetA", "BudgetB", "BudgetC", "BudgetD"]]
    for org_id, plan, status, custom in [
        (ids[0], "research", "active", {"api_calls_day": 77, "budgets": {"budget_day_usd": 3}}),
        (ids[1], "free", "trialing", {"team_members": 4}),
        (ids[3], "research", "past_due", {"team_members": 18}),
    ]:
        await pool.execute(
            """INSERT INTO org_subscriptions (org_id, plan_id, status, custom_limits_json)
               SELECT ?, id, ?, ? FROM subscription_plans WHERE name = ?""",
            org_id,
            status,
            json.dumps(custom),
            plan,
        )
    return ids


async def _verify_hosted_routes_and_history(pool, monkeypatch):
    ids = await _seed_billing(pool)
    repo = AuthnzBillingRepo(pool)
    service = subscription_service.SubscriptionService(billing_repo=repo)
    monkeypatch.setattr(subscription_service, "_subscription_service", service)
    async with pool.transaction() as conn:
        watched = Mock(wraps=conn)
        watched._is_sqlite = pool.pool is None
        all_rows, _ = await budgets.list_org_budgets(watched, org_ids=ids, page=1, limit=4)
        billing_reads = [
            call.args[0]
            for call in watched.mock_calls
            if call.args
            and isinstance(call.args[0], str)
            and ("FROM org_subscriptions" in call.args[0] or "FROM subscription_plans" in call.args[0])
        ]
        assert len(all_rows) == 4 and 1 <= len(billing_reads) <= 2
        visible, total = await budgets.list_org_budgets(conn, org_ids=ids, page=1, limit=2)
        assert total == 4 and [row["org_id"] for row in visible] == ids[:2]
        more, total = await budgets.list_org_budgets(conn, org_ids=ids, page=2, limit=2)
        assert total == 4 and [row["org_id"] for row in more] == ids[2:]
        assert await budgets.list_org_budgets(conn, org_ids=[], page=1, limit=10) == ([], 0)
    pool_rows, total = await budgets.list_org_budgets(pool, org_ids=[ids[0]], page=1, limit=1)
    assert total == 1 and pool_rows[0]["org_id"] == ids[0]
    async with _admin_client(pool, monkeypatch) as (client, audit):
        for org_id, name, label in zip(
            ids, ["research", "free", "free", "research"], ["Research", "Community", "Free", "Research"], strict=True
        ):
            provided = await client.get("/api/v1/admin/budgets", params={"org_id": org_id})
            item = provided.json()["items"][0]
            authority = await service.get_subscription(org_id)
            assert (
                (item["plan_name"], item["plan_display_name"])
                == (authority.plan_name, authority.plan_display_name)
                == (name, label)
            )
            expected = dict(authority.limits)
            expected.pop("budgets", None)
            effective = dict(item["effective_limits"])
            effective.pop("budgets", None)
            assert effective == expected
            if org_id != ids[0]:
                change = await client.put(f"/api/v1/admin/budgets/{org_id}", json={"budgets": {"budget_day_tokens": 6}})
                assert change.status_code == 200, change.text
                saved = change.json()
                assert (saved["plan_name"], saved["plan_display_name"]) == (name, label)
                saved_limits = dict(saved["effective_limits"])
                assert saved_limits.pop("budgets")["budget_day_tokens"] == 6
                assert saved_limits == expected
            if org_id == ids[3]:
                assert item["custom_limits"]["team_members"] == 18
                assert effective["api_calls_day"] == 13 and effective["team_members"] != 18
        paid = ids[0]
        url = f"/api/v1/admin/budgets/{paid}"
        update = await client.put(url, json={"budgets": {"budget_month_usd": 50}})
        assert update.status_code == 200, update.text
        value = update.json()
        assert (
            value["plan_name"],
            value["effective_limits"]["storage_mb"],
            value["effective_limits"]["api_calls_day"],
        ) == ("research", 2048, 77)
        assert value["custom_limits"] == {"api_calls_day": 77}
        assert value["budgets"]["budget_day_usd"] == 3
        clear = await client.put(url, json={"clear_budgets": True})
        assert clear.status_code == 200
        assert audit.await_args.kwargs["audit_changes"][0]["old_value"] == {"budget_day_usd": 3, "budget_month_usd": 50}
        listed = (await client.get("/api/v1/admin/budgets", params={"org_id": paid})).json()["items"][0]
        assert listed == clear.json()
        assert "budgets" not in listed["effective_limits"]
        assert listed["budgets"]["budget_day_usd"] is None
        update = await client.put(url, json={"budgets": {"budget_month_tokens": 12}})
        assert update.json()["budgets"]["budget_day_usd"] is None
        stored = await pool.fetchval("SELECT custom_limits_json FROM org_subscriptions WHERE org_id = ?", paid)
        assert json.loads(stored)["budgets"] == {"budget_day_usd": 3}


async def test_hosted_budget_plan_context_sqlite(sqlite_pool, monkeypatch):
    await _verify_hosted_routes_and_history(sqlite_pool, monkeypatch)


async def test_hosted_budget_plan_context_postgres(isolated_test_environment, monkeypatch):
    pool = await get_db_pool()
    await _verify_hosted_routes_and_history(pool, monkeypatch)


async def test_caller_transaction_keeps_budget_update_pending_until_commit(sqlite_pool):
    org_id = await _org(sqlite_pool, "Rollback")
    pending = None
    with pytest.raises(TransactionError):
        async with sqlite_pool.transaction() as conn:
            pending, _ = await budgets.upsert_org_budget(
                conn, org_id=org_id, budget_updates={"budget_day_usd": 8}, clear_budgets=False
            )
            raise RuntimeError("rollback")
    assert pending is not None and pending["budgets"]["budget_day_usd"] == 8
    assert await sqlite_pool.fetchval("SELECT COUNT(*) FROM org_budgets WHERE org_id = ?", org_id) == 0


async def _verify_acquired_connection_update(pool, monkeypatch):
    org_id = await _org(pool, "Borrowed")
    original = budgets._fetchrow
    states = []
    async with pool.acquire() as conn:

        def active():
            return conn.is_in_transaction() if pool.pool is not None else conn.in_transaction

        async def record(db, query, params, *, pg):
            if db is conn:
                states.append(active())
            return await original(db, query, params, pg=pg)

        monkeypatch.setattr(budgets, "_fetchrow", record)
        assert not active()
        await budgets.upsert_org_budget(
            conn, org_id=org_id, budget_updates={"budget_day_tokens": 7}, clear_budgets=False
        )
        assert states and all(states)
        assert not active()
    listed, _ = await budgets.list_org_budgets(pool, org_ids=[org_id], page=1, limit=1)
    assert listed[0]["budgets"]["budget_day_tokens"] == 7


async def test_acquired_sqlite_budget_connection_owns_its_merge(sqlite_pool, monkeypatch):
    await _verify_acquired_connection_update(sqlite_pool, monkeypatch)


async def test_acquired_postgres_budget_connection_owns_its_merge(isolated_test_environment, monkeypatch):
    await _verify_acquired_connection_update(await get_db_pool(), monkeypatch)


async def test_sqlite_waiting_writer_observes_the_committed_clear(sqlite_pool):
    pool = sqlite_pool
    org_id = await _org(pool, "WaitingClear")
    await budgets.upsert_org_budget(pool, org_id=org_id, budget_updates={"budget_day_usd": 9}, clear_budgets=False)
    started = asyncio.Event()

    async def update_from_another_connection():
        started.set()
        return await budgets.upsert_org_budget(
            pool, org_id=org_id, budget_updates={"budget_day_usd": 4}, clear_budgets=False
        )

    async with asyncio.TaskGroup() as tasks:
        async with pool.transaction() as first:
            await budgets.upsert_org_budget(first, org_id=org_id, budget_updates=None, clear_budgets=True)
            second = tasks.create_task(update_from_another_connection())
            await started.wait()
            stored = await pool.fetchval("SELECT budgets_json FROM org_budgets WHERE org_id = ?", org_id)
            assert json.loads(stored)["budget_day_usd"] == 9
    new, changes = second.result()
    assert new["budgets"]["budget_day_usd"] == 4
    assert (changes[0]["old_value"], changes[0]["new_value"]) == (None, 4)


async def _contended_updates(pool, org_id, first, second, second_clear=False):
    """Release the first writer only once PostgreSQL reports the second waiting for it."""
    result = {}
    ready = asyncio.Event()

    async def update_again():
        async with pool.transaction() as other:
            result["pid"] = await other.fetchval("SELECT pg_backend_pid()")
            ready.set()
            return await budgets.upsert_org_budget(
                other, org_id=org_id, budget_updates=second, clear_budgets=second_clear
            )

    async with asyncio.TaskGroup() as group:
        async with pool.transaction() as conn:
            pid = await conn.fetchval("SELECT pg_backend_pid()")
            await budgets.upsert_org_budget(conn, org_id=org_id, budget_updates=first, clear_budgets=first is None)
            task = group.create_task(update_again())
            async with asyncio.timeout(10):
                await ready.wait()
                while pid not in await pool.fetchval("SELECT pg_blocking_pids(?)", result["pid"]):
                    await asyncio.sleep(0.01)
    return task.result()


@pytest.mark.parametrize("existing", [False, True])
async def test_postgres_disjoint_budget_writes_observe_the_committing_writer(isolated_test_environment, existing):
    pool = await get_db_pool()
    org_id = await _org(pool, f"Competing{existing}")
    if existing:
        async with pool.transaction() as conn:
            await budgets.upsert_org_budget(
                conn, org_id=org_id, budget_updates={"budget_day_tokens": 22}, clear_budgets=False
            )
    await _contended_updates(
        pool,
        org_id,
        {"budget_day_usd": 4, "provider_budgets": {"openai": {"month_usd": 2}}},
        {"budget_month_usd": 50, "provider_budgets": {"anthropic": {"month_usd": 3}}},
    )
    async with pool.transaction() as conn:
        listed, _ = await budgets.list_org_budgets(conn, org_ids=[org_id], page=1, limit=1)
    assert listed[0]["budgets"].get("budget_day_usd") == 4
    assert listed[0]["budgets"]["budget_month_usd"] == 50
    assert listed[0]["budgets"]["provider_budgets"] == {"openai": {"month_usd": 2}, "anthropic": {"month_usd": 3}}
    if existing:
        assert listed[0]["budgets"]["budget_day_tokens"] == 22


@pytest.mark.parametrize("clear_first", [False, True])
async def test_postgres_clear_and_update_have_ordered_audit_values(isolated_test_environment, clear_first):
    pool = await get_db_pool()
    org_id = await _org(pool, "CompetingClear")
    async with pool.transaction() as conn:
        await budgets.upsert_org_budget(
            conn, org_id=org_id, budget_updates={"budget_day_usd": 3, "budget_month_usd": 40}, clear_budgets=False
        )
    if clear_first:
        item, audit = await _contended_updates(pool, org_id, None, {"budget_day_usd": 5})
        assert audit[0]["old_value"] is None
        assert "budget_month_usd" not in item["budgets"]
    else:
        _, audit = await _contended_updates(pool, org_id, {"budget_month_usd": 70}, None, second_clear=True)
        assert audit[0]["old_value"] == {"budget_day_usd": 3, "budget_month_usd": 70}
