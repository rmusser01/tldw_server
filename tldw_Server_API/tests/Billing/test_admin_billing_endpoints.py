"""Admin billing route contract: /api/v1/admin/billing/* (admin-webui perf plan A, stage 1).

Covers GET /api/v1/admin/billing/overview|subscriptions|events against a real
SQLite AuthNZ database. The OSS migrations retired the public billing schema
bootstrap (migrations 030-034 are no-ops), so the hosted billing tables are
provisioned here with the columns ``billing_repo`` addresses.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:3000")

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.billing_repo import AuthnzBillingRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.main import app

# Hosted billing tables as addressed by AuthnzBillingRepo (OSS migrations
# 030-034 retired the public bootstrap, so tests provision them directly).
_BILLING_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS subscription_plans (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    display_name TEXT,
    description TEXT,
    stripe_product_id TEXT,
    stripe_price_id TEXT,
    stripe_price_id_yearly TEXT,
    price_usd_monthly REAL,
    price_usd_yearly REAL,
    limits_json TEXT,
    is_active INTEGER DEFAULT 1,
    is_public INTEGER DEFAULT 1,
    sort_order INTEGER DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS org_subscriptions (
    id INTEGER PRIMARY KEY,
    org_id INTEGER UNIQUE NOT NULL,
    plan_id INTEGER NOT NULL,
    stripe_customer_id TEXT,
    stripe_subscription_id TEXT,
    stripe_subscription_status TEXT,
    billing_cycle TEXT DEFAULT 'monthly',
    current_period_start TEXT,
    current_period_end TEXT,
    status TEXT DEFAULT 'active',
    trial_end TEXT,
    cancel_at_period_end INTEGER DEFAULT 0,
    custom_limits_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS billing_audit_log (
    id INTEGER PRIMARY KEY,
    org_id INTEGER,
    user_id INTEGER,
    action TEXT NOT NULL,
    details TEXT,
    ip_address TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def _make_billing_db(tmp_path: Path, *, hosted: bool = True) -> Path:
    """Provision an AuthNZ SQLite DB with the requested billing profile."""
    import sqlite3

    db_path = tmp_path / "authnz_admin_billing.sqlite"
    ensure_authnz_tables(db_path)
    if not hosted:
        return db_path
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_BILLING_TABLES_SQL)
        conn.execute(
            "INSERT INTO organizations (id, name, slug) VALUES (1, 'Acme Corp', 'acme')"
        )
        conn.execute(
            "INSERT INTO organizations (id, name, slug) VALUES (2, 'Globex', 'globex')"
        )
        conn.execute(
            "INSERT INTO organizations (id, name, slug) VALUES (3, 'Initech', 'initech')"
        )
        conn.execute(
            "INSERT INTO organizations (id, name, slug) VALUES (4, 'Umbrella', 'umbrella')"
        )
        conn.execute(
            "INSERT INTO organizations (id, name, slug) VALUES (5, 'Stark Industries', 'stark')"
        )
        conn.execute(
            "INSERT INTO subscription_plans (id, name, display_name, price_usd_monthly, limits_json)"
            " VALUES (10, 'pro', 'Pro', 20.0, '{\"llm_tokens_month\": 100000}')"
        )
    return db_path


def _seed_subscription(
    conn: Any,
    *,
    org_id: int,
    status: str,
    created_at: str,
    plan_id: int = 10,
) -> None:
    conn.execute(
        "INSERT INTO org_subscriptions (org_id, plan_id, status, created_at)"
        " VALUES (?, ?, ?, ?)",
        (org_id, plan_id, status, created_at),
    )


async def _make_pool(db_path: Path) -> DatabasePool:
    pool = DatabasePool(
        Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{db_path}")
    )
    await pool.initialize()
    return pool


async def _admin_principal_override(request: Request) -> AuthPrincipal:
    principal = AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        subject="admin-billing-test",
        token_type="access",  # nosec B106
        jti=None,
        roles=["admin"],
        permissions=["system.configure"],
        is_admin=True,
        org_ids=[],
        team_ids=[],
        email="admin-billing@example.com",
    )
    request.state.auth = AuthContext(
        principal=principal, ip=None, user_agent=None, request_id=None
    )
    return principal


@pytest.fixture
async def billing_api(tmp_path, monkeypatch, request):
    """Async HTTP client against the real app with the billing DB pool swapped in."""
    import sqlite3

    from tldw_Server_API.app.services.app_lifecycle import reset_lifecycle_state

    db_path = _make_billing_db(tmp_path, hosted=getattr(request, "param", True))
    pool = await _make_pool(db_path)

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "unit-test-api-key-admin-billing")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users_admin_billing.db'}")

    async def _fake_get_db_pool() -> DatabasePool:
        return pool

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", _fake_get_db_pool)
    app.dependency_overrides[get_auth_principal] = _admin_principal_override
    reset_lifecycle_state(app)
    try:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"X-API-KEY": "unit-test-api-key-admin-billing"},
        ) as client:
            yield client, sqlite3.connect(db_path)
    finally:
        app.dependency_overrides.clear()
        await pool.close()


@pytest.mark.parametrize("billing_api", [False], indirect=True, ids=["public-schema"])
async def test_unprovisioned_billing_returns_not_available(billing_api) -> None:
    """All three admin reads report the optional feature as unavailable on OSS."""
    client, _conn = billing_api
    for route in ("overview", "subscriptions", "events"):
        response = await client.get(f"/api/v1/admin/billing/{route}")
        assert response.status_code == 404, (route, response.text)
        assert response.json() == {"detail": "Billing is not available on this server."}, route


@pytest.mark.parametrize("route", ["overview", "subscriptions", "events"])
async def test_admin_billing_reuses_the_schema_checked_repository(billing_api, monkeypatch, route) -> None:
    from tldw_Server_API.app.core.AuthNZ.repos import billing_repo

    client, _conn = billing_api
    repositories = []

    def record_repository(*args, **kwargs):
        repo = AuthnzBillingRepo(*args, **kwargs)
        repositories.append(repo)
        return repo

    monkeypatch.setattr(billing_repo, "AuthnzBillingRepo", record_repository)
    response = await client.get(f"/api/v1/admin/billing/{route}")

    assert response.status_code == 200, response.text
    assert len(repositories) == 1


@pytest.mark.parametrize("billing_api", [False], indirect=True, ids=["public-schema"])
async def test_unprovisioned_billing_checks_the_admin_role_first(billing_api) -> None:
    client, _conn = billing_api
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=2, roles=["user"]
    )
    response = await client.get("/api/v1/admin/billing/overview")
    assert response.status_code == 403
    assert response.json() == {"detail": "Access denied. Required role(s): admin"}


async def test_partial_billing_schema_keeps_operational_errors_visible(billing_api) -> None:
    """A damaged hosted subscription schema must not disable the valid event ledger."""
    client, conn = billing_api
    conn.execute("DROP TABLE subscription_plans")
    conn.commit()
    overview = await client.get("/api/v1/admin/billing/overview")
    events = await client.get("/api/v1/admin/billing/events")
    assert overview.status_code == 500
    assert "not available" not in overview.text.lower()
    assert overview.json()["error"]["code"] == "internal_server_error"
    assert events.status_code == 200
    assert events.json() == {"items": [], "total": 0}


async def test_analytics_preserves_metrics_without_hydrating_subscriptions(billing_api, monkeypatch) -> None:
    """One row per plan/status even for mixed cycles, without any limit decoding."""
    from tldw_Server_API.app.core.AuthNZ.repos import billing_repo

    client, conn = billing_api
    monkeypatch.setattr("tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled", lambda: True)
    conn.execute("UPDATE subscription_plans SET price_usd_monthly = 12.345, price_usd_yearly = 100.01")
    conn.execute(
        "INSERT INTO subscription_plans (id, name, display_name, price_usd_monthly, price_usd_yearly)"
        " VALUES (20, 'Starter', '', 2.5, 'invalid'), (30, 'legacy', 'Starter', NULL, 240)"
    )
    conn.executemany(
        "INSERT INTO org_subscriptions (org_id, plan_id, status, billing_cycle, trial_end, created_at)"
        " VALUES (?, 10, ' ACTIVE ', ?, ?, '2026-01-01')",
        [(i, "YEARLY" if i % 2 else "monthly", "2025-11-01" if i < 2 else "") for i in range(120)],
    )
    conn.executemany(
        "INSERT INTO org_subscriptions (org_id, plan_id, status, billing_cycle, trial_end, created_at)"
        " VALUES (?, 20, 'trialing', 'monthly', '2026-12-31', '2026-02-01')",
        [(i,) for i in range(120, 235)],
    )
    conn.execute(
        "INSERT INTO org_subscriptions (org_id, plan_id, status, billing_cycle, created_at) VALUES"
        " (235, 20, 'past_due', NULL, '2025-12-31'), (236, 20, 'canceled', NULL, '2025-12-31'),"
        " (237, 20, 'other', NULL, '2025-12-31'), (238, 20, 'active', 'yearly', '2025-12-31'),"
        " (239, 30, 'active', 'yearly', '2025-12-31')"
    )
    conn.commit()

    mapped = 0
    original_mapper = AuthnzBillingRepo._subscription_row_to_dict

    def track_mapping(repo, row):
        nonlocal mapped
        mapped += 1
        return original_mapper(repo, row)

    monkeypatch.setattr(AuthnzBillingRepo, "_subscription_row_to_dict", track_mapping)
    original = billing_repo.fetch_all
    sizes = []

    async def measure(*args, **kwargs):
        rows = await original(*args, **kwargs)
        sizes.append(len(rows))
        return rows

    monkeypatch.setattr(billing_repo, "fetch_all", measure)
    response = await client.get("/api/v1/admin/billing/analytics")
    assert response.status_code == 200, response.text
    assert mapped == 0
    assert sizes == [7]
    assert response.json() == {
        "mrr_cents": 60 * (1234 + 833) + 250,
        "subscriber_count": 238,
        "active_count": 122,
        "trialing_count": 115,
        "past_due_count": 1,
        "canceled_count": 1,
        "plan_distribution": [{"plan_name": "Starter", "count": 120}, {"plan_name": "Pro", "count": 120}],
        "trial_conversion_rate_pct": 1.7,
    }


async def test_analytics_breaks_equal_timestamp_ties_by_lowest_group_id(billing_api, monkeypatch) -> None:
    """The old creation-time ordering did not define this last tie."""
    client, conn = billing_api
    monkeypatch.setattr("tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled", lambda: True)
    conn.execute("INSERT INTO subscription_plans (id, name, price_usd_monthly) VALUES (20, '', 'invalid')")
    for org_id, plan, created in (
        (1, 20, "2026-01-01"),
        (2, 10, "2026-01-02"),
        (3, 10, "2026-01-02"),
        (4, 20, "2026-01-02"),
    ):
        _seed_subscription(conn, org_id=org_id, status="active", created_at=created, plan_id=plan)
    conn.commit()
    response = await client.get("/api/v1/admin/billing/analytics")
    assert response.status_code == 200, response.text
    assert response.json()["plan_distribution"] == [
        {"plan_name": "Unknown", "count": 2},
        {"plan_name": "Pro", "count": 2},
    ]
    assert response.json()["mrr_cents"] == 4000


async def test_analytics_empty_and_failed_ledger_are_distinct(billing_api, monkeypatch) -> None:
    client, conn = billing_api
    monkeypatch.setattr("tldw_Server_API.app.core.Billing.runtime_flags.is_billing_enabled", lambda: True)
    path = "/api/v1/admin/billing/analytics"
    response = await client.get(path)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "mrr_cents": 0,
        "subscriber_count": 0,
        "active_count": 0,
        "trialing_count": 0,
        "past_due_count": 0,
        "canceled_count": 0,
        "plan_distribution": [],
        "trial_conversion_rate_pct": 0.0,
    }
    conn.execute("DROP TABLE subscription_plans")
    conn.commit()
    failed = await client.get(path)
    assert failed.status_code == 503
    assert "subscription_plans" not in failed.text


@pytest.mark.integration
async def test_postgres_analytics_uses_only_grouped_columns(pg_temp_db) -> None:
    """Hosted tables intentionally omit all limits, customer IDs and other details."""
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"]))
    await pool.initialize()
    try:
        await pool.execute(
            "CREATE TABLE subscription_plans (id INTEGER PRIMARY KEY, name TEXT, display_name TEXT,"
            " price_usd_monthly NUMERIC, price_usd_yearly NUMERIC)"
        )
        await pool.execute(
            "CREATE TABLE org_subscriptions (id INTEGER PRIMARY KEY, plan_id INTEGER, status TEXT,"
            " billing_cycle TEXT, trial_end TIMESTAMPTZ, created_at TIMESTAMPTZ)"
        )
        await pool.execute("INSERT INTO subscription_plans VALUES (1, 'basic', 'Basic', 9.99, 100.01)")
        await pool.execute(
            "INSERT INTO org_subscriptions SELECT n, 1, 'active',"
            " CASE WHEN n % 2 = 0 THEN 'yearly' ELSE 'other' END,"
            " CASE WHEN n <= 20 THEN NOW() END, NOW() FROM generate_series(1, 500) AS n"
        )
        groups = await AuthnzBillingRepo(pool).list_subscription_analytics()
        assert len(groups) == 1
        assert groups[0]["subscription_count"] == 500
        assert groups[0]["yearly_count"] == 250
        assert groups[0]["trial_count"] == 20
    finally:
        await pool.close()


@pytest.mark.integration
async def test_postgres_recognizes_newly_provisioned_billing(pg_temp_db) -> None:
    """The same pool detects hosted relations when provisioning follows startup."""
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"]))
    await pool.initialize()
    try:
        repo = AuthnzBillingRepo(pool)
        assert not await repo.has_admin_billing_tables()
        await pool.execute("CREATE TABLE billing_audit_log (id BIGINT PRIMARY KEY)")
        assert await repo.has_admin_billing_tables()
    finally:
        await pool.close()


async def test_overview_counts_by_status(billing_api) -> None:
    """GET /overview returns the four-field shape BillingDashboardPage expects."""
    client, conn = billing_api
    _seed_subscription(conn, org_id=1, status="active", created_at="2026-01-01T00:00:00Z")
    _seed_subscription(conn, org_id=2, status="active", created_at="2026-01-02T00:00:00Z")
    _seed_subscription(conn, org_id=3, status="canceled", created_at="2026-01-03T00:00:00Z")
    conn.commit()

    resp = await client.get("/api/v1/admin/billing/overview")

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert set(data) == {
        "mrr",
        "active_subscriptions",
        "canceled_subscriptions",
        "past_due_subscriptions",
    }
    assert data["active_subscriptions"] == 2
    assert data["canceled_subscriptions"] == 1
    assert data["past_due_subscriptions"] == 0
    # MRR sums the active subscriptions' plan monthly price (2 x $20).
    assert data["mrr"] == pytest.approx(40.0)


async def test_subscriptions_status_filter_in_sql(tmp_path) -> None:
    """status filtering happens in SQL, not in a Python-side loop."""
    import sqlite3

    db_path = _make_billing_db(tmp_path)
    with sqlite3.connect(db_path) as conn:
        _seed_subscription(conn, org_id=1, status="active", created_at="2026-01-01T00:00:00Z")
        _seed_subscription(conn, org_id=2, status="active", created_at="2026-01-02T00:00:00Z")
        _seed_subscription(conn, org_id=3, status="canceled", created_at="2026-01-03T00:00:00Z")

    pool = await _make_pool(db_path)
    statements: list[tuple[str, tuple[Any, ...]]] = []

    class _CountingConn:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def execute(self, query: Any, *args: Any) -> Any:
            statements.append((str(query), tuple(args)))
            return await self._inner.execute(query, *args)

    class _CountingPool:
        def __init__(self, real_pool: DatabasePool) -> None:
            self._real_pool = real_pool

        @asynccontextmanager
        async def acquire(self, *, timeout: float | None = None):
            async with self._real_pool.acquire() as inner:
                yield _CountingConn(inner)

    try:
        repo = AuthnzBillingRepo(db_pool=_CountingPool(pool))  # type: ignore[arg-type]
        items, total = await repo.list_subscriptions(status="active", limit=100, offset=0)
    finally:
        await pool.close()

    assert total == 2
    assert [item["status"] for item in items] == ["active", "active"]

    rows_queries = [
        sql
        for sql, _params in statements
        if "FROM org_subscriptions" in sql and "COUNT(*)" not in sql
    ]
    # Exactly one rows query, and it carries the status filter in its WHERE clause.
    assert len(rows_queries) == 1
    assert "WHERE" in rows_queries[0]
    assert "status" in rows_queries[0]
    # Rows + truthful COUNT: no unfiltered fetch, no org name-map side query.
    assert len(statements) == 2


async def test_subscriptions_paginates_with_truthful_total(billing_api) -> None:
    """limit/offset page in SQL while total stays the truthful COUNT(*)."""
    client, conn = billing_api
    for org_id in range(1, 6):
        _seed_subscription(
            conn,
            org_id=org_id,
            status="active",
            created_at=f"2026-01-0{org_id}T00:00:00Z",
        )
    conn.commit()

    resp = await client.get(
        "/api/v1/admin/billing/subscriptions", params={"limit": 2, "offset": 0}
    )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert set(data) == {"items", "total"}
    assert len(data["items"]) == 2
    assert data["total"] == 5
    # Newest first (created_at DESC), org names resolved via the SQL JOIN.
    assert data["items"][0]["org_id"] == 5
    assert data["items"][0]["org_name"] == "Stark Industries"
    assert data["items"][1]["org_name"] == "Umbrella"


async def test_subscriptions_pages_over_one_hundred_and_filters_by_plan_and_status(billing_api) -> None:
    """Stable paging and filtered totals account for the full ledger and joined names."""
    client, conn = billing_api
    conn.execute("INSERT INTO subscription_plans (id, name, display_name) VALUES (20, 'enterprise', 'Enterprise')")
    for org_id in range(1, 105):
        if org_id > 5:
            conn.execute("INSERT INTO organizations (id, name, slug) VALUES (?, ?, ?)",
                         (org_id, f"Company {org_id}", f"company-{org_id}"))
        _seed_subscription(conn, org_id=org_id, plan_id=20 if org_id < 4 else 10,
                           status="trialing" if org_id == 1 else "active", created_at="2026-01-01")
    conn.commit()
    path = "/api/v1/admin/billing/subscriptions"
    first = (await client.get(path, params={"limit": 100})).json()
    last = (await client.get(path, params={"limit": 100, "offset": 100})).json()
    assert first["total"] == last["total"] == 104
    assert [row["org_id"] for row in first["items"] + last["items"]] == list(range(104, 0, -1))
    assert first["items"][0]["org_name"] == "Company 104"
    filtered = (await client.get(path, params={"plan_id": "20", "status": "active", "limit": 1})).json()
    assert filtered["total"] == 2
    assert [row["org_id"] for row in filtered["items"]] == [3]


async def test_events_pages_billing_audit_log(billing_api) -> None:
    """GET /events pages the real billing audit log with a truthful total."""
    client, conn = billing_api
    conn.executemany(
        "INSERT INTO billing_audit_log (org_id, user_id, action, details, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        [
            (1, 11, "subscription.created", '{"plan": "pro"}', "2026-01-01T00:00:00Z"),
            (2, 12, "subscription.plan_changed", '{"plan": "pro"}', "2026-01-02T00:00:00Z"),
            (3, 13, "subscription.canceled", '{"reason": "churn"}', "2026-01-03T00:00:00Z"),
        ],
    )
    conn.commit()

    resp = await client.get("/api/v1/admin/billing/events", params={"limit": 2})

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert set(data) == {"items", "total"}
    assert data["total"] == 3
    assert len(data["items"]) == 2
    first = data["items"][0]
    assert first["event_type"] == "subscription.canceled"
    assert first["user_id"] == 13
    assert first["created_at"] == "2026-01-03T00:00:00Z"


async def test_events_empty_shape_is_honest(billing_api) -> None:
    """With no billing events recorded the endpoint returns an empty page, not an error."""
    client, _conn = billing_api

    resp = await client.get("/api/v1/admin/billing/events")

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"items": [], "total": 0}


def test_legacy_public_billing_path_removed_and_admin_mount_present() -> None:
    """The old public /api/v1/billing mount stays gone; the admin mount serves the dashboard routes."""
    import importlib

    from tldw_Server_API.app import main as app_main
    from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

    app_main = importlib.reload(app_main)

    route_paths = {
        getattr(route, "path", "") for route in iter_served_routes(app_main.app.routes)
    }
    # The legacy public billing API was removed (test_billing_public_api_removed);
    # no deprecation alias may resurrect it.
    assert not any(path.startswith("/api/v1/billing") for path in route_paths)
    assert "/api/v1/admin/billing/overview" in route_paths
    assert "/api/v1/admin/billing/subscriptions" in route_paths
    assert "/api/v1/admin/billing/events" in route_paths


async def test_oldest_subscribed_organization_is_resolved(billing_api) -> None:
    """A filtered page can refer to an organization outside the newest 51."""
    client, conn = billing_api
    conn.execute("UPDATE organizations SET created_at = '2000-01-01' WHERE id = 1")
    conn.executemany(
        "INSERT INTO organizations (id, name, slug) VALUES (?, ?, ?)",
        [(i, f"Company {i}", f"company-{i}") for i in range(6, 53)],
    )
    _seed_subscription(conn, org_id=1, status="active", created_at="2026-01-01")
    _seed_subscription(conn, org_id=2, status="canceled", created_at="2026-01-02")
    conn.commit()

    response = await client.get("/api/v1/admin/billing/subscriptions", params={"status": "AcTiVe"})
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["total"] == 1
    (oldest,) = page["items"]
    assert (oldest["org_id"], oldest["org_name"]) == (1, "Acme Corp")
    assert oldest["plan"]["name"] == "Pro"


@pytest.mark.parametrize(
    "backend",
    [
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.integration, pytest.mark.postgres]),
    ],
)
async def test_subscription_projection_matches_only_requested_organizations(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Exercise both real drivers and record every read, including the count."""
    from datetime import datetime, timezone
    from unittest.mock import Mock

    from tldw_Server_API.app.api.v1.endpoints.billing import _subscription_to_response_item

    async with _subscription_connection(backend, request, tmp_path) as connection:
        driver = Mock(wraps=connection)

        class ProjectionPool:
            pool = connection if backend == "postgres" else None

            @asynccontextmanager
            async def acquire(self):
                yield driver

        repo = AuthnzBillingRepo(db_pool=ProjectionPool())  # type: ignore[arg-type]  # test stub pool
        rows, total = await repo.list_subscriptions(status="AcTiVe", plan_id="10")

    assert total == 2
    assert [(r["org_id"], r["org_name"]) for r in rows] == [(99, None), (1, "Oldest")]
    assert _subscription_to_response_item(rows[1], datetime.now(timezone.utc))["org_name"] == "Oldest"
    projection, count = driver.method_calls
    sql = " ".join(projection.args[0].lower().split())
    assert "left join organizations" in sql and "lower(os.status)" in sql and "plan_id" in sql
    assert "count(*)" in count.args[0].lower()


@asynccontextmanager
async def _subscription_connection(backend: str, request: pytest.FixtureRequest, tmp_path: Path):
    """Provide the hosted tables, including >51 orgs and an orphan, without production migrations."""
    from contextlib import AsyncExitStack

    async with AsyncExitStack() as stack:
        if backend == "postgres":
            import asyncpg

            connection = await asyncpg.connect(request.getfixturevalue("pg_temp_db")["dsn"])
            stack.push_async_callback(connection.close)
            await connection.execute(
                """
                CREATE TEMP TABLE organizations (id INTEGER PRIMARY KEY, name TEXT, created_at TIMESTAMPTZ);
                CREATE TEMP TABLE subscription_plans (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    display_name TEXT,
                    description TEXT,
                    price_usd_monthly NUMERIC,
                    price_usd_yearly NUMERIC,
                    limits_json TEXT,
                    is_active BOOLEAN DEFAULT TRUE,
                    is_public BOOLEAN DEFAULT TRUE,
                    sort_order INTEGER DEFAULT 0
                );
                CREATE TEMP TABLE org_subscriptions (
                    id INTEGER PRIMARY KEY,
                    org_id INTEGER NOT NULL,
                    plan_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    billing_cycle TEXT,
                    current_period_start TIMESTAMPTZ,
                    current_period_end TIMESTAMPTZ,
                    trial_start TIMESTAMPTZ,
                    trial_end TIMESTAMPTZ,
                    canceled_at TIMESTAMPTZ,
                    cancel_at_period_end BOOLEAN DEFAULT FALSE,
                    custom_limits_json TEXT,
                    stripe_customer_id TEXT,
                    stripe_subscription_id TEXT,
                    stripe_subscription_status TEXT,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ
                );
                INSERT INTO organizations VALUES (1, 'Oldest', '2000-01-01T00:00:00Z');
                INSERT INTO organizations
                SELECT g, 'Company ' || g, TIMESTAMPTZ '2025-01-01T00:00:00Z' + (g * INTERVAL '1 day')
                FROM generate_series(2, 53) AS g;
                INSERT INTO subscription_plans (id, name, display_name) VALUES (10, 'pro', 'Pro'), (20, 'premium', 'Premium');
                INSERT INTO org_subscriptions (id, org_id, plan_id, status, created_at) VALUES
                    (10, 1, 10, 'active', '2026-01-01T00:00:00Z'),
                    (11, 2, 10, 'canceled', '2026-01-02T00:00:00Z'),
                    (12, 99, 10, 'active', '2026-01-01T00:00:00Z'),
                    (13, 3, 20, 'active', '2026-01-03T00:00:00Z');
                """
            )
            yield connection
            return

        import aiosqlite

        connection = await stack.enter_async_context(aiosqlite.connect(tmp_path / "projection.sqlite"))
        await connection.executescript(_BILLING_TABLES_SQL.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE"))
        org_rows = ", ".join(f"({i}, 'Company {i}', '2025-01-01')" for i in range(2, 54))
        await connection.executescript(
            f"""
            CREATE TEMP TABLE organizations (id INTEGER PRIMARY KEY, name TEXT, created_at TEXT);
            INSERT INTO organizations VALUES (1, 'Oldest', '2000-01-01'), {org_rows};
            INSERT INTO subscription_plans (id, name) VALUES (10, 'pro'), (20, 'premium');
            INSERT INTO org_subscriptions (id, org_id, plan_id, status, created_at) VALUES
                (10, 1, 10, 'active', '2026-01-01'),
                (11, 2, 10, 'canceled', '2026-01-02'),
                (12, 99, 10, 'active', '2026-01-01'),
                (13, 3, 20, 'active', '2026-01-03');
            """
        )
        yield connection
