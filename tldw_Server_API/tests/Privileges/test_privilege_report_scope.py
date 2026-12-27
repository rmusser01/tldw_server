"""Regression coverage for scoped privilege reports and unavailable inputs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import privileges
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.PrivilegeMaps import PrivilegeMapService, PrivilegeTrendStore
from tldw_Server_API.app.core.PrivilegeMaps import service as service_module
from tldw_Server_API.app.services.privilege_snapshot_worker import process_snapshot_job
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = pytest.mark.asyncio


@pytest.fixture
def reports(monkeypatch):
    monkeypatch.setattr(service_module, "is_single_user_mode", lambda: False)
    service = PrivilegeMapService(route_registry={"test": []}, trend_store=AsyncMock())
    service.invalidate_cache()
    return service


@pytest.mark.parametrize("rows", [[], [{"id": 1, "role": "admin", "is_active": False}]])
async def test_empty_multi_user_reports_and_snapshots(reports, monkeypatch, rows):
    pool = AsyncMock()
    pool.fetchall.return_value = rows
    monkeypatch.setattr(service_module, "get_db_pool", AsyncMock(return_value=pool))
    identity = Mock()
    monkeypatch.setattr(service_module, "get_single_user_instance", identity)

    summary = await reports.get_org_summary(group_by="role", include_trends=True, since=None)
    assert summary["buckets"] == summary["trends"] == []
    snapshot, users = await reports.build_snapshot_summary(
        target_scope="user", org_id=None, team_id=None, user_ids=["1"]
    )
    assert users == []
    assert snapshot["users"] == snapshot["scopes"] == snapshot["endpoints"] == 0
    identity.assert_not_called()


async def test_configured_single_user_retains_admin(reports, monkeypatch):
    monkeypatch.setattr(service_module, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(service_module, "get_db_pool", AsyncMock(side_effect=RuntimeError()))
    monkeypatch.setattr(
        service_module,
        "get_single_user_instance",
        lambda: SimpleNamespace(id=1, username="local", roles=["admin"]),
    )
    summary = await reports.get_org_summary(group_by="role", include_trends=False, since=None)
    assert summary["buckets"][0]["key"] == "admin"
    assert summary["buckets"][0]["users"] == 1


@pytest.mark.parametrize(
    "table",
    [
        "users",
        "user_roles",
        "role_permissions",
        "user_permissions",
        "org_members",
        "team_members",
    ],
)
async def test_failed_required_reads_return_503_without_history(reports, monkeypatch, table):
    async def fetchall(query, *args):
        if f"FROM {table} " in query:
            error = sqlite3.OperationalError if table == "users" else RuntimeError
            raise error("internal database detail")
        if "FROM users " in query:
            return [{"id": 1, "username": "alive", "role": "viewer", "is_active": True}]
        if "FROM org_members " in query:
            return [{"org_id": "a", "user_id": 1}]
        return []

    monkeypatch.setattr(service_module, "get_db_pool", AsyncMock(return_value=SimpleNamespace(fetchall=fetchall)))
    store = AsyncMock()
    app = FastAPI()
    app.include_router(privileges.router)
    app.dependency_overrides[privileges.require_privilege_admin] = lambda: SimpleNamespace(user_id=1)
    app.dependency_overrides[privileges.get_privilege_map_service] = lambda: reports
    app.dependency_overrides[privileges.get_privilege_snapshot_store] = lambda: store
    payload = (
        {"target_scope": "team", "team_id": "1"}
        if table == "team_members"
        else {
            "target_scope": "org",
            "org_id": "a",
        }
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        summary = await client.get("/privileges/org?org_id=a&group_by=team")
        snapshot = await client.post("/privileges/snapshots", json=payload)
    assert summary.status_code == snapshot.status_code == 503
    assert summary.json() == snapshot.json() == {"detail": "Privilege data unavailable"}
    with pytest.raises(service_module.PrivilegeDataUnavailable):
        await process_snapshot_job(payload=payload, service=reports, store=store)
    store.add_snapshot.assert_not_awaited()
    reports._trend_store.record_snapshot.assert_not_awaited()


async def test_team_lookup_is_linear_and_membership_change_invalidates_cache(reports, monkeypatch):
    class CountedUsers(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    users = CountedUsers({"id": n} for n in range(1000))
    memberships = [{"user_id": n, "team_id": 3, "org_id": 2} for n in range(1000)]
    monkeypatch.setattr(reports, "_fetch_users", AsyncMock(return_value=users))
    monkeypatch.setattr(reports, "_fetch_team_memberships", AsyncMock(return_value=memberships))
    for expected in (1000, 999):
        summary = await reports.get_org_summary(group_by="team", include_trends=False, since=None)
        assert summary["buckets"][0]["users"] == expected
        assert users.scans <= 3
        users.scans = 0
        memberships.pop()


async def test_identical_memberships_do_not_share_cache_or_skip_history(reports, monkeypatch):
    monkeypatch.setattr(reports, "_fetch_users", AsyncMock(return_value=[{"id": 1}]))
    ids = ["a", "b", "__none__"]
    memberships = [{"user_id": 1, "org_id": org} for org in ids]
    monkeypatch.setattr(reports, "_fetch_org_memberships", AsyncMock(return_value=memberships))
    for org in [*ids, None, "a"]:
        await reports.get_org_summary(org_id=org, group_by="role", include_trends=False, since=None)
    writes = reports._trend_store.record_snapshot.await_args_list
    assert [call.kwargs["org_id"] for call in writes] == [*ids, None]


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path, monkeypatch, fresh_services):
    path = tmp_path / "authnz.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-org-filter-123456")
    monkeypatch.setenv("TEST_MODE", "true")
    reset_settings()
    ensure_authnz_tables(path)
    try:
        yield await get_db_pool()
    finally:
        reset_settings()


async def test_grouped_team_scope_and_activity(reports, sqlite_pool):
    pool = sqlite_pool
    shared, a, b, inactive = [await ensure_test_user(pool, f"member-{n}", is_active=n != 4) for n in range(1, 5)]
    async with pool.transaction() as conn:
        for org, members in [(1, [shared, a, inactive]), (2, [shared, b]), (3, [shared])]:
            await conn.execute(
                "INSERT INTO organizations (id, name, slug, owner_user_id) VALUES (?, ?, ?, ?)",
                (org, f"org-{org}", f"org-{org}", shared),
            )
            for user in members:
                await _execute_membership_scope_sql(
                    conn,
                    "INSERT INTO org_members (org_id, user_id, role, status) VALUES (?, ?, 'member', 'active')",
                    (org, user),
                    backend="sqlite",
                )
            if org == 3:
                continue
            await conn.execute(
                "INSERT INTO teams (id, org_id, name, slug) VALUES (?, ?, ?, ?)",
                (org, org, f"team-{org}", f"team-{org}"),
            )
            for user in members:
                await _execute_membership_scope_sql(
                    conn,
                    "INSERT INTO team_members (team_id, user_id, role, status) VALUES (?, ?, 'member', 'active')",
                    (org, user),
                    backend="sqlite",
                )

    for org, expected in [("1", {"1": 2}), ("2", {"2": 2}), ("3", {}), (None, {"1": 2, "2": 2})]:
        result = await reports.get_org_summary(org_id=org, group_by="team", include_trends=False, since=None)
        assert {item["key"]: item["users"] for item in result["buckets"]} == expected
    team = await reports.get_team_summary(team_id="1", group_by="member", include_trends=False, since=None)
    assert len(team["buckets"]) == 2


async def _check_trend_isolation(pool: DatabasePool) -> None:
    """Alternate scopes over one bucket while retaining unambiguous team history."""
    store = PrivilegeTrendStore(pool)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    await store.record_snapshot(
        scope="org",
        group_by="role",
        catalog_version="test",
        generated_at=start,
        org_id="legacy",
        buckets=[{"key": "viewer", "users": 91}],
    )
    await pool.execute("UPDATE privilege_trend_history SET org_bucket = '__global__' WHERE org_bucket = 'legacy'")
    for scope, org, team, count in [
        ("org", "a", None, 2),
        ("org", "b", None, 5),
        ("org", None, None, 8),
        ("team", None, "1", 4),
    ]:
        await store.record_snapshot(
            scope=scope,
            org_id=org,
            team_id=team,
            group_by="role",
            catalog_version="test",
            generated_at=end,
            buckets=[{"key": "viewer", "users": count}],
        )
    for scope, org, team, delta in [
        ("org", "b", None, 5),
        ("org", None, None, 2),
        ("org", "a", None, 8),
        ("team", None, "1", 6),
    ]:
        result = await store.compute_trends(
            scope=scope,
            org_id=org,
            team_id=team,
            group_by="role",
            bucket_counts={"viewer": {"users": 10}},
            window_start=start,
            window_end=end,
        )
        assert result[0]["delta_users"] == delta


async def test_sqlite_trend_isolation(sqlite_pool):
    await _check_trend_isolation(sqlite_pool)


@pytest.mark.postgres
async def test_postgres_trend_isolation_and_scoped_query(isolated_test_environment, reports):
    pool = await get_db_pool()
    assert pool.pool is not None
    await _check_trend_isolation(pool)
    assert await reports._fetch_team_memberships(org_id="-1") == []


async def test_account_with_missing_grants_never_becomes_a_synthetic_admin(reports, monkeypatch):
    monkeypatch.setattr(service_module, "is_single_user_mode", lambda: True)
    pool = AsyncMock()
    pool.fetchall.side_effect = [[{"id": 1, "role": "viewer", "is_active": True}], RuntimeError()]
    monkeypatch.setattr(service_module, "get_db_pool", AsyncMock(return_value=pool))
    identity = Mock(return_value=SimpleNamespace(id=1, username="local", roles=["admin"]))
    monkeypatch.setattr(service_module, "get_single_user_instance", identity)
    with pytest.raises(service_module.PrivilegeDataUnavailable):
        await reports.get_org_summary(group_by="role", include_trends=False, since=None)
    identity.assert_not_called()
