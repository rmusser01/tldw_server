"""Verify privilege map scope, freshness and bounded user/route expansion."""

from __future__ import annotations

import secrets
from collections import Counter
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

import tldw_Server_API.app.core.PrivilegeMaps.service as service_module
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.PrivilegeMaps.db_utils import _question_marks_to_dollar_params
from tldw_Server_API.app.core.PrivilegeMaps.introspection import DependencyMetadata, RouteMetadata
from tldw_Server_API.app.core.PrivilegeMaps.service import PrivilegeMapService
from tldw_Server_API.app.core.PrivilegeMaps.snapshots import PrivilegeSnapshotStore
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user
from tldw_Server_API.tests.Privileges.test_privilege_service_sqlite import _test_catalog

pytestmark = pytest.mark.asyncio


def _service() -> PrivilegeMapService:
    route = RouteMetadata(
        path="/example",
        methods=("POST", "GET"),
        tags=("page",),
        name="read",
        endpoint="tests.read",
        dependencies=(DependencyMetadata(id="dep", type="auth", module="test"),),
        rate_limit_resources=("scope",),
    )
    return PrivilegeMapService(
        catalog=_test_catalog(["scope.active"], version="privilege-pages"),
        route_registry={"scope.active": [route]},
    )


@pytest.fixture
async def scoped_pool(request, tmp_path, monkeypatch):
    url = request.getfixturevalue("pg_temp_db")["dsn"] if request.param == "postgres" else f"sqlite:///{tmp_path}/auth.db"
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=url, JWT_SECRET_KEY=secrets.token_hex(32)))
    await pool.initialize()
    if pool.pool is not None:
        from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg

        assert await ensure_authnz_core_tables_pg(pool)

    async def load():
        return pool

    monkeypatch.setattr(service_module, "get_db_pool", load)
    monkeypatch.setattr(service_module, "is_single_user_mode", lambda: False)
    try:
        yield pool
    finally:
        await pool.close()


async def _membership(pool, sql, *params):
    async with pool.transaction() as conn:
        if pool.pool is None:
            await _execute_membership_scope_sql(conn, sql, params, backend="sqlite")
        else:
            await _execute_membership_scope_sql(
                conn, _question_marks_to_dollar_params(sql, len(params)), *params, backend="postgres"
            )


@pytest.mark.parametrize("scoped_pool", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
async def test_scoped_reads_and_cache_freshness(scoped_pool, monkeypatch):
    pool = scoped_pool
    service = _service()
    service.invalidate_cache()
    uid = await ensure_test_user(pool, "priv-subject", role="subject")
    inactive = await ensure_test_user(pool, "priv-inactive", is_active=False)
    await pool.execute("INSERT INTO permissions (name, description, category) VALUES ('scope.active', 'scope', 'test')")
    perm = await pool.fetchval("SELECT id FROM permissions WHERE name = 'scope.active'")

    async def group(n: int, owner: int):
        name = f"group-{n}"
        await pool.execute("INSERT INTO organizations(name,slug,owner_user_id) VALUES (?, ?, ?)", name, name, owner)
        oid = await pool.fetchval("SELECT id FROM organizations WHERE slug = ?", name)
        await pool.execute("INSERT INTO teams(name,slug,org_id) VALUES (?, ?, ?)", name, name, oid)
        tid = await pool.fetchval("SELECT id FROM teams WHERE slug = ?", name)
        await _membership(pool, "INSERT INTO org_members(org_id,user_id,role,status) VALUES (?, ?, 'member','active')", oid, owner)
        await _membership(pool, "INSERT INTO team_members(team_id,user_id,role,status) VALUES (?, ?, 'member','active')", tid, owner)
        return oid, tid

    async def role(name: str):
        await pool.execute("INSERT INTO roles(name,description) VALUES (?, ?)", name, name)
        rid = await pool.fetchval("SELECT id FROM roles WHERE name = ?", name)
        await pool.execute("INSERT INTO role_permissions(role_id, permission_id) VALUES (?, ?)", rid, perm)
        return rid

    org_id, team_id = await group(0, uid)
    await _membership(pool, "INSERT INTO team_members(team_id,user_id,role,status) VALUES (?, ?, 'member','active')", team_id, inactive)
    await role("subject")
    rows = Counter()
    original = pool.fetchall

    async def counted(sql, *args):
        result = await original(sql, *args)
        rows["returned"] += len(result)
        return result

    monkeypatch.setattr(pool, "fetchall", counted)
    for size in [0, 12]:
        for n in range(1, size + 1):
            other = await ensure_test_user(pool, f"priv-other-{n}")
            rid = await role(f"other-role-{n}")
            await pool.execute("INSERT INTO user_roles(user_id,role_id) VALUES (?, ?)", other, rid)
            await pool.execute("INSERT INTO user_permissions(user_id,permission_id,granted) VALUES (?, ?, TRUE)", other, perm)
            await group(n, other)
        rows.clear()
        own = await service.get_self_map(user_id=str(uid), resource=None)
        assert own["items"][0]["status"] == "allowed"
        assert rows["returned"] <= 3
        rows.clear()
        summary = await service.get_org_summary(org_id=str(org_id), group_by="team", include_trends=False, since=None)
        assert [(b["key"], b["users"]) for b in summary["buckets"]] == [(str(team_id), 1)]
        assert rows["returned"] <= 6
        rows.clear()
        team = await service.get_team_summary(team_id=str(team_id), group_by="member", include_trends=False, since=None)
        assert [b["key"] for b in team["buckets"]] == [str(uid)]
        assert team["buckets"][0]["scopes"] == 1
        assert rows["returned"] <= 6

    expand = Mock(wraps=service._resolve_scopes_for_user)
    monkeypatch.setattr(service, "_resolve_scopes_for_user", expand)
    flags = Mock(wraps=service._feature_flags_for_user)
    monkeypatch.setattr(service, "_feature_flags_for_user", flags)

    async def summary_for_team():
        return (await service.get_team_summary(team_id=str(team_id), group_by="member", include_trends=False, since=None))["buckets"]

    await summary_for_team()
    expand.assert_not_called()
    flags.assert_not_called()
    await pool.execute("INSERT INTO user_permissions(user_id,permission_id,granted) VALUES (?, ?, FALSE)", uid, perm)
    assert (await summary_for_team())[0]["scopes"] == 0
    await pool.execute("UPDATE user_permissions SET granted = TRUE WHERE user_id = ?", uid)
    assert (await summary_for_team())[0]["scopes"] == 1
    await pool.execute(
        "UPDATE user_permissions SET granted = FALSE, expires_at = '2000-01-01 00:00:00+00' WHERE user_id = ?", uid
    )
    assert (await summary_for_team())[0]["scopes"] == 1
    assigned = await role("assigned")
    await pool.execute("INSERT INTO user_roles(user_id,role_id) VALUES (?, ?)", uid, assigned)
    assert (await summary_for_team())[0]["metadata"]["primary_role"] == "assigned"
    await pool.execute("UPDATE user_roles SET expires_at = '2000-01-01 00:00:00+00' WHERE user_id = ?", uid)
    assert (await summary_for_team())[0]["metadata"]["primary_role"] == "subject"
    await _membership(pool, "DELETE FROM team_members WHERE team_id = ? AND user_id = ?", team_id, uid)
    assert await summary_for_team() == []


async def test_page_counts_the_full_product_but_builds_only_requested_details(monkeypatch):
    service = _service()
    users = [{"id": i, "primary_role": "viewer"} for i in range(25_003)]

    async def fetch(**kwargs):
        return users

    monkeypatch.setattr(service, "_fetch_users", fetch)
    calls = Mock(wraps=service._detail_item)
    monkeypatch.setattr(service, "_detail_item", calls)
    page = await service.get_org_detail(
        page=49_998, page_size=1, resource="page", role_filter="viewer", dependency="ratelimit.scope",
    )
    assert page["total_items"] == 50_006
    assert [(i["user_id"], i["method"]) for i in page["items"]] == [("24998", "GET")]
    calls.assert_called_once()


@pytest.mark.parametrize("scoped_pool", ["sqlite"], indirect=True)
async def test_snapshot_cap_preserves_summary_and_export_order(scoped_pool, monkeypatch):
    service = _service()
    users = [{"id": i, "primary_role": "viewer"} for i in range(25_003)]
    store = PrivilegeSnapshotStore(pool=scoped_pool)
    snapshot = {
        "snapshot_id": "bounded",
        "generated_at": datetime.now(timezone.utc),
        "generated_by": "test",
        "target_scope": "org",
        "catalog_version": service.catalog.version,
        "summary": {"users": len(users)},
    }
    count = 0
    expand = service._detail_item

    def counted(*args):
        nonlocal count
        count += 1
        return expand(*args)

    monkeypatch.setattr(service, "_detail_item", counted)
    await store.add_snapshot(snapshot, detail_items=service.build_snapshot_detail(users))
    assert count == 50_000
    export = await store.export_snapshot(snapshot_id="bounded")
    assert export["summary"]["users"] == len(users)
    assert export["total_items"] == 50_000
    assert [(r["user_id"], r["method"]) for r in export["detail_items"][-2:]] == [("24999", "POST"), ("24999", "GET")]


@pytest.mark.parametrize("scoped_pool", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
async def test_unknown_identifiers_match_no_users_or_memberships(scoped_pool):
    service = _service()
    for value in ("", "not-numeric", "01", str(2**31), str(2**63)):
        assert not (await service.get_self_map(user_id=value, resource=None))["items"]
        assert not (await service.get_team_summary(
            team_id=value, group_by="member", include_trends=False, since=None,
        ))["buckets"]
        assert not (await service.get_org_summary(
            org_id=value, group_by="team", include_trends=False, since=None,
        ))["buckets"]
        assert not (await service.get_org_summary(
            org_id=value, group_by="role", include_trends=False, since=None,
        ))["buckets"]


async def test_user_signature_is_independent_of_membership_row_order():
    users = [{"id": "1", "username": "alice", "roles": ["admin"], "permissions": ["p.a"], "denied_permissions": []}]
    first = [
        {"team_id": "2", "user_id": "1", "team_name": "Beta", "org_id": "10"},
        {"team_id": "1", "user_id": "1", "team_name": "Alpha", "org_id": "10"},
    ]
    second = list(reversed(first))
    assert PrivilegeMapService._compute_user_signature(users, first) == (
        PrivilegeMapService._compute_user_signature(users, second)
    )
