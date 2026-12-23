"""Public organization detail and login bootstrap against the persisted AuthNZ state."""

import asyncio
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import org_deps
from tldw_Server_API.app.api.v1.endpoints import auth, orgs
from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def pool(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'organizations.db'}")
    reset_settings()
    pool = await database.get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    return pool


def organization_app(user_id):
    app = FastAPI()
    app.include_router(orgs.router, prefix="/api/v1")
    principal = AuthPrincipal(kind="user", user_id=user_id, roles=["user"])
    app.dependency_overrides[org_deps.get_auth_principal] = lambda: principal
    return app, principal


async def test_organization_detail_counts_only_requested_rows_beyond_one_thousand(pool, monkeypatch):
    member = await create_authnz_test_user(pool, username="detail-member", email="member@example.com")
    app, principal = organization_app(member)
    with sqlite3.connect(pool.db_path) as conn:
        target = conn.execute(
            "INSERT INTO organizations(name,slug,created_at) VALUES ('Old','old','2001-01-01')"
        ).lastrowid
        conn.executemany(
            "INSERT INTO organizations(name,created_at) VALUES (?, '2020-01-01')",
            [(f"Other {i}",) for i in range(1001)],
        )
        conn.execute("INSERT INTO org_members(org_id,user_id,role) VALUES (?,?, 'member')", (target, member))
        for i in range(1000):
            uid = conn.execute(
                "INSERT INTO users(username,email,password_hash) VALUES (?,?, 'fixture')",
                (f"u{i}", f"u{i}@example.com"),
            ).lastrowid
            conn.execute(
                "INSERT INTO org_members(org_id,user_id,status) VALUES (?,?,?)",
                (target, uid, "active" if i else "inactive"),
            )
        conn.executemany(
            "INSERT INTO teams(org_id,name,is_active) VALUES (?,?,?)", [(target, f"t{i}", bool(i)) for i in range(1001)]
        )
        conn.execute("INSERT INTO teams(org_id,name) VALUES (?, 'other')", (target + 1,))
        conn.execute("INSERT INTO org_members(org_id,user_id) VALUES (?,?)", (target + 1, uid))
    queries = []
    fetch_one = pool.fetchone

    async def record_projection(query, *args):
        row = await fetch_one(query, *args)
        queries.append((query, args, row))
        return row

    monkeypatch.setattr(pool, "fetchone", record_projection)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/orgs/{target}")
        assert response.status_code == 200, response.text
        assert len(queries) == 1
        statement, params, row = queries[0]
        assert params == (target,) and row["id"] == target
        assert statement.count("COUNT(*)") == 2 and "WHERE o.id = ?" in statement
        result = response.json()
        assert (result["member_count"], result["team_count"], result["user_role"]) == (1001, 1001, "member")
        assert result["name"] == "Old" and result["slug"] == "old" and result["is_active"] is True
        assert (await client.get(f"/api/v1/orgs/{target + 1}")).status_code == 403
        principal.roles = ["admin"]
        assert (await client.get("/api/v1/orgs/2147483647")).status_code == 404


async def test_competing_login_bootstraps_create_one_owner_and_one_default_team(pool, monkeypatch):
    owner = await create_authnz_test_user(pool, username="bootstrap", email="bootstrap@example.com")
    other_pool = database.DatabasePool(settings=pool.settings)
    await other_pool.initialize()
    pools = {"one": pool, "two": other_pool}
    original = AuthnzOrgsTeamsRepo._membership_transaction
    barrier = asyncio.Barrier(2)
    arrived = set()
    connections = []

    async def request_pool():
        return pools[asyncio.current_task().get_name()]

    @asynccontextmanager
    async def synchronized_transaction(repo):
        if id(repo.db_pool) not in arrived:
            arrived.add(id(repo.db_pool))
            await asyncio.wait_for(barrier.wait(), timeout=8)
        async with original(repo) as conn:
            connections.append(conn)
            yield conn

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(database, "get_db_pool", request_pool)
            scoped.setattr(orgs_teams, "get_db_pool", request_pool)
            scoped.setattr(AuthnzOrgsTeamsRepo, "_membership_transaction", synchronized_transaction)
            await asyncio.gather(
                *[asyncio.create_task(auth._ensure_user_org_membership(owner, "bootstrap"), name=key) for key in pools]
            )
        assert len({id(conn) for conn in connections}) >= 2
        await auth._ensure_user_org_membership(owner, "bootstrap")
        assert await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=?", owner) == 1
        assert await pool.fetchval("SELECT COUNT(*) FROM org_members WHERE user_id=? AND role='owner'", owner) == 1
        assert await pool.fetchval("SELECT COUNT(*) FROM team_members WHERE user_id=?", owner) == 1
    finally:
        await other_pool.close()


async def test_failed_membership_lookup_does_not_create_a_workspace(pool, monkeypatch):
    owner = await create_authnz_test_user(pool, username="lookup", email="lookup@example.com")

    async def failed_read(*args, **kwargs):
        raise RuntimeError("controlled membership read failure")

    monkeypatch.setattr(orgs_teams, "list_active_scope_memberships_for_user", failed_read)
    await auth._ensure_user_org_membership(owner, "lookup")
    assert await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=?", owner) == 0


@pytest.mark.parametrize(("membership_status", "expected_new"), [("active", 0), ("suspended", 1), (None, 1)])
async def test_legacy_direct_only_membership_keeps_an_accessible_workspace(pool, membership_status, expected_new):
    owner = await create_authnz_test_user(pool, username="legacy", email="legacy@example.com")
    with sqlite3.connect(pool.db_path) as conn:
        org_id = conn.execute("INSERT INTO organizations(name) VALUES ('Legacy')").lastrowid
        conn.execute(
            "INSERT INTO org_members(org_id,user_id,status) VALUES (?,?,?)", (org_id, owner, membership_status)
        )
    await auth._ensure_user_org_membership(owner, "legacy")
    assert await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=?", owner) == expected_new


async def test_failed_owner_publication_releases_name_slug_and_login_fallback(pool, monkeypatch):
    owner = await create_authnz_test_user(pool, username="fault", email="fault@example.com")
    app, _ = organization_app(owner)
    body = {"name": "Example", "slug": "example"}
    original = AuthnzOrgsTeamsRepo.provision_org_membership_on_connection

    async def fail_after_provision(repo, **kwargs):
        await original(repo, **kwargs)
        raise RuntimeError("controlled publication failure")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        with monkeypatch.context() as fault:
            fault.setattr(AuthnzOrgsTeamsRepo, "provision_org_membership_on_connection", fail_after_provision)
            assert (await client.post("/api/v1/orgs", json=body)).status_code == 500
            await auth._ensure_user_org_membership(owner, "fault")
        assert (
            await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=? OR slug=?", owner, "example")
            == 0
        )
        assert await pool.fetchval("SELECT COUNT(*) FROM org_members WHERE user_id=?", owner) == 0
        assert await pool.fetchval("SELECT COUNT(*) FROM team_members WHERE user_id=?", owner) == 0
        await auth._ensure_user_org_membership(owner, "fault")
        for request in (body, {"name": "Second", "slug": "second"}):
            response = await client.post("/api/v1/orgs", json=request)
            assert response.status_code == 201, response.text
            assert response.json()["user_role"] == "owner"
        assert await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=?", owner) == 3


async def test_preexisting_personal_name_collision_preserves_the_other_organization(pool):
    owner = await create_authnz_test_user(pool, username="collision", email="collision@example.com")
    original = await AuthnzOrgsTeamsRepo(pool).create_organization(name="collision Workspace", owner_user_id=None)
    await auth._ensure_user_org_membership(owner, "collision")
    owned = await pool.fetchone("SELECT id,name FROM organizations WHERE owner_user_id=?", owner)
    assert owned["name"].startswith("collision Workspace-") and owned["id"] != original["id"]
    await auth._ensure_user_org_membership(owner, "collision")
    assert await pool.fetchval("SELECT COUNT(*) FROM organizations WHERE owner_user_id=?", owner) == 1


async def test_postgres_detail_uses_one_bound_id_and_one_driver_row(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    # Run the actual DatabasePool SQL/argument adaptation up through asyncpg's fetchrow.
    pool = database.DatabasePool()
    monkeypatch.setattr(pool, "pool", object())
    connection = SimpleNamespace(
        fetchrow=AsyncMock(return_value={"id": 19, "is_active": False, "member_count": 1001, "team_count": 1002})
    )

    @asynccontextmanager
    async def acquire():
        yield connection

    monkeypatch.setattr(pool, "acquire", acquire)
    result = await AuthnzOrgsTeamsRepo(pool).get_organization_detail(19)
    sql, *args = connection.fetchrow.await_args.args
    assert args == [19] and "FROM public.organizations o WHERE o.id = $1" in sql
    assert "FROM public.org_members m WHERE m.org_id = o.id" in sql
    assert "FROM public.teams t WHERE t.org_id = o.id" in sql
    assert sql.count("COUNT(*)") == 2 and connection.fetchrow.await_count == 1
    assert result["is_active"] is False and result["member_count"] == 1001 and result["team_count"] == 1002


async def test_postgres_personal_bootstrap_checks_memberships_after_locking_the_owner():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext

    connection = SimpleNamespace(fetchrow=AsyncMock(side_effect=[{"id": 7}, {"exists": 1}]))

    @asynccontextmanager
    async def transaction(**_kwargs):
        yield connection

    repo = AuthnzOrgsTeamsRepo(SimpleNamespace(pool=object(), transaction=transaction))
    await repo.create_personal_organization_if_needed(
        name="Already enrolled",
        owner_user_id=7,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    lock, check = connection.fetchrow.await_args_list
    assert lock.args == ("SELECT id FROM public.users WHERE id = $1 FOR UPDATE", 7)
    assert "FROM public.org_members WHERE user_id = $1" in check.args[0]
    assert "FROM public.team_members" in check.args[0] and check.args[1:] == (7,)
