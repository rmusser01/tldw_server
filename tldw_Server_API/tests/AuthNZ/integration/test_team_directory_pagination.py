"""Exercise the self-service team directories on real AuthNZ databases."""

from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, org_deps
from tldw_Server_API.app.api.v1.endpoints import orgs
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


async def _seed(pool: DatabasePool, *, members: bool) -> tuple[int, int, int, int, int, list[int]]:
    """Create one visible organization and a second owner with a separate default team."""
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    repo = AuthnzOrgsTeamsRepo(pool)

    async def create_owner(name: str) -> tuple[int, int, int]:
        user = await users.create_user(name, f"{name}@example.org", "fixture-hash")
        org = await repo.create_organization_with_owner_membership(
            name=name, owner_user_id=user["id"], context=_BOOTSTRAP
        )
        team_id = await pool.fetchval("SELECT id FROM teams WHERE org_id = ?", org["id"])
        return user["id"], org["id"], team_id

    owner, org_id, team_id = await create_owner("directory-owner")
    _, other_org, other_team = await create_owner("other-owner")
    if members:
        # Organization provisioning adds each user to the same default team.
        ids = [owner]
        for n in range(102):
            user = await users.create_user(f"roster-{n}", f"roster-{n}@example.org", "fixture-hash")
            await repo.add_org_member(org_id=org_id, user_id=user["id"], context=_BOOTSTRAP)
            ids.append(user["id"])
    else:
        # Intentionally tie creation times across every page boundary.
        async with pool.transaction() as conn:
            await conn.executemany(
                "INSERT INTO teams (org_id, name) VALUES ($1, $2)"
                if pool.pool
                else "INSERT INTO teams (org_id, name) VALUES (?, ?)",
                [(org_id, f"Group {n}") for n in range(1000)],
            )
        ids = [row["id"] for row in await pool.fetchall("SELECT id FROM teams WHERE org_id = ?", org_id)]
        assert len(ids) == 1001
    return owner, org_id, team_id, other_org, other_team, sorted(ids, reverse=True)


async def _exercise_directory(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, members: bool) -> None:
    owner, org_id, team_id, other_org, other_team, expected = await _seed(pool, members=members)
    app = FastAPI()
    app.include_router(orgs.router)
    actor = AuthPrincipal(kind="user", user_id=owner)
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: actor
    for module in (orgs, org_deps):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    queries = AsyncMock(wraps=pool.fetchall)
    monkeypatch.setattr(pool, "fetchall", queries)
    path = f"/orgs/{org_id}/teams"
    url = f"{path}/{team_id}/members" if members else path
    key = "user_id" if members else "id"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        forbidden = f"/orgs/{other_org}/teams"
        if members:
            forbidden += f"/{other_team}/members"
            for missing in (other_team, -1):
                assert (await client.get(f"{path}/{missing}/members?offset=200")).status_code == 404
        assert (await client.get(forbidden)).status_code == 403

        first = await client.get(url)
        assert first.status_code == 200, first.text
        assert first.json()["total"] == len(expected)
        items = first.json()["items"]
        assert len(items) == 50
        assert first.json()["limit"] == 50 and first.json()["offset"] == 0
        assert all(item["org_id"] == org_id for item in items)
        if members:
            assert all(item["team_id"] == team_id and item["role"] == "member" for item in items)
        else:
            assert all(item["name"] and item["is_active"] for item in items)

        for invalid in ("limit=0", "limit=101", "offset=-1", f"offset={2**63}"):
            assert (await client.get(f"{url}?{invalid}")).status_code == 422

        seen = []
        for offset in range(0, len(expected) + 100, 100):
            queries.reset_mock()
            result = await client.get(url, params={"offset": offset, "limit": 100})
            assert result.status_code == 200, result.text
            body = result.json()
            more = offset + 100 < len(expected)
            metadata = {
                "total": len(expected),
                "limit": 100,
                "offset": offset,
                "has_more": more,
                "next_offset": offset + 100 if more else None,
            }
            assert body["pagination"] == {"mode": "offset", **metadata}
            assert {k: body[k] for k in metadata} == metadata
            assert len(body["items"]) == len(expected[offset : offset + 100])
            seen.extend(item[key] for item in body["items"])
            # Inspect the database fetch so a Python slice cannot satisfy this test.
            queries.assert_awaited_once()
            query, *args = queries.await_args.args
            bounds = "LIMIT $2 OFFSET $3" if pool.pool else "LIMIT ?2 OFFSET ?3"
            assert bounds in " ".join(query.upper().split())
            assert args[-2:] == [100, offset]
        assert seen == expected

        beyond = await client.get(url, params={"offset": 2**63 - 1})
        assert beyond.status_code == 200 and beyond.json()["items"] == []
        assert beyond.json()["total"] == len(expected)

        last = await client.get(url, params={"limit": 1, "offset": len(expected) - 1})
        assert [item[key] for item in last.json()["items"]] == expected[-1:]
        assert last.json()["total"] == len(expected)
        assert last.json()["next_offset"] is None

        # Existing small-directory clients omit both query parameters.
        if members:
            teams = (await client.get(path)).json()
            assert teams["total"] == 1 and teams["items"][0]["id"] == team_id
            assert teams["has_more"] is False and teams["next_offset"] is None
        else:
            roster = (await client.get(f"{path}/{team_id}/members")).json()
            assert roster["total"] == 1 and roster["items"][0]["user_id"] == owner
            empty = (await client.get(f"{path}/{expected[0]}/members")).json()
            assert empty["items"] == [] and empty["total"] == 0
            assert empty["has_more"] is False and empty["next_offset"] is None


@pytest.mark.parametrize("members", [False, True], ids=["teams", "members"])
async def test_sqlite_team_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, members: bool) -> None:
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        await _exercise_directory(pool, monkeypatch, members)
    finally:
        await pool.close()


@pytest.mark.parametrize("members", [False, True], ids=["teams", "members"])
async def test_postgres_team_directory(
    test_db_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, members: bool
) -> None:
    await _exercise_directory(test_db_pool, monkeypatch, members)
