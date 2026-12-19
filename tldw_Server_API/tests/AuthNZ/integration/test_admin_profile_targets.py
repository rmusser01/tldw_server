"""Admin profile selection uses one directory snapshot and the union of managed scopes."""

from __future__ import annotations

import sqlite3
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileBulkUpdateRequest
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.orgs_teams import add_org_member, add_team_member, create_organization, create_team
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.services import admin_profiles_service, admin_scope_service
from tldw_Server_API.tests.AuthNZ.integration import test_admin_profile_update_receipts as receipts

profiles = receipts.profiles
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


async def test_empty_profile_query_does_not_expand_to_the_directory(profiles: receipts.Profiles) -> None:
    """Omitting the filter allows all matching users. An explicit empty list selects none."""
    endpoint = "/api/v1/admin/users/profile"
    params = {"sections": "identity", "search": "target"}
    unfiltered = await profiles.client.get(endpoint, headers=profiles.admin, params=params)
    unfiltered.raise_for_status()
    assert [item["user"]["id"] for item in unfiltered.json()["profiles"]] == [profiles.target]
    for selection in ("", " , , "):
        response = await profiles.client.get(endpoint, headers=profiles.admin, params={**params, "user_ids": selection})
        response.raise_for_status()
        assert response.json()["total"] == 0
        assert response.json()["profiles"] == []


async def test_mixed_profile_targets_match_individual_authority(profiles: receipts.Profiles) -> None:
    pool = profiles.pool
    async with pool.transaction() as connection:
        writer = VersionedUserWriteGateway(pool.backend_type)
        extra_ids = []
        for name in ("scoped_admin", "outside_team"):
            result = await writer.insert_user(
                connection,
                values={
                    "username": name,
                    "email": name + "@example.com",
                    "role": "user",
                    "password_hash": uuid4().hex,
                    "uuid": str(uuid4()),
                    "is_active": True,
                },
            )
            extra_ids.append(result.affected_user_ids[0])
    actor, outsider = extra_ids
    a = (await create_organization(name="Managed organization", owner_user_id=None))["id"]
    b = (await create_organization(name="Team organization", owner_user_id=None))["id"]
    for org, member, role in (
        (a, actor, "admin"),
        (a, profiles.target, "member"),
        (b, actor, "member"),
        (b, profiles.other, "member"),
        (b, outsider, "member"),
    ):
        await add_org_member(org_id=org, user_id=member, role=role, context=BOOTSTRAP)
    team = (await create_team(org_id=b, name="Managed"))["id"]
    for member, role in ((actor, "lead"), (profiles.other, "member")):
        await add_team_member(team_id=team, user_id=member, role=role, context=BOOTSTRAP)

    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"])
    requested = [outsider, profiles.other, profiles.target, profiles.other]

    async def listed(**filters) -> list[int]:
        page, _ = await admin_profiles_service.list_user_profiles(
            principal=principal,
            sections="identity",
            include_sources=False,
            include_raw=False,
            mask_secrets=True,
            is_active=True,
            search=None,
            page=1,
            limit=10,
            session_manager=None,
            **{"user_ids": None, "role": None, "org_id": None, "team_id": None, **filters},
        )
        assert page.total == len(page.profiles)
        return [item.user.id for item in page.profiles]

    expected = [profiles.target, profiles.other]
    assert await listed() == sorted([actor, *expected])
    assert await listed(user_ids=",".join(map(str, requested))) == expected
    assert await listed(org_id=a, role="user") == sorted([actor, profiles.target])
    assert await listed(org_id=b) == sorted([actor, profiles.other])
    assert await listed(team_id=team) == sorted([actor, profiles.other])
    assert await listed(org_id=a, team_id=team) == []
    for user_id in expected:
        await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=True)
    with pytest.raises(HTTPException) as denied:
        await admin_scope_service.enforce_admin_user_scope(principal, outsider, require_hierarchy=True)
    assert denied.value.status_code == 403
    preview, _ = await admin_profiles_service.bulk_update_user_profiles(
        principal=principal,
        payload=UserProfileBulkUpdateRequest.model_validate(
            {
                "user_ids": requested,
                "dry_run": True,
                "updates": [{"key": receipts.PREFERENCE, "value": "reader"}],
            }
        ),
    )
    assert [item.user_id for item in preview.results] == expected
    assert preview.failed == 0
    assert preview.updated == 2

    # A single array parameter must stay nested when bound on PostgreSQL.
    platform = AuthPrincipal(kind="user", user_id=actor, roles=["admin"])
    for selection, targets in (([], []), ([outsider, outsider, profiles.target], [profiles.target, outsider])):
        assert (
            await admin_profiles_service._load_bulk_user_candidates(
                principal=platform,
                org_id=None,
                team_id=None,
                role=None,
                is_active=None,
                search=None,
                user_ids=selection,
            )
            == targets
        )


@pytest.mark.parametrize("profiles", ["sqlite"], indirect=True)
async def test_profile_directory_reads_bounded_by_page(
    profiles: receipts.Profiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    with sqlite3.connect(profiles.pool.db_path) as connection:
        connection.executemany(
            "INSERT INTO users (username, email, password_hash, role, is_active, created_at) "
            "VALUES (?, ?, ?, 'user', 1, '2026-01-01 00:00:00')",
            [(f"paged{i}", f"paged{i}@example.com", uuid4().hex) for i in range(1001)],
        )
        ids = [r[0] for r in connection.execute("SELECT id FROM users WHERE username LIKE 'paged%' ORDER BY id")]

    reads = []
    fetchall = profiles.pool.fetchall

    async def record_directory_rows(sql, *args):
        rows = await fetchall(sql, *args)
        if "from users" in sql.lower():
            reads.append(len(rows))
        return rows

    monkeypatch.setattr(profiles.pool, "fetchall", record_directory_rows)
    for params, expected, total in (
        ({}, ids[:2], 1001),
        ({"user_ids": str(ids[-1])}, [ids[-1]], 1),
        ({"page": 501}, [ids[-1]], 1001),
        ({"page": 502}, [], 1001),
    ):
        reads.clear()
        response = await profiles.client.get(
            "/api/v1/admin/users/profile",
            headers=profiles.admin,
            params={"sections": "identity", "search": "PAGED", "limit": 2, **params},
        )
        response.raise_for_status()
        data = response.json()
        assert [item["user"]["id"] for item in data["profiles"]] == expected
        assert data["total"] == total
        assert len(reads) == 1
        assert sum(reads) <= 2
