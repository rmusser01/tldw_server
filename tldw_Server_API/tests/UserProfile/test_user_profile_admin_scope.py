from __future__ import annotations

import sqlite3
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.admin import _load_bulk_user_candidates
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import ensure_authnz_schema_ready_once
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.orgs_teams import (
    add_org_member,
    add_team_member,
    create_organization,
    create_team,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.services import admin_profiles_service


@pytest.mark.unit
async def test_profile_admin_scope_enterprise_mode_denies_single_user_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enterprise mode's denial of single-user platform-admin rights must apply here too
    (same bug class as Qodo Q2; round 2 finding).

    subject="single_user" makes the real is_single_user_principal() return True for
    every caller, so this exercises the real enterprise-mode gate, not a per-module mock.
    user_id=None means the only way past is_platform_admin() is the old single-user
    short-circuit; with it removed, the function falls through to its own "no user_id"
    403 instead of granting full scope.
    """
    monkeypatch.setenv("ADMIN_UI_ENTERPRISE_MODE", "1")
    principal = AuthPrincipal(kind="user", user_id=None, is_admin=False, subject="single_user")
    with pytest.raises(HTTPException) as exc:
        await admin_profiles_service._get_profile_admin_scope(principal)
    assert exc.value.status_code == 403


@pytest.mark.unit
async def test_profile_admin_scope_allows_single_user_principal_outside_enterprise_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside enterprise mode, the single-user principal keeps full profile-admin scope."""
    monkeypatch.delenv("ADMIN_UI_ENTERPRISE_MODE", raising=False)
    principal = AuthPrincipal(kind="user", user_id=None, is_admin=False, subject="single_user")
    scope = await admin_profiles_service._get_profile_admin_scope(principal)
    assert scope.is_platform_admin is True

_BOOTSTRAP_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(
    trusted_reason=TrustedMembershipReason.BOOTSTRAP,
)


@pytest_asyncio.fixture
async def team_admin_env(tmp_path, monkeypatch, fresh_services) -> SimpleNamespace:
    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()
    await ensure_authnz_schema_ready_once()

    pool = await get_db_pool()
    suffix = uuid.uuid4().hex[:8]

    with sqlite3.connect(db_path) as maintenance:
        maintenance.execute(
            """
            INSERT INTO users (username, email, password_hash, is_active)
            VALUES (?, ?, ?, 1)
            """,
            (f"team_admin_{suffix}", f"team_admin_{suffix}@example.com", "x"),
        )
        maintenance.execute(
            """
            INSERT INTO users (username, email, password_hash, is_active)
            VALUES (?, ?, ?, 1)
            """,
            (f"team_member_{suffix}", f"team_member_{suffix}@example.com", "x"),
        )
        maintenance.execute(
            """
            INSERT INTO users (username, email, password_hash, is_active)
            VALUES (?, ?, ?, 1)
            """,
            (f"org_member_{suffix}", f"org_member_{suffix}@example.com", "x"),
        )

    admin_id = await pool.fetchval(
        "SELECT id FROM users WHERE username = ?",
        (f"team_admin_{suffix}",),
    )
    member_id = await pool.fetchval(
        "SELECT id FROM users WHERE username = ?",
        (f"team_member_{suffix}",),
    )
    outsider_id = await pool.fetchval(
        "SELECT id FROM users WHERE username = ?",
        (f"org_member_{suffix}",),
    )

    org = await create_organization(name=f"Scope Org {suffix}", owner_user_id=None)
    org_id = int(org["id"])
    await add_org_member(org_id=org_id, user_id=int(admin_id), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)
    await add_org_member(org_id=org_id, user_id=int(member_id), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)
    await add_org_member(org_id=org_id, user_id=int(outsider_id), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)

    team = await create_team(org_id=org_id, name=f"Scope Team {suffix}")
    team_id = int(team["id"])
    await add_team_member(team_id=team_id, user_id=int(admin_id), role="lead", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)
    await add_team_member(team_id=team_id, user_id=int(member_id), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)

    principal = AuthPrincipal(
        kind="user",
        user_id=int(admin_id),
        roles=[],
        permissions=[],
        is_admin=False,
        org_ids=[],
        team_ids=[],
        active_org_id=None,
        active_team_id=None,
    )
    return SimpleNamespace(
        principal=principal,
        org_id=org_id,
        team_id=team_id,
        admin_id=int(admin_id),
        member_id=int(member_id),
        suffix=suffix,
    )


@pytest.mark.asyncio
@pytest.mark.integration
async def test_team_admin_scope_bulk_candidates(team_admin_env: SimpleNamespace) -> None:
    target_ids = await _load_bulk_user_candidates(
        principal=team_admin_env.principal,
        org_id=None,
        team_id=None,
        role=None,
        is_active=None,
        search=None,
        user_ids=None,
    )
    assert set(target_ids) == {team_admin_env.admin_id, team_admin_env.member_id}

    team_only_ids = await _load_bulk_user_candidates(
        principal=team_admin_env.principal,
        org_id=team_admin_env.org_id,
        team_id=team_admin_env.team_id,
        role=None,
        is_active=None,
        search=None,
        user_ids=None,
    )
    assert set(team_only_ids) == {team_admin_env.admin_id, team_admin_env.member_id}


@pytest.mark.asyncio
@pytest.mark.integration
async def test_team_admin_empty_bulk_selection_skips_enumeration_and_enforces_scope(
    team_admin_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unexpected_member_listing(self: AuthnzOrgsTeamsRepo, team_id: int) -> None:
        pytest.fail(f"Empty selection enumerated members of team {team_id}")

    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_team_members", unexpected_member_listing)
    directory = Mock(wraps=admin_profiles_service.AuthnzUsersRepo)
    monkeypatch.setattr(admin_profiles_service, "AuthnzUsersRepo", directory)
    empty_team_ids = await _load_bulk_user_candidates(
        principal=team_admin_env.principal,
        org_id=team_admin_env.org_id,
        team_id=team_admin_env.team_id,
        role=None,
        is_active=None,
        search=None,
        user_ids=[],
    )
    assert empty_team_ids == []  # nosec B101 - pytest assertion
    directory.from_pool.assert_not_called()

    # An explicit empty selection still validates the requested tenant boundary.
    other_team = await create_team(org_id=team_admin_env.org_id, name=f"Unmanaged team {team_admin_env.suffix}")
    for scope_filters, expected_status in (
        ({"org_id": team_admin_env.org_id + 1000, "team_id": None}, 403),
        ({"org_id": team_admin_env.org_id, "team_id": team_admin_env.team_id + 1000}, 404),
        ({"org_id": team_admin_env.org_id, "team_id": other_team["id"]}, 403),
    ):
        with pytest.raises(HTTPException) as denied:
            await _load_bulk_user_candidates(
                principal=team_admin_env.principal,
                **scope_filters,
                role=None,
                is_active=None,
                search=None,
                user_ids=[],
            )
        assert denied.value.status_code == expected_status  # nosec B101 - pytest assertion
