"""Committed admin profile receipts through the mounted multi-user API."""

from __future__ import annotations

import secrets
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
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
from tldw_Server_API.app.core.AuthNZ.password_service import get_password_service
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.main import app
from tldw_Server_API.app.services import admin_profiles_service
from tldw_Server_API.app.services.storage_quota_service import reset_storage_service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
EMAIL = "identity.email"
PREFERENCE = "preferences.chat.default_character_id"


@dataclass
class Profiles:
    client: httpx.AsyncClient
    pool: DatabasePool
    admin: dict[str, str]
    target: int
    other: int

    async def get(self, user_id: int) -> dict:
        response = await self.client.get(
            f"/api/v1/admin/users/{user_id}/profile",
            params={"sections": "identity,preferences", "include_raw": True},
            headers=self.admin,
        )
        response.raise_for_status()
        return response.json()

    async def update(self, key: str, value: str | None, version: str, *, dry_run: bool = False) -> httpx.Response:
        return await self.client.patch(
            f"/api/v1/admin/users/{self.target}/profile",
            headers=self.admin,
            json={
                "profile_version": version,
                "dry_run": dry_run,
                "updates": [{"key": key, "value": value}],
            },
        )


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def profiles(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_services,
) -> AsyncIterator[Profiles]:
    backend = request.param
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if backend == "postgres"
        else f"sqlite:///{tmp_path / 'profiles.db'}"
    )
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_hex(32))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    reset_settings()
    await reset_storage_service()
    assert await setup_database()  # nosec B101
    pool = await get_db_pool()
    assert pool.backend_type == backend  # nosec B101
    users = UsersDB(pool)
    await users.initialize()
    repo = AuthnzUsersRepo(pool)
    password_service = get_password_service()
    password = password_service.generate_secure_password()
    password_hash = password_service.hash_password(password)
    ids: dict[str, int] = {}
    headers_by_name: dict[str, dict[str, str]] = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for name, role in (("actor", "admin"), ("target", "user"), ("other", "user")):
            user = await users.create_user(
                username=name,
                email=f"{name}@example.com",
                password_hash=password_hash,
                role=role,
                is_verified=True,
            )
            ids[name] = int(user["id"])
            await repo.assign_role_if_missing(user_id=ids[name], role_name=role)
            if name == "actor":
                # These fields require the catalog's user role in addition to the admin router role.
                await repo.assign_role_if_missing(user_id=ids[name], role_name="user")
            if name in {"actor", "target"}:
                login = await client.post("/api/v1/auth/login", data={"username": name, "password": password})
                login.raise_for_status()
                headers = {"Authorization": "Bearer " + login.json()["access_token"]}
                identity = await client.get("/api/v1/auth/me", headers=headers)
                identity.raise_for_status()
                assert int(identity.json()["id"]) == ids[name]  # nosec B101
                headers_by_name[name] = headers
        client.cookies.clear()
        try:
            yield Profiles(client, pool, headers_by_name["actor"], ids["target"], ids["other"])
        finally:
            # The profile routes cache a storage service bound to this fixture's database.
            await reset_storage_service()


def revision(payload: dict) -> datetime:
    return datetime.fromisoformat(payload["profile_version"].replace("Z", "+00:00"))


async def test_admin_email_validation_and_dry_run(profiles: Profiles) -> None:
    before = await profiles.get(profiles.target)
    other_before = await profiles.get(profiles.other)
    original = before["profile_version"]

    preview = await profiles.update(EMAIL, "New.Profile@EXAMPLE.COM", original, dry_run=True)
    preview.raise_for_status()
    assert preview.json() == {"applied": [EMAIL], "skipped": [], "profile_version": original}  # nosec B101
    assert await profiles.get(profiles.target) == before  # nosec B101

    update = await profiles.update(EMAIL, "New.Profile@EXAMPLE.COM", original)
    update.raise_for_status()
    committed = await profiles.get(profiles.target)
    assert committed["user"]["email"] == "new.profile@example.com"  # nosec B101
    assert committed["profile_version"] == update.json()["profile_version"]  # nosec B101
    assert revision(committed) > revision(before)  # nosec B101

    for dry_run in (True, False):
        invalid = await profiles.update(EMAIL, "invalid address", committed["profile_version"], dry_run=dry_run)
        assert invalid.status_code == 422  # nosec B101
        assert invalid.json()["error_code"] == "profile_update_invalid"  # nosec B101
        assert invalid.json()["errors"] == [{"key": EMAIL, "message": "invalid_email"}]  # nosec B101
        assert await profiles.get(profiles.target) == committed  # nosec B101
    assert await profiles.get(profiles.other) == other_before  # nosec B101


async def test_admin_can_reuse_committed_receipt_to_clear_preference(profiles: Profiles) -> None:
    before = await profiles.get(profiles.target)
    other_before = await profiles.get(profiles.other)
    created = await profiles.update(PREFERENCE, "reader", before["profile_version"])
    created.raise_for_status()
    set_profile = await profiles.get(profiles.target)
    assert set_profile["preferences"][PREFERENCE] == "reader"  # nosec B101
    assert set_profile["profile_version"] == created.json()["profile_version"]  # nosec B101
    assert revision(set_profile) > revision(before)  # nosec B101

    cleared = await profiles.update(PREFERENCE, None, created.json()["profile_version"])
    cleared.raise_for_status()
    after = await profiles.get(profiles.target)
    assert after["profile_version"] == cleared.json()["profile_version"]  # nosec B101
    assert revision(after) > revision(set_profile)  # nosec B101
    assert PREFERENCE not in after["preferences"]  # nosec B101
    assert not any(entry["key"] == PREFERENCE for entry in after["raw_overrides"]["user"])  # nosec B101

    stale = await profiles.update(PREFERENCE, "stale", created.json()["profile_version"])
    assert stale.status_code == 409  # nosec B101
    assert stale.json()["error_code"] == "profile_version_mismatch"  # nosec B101
    assert await profiles.get(profiles.target) == after  # nosec B101
    assert await profiles.get(profiles.other) == other_before  # nosec B101


@pytest.mark.parametrize("profiles", ["sqlite"], indirect=True)
async def test_two_identity_writes_in_one_sqlite_second(profiles: Profiles, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fix only SQLite's wall clock on new connections to this file. Both requests
    # still run their normal BEGIN IMMEDIATE, native SQL and committed readback.
    fixed_second = "2026-02-01 01:02:03"
    connect = sqlite3.connect

    def fixed_clock_connect(database, *args, **kwargs):
        connection = connect(database, *args, **kwargs)
        if str(database) == str(profiles.pool.db_path):
            connection.create_function("current_timestamp", 0, lambda: fixed_second)
        return connection

    monkeypatch.setattr(sqlite3, "connect", fixed_clock_connect)
    initial = await profiles.get(profiles.target)
    current = initial
    for email in ("first@example.com", "second@example.com"):
        updated = await profiles.update(EMAIL, email, current["profile_version"])
        updated.raise_for_status()
        committed = await profiles.get(profiles.target)
        assert committed["profile_version"] == updated.json()["profile_version"]  # nosec B101
        assert revision(committed) > revision(current)  # nosec B101
        assert committed["user"]["email"] == email  # nosec B101
        assert (
            await profiles.pool.fetchval("SELECT updated_at FROM users WHERE id = ?", profiles.target) == fixed_second
        )  # nosec B101
        current = updated.json()
    rejected = await profiles.update(EMAIL, "stale@example.com", initial["profile_version"])
    assert rejected.status_code == 409  # nosec B101
    assert (await profiles.get(profiles.target))["user"]["email"] == "second@example.com"  # nosec B101


@pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "confirmed-apply"])
async def test_empty_bulk_profile_selection_does_not_enumerate_or_write(
    profiles: Profiles, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    before = await profiles.get(profiles.target)
    # Observe the service's directory acquisition for both paged and single-query selection.
    directory = Mock(wraps=AuthnzUsersRepo)
    monkeypatch.setattr(admin_profiles_service, "AuthnzUsersRepo", directory)
    response = await profiles.client.post(
        "/api/v1/admin/users/profile/bulk",
        headers=profiles.admin,
        json={
            "search": "target",
            "user_ids": [],
            "dry_run": dry_run,
            "confirm": True,
            "updates": [{"key": PREFERENCE, "value": "reader"}],
        },
    )
    response.raise_for_status()
    assert response.json() == {  # nosec B101
        "dry_run": dry_run,
        "total_targets": 0,
        "updated": 0,
        "skipped": 0,
        "failed": 0,
        "results": [],
    }
    directory.from_pool.assert_not_called()
    assert await profiles.get(profiles.target) == before  # nosec B101


async def test_bulk_profile_selection_intersects_organization_and_team(profiles: Profiles) -> None:
    bootstrap = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    org = await create_organization(name="Profile targets", owner_user_id=None)
    for user_id in (profiles.target, profiles.other):
        await add_org_member(org_id=org["id"], user_id=user_id, role="member", context=bootstrap)
    team = await create_team(org_id=org["id"], name="Selected team")
    await add_team_member(team_id=team["id"], user_id=profiles.target, role="member", context=bootstrap)

    async def bulk(**selection):
        response = await profiles.client.post(
            "/api/v1/admin/users/profile/bulk",
            headers=profiles.admin,
            json={
                "org_id": org["id"],
                "dry_run": True,
                "updates": [{"key": PREFERENCE, "value": "reader"}],
                **selection,
            },
        )
        response.raise_for_status()
        return [row["user_id"] for row in response.json()["results"]]

    before = await profiles.get(profiles.target)
    assert await bulk() == sorted([profiles.target, profiles.other])  # nosec B101
    assert await bulk(user_ids=None) == sorted([profiles.target, profiles.other])  # nosec B101 - pytest assertion
    assert await bulk(team_id=team["id"], user_ids=[profiles.other, profiles.target]) == [profiles.target]  # nosec B101
    assert await bulk(user_ids=[profiles.other], dry_run=False, confirm=True) == [profiles.other]  # nosec B101
    assert await profiles.get(profiles.target) == before  # nosec B101
    assert (await profiles.get(profiles.other))["preferences"][PREFERENCE] == "reader"  # nosec B101
