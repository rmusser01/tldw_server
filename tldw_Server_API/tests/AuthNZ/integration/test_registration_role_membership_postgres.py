from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import RegistrationError
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    AnchorOwnership,
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import (
    AuthnzOrgsTeamsRepo,
)
from tldw_Server_API.app.services.registration_service import RegistrationService


class _PasswordService:
    def validate_password_strength(self, _password: str, _username: str) -> None:
        return None

    def hash_password(self, _password: str) -> str:
        return "hashed-password"


class _ObservedPool:
    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self.pool = pool.pool
        self.transaction_connections: list[Any] = []

    @asynccontextmanager
    async def transaction(
        self,
        *,
        acquire_timeout_seconds: float | None = None,
    ):
        async with self._pool.transaction(
            acquire_timeout_seconds=acquire_timeout_seconds,
        ) as conn:
            self.transaction_connections.append(conn)
            yield conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)


@pytest.mark.asyncio
async def test_unknown_registration_code_role_rolls_back_every_postgres_write(
    isolated_test_environment,
    tmp_path,
    monkeypatch, fresh_services
) -> None:
    _client, _db_name = isolated_test_environment
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT current_database()") == _db_name
    await pool.execute(
        """
            INSERT INTO registration_codes
                (code, max_uses, times_used, expires_at, role_to_grant, is_active)
            VALUES ($1, 1, 0, $2, $3, TRUE)
            """,
        "unknown-role-code",
        datetime.utcnow() + timedelta(hours=1),
        "missing-role",
    )

    settings = SimpleNamespace(
        ENABLE_REGISTRATION=True,
        REQUIRE_REGISTRATION_CODE=False,
        DEFAULT_USER_ROLE="user",
        DEFAULT_STORAGE_QUOTA_MB=5120,
        ENABLE_ORG_SCOPED_REGISTRATION_CODES=False,
        USER_DATA_BASE_PATH=str(tmp_path / "users"),
        CHROMADB_BASE_PATH=None,
    )
    service = RegistrationService(
        db_pool=pool,
        password_service=_PasswordService(),
        settings=settings,
    )
    monkeypatch.setattr(service, "_create_user_directories", lambda _user_id: True)

    with pytest.raises(RegistrationError, match="missing-role"):
        await service.register_user(
            username="postgres-rollback-user",
            email="postgres-rollback@example.com",
            password="StrongPass123!",
            registration_code="unknown-role-code",
        )

    user_count = await pool.fetchval(
        "SELECT COUNT(*) FROM users WHERE username = $1",
        "postgres-rollback-user",
    )
    membership_count = await pool.fetchval(
        """
            SELECT COUNT(*)
            FROM user_roles ur
            JOIN users u ON u.id = ur.user_id
            WHERE u.username = $1
            """,
        "postgres-rollback-user",
    )
    times_used = await pool.fetchval(
        "SELECT times_used FROM registration_codes WHERE code = $1",
        "unknown-role-code",
    )

    assert (user_count, membership_count, times_used) == (0, 0, 0)


@pytest.mark.asyncio
async def test_privileged_registration_writes_storage_quota_override_postgres(
    isolated_test_environment,
    tmp_path,
    monkeypatch, fresh_services
) -> None:
    """The privileged path writes limits.storage_quota_mb in the registration transaction; a plain signup writes none."""
    _client, _db_name = isolated_test_environment
    pool = await get_db_pool()
    settings = SimpleNamespace(
        ENABLE_REGISTRATION=True,
        REQUIRE_REGISTRATION_CODE=False,
        DEFAULT_USER_ROLE="user",
        DEFAULT_STORAGE_QUOTA_MB=5120,
        ENABLE_ORG_SCOPED_REGISTRATION_CODES=False,
        USER_DATA_BASE_PATH=str(tmp_path / "users"),
        CHROMADB_BASE_PATH=None,
    )
    service = RegistrationService(
        db_pool=pool,
        password_service=_PasswordService(),
        settings=settings,
    )
    monkeypatch.setattr(service, "_create_user_directories", lambda _user_id: True)

    plain = await service.register_user(
        username="pg-quota-plain",
        email="pg-quota-plain@example.com",
        password="StrongPass123!",
    )
    privileged = await service.register_user(
        username="pg-quota-admin-made",
        email="pg-quota-admin-made@example.com",
        password="StrongPass123!",
        created_by=int(plain["user_id"]),
        storage_quota_override=250,
    )

    sql = "SELECT value_json FROM user_config_overrides WHERE user_id = $1 AND key = 'limits.storage_quota_mb'"
    assert str(await pool.fetchval(sql, int(privileged["user_id"]))) == "250"
    assert await pool.fetchval(sql, int(plain["user_id"])) is None


def _registration_settings(tmp_path, *, org_scoped: bool) -> SimpleNamespace:
    return SimpleNamespace(
        ENABLE_REGISTRATION=True,
        REQUIRE_REGISTRATION_CODE=False,
        DEFAULT_USER_ROLE="user",
        DEFAULT_STORAGE_QUOTA_MB=5120,
        ENABLE_ORG_SCOPED_REGISTRATION_CODES=org_scoped,
        USER_DATA_BASE_PATH=str(tmp_path / "users"),
        CHROMADB_BASE_PATH=None,
    )


@pytest.mark.asyncio
async def test_invited_registration_is_single_use_across_connections(test_db_pool, tmp_path, monkeypatch):
    """Two workers registering with the same invitation get one success and one normal refusal."""
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.exceptions import InvalidRegistrationCodeError
    from tldw_Server_API.app.services import admin_system_ops_service as ops

    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "ops.json")
    address = "pg-invited@example.com"
    invitation = ops.create_invitation(email=address)
    settings = _registration_settings(tmp_path, org_scoped=False)
    settings.REQUIRE_REGISTRATION_CODE = True
    services = [
        RegistrationService(db_pool=test_db_pool, password_service=_PasswordService(), settings=settings)
        for _ in range(2)
    ]
    for service in services:
        monkeypatch.setattr(service, "_create_user_directories", lambda _id: True)
    results = await asyncio.gather(
        *(
            service.register_user(
                username=f"pg-invited-{index}", email=address, password=address, invitation_token=invitation["token"]
            )
            for index, service in enumerate(services)
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(item, dict) for item in results) == 1
    assert sum(isinstance(item, InvalidRegistrationCodeError) for item in results) == 1
    assert await test_db_pool.fetchval("SELECT COUNT(*) FROM users WHERE email=$1", address) == 1
    assert len(ops.list_invitations(status="accepted")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True])
async def test_registration_commit_error_releases_only_uncommitted_invitation(
    test_db_pool, tmp_path, monkeypatch, committed
):
    """A failed commit is retryable, but a connection error after commit is not."""
    from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
    from tldw_Server_API.app.services import admin_system_ops_service as ops

    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "ops.json")
    address = "pg-commit-invited@example.com"
    invitation = ops.create_invitation(email=address)
    pool = _ObservedPool(test_db_pool)
    service = RegistrationService(
        db_pool=pool, password_service=_PasswordService(), settings=_registration_settings(tmp_path, org_scoped=False)
    )
    monkeypatch.setattr(service, "_create_user_directories", lambda _id: True)

    @asynccontextmanager
    async def broken_commit(**kwargs):
        async with test_db_pool.transaction(**kwargs) as conn:
            yield conn
            if not committed:
                raise TransactionError("commit failed")
        raise TransactionError("release failed")

    monkeypatch.setattr(pool, "transaction", broken_commit)
    with pytest.raises(TransactionError):
        await service.register_user(
            username="pg-commit-invited", email=address, password=address, invitation_token=invitation["token"]
        )
    assert await test_db_pool.fetchval("SELECT COUNT(*) FROM users WHERE email=$1", address) == int(committed)
    assert ops.list_invitations()[0]["status"] == ("accepted" if committed else "pending")


@pytest.mark.asyncio
async def test_org_scoped_registration_uses_registration_writer_on_same_pg_connection(
    test_db_pool,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = AuthnzOrgsTeamsRepo(test_db_pool)
    organization = await repo.create_organization(name="PG registration organization")
    org_id = int(organization["id"])
    team = await repo.create_team(org_id=org_id, name="PG registration team")
    team_id = int(team["id"])
    async with test_db_pool.transaction() as conn:
        await conn.execute(
            """
            INSERT INTO registration_codes
                (code, max_uses, times_used, expires_at, role_to_grant, is_active,
                 org_id, org_role, team_id)
            VALUES ($1, 1, 0, $2, $3, TRUE, $4, $5, $6)
            """,
            "pg-org-registration-code",
            datetime.utcnow() + timedelta(hours=1),
            "user",
            org_id,
            "admin",
            team_id,
        )

    observed_pool = _ObservedPool(test_db_pool)
    service = RegistrationService(
        db_pool=observed_pool,
        password_service=_PasswordService(),
        settings=_registration_settings(tmp_path, org_scoped=True),
    )
    monkeypatch.setattr(service, "_create_user_directories", lambda _user_id: True)
    observed: list[dict[str, Any]] = []
    original = AuthnzOrgsTeamsRepo.provision_org_membership_on_connection

    async def _record(self, **kwargs):
        observed.append(kwargs)
        return await original(self, **kwargs)

    monkeypatch.setattr(
        AuthnzOrgsTeamsRepo,
        "provision_org_membership_on_connection",
        _record,
    )

    payload = await service.register_user(
        username="pg-org-registration-user",
        email="pg-org-registration-user@example.com",
        password="StrongPass123!",
        registration_code="pg-org-registration-code",
    )

    assert len(observed) == 1
    assert observed[0]["conn"] is observed_pool.transaction_connections[0]
    assert observed[0]["context"] == TrustedMembershipWriteContext(
        trusted_reason=TrustedMembershipReason.REGISTRATION,
    )
    assert observed[0]["anchor_ownership"] is AnchorOwnership.WRITER_OWNS_ANCHOR
    assert observed[0]["team_id"] == team_id
    assert observed[0]["team_role"] == "member"
    assert observed[0]["team_failure_is_best_effort"] is False
    assert await test_db_pool.fetchval(
        "SELECT role FROM org_members WHERE org_id = $1 AND user_id = $2",
        org_id,
        payload["user_id"],
    ) == "admin"
    assert await test_db_pool.fetchval(
        "SELECT role FROM team_members WHERE team_id = $1 AND user_id = $2",
        team_id,
        payload["user_id"],
    ) == "member"


@pytest.mark.asyncio
async def test_invite_registration_recovers_by_reserved_uuid_postgres(
    isolated_test_environment, fresh_services, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted response can only resume the user created by this invite."""
    from uuid import uuid4

    _, db_name = isolated_test_environment
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT current_database()") == db_name
    service = RegistrationService(
        db_pool=pool,
        settings=_registration_settings(tmp_path, org_scoped=False),
    )
    monkeypatch.setattr(service, "_create_user_directories", lambda _user_id: True)
    identity = {
        "username": "pg-child",
        "email": "pg-child@example.com",
        "password": service.password_service.generate_secure_password(username="pg-child"),
    }
    reservation = str(uuid4())
    user = await service.register_user(**identity, reserved_user_uuid=reservation)
    assert await service.registered_user_id(reservation, **identity) == str(user["user_id"])
    assert await service.registered_user_id(str(uuid4()), **identity) is None
