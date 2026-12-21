from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.federation import provisioning_service as provisioning_module
from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import (
    FederationProvisioningService,
)
from tldw_Server_API.app.core.AuthNZ.membership_writer import AnchorOwnership


@pytest.mark.parametrize(
    ("role_reads", "managed", "assigned", "applied"),
    (
        ([False, True], False, True, True),
        ([False, False], False, True, False),
        ([True], False, False, False),
        ([True], True, False, True),
    ),
)
@pytest.mark.asyncio
async def test_role_grants_preserve_assignment_and_managed_ownership(
    monkeypatch: pytest.MonkeyPatch,
    role_reads: list[bool],
    managed: bool,
    assigned: bool,
    applied: bool,
) -> None:
    users_repo = Mock()
    users_repo.has_role_assignment = AsyncMock(side_effect=role_reads)
    users_repo.assign_role_if_missing = AsyncMock(return_value=True)
    managed_repo = Mock()
    managed_repo.ensure_tables = AsyncMock()
    managed_repo.list_for_provider_user = AsyncMock(
        return_value=[{"grant_kind": "role", "target_ref": "member"}] if managed else [],
    )
    managed_repo.upsert_grant = AsyncMock()
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", lambda **_: users_repo)
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", lambda **_: Mock())
    monkeypatch.setattr(
        provisioning_module,
        "FederatedManagedGrantRepo",
        lambda **_: managed_repo,
    )

    result = await FederationProvisioningService(db_pool=object()).apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "jit_grant_only"}},
        user_id=7,
        mapped_claims={"derived_roles": ["member"]},
    )

    assert result == {
        "mode": "jit_grant_only",
        "applied": applied,
        "org_ids": [],
        "team_ids": [],
        "roles": ["member"] if applied else [],
        "revoked_org_ids": [],
        "revoked_team_ids": [],
        "revoked_roles": [],
    }
    if assigned:
        users_repo.assign_role_if_missing.assert_awaited_once_with(
            user_id=7,
            role_name="member",
        )
    else:
        users_repo.assign_role_if_missing.assert_not_awaited()
    if applied:
        managed_repo.upsert_grant.assert_awaited_once_with(
            identity_provider_id=5,
            user_id=7,
            grant_kind="role",
            target_ref="member",
        )
    else:
        managed_repo.upsert_grant.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_mapped_grants_ignores_memberships_with_missing_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StubOrgsRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def get_org_member(self, org_id: int, user_id: int):
            if org_id == 12 and user_id == 7:
                return {"role": "member"}
            return None

        async def get_team_member(self, team_id: int, user_id: int):
            return None

        async def list_memberships_for_user(self, user_id: int):
            return [
                {"org_id": None, "team_id": None, "team_name": "Unexpected"},
                {"org_id": 12, "team_id": 99, "team_name": provisioning_module.DEFAULT_BASE_TEAM_NAME},
            ]

    class _StubUsersRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def has_role_assignment(self, user_id: int, role_name: str) -> bool:
            return False

    class _StubManagedGrantRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def ensure_tables(self) -> None:
            return None

        async def list_for_provider_user(self, *, identity_provider_id: int, user_id: int):
            return [{"grant_kind": "org", "target_ref": "12"}]

    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", _StubOrgsRepo)
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", _StubUsersRepo)
    monkeypatch.setattr(provisioning_module, "FederatedManagedGrantRepo", _StubManagedGrantRepo)

    service = FederationProvisioningService(db_pool=None)

    preview = await service.preview_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "sync_managed_only"}},
        user_id=7,
        mapped_claims={"derived_org_ids": [], "derived_team_ids": [], "derived_roles": []},
    )

    assert preview["revoke_org_ids"] == [12]


@pytest.mark.asyncio
async def test_apply_mapped_grants_ignores_memberships_with_missing_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StubOrgsRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def get_org_member(self, org_id: int, user_id: int):
            if org_id == 12 and user_id == 7:
                return {"role": "member"}
            return None

        async def get_team_member(self, team_id: int, user_id: int):
            return None

        async def list_memberships_for_user(self, user_id: int):
            return [
                {"org_id": None, "team_name": None},
                {"org_id": 12, "team_name": provisioning_module.DEFAULT_BASE_TEAM_NAME},
            ]

        async def remove_org_member_on_connection(self, **kwargs):
            observed_removals.append(kwargs)
            return {"removed": True}

    class _StubUsersRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def has_role_assignment(self, user_id: int, role_name: str) -> bool:
            return False

        async def remove_role_if_present(self, user_id: int, role_name: str) -> bool:
            return False

    class _StubManagedGrantRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool
            self.deleted: list[tuple[str, str]] = []

        async def ensure_tables(self) -> None:
            return None

        async def list_for_provider_user(self, *, identity_provider_id: int, user_id: int):
            return [{"grant_kind": "org", "target_ref": "12"}]

        async def delete_grant(
            self,
            *,
            identity_provider_id: int,
            user_id: int,
            grant_kind: str,
            target_ref: str,
        ) -> None:
            self.deleted.append((grant_kind, target_ref))

        async def upsert_grant(self, **kwargs) -> None:  # noqa: ANN003
            return None

    class _ObservedPool:
        pool = None

        def __init__(self) -> None:
            self.transaction_count = 0
            self.conn = object()

        @asynccontextmanager
        async def transaction(
            self,
            *,
            acquire_timeout_seconds: float | None = None,
        ):
            assert acquire_timeout_seconds is not None
            self.transaction_count += 1
            yield self.conn

    observed_removals: list[dict] = []
    pool = _ObservedPool()
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", _StubOrgsRepo)
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", _StubUsersRepo)
    monkeypatch.setattr(provisioning_module, "FederatedManagedGrantRepo", _StubManagedGrantRepo)

    service = FederationProvisioningService(db_pool=pool)

    result = await service.apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "sync_managed_only"}},
        user_id=7,
        mapped_claims={"derived_org_ids": [], "derived_team_ids": [], "derived_roles": []},
    )

    assert result["revoked_org_ids"] == [12]
    assert pool.transaction_count == 1
    assert len(observed_removals) == 1
    assert observed_removals[0]["conn"] is pool.conn
    assert observed_removals[0]["preserve_non_default_teams"] is True
    assert (
        observed_removals[0]["context"]
        is provisioning_module._FEDERATION_MEMBERSHIP_CONTEXT
    )
    assert (
        observed_removals[0]["anchor_ownership"]
        is AnchorOwnership.WRITER_OWNS_ANCHOR
    )
    assert isinstance(observed_removals[0]["operation_time"], datetime)


@pytest.mark.asyncio
async def test_federated_org_grant_uses_bootstrap_writer_on_caller_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_grants: list[dict] = []

    class _ObservedPool:
        pool = None

        def __init__(self) -> None:
            self.transaction_count = 0
            self.conn = object()

        @asynccontextmanager
        async def transaction(
            self,
            *,
            acquire_timeout_seconds: float | None = None,
        ):
            assert acquire_timeout_seconds is not None
            self.transaction_count += 1
            yield self.conn

    class _StubOrgsRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def get_org_member(self, org_id: int, user_id: int):
            return None

        async def provision_org_membership_on_connection(self, **kwargs):
            observed_grants.append(kwargs)
            return Mock(org_membership=Mock(changed=True))

    class _StubUsersRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

    class _StubManagedGrantRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def ensure_tables(self) -> None:
            return None

        async def list_for_provider_user(self, **kwargs):
            return []

        async def upsert_grant(self, **kwargs) -> None:
            return None

    pool = _ObservedPool()
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", _StubOrgsRepo)
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", _StubUsersRepo)
    monkeypatch.setattr(
        provisioning_module,
        "FederatedManagedGrantRepo",
        _StubManagedGrantRepo,
    )

    result = await FederationProvisioningService(db_pool=pool).apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "jit_grant_only"}},
        user_id=7,
        mapped_claims={
            "derived_org_ids": [12],
            "derived_team_ids": [],
            "derived_roles": [],
        },
    )

    assert result["org_ids"] == [12]
    assert pool.transaction_count == 1
    assert len(observed_grants) == 1
    assert observed_grants[0]["conn"] is pool.conn
    assert (
        observed_grants[0]["context"]
        is provisioning_module._FEDERATION_MEMBERSHIP_CONTEXT
    )
    assert (
        observed_grants[0]["anchor_ownership"]
        is AnchorOwnership.WRITER_OWNS_ANCHOR
    )
    assert observed_grants[0]["team_id"] is None
    assert observed_grants[0]["team_role"] is None
    assert observed_grants[0]["team_failure_is_best_effort"] is False
    assert isinstance(observed_grants[0]["operation_time"], datetime)


@pytest.mark.parametrize(
    ("mode", "derived_roles", "managed_rows"),
    (
        ("jit_grant_only", ["member"], []),
        (
            "sync_managed_only",
            [],
            [{"grant_kind": "role", "target_ref": "member"}],
        ),
    ),
)
@pytest.mark.asyncio
async def test_role_grant_failures_do_not_render_backend_exception(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    derived_roles: list[str],
    managed_rows: list[dict[str, str]],
) -> None:
    secret = "secret SQL at /private/federation.db"

    class _StubOrgsRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

    class _StubUsersRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def has_role_assignment(self, **_kwargs) -> bool:
            raise RuntimeError(secret)

    class _StubManagedGrantRepo:
        def __init__(self, db_pool=None) -> None:
            self.db_pool = db_pool

        async def ensure_tables(self) -> None:
            return None

        async def list_for_provider_user(self, **_kwargs):
            return managed_rows

    class _Logger:
        def __init__(self) -> None:
            self.events: list[str] = []

        def bind(self, **values):
            self.events.append(repr(values))
            return self

        def warning(self, message: str, *args) -> None:
            self.events.append(message.format(*args))

    logger_stub = _Logger()
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", _StubOrgsRepo)
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", _StubUsersRepo)
    monkeypatch.setattr(
        provisioning_module,
        "FederatedManagedGrantRepo",
        _StubManagedGrantRepo,
    )
    monkeypatch.setattr(provisioning_module, "logger", logger_stub)

    await FederationProvisioningService(db_pool=object()).apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": mode}},
        user_id=7,
        mapped_claims={
            "derived_org_ids": [],
            "derived_team_ids": [],
            "derived_roles": derived_roles,
        },
    )

    rendered = "\n".join(logger_stub.events)
    assert secret not in rendered
    assert "RuntimeError" in rendered


@pytest.mark.asyncio
async def test_provider_cannot_claim_grants_created_after_lookup(monkeypatch):
    """A different writer won all three inserts after the provider read missing rows."""
    pool = Mock()

    @asynccontextmanager
    async def transaction(**kwargs):
        yield object()

    pool.transaction = transaction
    users = Mock()
    users.has_role_assignment = AsyncMock(side_effect=[False, True])
    users.assign_role_if_missing = AsyncMock(return_value=False)
    orgs = Mock()
    orgs.get_org_member = AsyncMock(return_value=None)
    orgs.get_team = AsyncMock(return_value={"org_id": 12, "is_active": True})
    orgs.get_team_member = AsyncMock(return_value=None)
    orgs.provision_org_membership_on_connection = AsyncMock(
        return_value=Mock(org_membership=Mock(changed=False))
    )
    orgs.add_team_member_on_connection = AsyncMock(return_value={"changed": False})
    grants = Mock()
    grants.ensure_tables = AsyncMock()
    grants.list_for_provider_user = AsyncMock(return_value=[])
    grants.upsert_grant = AsyncMock()
    monkeypatch.setattr(provisioning_module, "AuthnzUsersRepo", lambda **_: users)
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", lambda **_: orgs)
    monkeypatch.setattr(provisioning_module, "FederatedManagedGrantRepo", lambda **_: grants)

    result = await FederationProvisioningService(db_pool=pool).apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "jit_grant_only"}},
        user_id=7,
        mapped_claims={"derived_roles": ["member"], "derived_team_ids": [8], "derived_org_ids": [12]},
    )
    users.assign_role_if_missing.assert_awaited_once()
    orgs.provision_org_membership_on_connection.assert_awaited_once()
    orgs.add_team_member_on_connection.assert_awaited_once()
    grants.upsert_grant.assert_not_awaited()
    assert not result["applied"]



@pytest.mark.asyncio
async def test_jit_requires_verified_email_before_registration():
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.auth import _provision_federated_user

    registration = Mock()
    with pytest.raises(HTTPException) as exc:
        await _provision_federated_user(
            mapped_claims={"email": "alice@example.com"},
            registration_service=registration,
            default_role="user",
        )
    assert exc.value.status_code == 403
    assert not registration.mock_calls
