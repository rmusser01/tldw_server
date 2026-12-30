"""Unit contracts for federation snapshots and transaction-scoped membership operations."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.federation import provisioning_service as provisioning_module
from tldw_Server_API.app.core.AuthNZ.federation.claim_mapping import preview_claim_mapping
from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import (
    FederationProvisioningService,
    email_claim_trusted,
)
from tldw_Server_API.app.core.AuthNZ.membership_writer import AnchorOwnership
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import DEFAULT_BASE_TEAM_NAME

pytestmark = pytest.mark.asyncio


@pytest.fixture
def context(monkeypatch):
    """Observe savepoints and granted writes on the caller's sole connection."""
    conn = AsyncMock()
    pool = SimpleNamespace(pool=None, writes=[])

    @asynccontextmanager
    async def transaction(*, acquire_timeout_seconds=None, read_only=False):
        if not read_only:
            pool.writes.append(acquire_timeout_seconds)
        yield conn

    pool.transaction = transaction
    storage = AsyncMock()
    storage.membership_rows.return_value = []
    storage.active_roles.return_value = set()
    storage.ownership_rows.return_value = []
    managed = AsyncMock()
    orgs = AsyncMock()
    monkeypatch.setattr(provisioning_module, "storage", storage)
    monkeypatch.setattr(provisioning_module, "AuthnzOrgsTeamsRepo", lambda _: orgs)
    monkeypatch.setattr(provisioning_module, "FederatedManagedGrantRepo", lambda _: managed)
    return SimpleNamespace(
        service=FederationProvisioningService(pool),
        pool=pool,
        conn=conn,
        storage=storage,
        orgs=orgs,
        managed=managed,
        provider={"id": 5, "provisioning_policy": {"mode": "sync_managed_only"}},
    )


@pytest.mark.parametrize(
    ("present", "managed", "inserted", "applied"),
    ((False, False, True, True), (False, False, False, False), (True, False, False, False), (True, True, False, True)),
)
async def test_role_grants_preserve_assignment_and_managed_ownership(
    context,
    present: bool,
    managed: bool,
    inserted: bool,
    applied: bool,
) -> None:
    context.storage.active_roles.return_value = {"member"} if present else set()
    context.storage.assign_role.return_value = inserted
    if managed:
        context.storage.ownership_rows.return_value = [
            {"identity_provider_id": 5, "grant_kind": "role", "target_ref": "member"}
        ]
    result = await context.service.apply_mapped_grants(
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
    if present:
        context.storage.assign_role.assert_not_awaited()
    else:
        context.storage.assign_role.assert_awaited_once_with(context.conn, False, 7, "member")
    if inserted:
        context.managed.upsert_grant.assert_awaited_once_with(
            identity_provider_id=5, user_id=7, grant_kind="role", target_ref="member", conn=context.conn
        )
    else:
        context.managed.upsert_grant.assert_not_awaited()


def _stale_org(context) -> None:
    context.storage.membership_rows.return_value = [
        {"org_id": None, "team_id": None, "team_name": "Unexpected"},
        {"org_id": 12, "team_id": None, "role": "member"},
        {"org_id": 12, "team_id": 99, "team_name": DEFAULT_BASE_TEAM_NAME},
    ]
    context.storage.ownership_rows.return_value = [{"identity_provider_id": 5, "grant_kind": "org", "target_ref": "12"}]


async def test_preview_mapped_grants_ignores_memberships_with_missing_ids(context):
    _stale_org(context)
    preview = await context.service.preview_mapped_grants(provider=context.provider, user_id=7, mapped_claims={})
    assert preview["revoke_org_ids"] == [12]
    assert not context.pool.writes


def _check_writer(context, writer):
    assert len(context.pool.writes) == 1 and context.pool.writes[0] is not None
    writer.assert_awaited_once()
    kwargs = writer.await_args.kwargs
    assert kwargs["conn"] is context.conn
    assert kwargs["context"] is provisioning_module._FEDERATION_MEMBERSHIP_CONTEXT
    assert kwargs["anchor_ownership"] is AnchorOwnership.WRITER_OWNS_ANCHOR
    assert isinstance(kwargs["operation_time"], datetime)
    return kwargs


async def test_apply_mapped_grants_ignores_memberships_with_missing_ids(context):
    _stale_org(context)
    context.orgs.remove_org_member_on_connection.return_value = {"removed": True}
    result = await context.service.apply_mapped_grants(provider=context.provider, user_id=7, mapped_claims={})
    assert result["revoked_org_ids"] == [12]
    assert _check_writer(context, context.orgs.remove_org_member_on_connection)["preserve_non_default_teams"]
    assert context.managed.delete_grant.await_args.kwargs["conn"] is context.conn


async def test_federated_org_grant_uses_bootstrap_writer_on_caller_transaction(context):
    writer = context.orgs.provision_org_membership_on_connection
    writer.return_value = SimpleNamespace(org_membership=SimpleNamespace(changed=True))
    result = await context.service.apply_mapped_grants(
        provider=context.provider,
        user_id=7,
        mapped_claims={"derived_org_ids": [12]},
    )
    assert result["org_ids"] == [12]
    args = _check_writer(context, writer)
    assert args["team_id"] is None and args["team_role"] is None
    assert args["team_failure_is_best_effort"] is False
    assert context.managed.upsert_grant.await_args.kwargs["conn"] is context.conn


@pytest.mark.parametrize("revoke", [False, True])
async def test_role_grant_failures_do_not_render_backend_exception(context, monkeypatch, revoke):
    secret = "secret SQL at /private/federation.db"
    logger = Mock()
    monkeypatch.setattr(provisioning_module, "logger", logger)
    if revoke:
        context.storage.active_roles.return_value = {"member"}
        context.storage.ownership_rows.return_value = [
            {"identity_provider_id": 5, "grant_kind": "role", "target_ref": "member"}
        ]
        context.storage.remove_role.side_effect = RuntimeError(secret)
    else:
        context.storage.assign_role.side_effect = RuntimeError(secret)
    result = await context.service.apply_mapped_grants(
        provider=context.provider,
        user_id=7,
        mapped_claims={} if revoke else {"derived_roles": ["member"]},
    )
    assert not result["applied"]
    assert secret not in str(logger.mock_calls)
    logger.bind.assert_called_once_with(error_type="RuntimeError")
    context.conn.rollback_savepoint.assert_awaited_once()
    context.managed.delete_grant.assert_not_awaited()
    context.managed.upsert_grant.assert_not_awaited()


async def test_failed_team_resolution_warns_and_never_revokes_user_access(context):
    _stale_org(context)
    context.storage.team_parents.side_effect = RuntimeError("unavailable")
    args = {"provider": context.provider, "user_id": 7, "mapped_claims": {"derived_team_ids": [3]}}
    preview = await context.service.preview_mapped_grants(**args)
    assert preview["warnings"] == ["Failed to resolve mapped team 3"]
    assert not preview["would_change"]
    assert not (await context.service.apply_mapped_grants(**args))["applied"]
    context.managed.delete_grant.assert_not_awaited()


async def test_dependent_team_skipped_when_parent_ownership_fails(context):
    context.storage.team_parents.return_value = {91: 12}
    context.orgs.provision_org_membership_on_connection.return_value = SimpleNamespace(
        org_membership=SimpleNamespace(changed=True)
    )
    context.managed.upsert_grant.side_effect = RuntimeError("failed to record organization ownership")
    result = await context.service.apply_mapped_grants(
        provider=context.provider, user_id=7, mapped_claims={"derived_team_ids": [91]}
    )
    assert not result["applied"]
    context.orgs.add_team_member_on_connection.assert_not_awaited()


async def test_independent_child_preserves_parent_and_releases_provenance(context):
    _stale_org(context)
    context.storage.membership_rows.return_value.append({"org_id": 12, "team_id": 100, "team_name": "Manual"})
    args = {"provider": context.provider, "user_id": 7, "mapped_claims": {}}
    assert not (await context.service.preview_mapped_grants(**args))["would_change"]
    assert not (await context.service.apply_mapped_grants(**args))["applied"]
    context.orgs.remove_org_member_on_connection.assert_not_awaited()
    context.managed.delete_grant.assert_awaited_once_with(
        identity_provider_id=5, user_id=7, grant_kind="org", target_ref="12", conn=context.conn
    )


async def test_grant_conflict_reaches_transaction_boundary(context):
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseConcurrencyConflict

    context.storage.assign_role.side_effect = DatabaseConcurrencyConflict()
    with pytest.raises(DatabaseConcurrencyConflict):
        await context.service.apply_mapped_grants(
            provider=context.provider, user_id=7, mapped_claims={"derived_roles": ["member"]}
        )
    context.managed.upsert_grant.assert_not_awaited()


async def test_provider_cannot_claim_grants_created_after_lookup(context):
    """A different writer won all three inserts after the provider read missing rows."""
    context.storage.team_parents.return_value = {8: 12}
    context.storage.assign_role.return_value = False
    context.orgs.provision_org_membership_on_connection.return_value = SimpleNamespace(
        org_membership=SimpleNamespace(changed=False)
    )
    result = await context.service.apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "jit_grant_only"}},
        user_id=7,
        mapped_claims={"derived_roles": ["member"], "derived_team_ids": [8], "derived_org_ids": [12]},
    )
    context.storage.assign_role.assert_awaited_once()
    context.orgs.provision_org_membership_on_connection.assert_awaited_once()
    context.managed.upsert_grant.assert_not_awaited()
    assert not result["applied"]


async def test_provider_cannot_claim_a_team_membership_created_after_lookup(context):
    """The organization is held, so the lost team insert is reached."""
    context.storage.team_parents.return_value = {8: 12}
    context.storage.membership_rows.return_value = [{"org_id": 12, "team_id": None, "role": "member"}]
    context.orgs.add_team_member_on_connection.return_value = {"changed": False}
    result = await context.service.apply_mapped_grants(
        provider={"id": 5, "provisioning_policy": {"mode": "jit_grant_only"}},
        user_id=7,
        mapped_claims={"derived_team_ids": [8]},
    )
    context.orgs.add_team_member_on_connection.assert_awaited_once()
    context.managed.upsert_grant.assert_not_awaited()
    assert not result["applied"]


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


@pytest.mark.parametrize(
    ("claims_extra", "policy", "expected"),
    (
        ({"email_verified": True}, {}, True),
        ({"email_verified": "TRUE "}, {}, True),
        ({"email_verified": False}, {"assume_email_verified": True}, False),
        ({"email_verified": "false"}, {}, False),
        ({"email_verified": 1}, {}, False),
        ({}, {}, False),
        ({}, {"assume_email_verified": True}, True),
        ({}, {"assume_email_verified": "false"}, False),
    ),
)
def test_email_claim_trusted_needs_a_verified_email_or_the_providers_assurance(
    claims_extra: dict,
    policy: dict,
    expected: bool,
) -> None:
    mapped = preview_claim_mapping({}, {"sub": "s", "email": "a@example.com", **claims_extra})

    assert email_claim_trusted({"provisioning_policy": policy}, mapped) is expected


@pytest.mark.parametrize(
    ("mapping", "policy", "expected"),
    (
        ({"email": "upn"}, {}, False),
        ({"email": "upn"}, {"assume_email_verified": True}, True),
        ({"email": "upn", "email_verified": "   "}, {}, False),
        ({"email": "upn", "email_verified": "upn_verified"}, {}, False),
        ({"email": "email"}, {}, True),
    ),
)
def test_a_remapped_email_is_not_vouched_for_by_the_default_email_verified_claim(
    mapping: dict,
    policy: dict,
    expected: bool,
) -> None:
    claims = {"sub": "s", "email": "a@example.com", "upn": "a@example.com", "email_verified": True}

    mapped = preview_claim_mapping(mapping, claims)

    assert email_claim_trusted({"provisioning_policy": policy}, mapped) is expected
