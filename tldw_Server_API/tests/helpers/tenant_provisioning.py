"""Native SQLite and PostgreSQL contract checks for the admin tenant endpoint."""

import asyncio
import sqlite3
from contextlib import closing
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.admin import admin_tenant_provisioning as endpoint
from tldw_Server_API.app.core.AuthNZ.password_service import get_password_service
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection


async def _fresh_rows(pool, query):
    if pool.pool is not None:
        async with unmanaged_authnz_pg_connection() as conn:
            return [dict(row) for row in await conn.fetch(query)]
    with closing(sqlite3.connect(pool.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query)]


async def _counts(pool):
    rows = await _fresh_rows(
        pool,
        """SELECT (SELECT COUNT(*) FROM users) AS users,
                  (SELECT COUNT(*) FROM organizations) AS organizations,
                  (SELECT COUNT(*) FROM org_members) AS memberships""",
    )
    return rows[0]


async def check_tenant_provisioning(pool, principal, monkeypatch, scenario):
    """Count every write after reconnect, including the losing transaction's rows."""
    token = uuid4().hex[:12]
    payload = endpoint.TenantProvisionRequest(
        username=f"tenant_{token}", email=f"tenant_{token}@example.test",
        password=get_password_service().generate_secure_password(length=32), org_name=f"Org {token}",
    )
    before = await _counts(pool)

    if scenario in {"user_write", "org_write", "membership_write", "unrelated_unique"}:
        await _check_rollback(pool, principal, monkeypatch, scenario, payload, before)
    else:
        await _check_concurrent_conflict(pool, principal, monkeypatch, scenario, payload, before, token)


async def _check_rollback(pool, principal, monkeypatch, scenario, payload, before):
    # Fail after the named write so even that write must be rolled back.
    if scenario == "unrelated_unique":
        # UUID is supplied by the server; colliding here is an internal failure.
        existing = await _fresh_rows(pool, "SELECT uuid FROM users WHERE uuid IS NOT NULL LIMIT 1")
        insert = VersionedUserWriteGateway.insert_user

        async def insert_with_colliding_uuid(self, conn, *, values):
            return await insert(self, conn, values={**values, "uuid": existing[0]["uuid"]})

        monkeypatch.setattr(VersionedUserWriteGateway, "insert_user", insert_with_colliding_uuid)
    elif scenario == "user_write":
        method = VersionedUserWriteGateway.insert_user

        async def fail_after_user(self, *args, **kwargs):
            await method(self, *args, **kwargs)
            raise RuntimeError("injected tenant write failure")

        monkeypatch.setattr(VersionedUserWriteGateway, "insert_user", fail_after_user)
    else:
        method = AuthnzOrgsTeamsRepo.provision_org_membership_on_connection

        async def fail_after_org_or_membership(self, *args, **kwargs):
            if scenario == "membership_write":
                await method(self, *args, **kwargs)
            raise RuntimeError("injected tenant write failure")

        monkeypatch.setattr(AuthnzOrgsTeamsRepo, "provision_org_membership_on_connection", fail_after_org_or_membership)
    with pytest.raises(HTTPException) as raised:
        await endpoint.provision_tenant(payload, principal)
    assert raised.value.status_code == 500
    assert raised.value.detail == "Tenant provisioning failed"
    assert await _counts(pool) == before


async def _check_concurrent_conflict(pool, principal, monkeypatch, scenario, payload, before, token):
    second = payload.model_copy(update={
        "username": payload.username if scenario == "username" else f"other_{token}",
        "email": payload.email if scenario == "email" else f"other_{token}@example.test",
        "org_name": payload.org_name if scenario == "org_name" else f"Other {token}",
    })
    if pool.pool is not None:
        # Both PostgreSQL workers pass the username precheck before either inserts.
        # SQLite's BEGIN IMMEDIATE serializes writers before that read.
        barrier = asyncio.Barrier(2)
        insert = VersionedUserWriteGateway.insert_user

        async def simultaneous_inserts(self, *args, **kwargs):
            await asyncio.wait_for(barrier.wait(), timeout=10)
            return await insert(self, *args, **kwargs)

        monkeypatch.setattr(VersionedUserWriteGateway, "insert_user", simultaneous_inserts)

    outcomes = await asyncio.gather(
        endpoint.provision_tenant(payload, principal), endpoint.provision_tenant(second, principal),
        return_exceptions=True,
    )
    successes = [result for result in outcomes if isinstance(result, endpoint.TenantProvisionResponse)]
    errors = [result for result in outcomes if isinstance(result, HTTPException)]
    assert len(successes) == len(errors) == 1, outcomes
    assert errors[0].status_code == 409
    assert errors[0].detail == {
        "username": f"Username '{payload.username}' already exists",
        "email": "Email already registered",
        "org_name": "Organization name already exists",
    }[scenario]
    assert await _counts(pool) == {table: count + 1 for table, count in before.items()}
    graph = await _fresh_rows(
        pool,
        """SELECT u.id AS user_id, u.username, o.id AS org_id, o.name AS org_name,
                  m.role, m.status
           FROM users u JOIN organizations o ON o.owner_user_id = u.id
           JOIN org_members m ON m.org_id = o.id AND m.user_id = u.id""",
    )
    winner = successes[0]
    assert {
        "user_id": winner.user_id, "username": winner.username, "org_id": winner.org_id,
        "org_name": winner.org_name, "role": "owner", "status": "active",
    } in graph
