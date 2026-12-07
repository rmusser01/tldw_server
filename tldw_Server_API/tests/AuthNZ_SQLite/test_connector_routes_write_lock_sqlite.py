"""The connectors and email routes queue jobs and call providers with no write lock held (TASK-15682, A7, A8, B3)."""

from __future__ import annotations

import base64
import secrets
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import holds_write_transaction
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import api_key_for, bearer, login

pytestmark = pytest.mark.asyncio


async def _stored(sql: str, *params: Any) -> Any:
    return await (await get_db_pool()).fetchval(sql, *params)


async def _active_job_id(source_id: int) -> Any:
    return await _stored("SELECT active_job_id FROM external_source_sync_state WHERE source_id = ?", source_id)


@pytest.fixture
async def connectors_ctx(two_user_client, monkeypatch):
    """alice in an org of her own, signed in, with a drive and a gmail account and one source on each."""
    from tldw_Server_API.app.api.v1.endpoints import connectors as connectors_ep
    from tldw_Server_API.app.api.v1.endpoints import email as email_ep
    from tldw_Server_API.app.core.External_Sources import connectors_service

    ctx = two_user_client
    app = ctx.client.app
    # Multi-user mode requires connector secret encryption.
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(secrets.token_bytes(32)).decode("ascii"))
    monkeypatch.setenv("CONNECTOR_REDIRECT_BASE_URL", "https://app.example.com")
    monkeypatch.setitem(connectors_ep.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)
    monkeypatch.setitem(email_ep.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)
    pool = await get_db_pool()
    # Before sign-in, so the token carries the org.
    await AuthnzOrgsTeamsRepo(pool).create_organization_with_owner_membership(
        name="Alice org",
        owner_user_id=ctx.alice_id,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    # The connectors router is not mounted under pytest; the copied route list takes the mount away at teardown.
    monkeypatch.setattr(app.router, "routes", list(app.router.routes))
    if "/api/v1/connectors/sources" not in {route.path for route in iter_served_routes(app.routes)}:
        app.include_router(connectors_ep.router, prefix="/api/v1", tags=["connectors"])
    async with pool.transaction() as db:
        drive_acct = await connectors_service.create_account(
            db, ctx.alice_id, "drive", "Alice Drive", "alice@example.com",
            {"access_token": "drive-access", "refresh_token": "drive-refresh"},
        )
        gmail_acct = await connectors_service.create_account(
            db, ctx.alice_id, "gmail", "Alice Gmail", "alice@example.com",
            {"access_token": "gmail-access", "refresh_token": "gmail-refresh"},
        )
        drive_src = await connectors_service.create_source(
            db, account_id=int(drive_acct["id"]), provider="drive", remote_id="folder-1", type_="folder",
            path="/Folder 1", options={},
        )
        gmail_src = await connectors_service.create_source(
            db, account_id=int(gmail_acct["id"]), provider="gmail", remote_id="INBOX", type_="label",
            path=None, options={},
        )
    return SimpleNamespace(
        ctx=ctx,
        drive_acct=int(drive_acct["id"]),
        drive_src=int(drive_src["id"]),
        gmail_src=int(gmail_src["id"]),
        tokens=login(ctx.client, "alice", ctx.password),
    )


async def test_connector_jobs_are_queued_and_the_key_use_recorded(connectors_ctx) -> None:
    """An API-key read records the key's use; import, sync and email sync each queue their job."""
    c = connectors_ctx
    client = c.ctx.client
    key = api_key_for(client, c.tokens)
    headers = bearer(c.tokens)
    steps: list[tuple] = []

    accounts = client.get("/api/v1/connectors/accounts", headers={"X-API-KEY": key})
    usage = await _stored("SELECT usage_count FROM api_keys WHERE user_id = ?", c.ctx.alice_id)
    steps.append((accounts.status_code, len(accounts.json()), usage))

    imported = client.post(f"/api/v1/connectors/sources/{c.drive_src}/import", headers=headers)
    job_id = imported.json()["id"]
    steps.append((imported.status_code, await _active_job_id(c.drive_src)))

    # Sync right after the import of the same source: the same job comes back, still the one reservation. The job
    # count takes every status, so a second job created and then cancelled as superseded would show here.
    synced = client.post(f"/api/v1/connectors/sources/{c.drive_src}/sync", headers=headers)
    jobs = JobManager().count_jobs(domain="connectors", owner_user_id=str(c.ctx.alice_id))
    steps.append((synced.status_code, synced.json()["job"]["id"], await _active_job_id(c.drive_src), jobs))

    email_sync = client.post(f"/api/v1/email/sources/{c.gmail_src}/sync", headers=headers)
    email = email_sync.json()
    steps.append((email_sync.status_code, email["status"], await _active_job_id(c.gmail_src)))

    assert steps == [
        (200, 2, 1),
        (200, str(job_id)),
        (200, job_id, str(job_id), 1),
        (200, "queued", str(email["job"]["id"])),
    ]


async def test_connector_provider_calls_run_without_the_write_lock(connectors_ctx, monkeypatch) -> None:
    """zotero authorize, browse and add_source call the provider with no write lock held."""
    c = connectors_ctx
    client = c.ctx.client
    headers = bearer(c.tokens)
    held: list[bool] = []

    class _FakeConn:
        name = "fake"
        redirect_base = "http://ignored.example"

        async def request_temporary_credential(self, callback_url):
            held.append(holds_write_transaction())
            return {"oauth_token": "temp-token", "oauth_token_secret": "temp-secret"}

        def authorize_url(self, state=None, scopes=None, redirect_path=None):
            return "https://provider.example/authorize"

        async def list_files(self, account, parent_remote_id, page_size=50, cursor=None):
            held.append(holds_write_transaction())
            return [], None

        async def subscribe_webhook(self, account, *, resource, callback_url):
            held.append(holds_write_transaction())
            return None

    monkeypatch.setattr("tldw_Server_API.app.core.External_Sources.get_connector_by_name", lambda provider: _FakeConn())

    authorize = client.post("/api/v1/connectors/providers/zotero/authorize", headers=headers)
    states = await _stored(
        "SELECT COUNT(*) FROM external_oauth_state WHERE user_id = ? AND provider = ?", c.ctx.alice_id, "zotero"
    )
    browse = client.get(f"/api/v1/connectors/providers/drive/sources/browse?account_id={c.drive_acct}", headers=headers)
    added = client.post(
        "/api/v1/connectors/sources",
        headers=headers,
        json={"account_id": c.drive_acct, "provider": "drive", "remote_id": "root", "type": "folder"},
    )
    webhook = await _stored(
        "SELECT webhook_status FROM external_source_sync_state WHERE source_id = ?", added.json()["id"]
    )

    steps = [
        (authorize.status_code, states),
        (browse.status_code, browse.json()["items"]),
        (added.status_code, webhook),
    ]
    assert (steps, held) == ([(200, 1), (200, []), (200, "pending")], [False, False, False])
