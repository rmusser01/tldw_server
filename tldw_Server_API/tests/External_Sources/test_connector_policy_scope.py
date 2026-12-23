"""Policy selection from the authenticated principal through connector job execution."""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from secrets import token_bytes, token_urlsafe
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ import database, orgs_teams, settings
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.Jobs import manager
from tldw_Server_API.app.services import connectors_worker as worker

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def client_for(db, principal):
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_login_db_connection] = lambda: db
    app.dependency_overrides[api.get_auth_principal] = lambda: principal
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture(autouse=True)
def envelope_key(monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(32)).decode("ascii"))
    monkeypatch.setenv("CONNECTOR_REDIRECT_BASE_URL", "https://test.example")


async def concurrent_callback(first, second, monkeypatch):
    principal = AuthPrincipal(kind="user", user_id=42, org_ids=[7], roles=["member"])
    await svc.upsert_policy(first, 7, {"enabled_providers": ["zotero"], "account_linking_role": "member"})
    metadata = {"oauth_token": token_urlsafe(), "oauth_token_secret": token_urlsafe()}
    args = {"user_id": 42, "provider": "zotero", "state": token_urlsafe()}
    await svc.create_oauth_state(first, **args, metadata=metadata)
    assert not await svc.consume_oauth_state(first, **{**args, "provider": "notion"})
    assert not await svc.consume_oauth_state(first, **{**args, "user_id": 41})

    exchange = AsyncMock(return_value={"access_token": token_urlsafe()})
    monkeypatch.setattr(
        api._External_Sources, "get_connector_by_name", lambda _: SimpleNamespace(exchange_code=exchange)
    )
    # Finish schema setup before the contenders start so DDL locks cannot serialize the two requests.
    monkeypatch.setattr(svc, "_ensure_tables", AsyncMock())
    params = {"state": args["state"], "oauth_token": metadata["oauth_token"], "oauth_verifier": token_urlsafe()}
    url = "/connectors/providers/zotero/callback"
    async with client_for(first, principal) as left, client_for(second, principal) as right:
        responses = await asyncio.gather(left.get(url, params=params), right.get(url, params=params))
        assert sorted(response.status_code for response in responses) == [200, 403]
        rejected = next(response for response in responses if response.status_code == 403)
        assert rejected.json()["detail"] == "Invalid or expired OAuth state"
        assert (await left.get(url, params=params)).status_code == 403

        class Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(minutes=11)

        await svc.create_oauth_state(first, **args, metadata=metadata)
        monkeypatch.setenv("CONNECTOR_OAUTH_STATE_TTL_MINUTES", "10")
        monkeypatch.setattr(svc, "datetime", Later)
        expired = await left.get(url, params=params)
        assert expired.status_code == 403 and expired.json() == rejected.json()
    exchange.assert_awaited_once()
    assert json.loads(exchange.await_args.args[0]) == {**metadata, "oauth_verifier": params["oauth_verifier"]}
    assert len(await svc.list_accounts(first, 42)) == 1


async def test_sqlite_callback_has_one_winner(tmp_path, monkeypatch):
    path = tmp_path / "connectors.db"
    async with aiosqlite.connect(path) as first, aiosqlite.connect(path) as second:
        first.row_factory = second.row_factory = aiosqlite.Row
        await concurrent_callback(first, second, monkeypatch)


@pytest.mark.postgres
async def test_postgres_callback_has_one_winner(isolated_test_environment, monkeypatch):
    _, db_name = isolated_test_environment
    pool = database.DatabasePool()
    try:
        async with pool.acquire() as first, pool.acquire() as second:
            assert await first.fetchval("SELECT current_database()") == db_name
            assert await first.fetchval("SELECT pg_backend_pid()") != await second.fetchval("SELECT pg_backend_pid()")
            await concurrent_callback(first, second, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.parametrize("memberships", [[7, 9], [9, 7]])
async def test_active_org_governs_link_source_and_jobs(tmp_path, monkeypatch, memberships):
    principal = AuthPrincipal(kind="user", user_id=42, org_ids=memberships, active_org_id=9, roles=["member"])
    exchange = AsyncMock(return_value={"access_token": token_urlsafe()})
    monkeypatch.setattr(
        api._External_Sources, "get_connector_by_name", lambda _: SimpleNamespace(exchange_code=exchange)
    )

    class LocalJobs(manager.JobManager):
        def __init__(self):
            super().__init__(tmp_path / "jobs.db")

    jobs = LocalJobs()
    jobs.create_job(
        domain="connectors",
        queue="default",
        job_type="import",
        owner_user_id="42",
        payload={"source_id": 0, "user_id": 42},
    )
    monkeypatch.setattr(manager, "JobManager", LocalJobs)
    async with aiosqlite.connect(tmp_path / "connectors.db") as db, client_for(db, principal) as client:
        db.row_factory = aiosqlite.Row

        @asynccontextmanager
        async def transaction():
            yield db

        pool = SimpleNamespace(transaction=transaction)
        monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
        for org_id, role, limit in [(7, "admin", 3), (9, "member", 1)]:
            await svc.upsert_policy(
                db,
                org_id,
                {
                    "enabled_providers": ["notion"],
                    "account_linking_role": role,
                    "denied_remote_paths": ["/restricted"] if org_id == 9 else [],
                    "quotas_per_role": {"member": {"max_jobs_per_day": limit}},
                },
            )
        state = token_urlsafe()
        await svc.create_oauth_state(db, 42, "notion", state)
        linked = await client.get(
            "/connectors/providers/notion/callback", params={"code": token_urlsafe(), "state": state}
        )
        assert linked.status_code == 200, linked.text
        source = {"provider": "notion", "type": "page", "remote_id": "root", "account_id": linked.json()["id"]}
        denied = await client.post("/connectors/sources", json={**source, "path": "/restricted"})
        assert denied.status_code == 403
        created = await client.post("/connectors/sources", json=source)
        assert created.status_code == 200, created.text
        url = f"/connectors/sources/{created.json()['id']}"
        for action in ("import", "sync"):
            assert (await client.post(f"{url}/{action}")).status_code == 429
        principal.active_org_id = 7
        queued = await client.post(f"{url}/import")
        assert queued.status_code == 200, queued.text
        payload = jobs.get_job(int(queued.json()["id"]))["payload"]
        assert payload["policy_org_id"] == 7
        retry = await client.post(f"{url}/sync")
        assert retry.status_code == 200 and retry.json()["job"]["id"] == queued.json()["id"]
        principal.active_org_id = 9
        await svc.upsert_policy(db, 9, {"enabled_providers": ["notion"]})
        assert (await client.post(f"{url}/sync")).status_code == 409

        rows = [{"org_id": 9, "status": "active"}, {"org_id": 7, "status": "active"}]
        monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_org_memberships_for_user", AsyncMock(return_value=rows))
        policy = await worker._load_import_policy(pool, db, 42, payload["policy_org_id"])
        assert policy["org_id"] == 7
        rows[1]["status"] = "suspended"
        with pytest.raises(ValueError, match="membership"):
            await worker._load_import_policy(pool, db, 42, payload["policy_org_id"])


async def test_scoped_jobs_allow_only_the_fixed_single_user_without_memberships(monkeypatch):
    config = SimpleNamespace(AUTH_MODE="single_user", SINGLE_USER_FIXED_ID=42)
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, "list_org_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "get_policy", AsyncMock(return_value={"org_id": 1}))
    assert await worker._load_import_policy(None, None, 42, 1) == {"org_id": 1}
    for user_id, org_id in [(42, 2), (41, 1)]:
        with pytest.raises(ValueError, match="membership"):
            await worker._load_import_policy(None, None, user_id, org_id)
    config.AUTH_MODE = "multi_user"
    with pytest.raises(ValueError, match="membership"):
        await worker._load_import_policy(None, None, 42, 1)


async def test_unscoped_job_does_not_assume_the_first_of_multiple_organizations(monkeypatch):
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[{"org_id": 5}, {"org_id": 7}]))
    with pytest.raises(ValueError, match="Ambiguous"):
        await worker._load_import_policy(None, None, 42, None)


async def test_membership_read_error_is_handled_without_crashing_worker(monkeypatch):
    from tldw_Server_API.app.core.exceptions import MembershipReadError

    assert issubclass(MembershipReadError, worker._CONNECTOR_NONCRITICAL_EXCEPTIONS)
    assert issubclass(MembershipReadError, worker._CONNECTOR_STATE_ERRORS)

    monkeypatch.setattr(
        orgs_teams,
        "list_memberships_for_user",
        AsyncMock(side_effect=MembershipReadError()),
    )
    policy = await worker._load_import_policy(None, None, 42, None)
    assert policy["org_id"] == 1

    monkeypatch.setattr(
        AuthnzOrgsTeamsRepo,
        "list_org_memberships_for_user",
        AsyncMock(side_effect=MembershipReadError()),
    )
    with pytest.raises(MembershipReadError):
        await worker._load_import_policy(None, None, 42, 7)
