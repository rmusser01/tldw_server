"""Connector provider failure handling through offline adapters and native stores."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from secrets import token_urlsafe
from types import SimpleNamespace
from urllib.parse import parse_qs

import aiosqlite
import asyncpg
import httpx
import pytest

from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
from tldw_Server_API.app.core.External_Sources import connectors_service as sources
from tldw_Server_API.app.core.External_Sources import notion, onedrive, zotero
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import connectors_worker as worker

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
OWNER = 42
GRAPH_CURSOR = "https://graph.microsoft.com/v1.0/me/drive/root/delta?token=old"


@pytest.fixture(params=["sqlite", "postgres"])
async def provider_worker(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        dsn = str(request.getfixturevalue("pg_temp_db")["dsn"])

        @asynccontextmanager
        async def transaction():
            db = await asyncpg.connect(dsn)
            try:
                async with db.transaction():
                    yield db
            finally:
                await db.close()
    else:
        @asynccontextmanager
        async def transaction():
            async with aiosqlite.connect(tmp_path / "sources.sqlite") as db:
                db.row_factory = aiosqlite.Row
                db._is_sqlite = True
                try:
                    yield db
                except BaseException:
                    await db.rollback()
                    raise
                else:
                    await db.commit()

    async def pool():
        return SimpleNamespace(transaction=transaction)

    async def memberships(*_args):
        return []

    closed = []

    def open_media(user_id):
        media = worker.create_media_database(str(user_id), db_path=str(tmp_path / "media.db"))
        close_connection = media.close_connection

        def close():
            closed.append(user_id)
            return close_connection()

        media.close_connection = close
        return media

    monkeypatch.setattr(database, "get_db_pool", pool)
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", memberships)
    monkeypatch.setattr(worker, "_create_connector_media_db", open_media)
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("CONNECTORS_POLL_INTERVAL_SECONDS", "0.001")
    manager = JobManager(tmp_path / "jobs.sqlite")
    monkeypatch.setattr(worker, "JobManager", lambda: manager)

    async def add_source(provider, name, *, tokens=None, source_type="database"):
        async with transaction() as db:
            account = await sources.create_account(
                db, OWNER, provider, "Local fixture", None, tokens or {"access_token": token_urlsafe(18)},
            )
            source = await sources.create_source(
                db, account_id=account["id"], provider=provider,
                remote_id=name, type_=source_type, path="/", options={},
            )
        return account["id"], source["id"]

    def queue(source_id):
        return manager.create_job(
            domain="connectors", queue="default", job_type="import", owner_user_id=str(OWNER),
            payload={"source_id": source_id, "user_id": OWNER}, max_retries=3,
        )["id"]

    async def run():
        stop = asyncio.Event()
        acquire = manager.acquire_next_job

        def stop_after_queue(**kwargs):
            job = acquire(**kwargs)
            if job is None:
                stop.set()
            return job

        with monkeypatch.context() as patch:
            patch.setattr(manager, "acquire_next_job", stop_after_queue)
            await asyncio.wait_for(worker.run_connectors_worker(stop), timeout=10)

    async def state(source_id):
        async with transaction() as db:
            return await sources.get_source_sync_state(db, source_id=source_id)

    async def tokens(account_id):
        async with transaction() as db:
            return await sources.get_account_tokens(db, OWNER, account_id)

    return SimpleNamespace(
        transaction=transaction, add_source=add_source, queue=queue, run=run, state=state,
        tokens=tokens, manager=manager, closed=closed,
    )


@asynccontextmanager
async def provider_transport(monkeypatch, adapter_module, handler):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async def afetch(*, method, url, params=None, headers=None, json=None, data=None, **_kwargs):
            return await client.request(method, url, params=params, headers=headers, json=json, data=data)

        with monkeypatch.context() as patch:
            patch.setattr(adapter_module, "afetch", afetch)
            yield


@pytest.mark.parametrize("provider", ["notion", "zotero"])
@pytest.mark.parametrize("upstream_error", [429, "offline", 403], ids=["rate-limit", "connect", "denied"])
async def test_provider_error_settles_leased_source_and_continues(provider_worker, monkeypatch, provider, upstream_error):
    case = provider_worker
    if provider == "zotero":
        module = zotero
        source_type = "collection"
        credentials = {"access_token": token_urlsafe(18), "provider_user_id": "314"}
        success_body = []
    else:
        module = notion
        source_type = "database"
        credentials = None
        success_body = {"results": []}
    _, first_source = await case.add_source(provider, "first", tokens=credentials, source_type=source_type)
    _, second_source = await case.add_source(provider, "second", tokens=credentials, source_type=source_type)
    first, second = case.queue(first_source), case.queue(second_source)

    def upstream(req):
        if "/first/" in req.url.path:
            if upstream_error == "offline":
                raise httpx.ConnectError("offline fixture", request=req)
            return httpx.Response(upstream_error)
        assert "/second/" in req.url.path
        return httpx.Response(200, json=success_body)

    async with provider_transport(monkeypatch, module, upstream):
        await case.run()

    first_job = case.manager.get_job(first)
    if upstream_error == 403:
        assert first_job["status"] == "failed"
    else:
        assert first_job["status"] == "queued"
        assert first_job["retry_count"] == 1
        assert first_job["available_at"]
    assert case.manager.get_job(second)["status"] == "completed"
    state = await case.state(first_source)
    assert state["active_job_id"] is None
    assert state["active_job_started_at"] is None
    assert state["last_sync_failed_at"] is not None
    assert state["retry_backoff_count"] == 1
    assert (await case.state(second_source))["last_sync_succeeded_at"] is not None
    assert case.closed == [OWNER, OWNER]


@pytest.mark.parametrize("persist_refresh", [True, False], ids=["saved", "rejected"])
async def test_onedrive_reuses_only_durably_refreshed_tokens(provider_worker, monkeypatch, persist_refresh):
    case = provider_worker
    old_access, old_refresh, new_access, new_refresh = (token_urlsafe(20) for _ in range(4))
    account, source = await case.add_source(
        "onedrive", "root", tokens={"access_token": old_access, "refresh_token": old_refresh}, source_type="folder",
    )
    async with case.transaction() as db:
        await sources.upsert_source_sync_state(db, source_id=source, cursor=GRAPH_CURSOR)
    monkeypatch.setenv("CONNECTOR_ONEDRIVE_CLIENT_ID", "offline-client")
    monkeypatch.setenv("CONNECTOR_ONEDRIVE_CLIENT_SECRET", token_urlsafe(20))
    if not persist_refresh:
        async def rejected(*_args):
            return False

        monkeypatch.setattr(sources, "update_account_tokens", rejected)
    steps = []

    def upstream(req):
        if req.method == "POST":
            assert req.url.host == "login.microsoftonline.com"
            assert parse_qs(req.content.decode())["refresh_token"] == [old_refresh]
            steps.append("refresh")
            return httpx.Response(200, json={"access_token": new_access, "refresh_token": new_refresh})
        assert req.url.host == "graph.microsoft.com"
        if req.headers["Authorization"] == f"Bearer {old_access}":
            steps.append("old")
            return httpx.Response(401)
        assert req.headers["Authorization"] == f"Bearer {new_access}"
        steps.append("new")
        return httpx.Response(200, json={"value": [], "@odata.deltaLink": GRAPH_CURSOR})

    job = case.queue(source)
    async with provider_transport(monkeypatch, onedrive, upstream):
        await case.run()
    stored = await case.tokens(account)
    state = await case.state(source)
    if persist_refresh:
        assert steps == ["old", "refresh", "new"]
        assert stored["access_token"] == new_access and stored["refresh_token"] == new_refresh
        assert case.manager.get_job(job)["status"] == "completed"
    else:
        assert steps == ["old", "refresh"]
        assert stored["access_token"] == old_access and stored["refresh_token"] == old_refresh
        assert case.manager.get_job(job)["status"] == "failed"
    assert state["active_job_id"] is None


async def test_task_cancellation_releases_owned_connector_attempt(provider_worker, monkeypatch):
    case = provider_worker
    _, source = await case.add_source("notion", "first")
    job = case.queue(source)
    entered = asyncio.Event()

    async def blocked(_req):
        entered.set()
        await asyncio.Event().wait()

    async with provider_transport(monkeypatch, notion, blocked):
        task = asyncio.create_task(worker.run_connectors_worker())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert (await case.state(source))["active_job_id"] == str(job)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
    assert case.closed == [OWNER]
    assert (await case.state(source))["active_job_id"] is None
    released = case.manager.get_job(job)
    assert released["status"] == "queued"
    assert released["retry_count"] == 0


async def test_late_provider_error_does_not_clear_the_successor_lease(provider_worker, monkeypatch):
    case = provider_worker
    _, source = await case.add_source("notion", "first")
    job_id = case.queue(source)
    stop = asyncio.Event()

    async def upstream(req):
        first = case.manager.get_job(job_id)
        assert case.manager.release_job(
            job_id, worker_id=first["worker_id"], lease_id=first["lease_id"], enforce=True,
        )
        successor = case.manager.acquire_next_job(
            domain="connectors", queue="default", worker_id="next-worker", lease_seconds=120,
        )
        assert successor["id"] == job_id
        stop.set()
        raise httpx.ConnectError("offline fixture", request=req)

    async with provider_transport(monkeypatch, notion, upstream):
        await asyncio.wait_for(worker.run_connectors_worker(stop), 5)

    assert case.manager.get_job(job_id)["worker_id"] == "next-worker"
    state = await case.state(source)
    assert state["active_job_id"] == str(job_id)
    assert state["last_error"] is None
    assert case.closed == [OWNER]


async def test_provider_download_error_does_not_publish_empty_media(provider_worker, monkeypatch):
    case = provider_worker
    _, source = await case.add_source("notion", "first", source_type="page")
    job = case.queue(source)

    def upstream(req):
        assert req.url.path == "/v1/blocks/first/children"
        return httpx.Response(429)

    async with provider_transport(monkeypatch, notion, upstream):
        await case.run()

    assert case.manager.get_job(job)["status"] == "queued"
    state = await case.state(source)
    assert state["last_sync_failed_at"] is not None
    assert state["last_sync_succeeded_at"] is None
    async with case.transaction() as db:
        assert await sources.get_external_item_binding(
            db, source_id=source, provider="notion", external_id="first",
        ) is None


async def test_heartbeat_renews_during_listing_and_download(provider_worker, monkeypatch):
    """Both waits must see the same live attempt renew before the next item."""
    case = provider_worker
    _, source = await case.add_source("notion", "first")
    job_id = case.queue(source)
    loop = asyncio.get_running_loop()
    renewed = asyncio.Event()
    renew = case.manager.renew_live_lease
    waits = []

    def observe(jid, lease, *, seconds):
        result = renew(jid, lease, seconds=seconds)
        if result and jid == job_id:
            loop.call_soon_threadsafe(renewed.set)
        return result

    async def paused(req):
        renewed.clear()
        await asyncio.wait_for(renewed.wait(), timeout=1.5)
        waits.append(req.url.path)
        return httpx.Response(200, json={"results": [{"id": "doc"}] if req.method == "POST" else []})

    monkeypatch.setattr(worker, "_LEASE_RENEW_INTERVAL", 0.02, raising=False)
    monkeypatch.setattr(case.manager, "renew_live_lease", observe)
    async with provider_transport(monkeypatch, notion, paused):
        await case.run()
    assert waits == ["/v1/databases/first/query", "/v1/blocks/doc/children"]
    assert case.manager.get_job(job_id)["status"] == "completed"
    assert not any(t.get_name() == f"connector-lease-{job_id}" for t in asyncio.all_tasks())


@pytest.mark.parametrize("source_type", ["database", "page"])
async def test_stale_success_cannot_publish_for_same_job_successor(
    provider_worker, monkeypatch, source_type,
):
    case = provider_worker
    _, source = await case.add_source("notion", "first", source_type=source_type)
    job_id = case.queue(source)
    stop = asyncio.Event()
    media = []
    ingest = worker._ingest_connector_media

    def observe(**kwargs):
        media.append(kwargs["url"])
        return ingest(**kwargs)

    monkeypatch.setattr(worker, "_ingest_connector_media", observe)

    async def replace(_req):
        first = case.manager.get_job(job_id)
        assert case.manager.release_job(
            job_id, worker_id=first["worker_id"], lease_id=first["lease_id"], enforce=True,
        )
        successor = case.manager.acquire_next_job(
            domain="connectors", queue="default", worker_id=first["worker_id"], lease_seconds=120,
        )
        assert successor["id"] == job_id and successor["lease_id"] != first["lease_id"]
        async with case.transaction() as db:
            await sources.start_source_sync_job(db, source_id=source, job_id=str(job_id))
            await sources.upsert_source_sync_state(db, source_id=source, cursor="successor")
        stop.set()
        return httpx.Response(200, json={"results": []})

    async with provider_transport(monkeypatch, notion, replace):
        await asyncio.wait_for(worker.run_connectors_worker(stop), timeout=5)
    assert media == []
    state = await case.state(source)
    assert state["active_job_id"] == str(job_id)
    assert state["cursor"] == "successor"
    assert state["last_sync_succeeded_at"] is None and state["last_sync_failed_at"] is None
    assert case.manager.get_job(job_id)["status"] == "processing"
    async with case.transaction() as db:
        assert await sources.get_external_item_binding(
            db, source_id=source, provider="notion", external_id="first",
        ) is None


@pytest.mark.parametrize("provider", ["notion", "zotero"])
async def test_revoked_heartbeat_interrupts_provider_and_discards_late_response(
    provider_worker, monkeypatch, provider,
):
    """Even an adapter that returns after cancellation must not publish."""
    case = provider_worker
    reference = provider == "zotero"
    _, source = await case.add_source(
        provider, "first", source_type="collection" if reference else "page",
        tokens={"access_token": token_urlsafe(18), "provider_user_id": "314"},
    )
    job_id = case.queue(source)
    blocked = asyncio.Event()
    interrupted = asyncio.Event()

    def renew(jid, lease, *, seconds):
        return not blocked.is_set()

    async def upstream(_req):
        blocked.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            interrupted.set()
            if reference:
                return httpx.Response(200, headers={"Last-Modified-Version": "99"}, json=[])
            return httpx.Response(200, json={"results": []})
        raise AssertionError("Revoked delivery was left running")

    monkeypatch.setattr(worker, "_LEASE_RENEW_INTERVAL", 0.02)
    monkeypatch.setattr(case.manager, "renew_live_lease", renew)
    async with provider_transport(monkeypatch, zotero if reference else notion, upstream):
        await case.run()

    assert interrupted.is_set()
    state = await case.state(source)
    assert state["active_job_id"] == str(job_id)
    assert not state["cursor"] and not state["last_sync_succeeded_at"] and not state["last_sync_failed_at"]
    assert case.manager.get_job(job_id)["status"] == "processing"
    assert not any(t.get_name() == f"connector-lease-{job_id}" for t in asyncio.all_tasks())
