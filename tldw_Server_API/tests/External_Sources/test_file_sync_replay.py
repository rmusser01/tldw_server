"""Exercise connector replay through a fresh Jobs worker and reopened native stores."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from secrets import token_urlsafe
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest

from tldw_Server_API.app.core import External_Sources
from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
from tldw_Server_API.app.core.DB_Management import Connectors_DB as receipts
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.External_Sources import connectors_service as sources
from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncChange
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import connectors_worker as worker

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def file_change(file_id, revision):
    return FileSyncChange(
        "content_updated",
        file_id,
        remote_name=file_id + ".txt",
        remote_parent_id="root",
        remote_revision=revision,
        metadata={"mime_type": "text/plain", "fixture_revision": revision},
    )


@pytest.fixture
def file_provider():
    return "drive"


@pytest.fixture(params=["sqlite", "postgres"])
async def file_sync(request, tmp_path, monkeypatch, file_provider):
    auth_file, media_file, jobs_file = (tmp_path / name for name in ("sources.db", "media.db", "jobs.db"))
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("CONNECTORS_POLL_INTERVAL_SECONDS", "0.001")

    pg_backend = None
    if request.param == "postgres":
        pg_backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))

    def open_media(user):
        return worker.create_media_database(str(user), db_path=str(media_file), backend=pg_backend)

    @asynccontextmanager
    async def transaction():
        async with aiosqlite.connect(auth_file) as db:
            db.row_factory = aiosqlite.Row
            db._is_sqlite = True
            try:
                yield db
            except BaseException:
                await db.rollback()
                raise
            else:
                await db.commit()

    async with transaction() as db:
        account = await sources.create_account(db, 42, file_provider, "Local fixture", None, {})
        source = await sources.create_source(
            db,
            account_id=account["id"],
            provider=file_provider,
            remote_id="root",
            type_="folder",
            path="/",
            options={"recursive": True, "include_types": ["txt", "pdf"]},
        )
    sid = source["id"]
    local = SimpleNamespace(
        changes=[file_change("one", "a"), file_change("missing", "a"), file_change("three", "a")],
        pages={},
        transfer_hook=None,
        broken="missing",
        queries=[],
        transfers=[],
        source=sid,
        account=account["id"],
        jobs=jobs_file,
        transaction=transaction,
        media_file=media_file,
    )

    class Drive:
        async def list_changes(self, account, *, cursor, page_size):
            local.queries.append(("changes", cursor))
            return local.pages.get(cursor, (list(local.changes) if cursor == "start" else [], None, "next"))

        async def list_files(self, account, parent, *, cursor, page_size):
            local.queries.append(("listing", cursor))
            return [
                {
                    "id": c.remote_id,
                    "name": c.remote_name,
                    "mimeType": c.metadata["mime_type"],
                    "md5Checksum": c.remote_revision,
                    "modifiedTime": c.metadata.get("modified_at"),
                }
                for c in local.changes
            ], None

        async def get_start_page_token(self, account):
            return "next"

        async def download_file(self, account, file_id, **kwargs):
            matching = next((c for c in local.changes if c.remote_id == file_id), None)
            return await self.download_or_export(account, file_id, metadata=matching.metadata if matching else None)

        async def download_or_export(self, account, file_id, *, metadata=None):
            version = (metadata or {}).get("fixture_revision", "a")
            local.transfers.append((file_id, version))
            if local.transfer_hook:
                await local.transfer_hook()
            if file_id == local.broken:
                raise OSError("temporary read failure")
            return f"{file_id} {version}".encode()

    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=SimpleNamespace(transaction=transaction)))
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _: Drive())
    monkeypatch.setattr(
        worker,
        "_create_connector_media_db",
        open_media,
    )

    async def seed(cursor=None):
        async with transaction() as db:
            await sources.upsert_source_sync_state(db, source_id=sid, cursor=cursor, cursor_kind="drive_changes")

    def new_job(source_id=sid):
        return JobManager(jobs_file).create_job(
            domain="connectors",
            queue="default",
            job_type="import",
            owner_user_id="42",
            payload={"source_id": source_id, "user_id": 42},
            max_retries=3,
        )["id"]

    async def run_once(job_id):
        manager = JobManager(jobs_file)
        original = manager.acquire_next_job
        stop = asyncio.Event()

        def take_only_one(**kwargs):
            found = original(**kwargs)
            stop.set()
            return found

        with monkeypatch.context() as patch:
            patch.setattr(manager, "acquire_next_job", take_only_one)
            patch.setattr(worker, "JobManager", lambda: manager)
            await asyncio.wait_for(worker.run_connectors_worker(stop), 15)
        return manager.get_job(job_id)

    async def state():
        async with transaction() as db:
            return await sources.get_source_sync_state(db, source_id=sid)

    def versions():
        media = open_media(42)
        try:
            rows = media.execute_query(
                "SELECT m.url, v.content FROM Media m JOIN DocumentVersions v ON m.id = v.media_id "
                "ORDER BY m.url, v.version_number"
            ).fetchall()
            return [(row["url"], row["content"]) for row in rows]
        finally:
            media.close_connection()

    def abandon_lease(job_id):
        manager = JobManager(jobs_file)
        lease = manager.get_job(job_id)["lease_id"]
        with sqlite3.connect(jobs_file) as db:
            db.execute("UPDATE jobs SET leased_until='2000-01-01 00:00:00' WHERE id=?", (job_id,))
        assert manager.recover_expired_lease(job_id, lease)

    def advance_retry(job_id):
        # Advance just the native retry timer so the next fresh worker can claim it.
        with sqlite3.connect(jobs_file) as db:
            db.execute("UPDATE jobs SET available_at = '2000-01-01 00:00:00' WHERE id = ?", (job_id,))

    yield SimpleNamespace(
        local=local,
        seed=seed,
        new_job=new_job,
        run_once=run_once,
        state=state,
        versions=versions,
        advance_retry=advance_retry,
        abandon_lease=abandon_lease,
    )
    if pg_backend:
        pg_backend.get_pool().close_all()


async def assert_cancelled_attempt_released(file_sync, job_id):
    job = JobManager(file_sync.local.jobs).get_job(job_id)
    assert job["status"] == "queued" and job["lease_id"] is None and job["retry_count"] == 0
    assert (await file_sync.state())["active_job_id"] is None


@pytest.mark.parametrize("cursor", ["start", None], ids=["incremental", "bootstrap"])
async def test_failed_unbound_transfer_restarts_without_remote_mutation(file_sync, cursor):
    f = file_sync
    await f.seed(cursor)
    job_id = f.new_job()
    first = await f.run_once(job_id)
    state = await f.state()
    assert state["cursor"] == cursor
    assert state["last_sync_failed_at"] and not state["last_sync_succeeded_at"] and not state["last_bootstrap_at"]
    assert first["status"] in {"queued", "pending", "scheduled"}
    assert json.loads(first["progress_message"])["failed"] == 1
    assert f.versions() == [("drive://one", "one a"), ("drive://three", "three a")]

    f.local.broken = None
    f.advance_retry(job_id)
    second = await f.run_once(job_id)
    assert second["status"] == "completed"
    assert f.versions() == [("drive://missing", "missing a"), ("drive://one", "one a"), ("drive://three", "three a")]
    state = await f.state()
    assert state["cursor"] == "next" and state["last_sync_succeeded_at"]
    assert bool(state["last_bootstrap_at"]) == (cursor is None)


async def test_replay_orders_same_file_and_does_not_repeat_successes(file_sync):
    f = file_sync
    await f.seed("start")
    f.local.changes = [
        file_change("one", "a"),
        file_change("one", "b"),
        file_change("missing", "a"),
        file_change("missing", "b"),
        file_change("three", "a"),
    ]
    job_id = f.new_job()
    first = await f.run_once(job_id)
    assert f.local.transfers == [("one", "a"), ("one", "b"), ("missing", "a"), ("three", "a")]
    assert json.loads(first["progress_message"])["deferred"] == 1
    f.local.broken = None
    f.advance_retry(job_id)
    f.local.transfers.clear()
    second = await f.run_once(job_id)
    assert second["status"] == "completed"
    assert f.local.transfers == [("missing", "a"), ("missing", "b")]
    assert f.versions() == [
        ("drive://missing", "missing a"),
        ("drive://missing", "missing b"),
        ("drive://one", "one a"),
        ("drive://one", "one b"),
        ("drive://three", "three a"),
    ]


@pytest.mark.parametrize("initial", [False, True], ids=["create", "update"])
async def test_interrupted_after_native_media_commit_resumes_the_same_effect(file_sync, monkeypatch, initial):
    f = file_sync
    f.local.broken = None
    if initial:
        await f.seed("start")
        f.local.changes = [file_change("one", "old")]
        assert (await f.run_once(f.new_job()))["status"] == "completed"
    await f.seed("start")
    f.local.changes = [file_change("one", "a"), file_change("later", "a")]
    job = f.new_job()
    interrupt = AsyncMock(side_effect=asyncio.CancelledError)
    with monkeypatch.context() as patch:
        patch.setattr(sources, "upsert_external_item_binding", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await f.run_once(job)
    assert (await f.state())["cursor"] == "start"
    before = [("drive://one", "one old")] if initial else []
    assert f.versions() == before + [("drive://one", "one a")]
    await assert_cancelled_attempt_released(f, job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.versions() == [("drive://later", "later a"), *before, ("drive://one", "one a")]
    async with f.local.transaction() as db:
        bound = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
    assert bound["version"] == "a" and bound["current_version_number"] == len(before) + 1


async def test_reordered_siblings_and_incidental_urls_do_not_repeat_an_acknowledged_effect(file_sync):
    f = file_sync
    await f.seed("start")
    job = f.new_job()
    await f.run_once(job)
    one, missing, three = f.local.changes
    one.metadata["remote_url"] = "https://example.test/new-link"
    f.local.changes = [missing, three, one]
    f.local.broken = None
    f.local.transfers.clear()
    f.advance_retry(job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.local.transfers == [("missing", "a")]
    assert len(f.versions()) == 3


async def test_checkpoint_commit_failure_retains_page_receipts(file_sync, monkeypatch):
    f = file_sync
    await f.seed("start")
    f.local.broken = None
    job = f.new_job()
    original = sources.upsert_source_sync_state

    async def fail_commit(db, *, source_id, **updates):
        if "cursor" in updates and updates["cursor"] == "next":
            raise sqlite3.OperationalError("simulated disk write failure")
        return await original(db, source_id=source_id, **updates)

    with monkeypatch.context() as patch:
        patch.setattr(sources, "upsert_source_sync_state", fail_commit)
        partial = await f.run_once(job)
    assert partial["status"] in {"queued", "scheduled", "pending"}
    assert (await f.state())["cursor"] == "start"
    f.local.transfers.clear()
    f.advance_retry(job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.local.transfers == []
    async with f.local.transaction() as db:
        assert (await (await db.execute("SELECT count(*) FROM external_file_sync_page_items")).fetchone())[0] == 0


async def test_postgres_page_receipts_respect_source_and_transaction(pg_temp_db):
    import asyncpg

    db = await asyncpg.connect(str(pg_temp_db["dsn"]))
    try:
        await receipts.ensure_connectors_tables(db, is_postgres=True)
        account = await db.fetchval("INSERT INTO external_accounts(user_id,provider) VALUES(42,'drive') RETURNING id")
        source_ids = [
            await db.fetchval(
                "INSERT INTO external_sources(account_id,provider,remote_id,type) VALUES($1,'drive',$2,'folder') RETURNING id",
                account,
                root,
            )
            for root in ("root", "other")
        ]
        source, other = source_ids
        async with db.transaction():
            assert not await receipts.read_file_page_items(db, source, "start", postgres=True)
            await receipts.acknowledge_file_page_item(db, source, "start", "event", postgres=True)
            await receipts.acknowledge_file_page_item(db, source, "start", "event", postgres=True)
        with pytest.raises(RuntimeError, match="interrupted"):
            async with db.transaction():
                await receipts.clear_file_page_items(db, source, "start", postgres=True)
                raise RuntimeError("interrupted")
        assert await receipts.read_file_page_items(db, source, "start", postgres=True) == {"event"}
        assert not await receipts.read_file_page_items(db, other, "start", postgres=True)
        assert not await receipts.read_file_page_items(db, source, "later", postgres=True)
        await db.execute("DELETE FROM external_sources WHERE id=$1", source)
        assert not await receipts.read_file_page_items(db, source, "start", postgres=True)
    finally:
        await db.close()


async def test_duplicate_revision_crossing_a_page_keeps_newer_bound_version(file_sync):
    f = file_sync
    f.local.broken = None
    await f.seed("start")
    a, b = file_change("one", "a"), file_change("one", "b")
    f.local.pages = {"start": ([a, b], "middle", None), "middle": ([a], None, "end")}
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    assert f.versions() == [("drive://one", "one a"), ("drive://one", "one b")]
    async with f.local.transaction() as db:
        bound = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
    assert (bound["current_version_number"], bound["version"]) == (2, "b")
    assert (await f.state())["cursor"] == "end"


@pytest.mark.parametrize("initial", [False, True], ids=["create", "update"])
async def test_interrupted_bootstrap_resumes_after_media_before_binding(file_sync, monkeypatch, initial):
    f = file_sync
    f.local.broken = None
    if initial:
        await f.seed("start")
        f.local.changes = [file_change("one", "old")]
        assert (await f.run_once(f.new_job()))["status"] == "completed"
    await f.seed(None)
    f.local.changes = [file_change("one", "a")]
    job = f.new_job()
    with monkeypatch.context() as patch:
        patch.setattr(sources, "upsert_external_item_binding", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await f.run_once(job)
    assert not (await f.state())["last_bootstrap_at"]
    before = [("drive://one", "one old")] if initial else []
    assert f.versions() == before + [("drive://one", "one a")]
    await assert_cancelled_attempt_released(f, job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.versions() == before + [("drive://one", "one a")]
    assert (await f.state())["last_bootstrap_at"]


@pytest.mark.parametrize("cursor", ["start", None], ids=["delta", "snapshot"])
async def test_failed_document_conversion_retains_checkpoint_and_successful_siblings(file_sync, monkeypatch, cursor):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    f = file_sync
    f.local.broken = None
    await f.seed(cursor)
    bad = file_change("scan.pdf", "a")
    bad.remote_name = "scan.pdf"
    bad.metadata["mime_type"] = "application/pdf"
    f.local.changes = [file_change("one", "a"), bad, file_change("three", "a")]
    module = ModuleType("tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib")
    module.process_pdf = Mock(return_value={"status": "Error", "content": "", "error": "temporary converter failure"})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    job = f.new_job()
    first = await f.run_once(job)
    assert json.loads(first["progress_message"])["failed"] == 1
    assert (await f.state())["cursor"] == cursor
    assert f.versions() == [("drive://one", "one a"), ("drive://three", "three a")]
    module.process_pdf.return_value = {"status": "Success", "content": "recovered document", "error": None}
    f.advance_retry(job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.versions() == [
        ("drive://one", "one a"),
        ("drive://scan.pdf", "recovered document"),
        ("drive://three", "three a"),
    ]


async def test_expired_download_cannot_publish_over_successor(file_sync):
    f = file_sync
    f.local.broken = None
    await f.seed("start")
    f.local.pages["start"] = ([file_change("one", "old")], None, "old-end")
    in_transfer, release = asyncio.Event(), asyncio.Event()

    async def pause_once():
        f.local.transfer_hook = None
        in_transfer.set()
        await release.wait()

    f.local.transfer_hook = pause_once
    job = f.new_job()
    stalled = asyncio.create_task(f.run_once(job))
    try:
        await asyncio.wait_for(in_transfer.wait(), timeout=10)
        f.abandon_lease(job)
        f.advance_retry(job)
        f.local.pages["start"] = ([file_change("one", "fresh")], None, "new-end")
        assert (await f.run_once(job))["status"] == "completed"
    finally:
        release.set()
        await stalled
    assert f.versions() == [("drive://one", "one fresh")]
    assert (await f.state())["cursor"] == "new-end"


@pytest.fixture
def synthetic_file_provider(file_sync, file_provider, monkeypatch):
    from tldw_Server_API.app.core.External_Sources import google_drive, onedrive

    token = {"access_token": token_urlsafe(12)}
    adapter = google_drive.GoogleDriveConnector() if file_provider == "drive" else onedrive.OneDriveConnector()
    state = SimpleNamespace(revision="first", token=token, adapter=adapter, sync=file_sync)

    async def _account_tokens(*_args, **_kwargs):
        return token

    def _wire_item():
        return {
            "id": "one",
            "name": "one.txt",
            "mimeType": "text/plain",
            "version": state.revision,
            "md5Checksum": "hash",
            "parents": ["root"],
            "eTag": state.revision,
            "parentReference": {"id": "root"},
            "file": {"mimeType": "text/plain"},
        }

    async def _fetch(*, url, **kwargs):
        if url.endswith("startPageToken"):
            body = {"startPageToken": "next"}
        elif url.endswith("/files"):
            item = _wire_item()
            if "version" not in kwargs["params"]["fields"]:
                item.pop("version")
            body = {"files": [item]}
        elif url.endswith("/changes"):
            body = {"changes": [{"fileId": "one", "file": _wire_item()}], "newStartPageToken": "more"}
        elif url.endswith("/children"):
            body = {"value": [_wire_item()]}
        elif url.endswith("/delta"):
            body = {"value": [], "@odata.nextLink": "https://graph.microsoft.com/v1.0/me/drive/root/delta?next"}
        else:
            body = {
                "value": [_wire_item()],
                "@odata.deltaLink": "https://graph.microsoft.com/v1.0/me/drive/root/delta?more",
            }
        return httpx.Response(200, json=body, request=httpx.Request("GET", "https://example.test/synthetic"))

    async def _download(*_args, **_kwargs):
        return state.revision.encode()

    module = google_drive if file_provider == "drive" else onedrive
    monkeypatch.setattr(sources, "get_account_tokens", _account_tokens)
    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _name: adapter)
    monkeypatch.setattr(module, "afetch", _fetch)
    monkeypatch.setattr(adapter, "download_file", _download)
    monkeypatch.setattr(adapter, "download_or_export", _download)
    return state


@pytest.mark.parametrize("file_provider", ["drive", "onedrive"])
async def test_provider_listing_and_delta_share_native_revision(synthetic_file_provider, file_provider):
    f = synthetic_file_provider.sync
    if file_provider == "onedrive":
        # Native OneDrive folder traversal is covered by TASK-15721.1257.
        files, _ = await synthetic_file_provider.adapter.list_files(
            {"tokens": synthetic_file_provider.token}, "root",
        )
        assert files[0]["remote_revision"] == "first"
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    if file_provider == "drive":
        assert f.versions() == [("drive://one", "first")]

    assert (await f.run_once(f.new_job()))["status"] == "completed"
    assert f.versions() == [(file_provider + "://one", "first")]
    synthetic_file_provider.revision = "second"
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    assert f.versions() == [(file_provider + "://one", "first"), (file_provider + "://one", "second")]


@pytest.mark.parametrize("cancel", [True, False], ids=["cancelled", "storage-error"])
async def test_interrupted_receipt_retains_pending_restore(file_sync, monkeypatch, cancel):
    f = file_sync
    f.local.broken = None
    await f.seed("start")
    f.local.changes = [file_change("one", "a")]
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    await f.seed("start")
    f.local.changes = [FileSyncChange("deleted", "one")]
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    await f.seed("start")
    f.local.changes = [file_change("one", "b")]
    job = f.new_job()
    with monkeypatch.context() as patch:
        failure = asyncio.CancelledError() if cancel else sqlite3.OperationalError("interrupted receipt")
        patch.setattr(receipts, "acknowledge_file_page_item", AsyncMock(side_effect=failure))
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await f.run_once(job)
        else:
            result = await f.run_once(job)
            assert json.loads(result["progress_message"])["failed"] == 1
    async with f.local.transaction() as db:
        binding = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
    assert binding["sync_status"] == "archived_upstream_removed"
    if cancel:
        await assert_cancelled_attempt_released(f, job)
    else:
        f.advance_retry(job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.versions() == [("drive://one", "one a")]
    async with f.local.transaction() as db:
        rows = await (
            await db.execute("SELECT event_type FROM external_item_events WHERE external_item_id=?", (binding["id"],))
        ).fetchall()
    assert [row[0] for row in rows].count("restored_upstream") == 1


@pytest.mark.parametrize("method", ["update_job_progress", "fail_job"])
async def test_jobs_transport_failure_preserves_checkpoint_and_worker_serves_next_source(
    file_sync, monkeypatch, method
):
    f = file_sync
    await f.seed("start")
    async with f.local.transaction() as db:
        other = await sources.create_source(
            db, account_id=f.local.account, provider="drive", remote_id="other", type_="folder", path="/", options={}
        )
    first, second = f.new_job(), f.new_job(other["id"])
    manager = JobManager(f.local.jobs)
    stop = asyncio.Event()
    take = manager.acquire_next_job

    def acquire(**kwargs):
        job = take(**kwargs)
        if job and job["id"] == second:
            f.local.broken = None
            stop.set()
        return job

    original = getattr(manager, method)

    def interrupted(job_id, *args, **kwargs):
        if job_id == first:
            raise sqlite3.OperationalError("transient Jobs write failure")
        return original(job_id, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "acquire_next_job", acquire)
        patch.setattr(manager, method, interrupted)
        patch.setattr(worker, "JobManager", lambda: manager)
        await asyncio.wait_for(worker.run_connectors_worker(stop), 15)
    assert manager.get_job(second)["status"] == "completed"
    assert (await f.state())["cursor"] == "start"
    f.abandon_lease(first)
    f.advance_retry(first)
    assert (await f.run_once(first))["status"] == "completed"


async def test_policy_degraded_item_is_terminal_and_an_unbound_exclusion_stays_unbound(file_sync):
    f = file_sync
    await f.seed("start")
    f.local.changes = [file_change("one", "a")]
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    f.local.changes = [file_change("one", "b"), file_change("excluded", "a")]
    for change in f.local.changes:
        change.remote_name = change.remote_id + ".blocked"
    await f.seed("start")
    job = await f.run_once(f.new_job())
    assert (job["status"], job["result"]["failed"], job["result"]["degraded"]) == ("completed", 1, 1)
    assert (await f.state())["cursor"] == "next" and f.versions() == [("drive://one", "one a")]
    async with f.local.transaction() as db:
        bound = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
        excluded = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="excluded"
        )
    assert bound["sync_status"] == "degraded" and excluded is None


async def test_reopened_sqlite_file_receipt_read_does_not_issue_ddl(tmp_path):
    path = tmp_path / "existing-connector.db"
    async with aiosqlite.connect(path) as db:
        await receipts.ensure_connectors_tables(db, is_postgres=False)
        assert not await receipts.read_file_page_items(db, 1, "start", postgres=False)
        await db.commit()
    async with aiosqlite.connect(path) as db:
        statements = []
        await db.set_trace_callback(statements.append)
        assert not await receipts.read_file_page_items(db, 1, "start", postgres=False)
    assert statements and all(sql.lstrip().upper().startswith("SELECT") for sql in statements)


async def test_expired_worker_cannot_acknowledge_another_processing_attempt(file_sync, monkeypatch):
    f = file_sync
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "0")
    await f.seed("start")
    f.local.changes = [file_change("one", "a")]
    in_transfer, release = asyncio.Event(), asyncio.Event()

    async def stall():
        in_transfer.set()
        await release.wait()

    f.local.transfer_hook = stall
    job = f.new_job()
    stale = asyncio.create_task(f.run_once(job))
    try:
        await asyncio.wait_for(in_transfer.wait(), timeout=10)
        f.abandon_lease(job)
        f.advance_retry(job)
        manager = JobManager(f.local.jobs)
        next_attempt = manager.acquire_next_job(
            domain="connectors", queue="default", worker_id="successor", lease_seconds=120
        )
        assert next_attempt and next_attempt["id"] == job
    finally:
        release.set()
        await stale
    assert manager.get_job(job)["status"] == "processing" and (await f.state())["cursor"] == "start"
    assert f.versions() == []


async def test_file_completion_requires_the_publishing_lease_under_global_opt_out(file_sync, monkeypatch):
    f = file_sync
    f.local.broken = None
    await f.seed("start")
    job = f.new_job()
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "0")
    complete = JobManager.complete_job

    def switch_before_ack(manager, job_id, **kwargs):
        f.abandon_lease(job_id)
        f.advance_retry(job_id)
        successor = manager.acquire_next_job(
            domain="connectors", queue="default", worker_id="successor", lease_seconds=120
        )
        assert successor["id"] == job_id
        return complete(manager, job_id, **kwargs)

    monkeypatch.setattr(JobManager, "complete_job", switch_before_ack)
    assert (await f.run_once(job))["status"] == "processing"


async def test_bootstrap_reconcile_failure_preserves_modified_at_and_recovers_on_retry(file_sync, monkeypatch):
    from tldw_Server_API.app.core.External_Sources import sync_coordinator

    f = file_sync
    f.local.broken = None
    first_rev = file_change("one", "v1")
    first_rev.metadata["modified_at"] = "2026-01-01T00:00:00Z"
    f.local.changes = [first_rev]
    await f.seed(None)
    assert (await f.run_once(f.new_job()))["status"] == "completed"
    assert f.versions() == [("drive://one", "one v1")]

    second_rev = file_change("one", "v2")
    second_rev.metadata["modified_at"] = "2026-01-02T00:00:00Z"
    f.local.changes = [second_rev]
    await f.seed(None)
    job = f.new_job()

    async def fail_reconcile(*_args, **_kwargs):
        raise RuntimeError("transient reconcile failure")

    with monkeypatch.context() as patch:
        patch.setattr(sync_coordinator, "reconcile_file_change", fail_reconcile)
        partial = await f.run_once(job)

    progress = json.loads(partial["progress_message"])
    assert partial["status"] in {"queued", "pending", "scheduled"}
    assert (progress["failed"], progress["degraded"]) == (1, 1)
    assert f.versions() == [("drive://one", "one v1")]
    async with f.local.transaction() as db:
        degraded = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
    assert degraded["sync_status"] == "degraded"
    assert degraded["modified_at"] == "2026-01-01T00:00:00Z"

    f.advance_retry(job)
    assert (await f.run_once(job))["status"] == "completed"
    assert f.versions() == [("drive://one", "one v1"), ("drive://one", "one v2")]
    async with f.local.transaction() as db:
        recovered = await sources.get_external_item_binding(
            db, source_id=f.local.source, provider="drive", external_id="one"
        )
    assert recovered["sync_status"] == "active"
    assert recovered["version"] == "v2"
    assert recovered["modified_at"] == "2026-01-02T00:00:00Z"
