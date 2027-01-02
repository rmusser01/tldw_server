"""Exercise source creation, native provider pages, and fresh connector workers on SQLite."""

import asyncio
import base64
import json
import sqlite3
from contextlib import asynccontextmanager
from secrets import token_bytes, token_urlsafe
from types import SimpleNamespace
from unittest.mock import AsyncMock
from weakref import WeakSet

import aiosqlite
import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import connectors
from tldw_Server_API.app.api.v1.schemas.connectors import ConnectorSourceCreateRequest
from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.External_Sources import google_drive, onedrive
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import connectors_worker as worker

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
GRAPH = "https://graph.microsoft.com/v1.0/me/drive"
GRAPH_END = GRAPH + "/root/delta?token=inventory"
GRAPH_NEXT = GRAPH + "/root/delta?next=2"
GRAPH_LIVE = GRAPH + "/root/delta?token=live"


class Provider:
    """Two provider pages share a folder tree and a file that changes between pages."""

    def __init__(self):
        self.empty = False
        self.interrupt = False
        self.fail_file = None
        self.allow_watch = True
        self.revision = 1
        self.listings = []
        self.positions = []
        self.transfers = []
        self.signature = None
        self.serving_delta = False
        self.graph_terminal = GRAPH_END
        self.created_during_listing = False
        self.other_parent_status = None
        self.root_real_id = None
        self.start_page_token = None

    def page_two(self):
        self.revision = 2
        if self.interrupt:
            self.interrupt = False
            raise OSError("catalog interrupted")

    def google_item(self, ident, folder=False):
        return {
            "id": ident,
            "name": ident + ("" if folder else ".txt"),
            "version": "1",
            "mimeType": "application/vnd.google-apps.folder" if folder else "text/plain",
        }

    def graph_item(self, ident, parent, folder=False, rev=1):
        return {
            "id": ident,
            "name": ident + ("" if folder else ".txt"),
            "parentReference": {"id": parent},
            "eTag": str(rev),
            **({"folder": {}} if folder else {"file": {"mimeType": "text/plain"}}),
        }

    async def fetch(self, *, method, url, params=None, **kwargs):
        request = httpx.Request(method, url)
        params = params or {}
        if url.endswith("/startPageToken"):
            token = self.start_page_token or str(self.revision)
            self.positions.append(self.revision)
            data = {"startPageToken": token}
        elif url.endswith("/changes/watch") or url.endswith("/subscriptions"):
            body = kwargs["json"]
            self.signature = body.get("token") or body.get("clientState")
            if not self.allow_watch:
                raise OSError("watch unavailable")
            data = {"id": "watch", "resourceId": "resource", "clientState": self.signature}
        elif url.endswith("/files"):
            parent = params["q"].split("'")[1]
            page = params.get("pageToken")
            self.listings.append((parent, page))
            data = {"files": []}
            if not self.empty:
                if parent == "selected" and not page:
                    data = {"files": [self.google_item("a"), self.google_item("nested", True)], "nextPageToken": "2"}
                elif parent == "selected":
                    self.page_two()
                    data = {"files": [self.google_item("b")]}
                elif parent == "nested":
                    data = {"files": [self.google_item("c")]}
                elif parent == "root" and self.root_real_id:
                    if not page:
                        data = {
                            "files": [{**self.google_item("a"), "parents": [self.root_real_id]}],
                            "nextPageToken": "2",
                        }
                    else:
                        self.page_two()
                        data = {"files": [{**self.google_item("b"), "parents": [self.root_real_id]}]}
                else:
                    pytest.fail(f"Drive listed an unrelated folder {parent}")
        elif url.endswith("/files/a") and not params.get("alt"):
            data = self.google_item("a")
        elif url.endswith("/changes"):
            self.serving_delta = True
            data = {"changes": [], "newStartPageToken": "live"}
            if params["pageToken"] == "1" and self.revision == 2:
                parent_id = self.root_real_id or "selected"
                data["changes"] = [
                    {
                        "fileId": "a",
                        "file": {
                            **self.google_item("a"),
                            "version": "2",
                            "parents": [parent_id],
                        },
                    },
                    {"fileId": "b", "file": {**self.google_item("b"), "parents": [parent_id]}},
                ]
            if self.created_during_listing and self.revision == 2:
                for ident, parent in (("direct", "selected"), ("deep", "nested"), ("foreign", "other")):
                    data["changes"].append({"fileId": ident, "file": {**self.google_item(ident), "parents": [parent]}})
        elif url == GRAPH + "/root/delta":
            self.listings.append(("graph", 1))
            data = {
                "value": [
                    self.graph_item("c", "nested"),
                    self.graph_item("foreign", "other"),
                    self.graph_item("a", "selected", rev=0),
                    self.graph_item("gone", "selected"),
                ],
                "@odata.nextLink": GRAPH_NEXT,
            }
        elif url == GRAPH_NEXT:
            self.listings.append(("graph", 2))
            self.page_two()
            data = {
                "value": [
                    self.graph_item("a", "selected"),
                    self.graph_item("b", "selected"),
                    self.graph_item("nested", "selected", True),
                    {"id": "gone", "deleted": {}},
                ]
                if not self.empty
                else [{"id": i, "deleted": {}} for i in ("a", "gone")],
                "@odata.deltaLink": self.graph_terminal,
            }
        elif url in {GRAPH_END, GRAPH_LIVE}:
            self.serving_delta = True
            data = {
                "value": [self.graph_item("a", "selected", rev=2), self.graph_item("b", "selected")]
                if url == GRAPH_END and not self.empty
                else [],
                "@odata.deltaLink": GRAPH_LIVE,
            }
            if self.created_during_listing:
                data["value"].extend(
                    self.graph_item(ident, parent)
                    for ident, parent in (("direct", "selected"), ("deep", "nested"), ("foreign", "other"))
                )
        elif url.rsplit("/", 1)[-1] in {"nested", "other"}:
            ident = url.rsplit("/", 1)[-1]
            if ident == "other" and self.other_parent_status is not None:
                return httpx.Response(self.other_parent_status, request=request)
            parent = "selected" if ident == "nested" else None
            data = (
                {**self.google_item(ident, True), "parents": [parent] if parent else []}
                if "/drive/v3/" in url
                else self.graph_item(ident, parent, True)
            )
        elif params.get("alt") == "media" or url.endswith("/content"):
            ident = url.split("/")[-2 if url.endswith("/content") else -1]
            self.transfers.append(ident)
            if self.fail_file == ident:
                raise OSError("transfer interrupted")
            revision = 2 if self.serving_delta and ident == "a" else 1
            return httpx.Response(200, content=f"{ident} revision {revision}".encode(), request=request)
        else:
            pytest.fail(f"Unexpected provider operation {method} {url}")
        return httpx.Response(200, json=data, request=request)


@pytest.fixture
async def catalog(tmp_path, monkeypatch, request):
    provider = request.param
    remote = Provider()
    jobs_file = tmp_path / "jobs.db"
    media_file = tmp_path / "media.db"
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("CONNECTORS_POLL_INTERVAL_SECONDS", "0.001")
    monkeypatch.setattr(google_drive if provider == "drive" else onedrive, "afetch", remote.fetch)

    @asynccontextmanager
    async def transaction():
        async with aiosqlite.connect(tmp_path / "connectors.db") as db:
            db.row_factory = aiosqlite.Row
            db._is_sqlite = True
            yield db
            await db.commit()

    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=SimpleNamespace(transaction=transaction)))
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        worker,
        "_create_connector_media_db",
        lambda uid: worker.create_media_database(str(uid), db_path=str(media_file)),
    )

    async def create(recursive=True, remote_id="selected", source_type="folder"):
        async with transaction() as db:
            account = await svc.create_account(db, 42, provider, "Test", None, {"access_token": token_urlsafe()})
            result = await connectors.add_source(
                None,
                ConnectorSourceCreateRequest(
                    account_id=account["id"],
                    provider=provider,
                    remote_id=remote_id,
                    type=source_type,
                    options={"recursive": recursive},
                ),
                db=db,
                principal=SimpleNamespace(user_id=42),
                org_policy={"enabled_providers": [provider]},
            )
            return result.id

    async def run(source, retry=None):
        manager = JobManager(jobs_file)
        if retry is None:
            jid = manager.create_job(
                domain="connectors",
                queue="default",
                job_type="import",
                owner_user_id="42",
                payload={"source_id": source, "user_id": 42},
                max_retries=3,
            )["id"]
        else:
            jid = retry
            with sqlite3.connect(jobs_file) as db:
                db.execute("UPDATE jobs SET available_at='2000-01-01' WHERE id=?", (jid,))
        acquire = manager.acquire_next_job
        stop = asyncio.Event()

        def acquire_one(**kwargs):
            stop.set()
            return acquire(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(manager, "acquire_next_job", acquire_one)
            patch.setattr(worker, "JobManager", lambda: manager)
            await asyncio.wait_for(worker.run_connectors_worker(stop), 15)
        return manager.get_job(jid)

    async def state(source):
        async with transaction() as db:
            return await svc.get_source_sync_state(db, source_id=source)

    async def inventory(source):
        async with transaction() as db:
            rows = await db.execute_fetchall(
                "SELECT external_id, version, current_version_number FROM external_items WHERE source_id=? ORDER BY external_id",
                (source,),
            )
            return [tuple(row) for row in rows]

    def content():
        with sqlite3.connect(media_file) as db:
            return db.execute(
                "SELECT m.title, v.content FROM Media m JOIN DocumentVersions v ON m.id=v.media_id "
                "ORDER BY m.title, v.version_number"
            ).fetchall()

    return SimpleNamespace(
        content=content,
        media_file=media_file,
        provider=provider,
        remote=remote,
        create=create,
        run=run,
        state=state,
        inventory=inventory,
        transaction=transaction,
    )


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_populated_subfolder_hands_off_to_delta(catalog):
    c = catalog
    source = await c.create()
    provisioned = await c.state(source)
    assert provisioned["webhook_status"] == "active"
    assert provisioned["webhook_metadata"]["clientState"] == c.remote.signature
    first = await c.run(source)
    assert first["status"] == "completed"
    assert await c.inventory(source) == [("a", "1", 1), ("b", "1", 1), ("c", "1", 1)]
    snapshot = await c.state(source)
    assert snapshot["last_bootstrap_at"]
    assert snapshot["cursor"] == ("1" if c.provider == "drive" else GRAPH_END)
    pages = c.remote.listings.copy()
    assert (await c.run(source))["status"] == "completed"
    assert c.remote.listings == pages
    assert await c.inventory(source) == [("a", "2", 2), ("b", "1", 1), ("c", "1", 1)]
    assert (await c.state(source))["webhook_metadata"] == provisioned["webhook_metadata"]
    assert c.content() == [
        ("a.txt", "a revision 1"),
        ("a.txt", "a revision 2"),
        ("b.txt", "b revision 1"),
        ("c.txt", "c revision 1"),
    ]


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_page_interruption_retries_entire_catalog(catalog):
    c = catalog
    c.remote.allow_watch = False
    c.remote.interrupt = True
    source = await c.create(recursive=False)
    job = await c.run(source)
    assert job["status"] in {"pending", "queued", "scheduled"}
    assert not (await c.state(source))["last_bootstrap_at"]
    if c.provider == "drive":
        assert await c.inventory(source) == [("a", "1", 1)]
        assert json.loads(job["progress_message"])["processed"] == 1
        assert (await c.state(source))["bootstrap_cursor"] == "1"
    else:
        # Only the final Graph page can resolve repeated items and tombstones.
        assert await c.inventory(source) == []
    assert (await c.run(source, retry=job["id"]))["status"] == "completed"
    assert c.remote.transfers.count("a") == 1
    assert await c.inventory(source) == [("a", "1", 1), ("b", "1", 1)]
    assert (await c.run(source))["status"] == "completed"
    assert await c.inventory(source) == [("a", "2", 2), ("b", "1", 1)]
    if c.provider == "drive":
        # One request for the failed watch, one before listing, none after the interruption.
        assert c.remote.positions == [1, 1]


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_empty_folder_records_complete_snapshot(catalog):
    c = catalog
    c.remote.empty = True
    source = await c.create()
    assert (await c.run(source))["status"] == "completed"
    state = await c.state(source)
    assert state["last_bootstrap_at"]
    assert state["cursor"] == ("1" if c.provider == "drive" else GRAPH_END)
    assert c.remote.listings
    assert not c.remote.transfers
    assert await c.inventory(source) == []


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_transfer_interruption_preserves_completed_siblings_on_restart(catalog):
    c = catalog
    c.remote.fail_file = "b"
    source = await c.create()
    job = await c.run(source)
    assert job["status"] in {"pending", "queued", "scheduled"}
    assert not (await c.state(source))["last_bootstrap_at"]
    assert await c.inventory(source) == [("a", "1", 1), ("c", "1", 1)]
    c.remote.fail_file = None
    c.remote.transfers.clear()
    assert (await c.run(source, retry=job["id"]))["status"] == "completed"
    assert c.remote.transfers == ["b"]
    assert await c.inventory(source) == [("a", "1", 1), ("b", "1", 1), ("c", "1", 1)]


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_single_file_source(catalog):
    source = await catalog.create(remote_id="a", source_type="file")
    assert (await catalog.run(source))["status"] == "completed"
    assert await catalog.inventory(source) == [("a", "1", 1)]


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
@pytest.mark.parametrize("already_bootstrapped", [False, True])
async def test_existing_drive_watch_cursor_preserved(catalog, already_bootstrapped):
    c = catalog
    source = await c.create()
    async with c.transaction() as db:
        # Prior versions stored the watch token directly as an incremental position.
        await svc.upsert_source_sync_state(
            db,
            source_id=source,
            cursor="1",
            bootstrap_cursor=None,
            last_bootstrap_at="2025-01-02 00:00:00" if already_bootstrapped else None,
        )
    assert (await c.run(source))["status"] == "completed"
    assert bool(c.remote.listings) != already_bootstrapped
    assert (await c.state(source))["cursor"] == ("live" if already_bootstrapped else "1")


@pytest.mark.parametrize("catalog", ["onedrive"], indirect=True)
async def test_missing_terminal_delta_link_does_not_commit_catalog(catalog):
    c = catalog
    source = await c.create()
    c.remote.graph_terminal = None
    job = await c.run(source)
    assert job["status"] in {"pending", "queued", "scheduled"}
    assert not (await c.state(source))["last_bootstrap_at"]
    assert not c.remote.transfers


@pytest.mark.postgres
async def test_pending_position_upgrades_legacy_postgres_state(isolated_test_environment, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(32)).decode("ascii"))
    _, database_name = isolated_test_environment
    pool = database.DatabasePool()
    try:
        async with pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == database_name
            account = await svc.create_account(db, 42, "drive", "Test", None, {})
            source = await svc.create_source(
                db, account_id=account["id"], provider="drive", remote_id="old", type_="folder", path="/old", options={}
            )
            source_id = source["id"]
            await svc.upsert_source_sync_state(db, source_id=source_id, webhook_metadata={"clientState": "opaque"})
            # Recreate the pre-migration store, which had no recorded connector version.
            await db.execute("ALTER TABLE external_source_sync_state DROP COLUMN bootstrap_cursor")
            await db.execute("DELETE FROM external_connector_migrations")
            await svc.upsert_source_sync_state(db, source_id=source_id, bootstrap_cursor="original")
            pending = await svc.upsert_source_sync_state(db, source_id=source_id, webhook_status="active")
            assert pending["bootstrap_cursor"] == "original" and pending["cursor"] is None
            complete = await svc.upsert_source_sync_state(
                db, source_id=source_id, bootstrap_cursor=None, cursor="original"
            )
            assert complete["bootstrap_cursor"] is None and complete["cursor"] == "original"
            assert complete["webhook_metadata"] == {"clientState": "opaque"}
    finally:
        await pool.close()


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
@pytest.mark.parametrize("recursive", [False, True])
async def test_unbound_changes_during_listing_respect_selected_folder(catalog, recursive):
    c = catalog
    c.remote.created_during_listing = True
    source = await c.create(recursive=recursive)
    assert (await c.run(source))["status"] == "completed"
    assert (await c.run(source))["status"] == "completed"
    actual = [row[0] for row in await c.inventory(source)]
    assert actual == (["a", "b", "c", "deep", "direct"] if recursive else ["a", "b", "direct"])
    assert "foreign" not in c.remote.transfers


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
@pytest.mark.parametrize("status_code", [403, 404])
async def test_unbound_change_inaccessible_ancestor_skipped_without_stalling_sync(catalog, status_code):
    c = catalog
    c.remote.created_during_listing = True
    c.remote.other_parent_status = status_code
    source = await c.create(recursive=True)
    assert (await c.run(source))["status"] == "completed"
    assert (await c.run(source))["status"] == "completed"
    actual = [row[0] for row in await c.inventory(source)]
    assert actual == ["a", "b", "c", "deep", "direct"]
    assert "foreign" not in c.remote.transfers
    assert (await c.state(source))["cursor"] == ("live" if c.provider == "drive" else GRAPH_LIVE)


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_unbound_change_server_error_fails_job_without_crashing_worker(catalog):
    c = catalog
    c.remote.created_during_listing = True
    c.remote.other_parent_status = 500
    source = await c.create(recursive=True)
    assert (await c.run(source))["status"] == "completed"
    job = await c.run(source)
    assert job["status"] in {"pending", "queued", "scheduled"}
    assert job["error_message"]
    state = await c.state(source)
    assert state["cursor"] == ("1" if c.provider == "drive" else GRAPH_END)
    assert state["last_error"]


@pytest.mark.parametrize("catalog", ["drive", "onedrive"], indirect=True)
async def test_needs_full_rescan_replaces_stale_cursor(catalog):
    c = catalog
    source = await c.create()
    c.remote.start_page_token = "fresh-drive-token"
    async with c.transaction() as db:
        await svc.upsert_source_sync_state(
            db,
            source_id=source,
            cursor="stale-cursor",
            bootstrap_cursor=None,
            last_bootstrap_at="2025-01-01 00:00:00",
            needs_full_rescan=True,
        )
    assert (await c.run(source))["status"] == "completed"
    assert c.remote.listings
    assert await c.inventory(source) == [("a", "1", 1), ("b", "1", 1), ("c", "1", 1)]
    state = await c.state(source)
    assert not state["needs_full_rescan"]
    assert state["bootstrap_cursor"] is None
    assert state["cursor"] == ("fresh-drive-token" if c.provider == "drive" else GRAPH_END)


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_drive_root_source_deduplicates_overlapping_catchup_change(catalog):
    c = catalog
    c.remote.root_real_id = "0AArealdriveroot"
    source = await c.create(remote_id="root")
    assert (await c.run(source))["status"] == "completed"
    assert await c.inventory(source) == [("a", "1", 1), ("b", "1", 1)]
    assert (await c.run(source))["status"] == "completed"
    assert await c.inventory(source) == [("a", "2", 2), ("b", "1", 1)]
    assert c.remote.transfers.count("b") == 1
    assert c.content() == [
        ("a.txt", "a revision 1"),
        ("a.txt", "a revision 2"),
        ("b.txt", "b revision 1"),
    ]


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_drive_rescan_streams_pages_and_only_skips_proven_revisions(catalog, monkeypatch):
    source = await catalog.create()
    events = []
    revision = "1"

    async def list_files(self, account, parent, *, page_size, cursor):
        page = int(cursor or 1)
        events.append(("page", page))
        rows = []
        for ident in (("stable", "changed"), ("weak", "checksum", "blank"), ("degraded",))[page - 1]:
            row = {"id": ident, "name": ident + ".txt", "mimeType": "text/plain", "modifiedTime": "2026-01-01"}
            if ident == "checksum":
                row["md5Checksum"] = "same"
            elif ident == "blank":
                row["remote_revision"] = " "
            elif ident != "weak":
                row["remote_revision"] = revision if ident == "changed" else "1"
            rows.append(row)
        return rows, str(page + 1) if page < 3 else None

    async def download(self, account, ident, **kwargs):
        events.append(("download", ident))
        content_revision = revision if ident in {"changed", "weak", "blank"} else "1"
        return f"{ident} {content_revision}".encode()

    convert = worker._convert_document_bytes_to_text

    async def convert_file(**kwargs):
        events.append(("convert", kwargs["name"]))
        return await convert(**kwargs)

    monkeypatch.setattr(google_drive.GoogleDriveConnector, "list_files", list_files)
    monkeypatch.setattr(google_drive.GoogleDriveConnector, "download_file", download)
    monkeypatch.setattr(worker, "_convert_document_bytes_to_text", convert_file)
    assert (await catalog.run(source))["status"] == "completed"
    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
        await svc.upsert_external_item_binding(
            db, source_id=source, provider="drive", external_id="degraded", sync_status="degraded"
        )
    revision = "2"
    events.clear()
    job = await catalog.run(source)
    assert job["status"] == "completed"
    assert events == [
        ("page", 1),
        ("download", "changed"),
        ("convert", "changed.txt"),
        ("page", 2),
        ("download", "weak"),
        ("convert", "weak.txt"),
        ("download", "checksum"),
        ("convert", "checksum.txt"),
        ("download", "blank"),
        ("convert", "blank.txt"),
        ("page", 3),
        ("download", "degraded"),
        ("convert", "degraded.txt"),
    ]
    assert job["result"]["total"] == 6
    assert await catalog.inventory(source) == [
        ("blank", None, 2),
        ("changed", "2", 2),
        ("checksum", "same", 1),
        ("degraded", "1", 1),
        ("stable", "1", 1),
        ("weak", None, 2),
    ]
    async with catalog.transaction() as db:
        repaired = await svc.get_external_item_binding(db, source_id=source, provider="drive", external_id="degraded")
    assert repaired["sync_status"] == "active"


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
@pytest.mark.parametrize("recursive", [True, False])
async def test_wide_drive_releases_filtered_pages_and_visits_folders_once(catalog, monkeypatch, recursive):
    class PageMarker:
        """A value retained as long as any file from a page remains in memory."""

    source = await catalog.create(recursive=recursive)
    folders = [str(i) for i in range(256)]
    listing = []
    markers: WeakSet[PageMarker] = WeakSet()
    retained = []

    async def list_files(self, account, parent, *, page_size, cursor):
        listing.append(parent)
        if parent == "selected":
            return [{"id": name, "is_folder": True} for name in [*folders, *folders]], None
        retained.append(len(markers))
        marker = PageMarker()
        markers.add(marker)
        return [
            {"id": "selected", "is_folder": True},
            {"id": parent + ".txt", "size": 10**12, "marker": marker},
        ], None

    monkeypatch.setattr(google_drive.GoogleDriveConnector, "list_files", list_files)
    monkeypatch.setattr(svc, "get_policy", AsyncMock(return_value={"max_file_size_mb": 1}))
    job = await catalog.run(source)
    assert job["status"] == "completed"
    assert listing == (["selected", *folders] if recursive else ["selected"])
    assert not catalog.remote.transfers
    assert max(retained, default=0) <= 1


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_drive_rebinds_legacy_cache_entry_even_when_revision_and_content_match(catalog):
    from hashlib import sha256

    source = await catalog.create(remote_id="a", source_type="file")
    async with catalog.transaction() as db:
        await svc.record_ingested_item(
            db,
            source_id=source,
            provider="drive",
            external_id="a",
            name="a.txt",
            mime="text/plain",
            size=12,
            version="1",
            modified_at=None,
            content_hash=sha256(b"a revision 1").hexdigest(),
        )
    assert (await catalog.run(source))["status"] == "completed"
    assert catalog.remote.transfers == ["a"]
    assert await catalog.inventory(source) == [("a", "1", 1)]
    assert catalog.content() == [("a.txt", "a revision 1")]


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_binding_read_failure_retries_without_losing_other_pages(catalog, monkeypatch):
    source = await catalog.create()
    read = svc.get_external_item_binding

    async def read_binding(db, **kwargs):
        if kwargs["external_id"] == "a":
            raise sqlite3.OperationalError("binding unavailable")
        return await read(db, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(svc, "get_external_item_binding", read_binding)
        job = await catalog.run(source)

    assert job["status"] in {"pending", "queued", "scheduled"}
    assert json.loads(job["progress_message"])["failed"] == 1
    assert not (await catalog.state(source))["last_bootstrap_at"]
    assert catalog.remote.transfers == ["b", "c"]
    assert (await catalog.run(source, retry=job["id"]))["status"] == "completed"
    assert catalog.remote.transfers == ["b", "c", "a"]


@pytest.mark.parametrize("catalog", ["onedrive"], indirect=True)
async def test_graph_weak_etag_needs_content_hash_even_when_unchanged(catalog, monkeypatch):
    source = await catalog.create(recursive=False)
    graph_item = catalog.remote.graph_item

    def weak_tag(ident, *args, **kwargs):
        item = graph_item(ident, *args, **kwargs)
        if ident == "a":
            item["eTag"] = 'W/"same"'
        return item

    monkeypatch.setattr(catalog.remote, "graph_item", weak_tag)
    assert (await catalog.run(source))["status"] == "completed"
    catalog.remote.transfers.clear()
    catalog.remote.serving_delta = True
    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
    assert (await catalog.run(source))["status"] == "completed"
    assert catalog.remote.transfers == ["a"]
    assert catalog.content() == [
        ("a.txt", "a revision 1"),
        ("a.txt", "a revision 2"),
        ("b.txt", "b revision 1"),
    ]


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_drive_rescan_replaces_content_on_export_mime_change_with_same_revision(catalog, monkeypatch):
    source = await catalog.create()
    export_format = "txt"

    async def list_files(self, account, parent, *, page_size, cursor):
        return [
            {
                "id": "doc1",
                "name": "Doc",
                "mimeType": "application/vnd.google-apps.document",
                "remote_revision": "rev-1",
            }
        ], None

    async def download(self, account, ident, *, mime_type=None, export_mime=None, **kwargs):
        return f"exported as {export_mime}".encode()

    async def decode_bytes(*, raw, name, effective_mime):
        return raw.decode()

    async def get_policy(*_args, **_kwargs):
        return {"allowed_export_formats": [export_format]}

    for target, attr, replacement in (
        (google_drive.GoogleDriveConnector, "list_files", list_files),
        (google_drive.GoogleDriveConnector, "download_file", download),
        (worker, "_convert_document_bytes_to_text", decode_bytes),
        (svc, "get_policy", get_policy),
    ):
        monkeypatch.setattr(target, attr, replacement)

    assert (await catalog.run(source))["status"] == "completed"
    assert catalog.content() == [("Doc", "exported as text/plain")]

    export_format = "pdf"
    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
    assert (await catalog.run(source))["status"] == "completed"
    assert catalog.content() == [("Doc", "exported as text/plain"), ("Doc", "exported as application/pdf")]


@pytest.mark.parametrize("catalog", ["drive"], indirect=True)
async def test_drive_rescan_reconciles_metadata_rename_and_trashed_media(catalog, monkeypatch):
    source = await catalog.create()
    current_name = "alpha.txt"
    downloads = []

    async def list_files(self, account, parent, *, page_size, cursor):
        return [
            {"id": "f1", "name": current_name, "mimeType": "text/plain", "remote_revision": "1"}
        ], None

    async def download(self, account, ident, **kwargs):
        downloads.append(ident)
        return b"same body"

    monkeypatch.setattr(google_drive.GoogleDriveConnector, "list_files", list_files)
    monkeypatch.setattr(google_drive.GoogleDriveConnector, "download_file", download)

    assert (await catalog.run(source))["status"] == "completed"
    assert downloads == ["f1"]

    # Metadata-only rename with unchanged content hash reconciles so the following rescan skips download.
    current_name = "renamed.txt"
    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
    assert (await catalog.run(source))["status"] == "completed"
    assert downloads == ["f1", "f1"]
    async with catalog.transaction() as db:
        binding = await svc.get_external_item_binding(db, source_id=source, provider="drive", external_id="f1")
    assert binding["name"] == "renamed.txt"

    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
    assert (await catalog.run(source))["status"] == "completed"
    assert downloads == ["f1", "f1"]

    # Trashing the bound media forces re-download on the next rescan instead of skipping.
    with sqlite3.connect(catalog.media_file) as media_conn:
        media_conn.execute("UPDATE Media SET deleted = 1, version = version + 1 WHERE id = ?", (int(binding["media_id"]),))
    async with catalog.transaction() as db:
        await svc.upsert_source_sync_state(db, source_id=source, needs_full_rescan=True)
    trashed_job = await catalog.run(source)
    assert trashed_job["status"] in {"pending", "queued", "scheduled"}
    assert downloads == ["f1", "f1", "f1"]
    async with catalog.transaction() as db:
        degraded_binding = await svc.get_external_item_binding(db, source_id=source, provider="drive", external_id="f1")
    assert degraded_binding["sync_status"] == "degraded"
