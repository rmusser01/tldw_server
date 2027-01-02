from __future__ import annotations

import hashlib
import json
from pathlib import Path
from secrets import token_urlsafe

import aiosqlite
import pytest

from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.DB_Management.media_db.legacy_wrappers import get_document_version
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncChange
from tldw_Server_API.app.core.External_Sources.sync_coordinator import (
    FileSyncContentPayload,
    reconcile_file_change,
)


@pytest.fixture
async def connectors_db(tmp_path: Path):
    db = await aiosqlite.connect(tmp_path / "connectors.sqlite3")
    db.row_factory = aiosqlite.Row
    db._is_sqlite = True
    try:
        yield db
    finally:
        await db.close()


@pytest.fixture
def media_db(tmp_path: Path, test_media_db_factory) -> MediaDbLike:
    return test_media_db_factory(tmp_path / "media.sqlite3", client_id="sync-test")


async def _create_account_and_source(db: aiosqlite.Connection) -> tuple[dict, dict]:
    return await _create_account_and_source_for_provider(db, provider="drive")


async def _create_account_and_source_for_provider(
    db: aiosqlite.Connection,
    *,
    provider: str,
) -> tuple[dict, dict]:
    account = await svc.create_account(
        db,
        user_id=11,
        provider=provider,
        display_name=provider.title(),
        email="sync@example.com",
        tokens={"access_token": "token"},
    )
    source = await svc.create_source(
        db,
        account_id=account["id"],
        provider=provider,
        remote_id="root",
        type_="collection" if provider in svc.REFERENCE_MANAGER_PROVIDERS else "folder",
        path="/",
        options={"recursive": True},
    )
    return account, source


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_created_change_creates_media_binding_and_initial_version(
    connectors_db: aiosqlite.Connection,
    media_db: MediaDbLike,
) -> None:
    _, source = await _create_account_and_source(connectors_db)

    result = await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source["id"],
        provider="drive",
        change=FileSyncChange(
            event_type="created",
            remote_id="file-created",
            remote_name="created.txt",
            remote_parent_id="folder-1",
            remote_path="/finance/created.txt",
            remote_revision="rev-1",
            remote_hash="remote-hash-created",
            metadata={
                "mime_type": "text/plain",
                "size": 64,
                "modified_at": "2026-03-06T12:00:00Z",
                "remote_url": "https://drive.google.com/file/d/file-created/view",
            },
        ),
        content=FileSyncContentPayload(
            text="Brand new synced body",
            prompt="Initial sync import",
            analysis_content="Imported from external delta",
            safe_metadata={"export_mime": "text/plain"},
        ),
        job_id="job-sync-created",
    )

    media_id = int(result.media_id or 0)
    media_row = media_db.get_media_by_id(media_id)
    latest_version = get_document_version(media_db, media_id)
    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-created",
    )
    event_rows = await (await connectors_db.execute(
        "SELECT event_type, payload_json FROM external_item_events ORDER BY id ASC"
    )).fetchall()

    assert result.action == "created"
    assert media_id > 0
    assert media_row is not None
    assert media_row["title"] == "created.txt"
    assert media_row["content"] == "Brand new synced body"
    assert media_row["version"] == 1
    assert latest_version is not None
    assert latest_version["version_number"] == 1
    assert latest_version["content"] == "Brand new synced body"
    assert json.loads(latest_version["safe_metadata"]) == {
        "export_mime": "text/plain",
        "provider": "drive",
        "remote_hash": "remote-hash-created",
        "remote_id": "file-created",
        "remote_path": "/finance/created.txt",
        "remote_revision": "rev-1",
        "source_id": source["id"],
        "sync_job_id": "job-sync-created",
        "sync_kind": "created",
    }
    assert binding is not None
    assert binding["media_id"] == media_id
    assert binding["name"] == "created.txt"
    assert binding["version"] == "rev-1"
    assert binding["hash"] == "remote-hash-created"
    assert binding["sync_status"] == "active"
    assert binding["current_version_number"] == 1
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "created"
    assert json.loads(event_rows[0]["payload_json"])["remote_revision"] == "rev-1"


@pytest.mark.asyncio
async def test_zotero_imports_pdf_after_non_pdf_children(connectors_db, media_db, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import httpx

    from tldw_Server_API.app.core.External_Sources import zotero
    from tldw_Server_API.app.core.External_Sources.reference_manager_import import sync_reference_manager_source

    account, source = await _create_account_and_source_for_provider(connectors_db, provider="zotero")
    account.update(provider_user_id="123", access_token=token_urlsafe())
    starts = []

    async def fetch(*, method, url, params=None, **kwargs):
        request = httpx.Request(method, url)
        if url.endswith("/items/top"):
            return httpx.Response(
                200, request=request, json=[{"key": "paper", "data": {"itemType": "book", "title": "Book"}}]
            )
        if url.endswith("/paper/children"):
            start = int((params or {}).get("start", 0))
            starts.append(start)
            pages = {
                0: [
                    {"key": "note", "data": {"itemType": "note"}},
                    {"key": "other", "data": {"contentType": "text/html"}},
                ],
                2: [
                    {
                        "key": "pdf",
                        "data": {
                            "itemType": "attachment",
                            "contentType": "application/pdf",
                            "title": "Paper.pdf",
                            "linkMode": "imported_file",
                        },
                    }
                ],
            }
            return httpx.Response(200, request=request, headers={"Total-Results": "3"}, json=pages[start])
        assert url.endswith("/items/pdf/file")
        return httpx.Response(200, request=request, content=b"PDF body")

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    monkeypatch.setattr(zotero, "afetch", fetch)
    convert = AsyncMock(return_value="Extracted paper")
    result = await sync_reference_manager_source(
        connectors_pool=SimpleNamespace(transaction=transaction),
        connector=zotero.ZoteroConnector(),
        account=account,
        source=source,
        sync_state={},
        media_db=media_db,
        job_id="17",
        convert_bytes_to_text=convert,
    )
    assert starts == [0, 2]
    assert (result["imported"], result["metadata_only"], result["failed"]) == (1, 0, 0)
    assert convert.await_args.args[0] == b"PDF body"
    binding = await svc.get_reference_item_binding(
        connectors_db, source_id=source["id"], provider="zotero", provider_item_key="paper"
    )
    assert media_db.get_media_by_id(binding["media_id"])["content"] == "Extracted paper"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_created_change_uses_media_repository_api(
    connectors_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.External_Sources.sync_coordinator as sync_coordinator_module

    _, source = await _create_account_and_source(connectors_db)
    calls: list[dict[str, object]] = []

    class _FakeMediaRepository:
        def add_media_with_keywords(self, **kwargs):
            calls.append(kwargs)
            return 77, "repo-created", "created"

    monkeypatch.setattr(
        sync_coordinator_module,
        "get_media_repository",
        lambda media_db: _FakeMediaRepository(),
        raising=False,
    )

    result = await sync_coordinator_module.reconcile_file_change(
        connectors_db,
        object(),
        source_id=source["id"],
        provider="drive",
        change=FileSyncChange(
            event_type="created",
            remote_id="file-created-via-repo",
            remote_name="created-via-repo.txt",
            remote_parent_id="folder-1",
            remote_path="/finance/created-via-repo.txt",
            remote_revision="rev-1",
            remote_hash="remote-hash-created-via-repo",
            metadata={
                "mime_type": "text/plain",
                "size": 64,
                "modified_at": "2026-03-06T12:00:00Z",
            },
        ),
        content=FileSyncContentPayload(
            text="Repository-backed create",
            prompt="Initial sync import",
            analysis_content="Imported from repository API",
            safe_metadata={"export_mime": "text/plain"},
        ),
        job_id="job-sync-created-via-repo",
    )

    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-created-via-repo",
    )

    assert result.action == "created"
    assert result.media_id == 77
    assert binding is not None
    assert binding["media_id"] == 77
    assert calls == [
        {
            "url": "drive://file-created-via-repo",
            "title": "created-via-repo.txt",
            "media_type": "document",
            "content": "Repository-backed create",
            "keywords": [],
            "prompt": "Initial sync import",
            "analysis_content": "Imported from repository API",
            "safe_metadata": json.dumps(
                {
                    "export_mime": "text/plain",
                    "provider": "drive",
                    "remote_hash": "remote-hash-created-via-repo",
                    "remote_id": "file-created-via-repo",
                    "remote_path": "/finance/created-via-repo.txt",
                    "remote_revision": "rev-1",
                    "source_id": source["id"],
                    "sync_job_id": "job-sync-created-via-repo",
                    "sync_kind": "created",
                },
                sort_keys=True,
            ),
            "overwrite": False,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_content_update_updates_media_fts_versions_and_binding(
    connectors_db: aiosqlite.Connection,
    media_db: MediaDbLike,
) -> None:
    _, source = await _create_account_and_source(connectors_db)
    media_id, _, _ = media_db.add_media_with_keywords(
        title="Quarterly Report",
        content="Original sync body",
        media_type="document",
    )
    await svc.upsert_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-1",
        media_id=media_id,
        name="quarterly.txt",
        sync_status="active",
        current_version_number=1,
        version="rev-1",
        content_hash="remote-hash-1",
    )

    result = await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source["id"],
        provider="drive",
        change=FileSyncChange(
            event_type="content_updated",
            remote_id="file-1",
            remote_name="quarterly.txt",
            remote_parent_id="folder-1",
            remote_path="/finance/quarterly.txt",
            remote_revision="rev-2",
            remote_hash="remote-hash-2",
            metadata={
                "mime_type": "text/plain",
                "size": 128,
                "modified_at": "2026-03-06T12:00:00Z",
                "remote_url": "https://drive.google.com/file/d/file-1/view",
            },
        ),
        content=FileSyncContentPayload(
            text="Updated sync body",
            prompt="Sync refresh",
            analysis_content="Latest upstream revision",
            safe_metadata={"export_mime": "text/plain"},
        ),
        job_id="job-sync-1",
    )

    media_row = media_db.get_media_by_id(media_id)
    latest_version = get_document_version(media_db, media_id)
    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-1",
    )
    event_rows = await (await connectors_db.execute(
        "SELECT event_type, payload_json FROM external_item_events ORDER BY id ASC"
    )).fetchall()
    updated_results, updated_total = media_db.search_media_db(
        search_query='"Updated"',
        search_fields=["content"],
    )
    original_results, original_total = media_db.search_media_db(
        search_query='"Original"',
        search_fields=["content"],
    )

    assert result.action == "version_created"
    assert result.media_id == media_id
    assert media_row is not None
    assert media_row["content"] == "Updated sync body"
    assert media_row["content_hash"] == hashlib.sha256("Updated sync body".encode()).hexdigest()
    assert media_row["version"] == 2
    assert latest_version is not None
    assert latest_version["version_number"] == 2
    assert latest_version["content"] == "Updated sync body"
    assert latest_version["prompt"] == "Sync refresh"
    assert latest_version["analysis_content"] == "Latest upstream revision"
    assert json.loads(latest_version["safe_metadata"]) == {
        "export_mime": "text/plain",
        "provider": "drive",
        "remote_hash": "remote-hash-2",
        "remote_id": "file-1",
        "remote_path": "/finance/quarterly.txt",
        "remote_revision": "rev-2",
        "source_id": source["id"],
        "sync_job_id": "job-sync-1",
        "sync_kind": "content_updated",
    }
    assert binding is not None
    assert binding["media_id"] == media_id
    assert binding["version"] == "rev-2"
    assert binding["hash"] == "remote-hash-2"
    assert binding["remote_path"] == "/finance/quarterly.txt"
    assert binding["current_version_number"] == 2
    assert binding["sync_status"] == "active"
    assert binding["last_content_sync_at"] is not None
    assert binding["last_metadata_sync_at"] is not None
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "content_updated"
    assert json.loads(event_rows[0]["payload_json"])["remote_revision"] == "rev-2"
    assert updated_total == 1
    assert updated_results[0]["id"] == media_id
    assert original_total == 0
    assert original_results == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_created_change_uses_provider_modified_timestamp_aliases(
    connectors_db: aiosqlite.Connection,
    media_db: MediaDbLike,
) -> None:
    _, source = await _create_account_and_source_for_provider(connectors_db, provider="onedrive")

    await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source["id"],
        provider="onedrive",
        change=FileSyncChange(
            event_type="created",
            remote_id="item-22",
            remote_name="alias.txt",
            remote_revision="etag-2",
            metadata={
                "mime_type": "text/plain",
                "size": 33,
                "last_modified": "2026-03-06T12:00:00Z",
            },
        ),
        content=FileSyncContentPayload(text="alias timestamp body"),
        job_id="job-sync-alias",
    )

    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="onedrive",
        external_id="item-22",
    )

    assert binding is not None
    assert binding["modified_at"] == "2026-03-06T12:00:00Z"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_deleted_change_archives_media_and_binding(
    connectors_db: aiosqlite.Connection,
    media_db: MediaDbLike,
) -> None:
    _, source = await _create_account_and_source(connectors_db)
    media_id, _, _ = media_db.add_media_with_keywords(
        title="Archive Me",
        content="Archive body",
        media_type="document",
    )
    await svc.upsert_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-archive",
        media_id=media_id,
        name="archive.txt",
        sync_status="active",
    )

    result = await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source["id"],
        provider="drive",
        change=FileSyncChange(
            event_type="deleted",
            remote_id="file-archive",
            remote_name="archive.txt",
        ),
        job_id="job-sync-archive",
    )

    active_row = media_db.get_media_by_id(media_id)
    trashed_row = media_db.get_media_by_id(media_id, include_trash=True)
    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-archive",
    )
    event_rows = await (await connectors_db.execute(
        "SELECT event_type, payload_json FROM external_item_events ORDER BY id ASC"
    )).fetchall()

    assert result.action == "archived"
    assert result.media_id == media_id
    assert active_row is None
    assert trashed_row is not None
    assert trashed_row["is_trash"] == 1
    assert binding is not None
    assert binding["sync_status"] == "archived_upstream_removed"
    assert binding["remote_deleted_at"] is not None
    assert binding["last_metadata_sync_at"] is not None
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "deleted_upstream"
    assert json.loads(event_rows[0]["payload_json"])["sync_status"] == "archived_upstream_removed"


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed_delta", [False, True])
async def test_onedrive_worker_archives_empty_tombstone_without_downloading(
    connectors_db, media_db, monkeypatch, mixed_delta
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    import httpx

    from tldw_Server_API.app.core import External_Sources
    from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
    from tldw_Server_API.app.core.External_Sources import onedrive
    from tldw_Server_API.app.services import connectors_worker

    _, source = await _create_account_and_source_for_provider(connectors_db, provider="onedrive")
    source_id = source["id"]
    created = await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source_id,
        provider="onedrive",
        change=FileSyncChange(event_type="created", remote_id="report", remote_name="report.txt"),
        content=FileSyncContentPayload(text="Original text"),
    )
    await svc.upsert_source_sync_state(
        connectors_db, source_id=source_id, cursor="https://graph.microsoft.com/v1.0/me/drive/root/delta"
    )

    items = [{"id": "report", "deleted": {}}]
    if mixed_delta:
        items.extend(
            [
                {"id": "folder", "folder": {"childCount": 1}},
                {"id": "file", "name": "child.txt", "file": {"mimeType": "text/plain"}},
            ]
        )
    downloads = []

    async def fetch(*, method, url, **kwargs):
        if url.endswith("/delta"):
            return httpx.Response(
                200,
                request=httpx.Request(method, url),
                json={
                    "value": items,
                    "@odata.deltaLink": "https://graph.microsoft.com/v1.0/me/drive/root/delta?cursor=2",
                },
            )
        if url.endswith("/items/file/content"):
            downloads.append("file")
            return httpx.Response(200, request=httpx.Request(method, url), content=b"Child text")
        pytest.fail(f"Unexpected OneDrive request: {url}")

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    monkeypatch.setattr(onedrive, "afetch", fetch)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=SimpleNamespace(transaction=transaction)))
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _: onedrive.OneDriveConnector())
    monkeypatch.setattr(connectors_worker, "create_media_database", lambda **kwargs: media_db)
    jobs = Mock()
    await connectors_worker._process_import_job(
        jobs, jid=17, worker_id="worker", lease_id="lease", source_id=source_id, user_id=11
    )
    assert jobs.complete_job.call_args.kwargs["result"]["processed"] == (2 if mixed_delta else 1)
    assert downloads == (["file"] if mixed_delta else [])
    assert media_db.get_media_by_id(created.media_id, include_trash=True)["is_trash"] == 1
    binding = await svc.get_external_item_binding(
        connectors_db, source_id=source_id, provider="onedrive", external_id="report"
    )
    assert binding["sync_status"] == "archived_upstream_removed"
    async with connectors_db.execute("SELECT event_type FROM external_item_events ORDER BY id") as cursor:
        events = [row[0] for row in await cursor.fetchall()]
    assert events == ["created", "deleted_upstream"] + (["created"] if mixed_delta else [])


@pytest.mark.asyncio
@pytest.mark.unit
async def test_reconcile_restored_change_restores_media_and_binding(
    connectors_db: aiosqlite.Connection,
    media_db: MediaDbLike,
) -> None:
    _, source = await _create_account_and_source(connectors_db)
    media_id, _, _ = media_db.add_media_with_keywords(
        title="Restore Me",
        content="Restore body",
        media_type="document",
    )
    media_db.mark_as_trash(media_id)
    await svc.upsert_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-restore",
        media_id=media_id,
        name="restore.txt",
        sync_status="archived_upstream_removed",
        remote_deleted_at="2026-03-05T00:00:00Z",
    )

    result = await reconcile_file_change(
        connectors_db,
        media_db,
        source_id=source["id"],
        provider="drive",
        change=FileSyncChange(
            event_type="restored",
            remote_id="file-restore",
            remote_name="restore-renamed.txt",
            remote_parent_id="folder-restore",
            remote_path="/restored/restore-renamed.txt",
            remote_revision="rev-3",
        ),
        job_id="job-sync-restore",
    )

    media_row = media_db.get_media_by_id(media_id)
    binding = await svc.get_external_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="drive",
        external_id="file-restore",
    )
    event_rows = await (await connectors_db.execute(
        "SELECT event_type, payload_json FROM external_item_events ORDER BY id ASC"
    )).fetchall()

    assert result.action == "restored"
    assert result.media_id == media_id
    assert media_row is not None
    assert media_row["is_trash"] == 0
    assert binding is not None
    assert binding["sync_status"] == "active"
    assert binding["name"] == "restore-renamed.txt"
    assert binding["version"] == "rev-3"
    assert binding["remote_parent_id"] == "folder-restore"
    assert binding["remote_path"] == "/restored/restore-renamed.txt"
    assert binding["remote_deleted_at"] is None
    assert binding["access_revoked_at"] is None
    assert binding["last_metadata_sync_at"] is not None
    assert len(event_rows) == 1
    assert event_rows[0]["event_type"] == "restored_upstream"
    assert json.loads(event_rows[0]["payload_json"])["sync_status"] == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["delta", "bootstrap", "legacy"])
async def test_pdf_failure_retains_connector_state_until_successful_retry(mode, connectors_db, media_db, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager, nullcontext
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core import External_Sources
    from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
    from tldw_Server_API.app.services import connectors_worker as worker

    provider = "notion" if mode == "legacy" else "drive"
    _, source = await _create_account_and_source_for_provider(connectors_db, provider=provider)
    source_id = source["id"]
    lookup = {"source_id": source_id, "provider": provider, "external_id": "report"}
    listing = [{"id": "report", "name": "report.pdf", "mimeType": "application/pdf", "md5Checksum": "rev-2"}]
    connector = SimpleNamespace(
        list_changes=AsyncMock(
            return_value=(
                [
                    FileSyncChange(
                        event_type="content_updated",
                        remote_id="report",
                        remote_name="report.pdf",
                        remote_revision="rev-2",
                        metadata={"mime_type": "application/pdf"},
                    )
                ],
                None,
                "c2",
            )
        ),
        list_files=AsyncMock(return_value=(listing, None)),
        list_sources=AsyncMock(return_value=(listing, None)),
        download_or_export=AsyncMock(return_value=b"remote PDF"),
        download_file=AsyncMock(return_value=b"remote PDF"),
        get_start_page_token=AsyncMock(return_value="c2"),
    )
    if mode == "delta":
        await svc.upsert_source_sync_state(connectors_db, source_id=source_id, cursor="c1")
        initial = await reconcile_file_change(
            connectors_db,
            media_db,
            source_id=source_id,
            provider=provider,
            change=FileSyncChange(
                event_type="created",
                remote_id="report",
                remote_name="report.pdf",
                remote_revision="rev-1",
                metadata={"mime_type": "application/pdf"},
            ),
            content=FileSyncContentPayload(text="Prior readable version"),
        )

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=SimpleNamespace(transaction=transaction)))
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _name: connector)
    monkeypatch.setattr(worker, "create_media_database", lambda **_kwargs: media_db)
    converter = Mock(
        side_effect=[
            {"status": "Error", "error": None, "content": "incomplete parser output"},
            {"status": "Warning", "content": "  Recovered PDF text  "},
        ]
    )
    monkeypatch.setattr(pdf, "process_pdf", converter)
    jm = Mock()
    args = {"jid": 17, "worker_id": "worker", "lease_id": "lease", "source_id": source_id, "user_id": 11}

    jm.lock_live_lease.side_effect = lambda job_id, lease_id: nullcontext(
        job_id == args["jid"] and lease_id == args["lease_id"]
    )
    stop = asyncio.Event()
    jm.acquire_next_job.return_value = {
        "id": args["jid"],
        "lease_id": args["lease_id"],
        "payload": {"source_id": source_id, "user_id": 11},
    }
    jm.fail_job.side_effect = lambda *a, **kw: stop.set()
    jm.complete_job.side_effect = lambda *a, **kw: stop.set()
    monkeypatch.setattr(worker, "JobManager", lambda: jm)
    await asyncio.wait_for(worker.run_connectors_worker(stop), timeout=15)
    jm.lock_live_lease.assert_any_call(args["jid"], args["lease_id"])
    jm.complete_job.assert_not_called()
    assert jm.fail_job.call_args.kwargs["retryable"] is True
    binding = await svc.get_external_item_binding(connectors_db, **lookup)
    state = await svc.get_source_sync_state(connectors_db, source_id=source_id) or {}
    assert state.get("cursor") == ("c1" if mode == "delta" else None)
    if mode == "delta":
        assert binding["version"] == "rev-1" and binding["current_version_number"] == 1
        assert get_document_version(media_db, initial.media_id)["content"] == "Prior readable version"
    else:
        assert binding is None
        assert media_db.get_media_by_url(f"{provider}://report") is None

    await worker._process_import_job(jm, **args)
    binding = await svc.get_external_item_binding(connectors_db, **lookup)
    assert binding["version"] == "rev-2"
    media = media_db.get_media_by_url(f"{provider}://report")
    assert media["content"] == "Recovered PDF text"
    if mode != "legacy":
        assert get_document_version(media_db, media["id"])["version_number"] == (2 if mode == "delta" else 1)
        assert (await svc.get_source_sync_state(connectors_db, source_id=source_id))["cursor"] == "c2"
    assert jm.complete_job.call_args.kwargs["result"]["processed"] == 1
    assert converter.call_count == 2
    assert all(call.kwargs["perform_chunking"] is False for call in converter.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "downloads", "skip_counts", "imported"),
    [
        ([".pdf"], ["understated", "exact", "unknown"], {"file_too_large": 3}, 1),
        (["text/"], [], {"disallowed_file_type": 4}, 0),
    ],
)
async def test_reference_attachment_policy_preserves_bindings_and_selects_eligible_files(
    connectors_db, media_db, allowed, downloads, skip_counts, imported
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.External_Sources.reference_manager_import import sync_reference_manager_source
    from tldw_Server_API.app.core.External_Sources.reference_manager_types import (
        NormalizedReferenceItem,
        ReferenceAttachmentCandidate,
    )

    def item(key, sizes):
        return NormalizedReferenceItem(
            provider="zotero",
            provider_item_key=key,
            title=key,
            attachments=[
                ReferenceAttachmentCandidate(
                    provider="zotero",
                    provider_item_key=key,
                    attachment_key=name,
                    mime_type="application/pdf",
                    size_bytes=size,
                    title="Full Text",
                    metadata={"filename": f"{name}.pdf"},
                )
                for name, size in sizes
            ],
        )

    account, source = await _create_account_and_source_for_provider(connectors_db, provider="zotero")
    items = [
        item("multiple", [("exact", 2), ("known-large", 5), ("understated", 4)]),
        item("no-fit", [("unknown", None)]),
    ]
    payloads = {"exact": b"1234", "unknown": b"123456"}

    async def download(account, file_id, *, mime_type, max_bytes):
        from tldw_Server_API.app.core.exceptions import ResponseTooLargeError

        assert max_bytes == 4
        if file_id == "understated":
            raise ResponseTooLargeError("Response exceeds max_response_bytes limit")
        return payloads[file_id]

    connector = SimpleNamespace(
        list_collection_items=AsyncMock(return_value=(items, "next-page")),
        download_file=AsyncMock(side_effect=download),
    )

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    convert = AsyncMock(return_value="Approved article")
    result = await sync_reference_manager_source(
        connectors_pool=SimpleNamespace(transaction=transaction),
        connector=connector,
        account=account,
        source=source,
        sync_state={"cursor": "previous-page"},
        media_db=media_db,
        job_id="import",
        convert_bytes_to_text=convert,
        allowed_file_types=allowed,
        max_bytes=4,
    )
    assert [call.args[1] for call in connector.download_file.await_args_list] == downloads
    assert (result["processed"], result["failed"], result["cursor"]) == (2, 0, "next-page")
    assert (result["imported"], result["metadata_only"]) == (imported, 2 - imported)
    assert result["attachment_skips"] == skip_counts
    assert convert.await_count == imported
    bindings = [
        await svc.get_reference_item_binding(
            connectors_db, source_id=source["id"], provider="zotero", provider_item_key=entry.provider_item_key
        )
        for entry in items
    ]
    for binding in bindings[imported:]:
        assert binding["media_id"] is None
        assert binding["dedupe_match_reason"] == "metadata_only"
        assert "selected_attachment" not in binding["raw_reference_metadata"]
    if imported:
        convert.assert_awaited_once_with(b"1234", "exact.pdf", "application/pdf")
        assert bindings[0]["raw_reference_metadata"]["selected_attachment"]["attachment_key"] == "exact"
        assert media_db.get_media_by_id(bindings[0]["media_id"])["content"] == "Approved article"


@pytest.mark.asyncio
async def test_reference_pdf_attachment_uses_connector_conversion_and_retries_failed_page(
    connectors_db, media_db, monkeypatch
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.External_Sources.reference_manager_import import sync_reference_manager_source
    from tldw_Server_API.app.core.External_Sources.reference_manager_types import (
        NormalizedReferenceItem,
        ReferenceAttachmentCandidate,
    )
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
    from tldw_Server_API.app.services.connectors_worker import _convert_document_bytes_to_text

    account, source = await _create_account_and_source_for_provider(connectors_db, provider="zotero")
    attachment = ReferenceAttachmentCandidate(
        provider="zotero",
        provider_item_key="paper",
        attachment_key="pdf",
        mime_type="application/pdf",
        title="article.pdf",
    )
    item = NormalizedReferenceItem(
        provider="zotero", provider_item_key="paper", title="Article", attachments=[attachment]
    )
    connector = SimpleNamespace(
        list_collection_items=AsyncMock(return_value=([item], "next-page")),
        download_file=AsyncMock(return_value=b"PDF bytes"),
    )

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    convert = Mock(
        side_effect=[{"status": "Error", "content": "partial"}, {"status": "Success", "content": "Article text"}]
    )
    monkeypatch.setattr(pdf, "process_pdf", convert)
    args = {
        "connectors_pool": SimpleNamespace(transaction=transaction),
        "connector": connector,
        "account": account,
        "source": source,
        "sync_state": {"cursor": "old-page"},
        "media_db": media_db,
        "job_id": "17",
        "convert_bytes_to_text": _convert_document_bytes_to_text,
    }
    failed = await sync_reference_manager_source(**args)
    assert (failed["failed"], failed["processed"], failed["cursor"]) == (1, 0, "old-page")
    retried = await sync_reference_manager_source(**args)
    assert (retried["failed"], retried["imported"], retried["cursor"]) == (0, 1, "next-page")
    assert convert.call_count == 2


@pytest.mark.asyncio
async def test_reference_sync_reuses_legacy_unicode_metadata_then_its_provider_binding(
    connectors_db,
    media_db,
    monkeypatch,
):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.External_Sources import reference_manager_import as importer
    from tldw_Server_API.app.core.External_Sources.reference_manager_types import NormalizedReferenceItem

    account, source = await _create_account_and_source_for_provider(connectors_db, provider="zotero")
    media_id, _, _ = media_db.add_media_with_keywords(
        url="https://example.org/prior",
        title="original.pdf",
        media_type="document",
        content="Prior import",
        safe_metadata=json.dumps({"title": "ＡＩ：研究", "authors": "佐藤", "year": 2020}),
        keywords=[],
    )
    item = NormalizedReferenceItem(
        provider="zotero", provider_item_key="new-catalog-key", title="AI 研究", authors="佐藤", year="2020"
    )
    connector = SimpleNamespace(
        list_collection_items=AsyncMock(return_value=([item], None)),
        list_item_attachments=AsyncMock(return_value=[]),
    )

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    args = {
        "connectors_pool": SimpleNamespace(transaction=transaction),
        "connector": connector,
        "account": account,
        "source": source,
        "sync_state": None,
        "media_db": media_db,
        "job_id": "legacy",
        "convert_bytes_to_text": AsyncMock(),
    }
    first = await importer.sync_reference_manager_source(**args)
    binding = await svc.get_reference_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="zotero",
        provider_item_key=item.provider_item_key,
    )
    assert (first["failed"], first["duplicates"], first["imported"]) == (0, 1, 0)
    assert (binding["media_id"], binding["dedupe_match_reason"]) == (media_id, "metadata_fingerprint")

    def unexpected_lookup(*_args):
        pytest.fail("provider binding must win before DOI, download, hash or fingerprint work")

    monkeypatch.setattr(importer, "_find_doi_match", unexpected_lookup)
    monkeypatch.setattr(importer, "_load_item_attachments", unexpected_lookup)
    second = await importer.sync_reference_manager_source(**args)
    binding = await svc.get_reference_item_binding(
        connectors_db,
        source_id=source["id"],
        provider="zotero",
        provider_item_key=item.provider_item_key,
    )
    assert (second["failed"], second["duplicates"], second["imported"]) == (0, 1, 0)
    assert (binding["media_id"], binding["dedupe_match_reason"]) == (media_id, "same_provider_item")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_drive_import_versions_changed_native_export_with_same_modified_time(connectors_db, media_db, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core import External_Sources
    from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
    from tldw_Server_API.app.services import connectors_worker as worker

    _, source = await _create_account_and_source(connectors_db)
    # A native Google Doc has no md5Checksum.
    listing = [
        {
            "id": "doc",
            "name": "Report",
            "mimeType": "application/vnd.google-apps.document",
            "modifiedTime": "2026-03-17T12:30:00Z",
        }
    ]
    connector = SimpleNamespace(
        list_files=AsyncMock(return_value=(listing, None)),
        get_start_page_token=AsyncMock(return_value="cursor"),
        download_file=AsyncMock(side_effect=[b"First draft", b"Edited draft", b"Edited draft"]),
    )

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=SimpleNamespace(transaction=transaction)))
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", AsyncMock(return_value=[]))
    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _name: connector)
    monkeypatch.setattr(worker, "_create_connector_media_db", lambda _user_id: media_db)

    jm = Mock()
    processed = []
    for jid in (1, 2, 3):
        await svc.upsert_source_sync_state(connectors_db, source_id=source["id"], needs_full_rescan=True)
        await worker._process_import_job(
            jm, jid=jid, worker_id="worker", lease_id="lease", source_id=source["id"], user_id=11
        )
        processed.append(jm.complete_job.call_args.kwargs["result"]["processed"])

    assert processed == [1, 1, 0]
    media = media_db.get_media_by_url("drive://doc")
    latest = get_document_version(media_db, media["id"])
    assert (latest["content"], latest["version_number"]) == ("Edited draft", 2)
