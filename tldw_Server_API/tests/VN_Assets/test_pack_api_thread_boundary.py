"""Exercise real VN pack SQLite operations while another ASGI request completes."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from anyio.to_thread import current_default_thread_limiter
from fastapi import FastAPI
from PIL import Image

from tldw_Server_API.app.api.v1.endpoints import vn_assets
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import VNAssetPackCreate, VNAssetSlotCreate
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService

pytestmark = pytest.mark.integration


@pytest.fixture
def owner_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[CharactersRAGDB]:
    """Keep an independent connection open to verify persisted changes after each request."""
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    db = CharactersRAGDB(str(tmp_path / "vn.db"), client_id="vn-pack-api")
    try:
        assert db.backend_type.value == "sqlite"
        yield db
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "held_method", "status"),
    [
        ("create", "create_pack", 201),
        ("manifest", "list_items", 200),
        ("readiness", "list_slots", 200),
        ("prompt", "get_character", 200),
        ("review", "update_item_review", 200),
        ("bulk", "bulk_update_item_review", 200),
        ("upload", "update_item_storage", 201),
        ("cancelled_upload", "update_item_storage", 201),
        ("cancel_before_upload", "claim_idempotency_record", 201),
        ("cleanup", "list_items", 200),
        ("export", "create_portability_job", 202),
        ("preview", "create_import_preview", 202),
        ("foreign", "get_pack", 404),
    ],
)
async def test_pack_request_releases_sqlite_and_allows_concurrent_asgi_requests(
    owner_db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    held_method: str,
    status: int,
) -> None:
    """A slow pack read/write must neither block the loop nor leak its worker connection."""
    monkeypatch.setenv("VN_PACK_IMPORT_PREVIEW_STAGING_ROOT", str(tmp_path))
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: tmp_path))
    jobs = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    assert jobs.db_path == tmp_path / "jobs.db"
    service = VNAssetPackService(owner_db, owner_user_id=42, jobs_manager=jobs)
    character = owner_db.add_character_card({"name": "Mira"})
    pack = service.create_pack(VNAssetPackCreate(title="Archive", primary_character_id=character))
    slot = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="mira"))
    item = service.repo.create_item(pack_id=pack.id, slot_id=slot.id, generated_file_id=21, mime_type="image/png")
    owner = owner_db.get_connection()
    image = tmp_path / "mira.png"
    Image.new("RGB", (1, 1)).save(image)
    loop = asyncio.get_running_loop()
    app = FastAPI()
    app.include_router(vn_assets.router)

    @app.get("/ping")
    async def ping() -> str:
        return "alive"

    async def load_files(ids: list[int]) -> list[dict[str, Any]]:
        assert asyncio.get_running_loop() is loop
        return [
            {
                "id": 21,
                "user_id": 42,
                "storage_path": image.name,
                "mime_type": "image/png",
                "source_feature": "vn_assets",
                "source_ref": f"vn_asset_item:{item['id']}",
                "is_deleted": False,
            }
        ]

    async def upload(**kwargs: Any) -> dict[str, Any]:
        assert asyncio.get_running_loop() is loop
        return {"id": 22, "storage_path": "upload.png", "mime_type": "image/png"}

    monkeypatch.setattr(generated_file_helpers, "save_and_register_vn_asset_image", upload)
    app.dependency_overrides[vn_assets.get_request_user] = lambda: vn_assets.User(
        id=43 if operation == "foreign" else 42,
        username="reader",
    )
    app.dependency_overrides[vn_assets.get_chacha_db_for_user] = lambda: owner_db
    app.dependency_overrides[vn_assets._job_manager] = lambda: jobs
    app.dependency_overrides[vn_assets._runtime_file_records_loader] = lambda: load_files
    app.dependency_overrides[vn_assets._generated_files_repo] = lambda: None
    app.dependency_overrides[vn_assets._storage_service] = lambda: SimpleNamespace(unregister_generated_file=None)
    base = f"/vn-assets/packs/{pack.id}"
    key = {"idempotency_key": "one-action"}
    requests = {
        "create": ("POST", "/vn-assets/packs", {"json": {"title": "New", "primary_character_id": character}}),
        "manifest": ("GET", f"{base}/manifest", {}),
        "readiness": ("GET", f"{base}/readiness", {}),
        "prompt": ("POST", f"{base}/prompt-preview", {"json": {"slot_id": slot.id}}),
        "review": ("PATCH", f"{base}/items/{item['id']}/review", {"json": {"review_status": "approved"}}),
        "bulk": (
            "POST",
            f"{base}/items/bulk-review",
            {"json": {"review_status": "approved", "item_ids": [item["id"]]}},
        ),
        "upload": (
            "POST",
            f"{base}/items/upload",
            {
                "data": {**key, "slot_id": str(slot.id)},
                "files": {"file": ("asset.png", image.read_bytes(), "image/png")},
            },
        ),
        "cleanup": ("POST", f"{base}/cleanup", {"json": {**key, "dry_run": False}}),
        "export": ("POST", f"{base}/export", {"json": key}),
        "preview": (
            "POST",
            "/vn-assets/import/previews",
            {
                "data": key,
                "files": {"archive": ("test.tldw-vnpack", b"preview", "application/zip")},
            },
        ),
        "foreign": ("GET", f"{base}/manifest", {}),
    }
    cancel_upload = operation in {"cancelled_upload", "cancel_before_upload"}
    method, url, kwargs = requests["upload" if cancel_upload else operation]
    started = asyncio.Event()
    release = threading.Event()
    observed: set[sqlite3.Connection] = set()
    original = getattr(VNAssetPacksRepository, held_method)
    connect = owner_db.get_connection

    def track_connection() -> sqlite3.Connection:
        connection = connect()
        observed.add(connection)
        return connection

    def hold(repo: VNAssetPacksRepository, *args: Any, **options: Any) -> Any:
        loop.call_soon_threadsafe(started.set)
        if repo.db.get_connection() is not owner:
            assert release.wait(5), "the second request stalled"
        return original(repo, *args, **options)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        with monkeypatch.context() as spy:
            spy.setattr(owner_db, "get_connection", track_connection)
            spy.setattr(VNAssetPacksRepository, held_method, hold)
            task = asyncio.create_task(client.request(method, url, **kwargs))
            try:
                await asyncio.wait_for(started.wait(), 5)
                assert (await client.get("/ping")).json() == "alive"
                assert not task.done()
                if cancel_upload:
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
            finally:
                release.set()
                if cancel_upload:
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    response = await task
            if cancel_upload:
                if operation == "cancel_before_upload":
                    assert len((await client.get(f"{base}/items")).json()) == 1
                response = await client.request(method, url, **kwargs)
            assert response.status_code == status, response.text
            if operation in {"upload", "cleanup", "export", "preview"}:
                replay = await client.request(method, url, **kwargs)
                assert (replay.status_code, replay.json()) == (status, response.json())
    assert observed and owner not in observed
    for connection in observed:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
    assert owner_db.get_connection() is owner and not owner.in_transaction
    if operation == "create":
        assert service.get_pack(response.json()["id"]).title == "New"
    elif operation in {"review", "bulk"}:
        assert service.get_item_for_pack(pack.id, item["id"]).review_status == "approved"
    elif operation == "upload" or cancel_upload:
        assert [row.generated_file_id for row in service.list_items(pack.id)].count(22) == 1


def test_direct_pack_call_leaves_an_existing_transaction_to_its_caller(owner_db: CharactersRAGDB) -> None:
    """A caller that already owned this thread's connection must still own it on return."""
    service = VNAssetPackService(owner_db, owner_user_id=42)
    character = owner_db.add_character_card({"name": "Mira"})
    with owner_db.transaction() as connection:
        pack = vn_assets.create_pack(
            request=VNAssetPackCreate(title="Transaction", primary_character_id=character),
            service=service,
        )
        assert connection.in_transaction
        assert service.get_pack(pack.id).title == "Transaction"


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback", [False, True])
async def test_cancelled_review_drains_the_pending_write(
    owner_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    rollback: bool,
) -> None:
    """Cancellation cannot outlive the review transaction or leave its connection open."""
    service = VNAssetPackService(owner_db, owner_user_id=42)
    character = owner_db.add_character_card({"name": "Mira"})
    pack = service.create_pack(VNAssetPackCreate(title="Archive", primary_character_id=character))
    slot = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="pose"))
    item = service.repo.create_item(pack_id=pack.id, slot_id=slot.id)
    owner = owner_db.get_connection()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    observed: list[sqlite3.Connection] = []
    update = service.repo.update_item_review

    def held_update(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        with owner_db.transaction() as connection:
            changed = update(*args, **kwargs)
            observed.append(connection)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            if rollback:
                raise OSError("review write failed")
            return changed

    monkeypatch.setattr(service.repo, "update_item_review", held_update)
    request = vn_assets.VNAssetReviewRequest(review_status="rejected")
    task = asyncio.create_task(vn_assets.review_item(pack.id, item["id"], request, service))
    try:
        await asyncio.wait_for(started.wait(), 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert owner is owner_db.get_connection() and not owner.in_transaction
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        observed[0].execute("SELECT 1")
    assert service.get_item_for_pack(pack.id, item["id"]).review_status == ("draft" if rollback else "rejected")


@pytest.mark.asyncio
async def test_cancelled_queued_pack_mutation_never_runs(owner_db: CharactersRAGDB) -> None:
    """A blocked read occupies the sole worker permit until its connection closes."""
    service = VNAssetPackService(owner_db, owner_user_id=42)
    character = owner_db.add_character_card({"name": "Mira"})
    request = VNAssetPackCreate(title="Queued", primary_character_id=character)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    limiter = current_default_thread_limiter()
    previous = limiter.total_tokens

    def held_read() -> list[dict[str, Any]]:
        rows = service.repo.list_packs(owner_user_id=42)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return rows

    limiter.total_tokens = 1
    read = asyncio.create_task(service.repo.run_pack_operation(held_read))
    write = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        write = asyncio.create_task(service.repo.run_pack_operation(service.create_pack, request))
        await asyncio.sleep(0)
        assert limiter.statistics().tasks_waiting == 1
        write.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(write, 1)
    finally:
        release.set()
        limiter.total_tokens = previous
        if write is not None:
            await asyncio.gather(write, return_exceptions=True)
        await read
    assert service.list_packs() == []


@pytest.mark.asyncio
async def test_cancelled_preview_waiting_for_worker_removes_unclaimed_archive(
    owner_db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not strand staged upload bytes when cancelled before queue admission."""
    monkeypatch.setenv("VN_PACK_IMPORT_PREVIEW_STAGING_ROOT", str(tmp_path))
    jobs = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    assert jobs.db_path == tmp_path / "jobs.db"
    service = VNAssetPackService(owner_db, owner_user_id=42, jobs_manager=jobs)
    limiter = current_default_thread_limiter()
    previous = limiter.total_tokens
    staged = asyncio.Event()
    digest = vn_assets._file_sha256
    holder = object()

    async def occupy_worker(path: Path) -> str:
        checksum = await digest(path)
        await limiter.acquire_on_behalf_of(holder)
        staged.set()
        return checksum

    monkeypatch.setattr(vn_assets, "_file_sha256", occupy_worker)
    limiter.total_tokens = 1
    with BytesIO(b"staged") as stream:
        task = asyncio.create_task(
            vn_assets.start_pack_import_preview(
                archive=vn_assets.UploadFile(file=stream, filename="test.tldw-vnpack"),
                idempotency_key="cancel-preview",
                request_id=None,
                service=service,
                current_user=vn_assets.User(id=42, username="reader"),
                jobs_manager=jobs,
            )
        )
        try:
            await asyncio.wait_for(staged.wait(), 5)
            assert limiter.statistics().tasks_waiting == 1
            assert list((tmp_path / "42").glob("*.tldw-vnpack"))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        finally:
            if staged.is_set():
                limiter.release_on_behalf_of(holder)
            limiter.total_tokens = previous
            await asyncio.gather(task, return_exceptions=True)
    assert not list((tmp_path / "42").glob("*.tldw-vnpack"))
    assert jobs.list_jobs(domain="vn_assets") == []
