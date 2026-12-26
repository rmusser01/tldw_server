"""Image ingestion stores originals without extracting or indexing text."""

import asyncio
import hashlib
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import get_usage_event_logger
from tldw_Server_API.app.api.v1.endpoints.media.add import router
from tldw_Server_API.app.api.v1.schemas.media_response_models import MediaItemProcessResult
from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.Image_Search.contracts import ImageLimits, ImageSearchError
from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence


def image_bytes(color="red", format="PNG"):
    """Produce independent small valid static originals."""
    output = BytesIO()
    Image.new("RGB", (2, 3), color).save(output, format=format)
    return output.getvalue()


class MemoryStorage:
    """Remote-style storage double that preserves the managed key contract."""

    def __init__(self):
        self.objects = {}
        self.fail_store = False
        self.fail_read = False

    async def store(self, *, user_id, media_id, filename, data, mime_type):
        if self.fail_store:
            raise OSError("private backend detail")
        key = f"{user_id}/media/{media_id}/{filename}"
        self.objects[key] = data
        return key

    async def exists(self, path):
        return path in self.objects

    async def retrieve_stream(self, path):
        if self.fail_read:
            raise OSError("private read detail")
        yield self.objects[path]

    async def delete(self, path):
        return self.objects.pop(path, None) is not None


@pytest.fixture
def upload_db(tmp_path):
    """Use the real transactional DAL to observe row and rollback behavior."""
    db = create_media_database(db_path=str(tmp_path / "media.db"), client_id="321")
    yield db
    db.close_connection()


@pytest.fixture
def storage():
    return MemoryStorage()


@pytest.fixture
def upload_client(upload_db, storage, monkeypatch):
    """Exercise the real media route/form parser with infrastructure injected."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/media")
    for dep in router.routes[0].dependencies:
        app.dependency_overrides[dep.dependency] = lambda: None
    app.dependency_overrides[get_media_db_for_user] = lambda: upload_db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=321)
    app.dependency_overrides[get_usage_event_logger] = lambda: SimpleNamespace(log_event=lambda *a, **k: None)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    from tldw_Server_API.app.services import storage_quota_service

    async def quota(*args, **kwargs):
        return True, {}

    async def register_media_original(user_id, media_db, *, media_id, file_size, **metadata):
        media_db.insert_media_file(
            media_id=media_id,
            file_type="original",
            file_size=file_size,
            replace_original=True,
            **metadata,
        )

    async def reconcile_media_originals(user_id, media_db):
        return None

    monkeypatch.setattr(
        storage_quota_service,
        "get_storage_quota_service",
        lambda: SimpleNamespace(
            check_quota=quota,
            register_media_original=register_media_original,
            reconcile_media_originals=reconcile_media_originals,
        ),
    )
    yield TestClient(app)


def upload(client, data=None, *, payload=None, mime="image/png"):
    form = {"media_type": "image", "keep_original_file": "true", "perform_analysis": "false"}
    if data:
        form.update(data)
    return client.post("/api/v1/media/add", data=form, files={"files": ("picture.png", payload or image_bytes(), mime)})


def test_storage_quota_refusal_prevents_image_publication(upload_client, upload_db, storage, monkeypatch):
    """A retained image must pass serialized quota accounting before it becomes readable."""
    from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
    from tldw_Server_API.app.services import storage_quota_service

    calls = []

    async def refuse(user_id: int, media_db, *, media_id: int, file_size: int, **metadata):
        calls.append((user_id, media_id, file_size))
        raise QuotaExceededError(1.0, 1.0)

    async def reconcile(user_id: int, media_db):
        return None

    monkeypatch.setattr(
        storage_quota_service,
        "get_storage_quota_service",
        lambda: SimpleNamespace(register_media_original=refuse, reconcile_media_originals=reconcile),
    )
    response = upload(upload_client)
    assert response.status_code == 413, response.text
    assert len(calls) == 1 and calls[0][0] == 321 and calls[0][2] == len(image_bytes())
    assert not storage.objects
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0


async def test_persist_original_image_enforces_serialized_storage_quota_sequential_and_concurrent(
    tmp_path, upload_db, storage, monkeypatch
):
    """Durable image uploads account bytes through StorageQuotaService.register_media_original."""
    import asyncio
    import sqlite3

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image
    from tldw_Server_API.app.core.Usage import quota_resolver
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

    async def _one_mb_limit(user_id: int, key: str, *, db_pool):
        return 1.0

    monkeypatch.setattr(quota_resolver, "uncached_user_quota", _one_mb_limit)

    auth_db_path = tmp_path / "auth_quota.db"
    pool = DatabasePool(
        settings=get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{auth_db_path}"})
    )
    await pool.initialize()
    try:
        payload_1 = image_bytes(color=(10, 20, 30))
        payload_2 = image_bytes(color=(40, 50, 60))
        # Set quota to allow exactly 1 image (~69 bytes) but not 2 (~138 bytes)
        used_for_one_slot = 1.0 - ((len(payload_1) + 10) / (1024 * 1024))
        with sqlite3.connect(str(auth_db_path)) as raw_conn:
            raw_conn.execute(
                "INSERT INTO users (id, uuid, username, email, password_hash, storage_quota_mb, storage_used_mb) "
                "VALUES (321, 'u321-uuid', 'u321', 'u321@example.com', 'hash', 1, ?)",
                (used_for_one_slot,),
            )
            raw_conn.commit()
        quota_service = StorageQuotaService(db_pool=pool)
        await quota_service.initialize()

        # Concurrent uploads of two distinct images: exactly one succeeds, the other gets QuotaExceededError
        limits = ImageLimits(
            max_bytes=1024 * 1024,
            max_pixels=1_000_000,
            mime_types=frozenset({"image/png"}),
        )
        outcomes = await asyncio.gather(
            persist_original_image(
                user_id="321", filename="a.png", data=payload_1, mime_type="image/png",
                media_db=upload_db, storage=storage, limits=limits, quota_service=quota_service,
            ),
            persist_original_image(
                user_id="321", filename="b.png", data=payload_2, mime_type="image/png",
                media_db=upload_db, storage=storage, limits=limits, quota_service=quota_service,
            ),
            return_exceptions=True,
        )
        successes = [o for o in outcomes if isinstance(o, tuple)]
        quota_errors = [o for o in outcomes if isinstance(o, QuotaExceededError)]
        assert len(successes) == 1
        assert len(quota_errors) == 1
        assert len(storage.objects) == 1
        # Sequential follow-up with a third distinct image also fails with QuotaExceededError
        with pytest.raises(QuotaExceededError):
            await persist_original_image(
                user_id="321", filename="c.png", data=image_bytes(color=(70, 80, 90)),
                mime_type="image/png", media_db=upload_db, storage=storage,
                limits=limits, quota_service=quota_service,
            )
        assert len(storage.objects) == 1
    finally:
        await pool.close()


def test_original_file_reference_is_an_explicit_integer_field():
    field = MediaItemProcessResult.model_fields["original_file_id"]
    assert field.annotation == int | None


@pytest.mark.parametrize(
    "settings,success",
    [({}, True), ({"max_image_bytes": 1}, False), ({"max_image_pixels": 1}, False), ({"max_image_bytes": True}, False)],
)
def test_upload_caps_apply_with_search_disabled_and_no_provider(
    upload_client, upload_db, storage, monkeypatch, settings, success
):
    import json

    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "false")
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", json.dumps(settings))
    response = upload(upload_client)
    item = response.json()["results"][0]
    assert (item["status"] == "Success") is success
    assert bool(storage.objects) is success
    assert bool(upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"]) is success


def test_upload_returns_owned_numeric_readable_original(upload_client, upload_db, storage, monkeypatch):
    from tldw_Server_API.tests.test_utils import create_test_media

    previous_media = create_test_media(upload_db, title="Previous document", content="Prior content")
    for filename in ("preview.png", "small.png"):
        upload_db.insert_media_file(previous_media, "thumbnail", f"321/media/{previous_media}/{filename}")

    def forbidden(*args, **kwargs):
        pytest.fail("Image ingestion reached an inference/search/indexing hook")

    for name in (
        "process_document_like_item",
        "process_batch_media",
        "persist_claims_if_applicable",
        "schedule_media_add_embeddings",
        "sync_media_add_results_to_collections",
        "resolve_chunking_options_and_plan",
    ):
        monkeypatch.setattr(persistence, name, forbidden)
    monkeypatch.setattr(upload_db, "_update_fts_media", forbidden)
    monkeypatch.setattr(upload_db, "create_document_version", forbidden)
    from tldw_Server_API.app.core.Monitoring import topic_monitoring_service

    monkeypatch.setattr(topic_monitoring_service, "get_topic_monitoring_service", forbidden)
    response = upload(upload_client, {"generate_embeddings": "true", "perform_claims_extraction": "true"})
    assert response.status_code == 200, response.text
    item = response.json()["results"][0]
    row = upload_db.get_media_file(item["db_id"], "original")
    assert item["original_file_id"] == row["id"] and type(item["original_file_id"]) is int
    assert item["original_file_id"] != item["db_id"]
    assert storage.objects[row["storage_path"]] == image_bytes()
    assert row["checksum"] == hashlib.sha256(image_bytes()).hexdigest()
    media = upload_db.get_media_by_id(item["db_id"])
    assert (media["type"], media["content"], media["owner_user_id"]) == ("image", "", 321)
    assert upload_db.execute_query("SELECT count(*) AS n FROM DocumentVersions").fetchone()["n"] == 0


@pytest.mark.parametrize(
    "data", [{"keep_original_file": "false"}, {"perform_analysis": "true"}, {"urls": "https://example.com/image.png"}]
)
def test_incompatible_image_forms_do_not_persist(upload_client, upload_db, storage, data):
    response = upload(upload_client, data)
    assert response.status_code in (400, 422), response.text
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0
    assert not storage.objects


@pytest.mark.parametrize("missing", ["keep_original_file", "perform_analysis"])
def test_missing_required_image_form_values_are_rejected(upload_client, missing):
    form = {"media_type": "image", "keep_original_file": "true", "perform_analysis": "false"}
    form.pop(missing)
    response = upload_client.post(
        "/api/v1/media/add", data=form, files={"files": ("image.png", image_bytes(), "image/png")}
    )
    assert response.status_code in (400, 422), response.text


def test_url_only_image_input_is_rejected(upload_client):
    response = upload_client.post(
        "/api/v1/media/add",
        data={
            "media_type": "image",
            "keep_original_file": "true",
            "perform_analysis": "false",
            "urls": "https://example.com/image.png",
        },
    )
    assert response.status_code in (400, 422), response.text


@pytest.mark.parametrize(
    "payload,mime",
    [
        (b"corrupt", "image/png"),
        (image_bytes(), "image/jpeg"),
        (image_bytes(format="GIF"), "image/gif"),
        (image_bytes() + b"x" * (3 * 1024 * 1024), "image/png"),
    ],
    ids=["corrupt", "mime-mismatch", "gif", "byte-limit"],
)
def test_invalid_images_leave_no_records(upload_client, upload_db, storage, payload, mime):
    response = upload(upload_client, payload=payload, mime=mime)
    assert response.status_code == 207, response.text
    assert not response.json()["results"][0].get("original_file_id")
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0
    assert not storage.objects


def test_image_application_staging_stops_at_the_configured_cap(upload_client, monkeypatch):
    from starlette.datastructures import UploadFile

    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"max_image_bytes": 100}')
    original_read = UploadFile.read
    oversized_read_sizes = []

    async def read(file, size=-1):
        if file.filename == "oversize.png":
            oversized_read_sizes.append(size)
        return await original_read(file, size)

    monkeypatch.setattr(UploadFile, "read", read)
    response = upload_client.post(
        "/api/v1/media/add",
        data={"media_type": "image", "keep_original_file": "true", "perform_analysis": "false"},
        files=[
            ("files", ("oversize.png", image_bytes() + bytes(200), "image/png")),
            ("files", ("picture.png", image_bytes(), "image/png")),
        ],
    )

    assert response.status_code == 207
    assert [item["status"] for item in response.json()["results"]] == ["Error", "Success"]
    assert oversized_read_sizes == [101]


@pytest.mark.parametrize("failure", ["store", "read", "db"])
def test_partial_failure_compensates_new_resources(upload_client, upload_db, storage, monkeypatch, failure):
    if failure == "db":
        monkeypatch.setattr(
            upload_db, "insert_media_file", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("private db detail"))
        )
    else:
        setattr(storage, f"fail_{failure}", True)
    response = upload(upload_client)
    assert response.status_code == 207, response.text
    assert not response.json()["results"][0].get("original_file_id")
    assert "private" not in response.text
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0
    assert not storage.objects


def test_deduplicated_original_is_preserved(upload_client, upload_db, storage):
    first = upload(upload_client).json()["results"][0]
    before = dict(storage.objects)
    second = upload(upload_client).json()["results"][0]
    assert second["original_file_id"] == first["original_file_id"]
    assert storage.objects == before


def test_original_is_deduplicated_after_a_text_edit(upload_client, upload_db):
    first = upload(upload_client).json()["results"][0]
    upload_db.apply_media_item_update(media_id=first["db_id"], fields={"content": "Zebra description"})

    replay = upload(upload_client).json()["results"][0]
    assert replay["original_file_id"] == first["original_file_id"]


def test_different_originals_do_not_collapse_on_empty_content(upload_client):
    red = upload(upload_client).json()["results"][0]
    blue = upload(upload_client, payload=image_bytes("blue")).json()["results"][0]
    assert red["db_id"] != blue["db_id"]


@pytest.mark.parametrize("format,mime", [("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_upload_preserves_jpeg_and_webp_original_bytes(upload_client, upload_db, storage, format, mime):
    data = image_bytes(format=format)
    response = upload(upload_client, payload=data, mime=mime)
    assert response.status_code == 200, response.text
    item = response.json()["results"][0]
    row = upload_db.get_media_file(item["db_id"], "original")
    assert (row["mime_type"], row["file_size"], storage.objects[row["storage_path"]]) == (mime, len(data), data)


@pytest.mark.parametrize("kind", ["animated", "pixel-limit"])
def test_nonstatic_or_oversized_decoded_images_do_not_persist(upload_client, upload_db, storage, kind):
    buffer = BytesIO()
    if kind == "animated":
        Image.new("RGB", (2, 3), "red").save(
            buffer, format="PNG", save_all=True, append_images=[Image.new("RGB", (2, 3), "blue")]
        )
    else:
        Image.new("RGB", (4001, 4000), "red").save(buffer, format="PNG")
    response = upload(upload_client, payload=buffer.getvalue())
    assert response.status_code == 207, response.text
    assert not response.json()["results"][0].get("original_file_id")
    assert not storage.objects
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0


def test_failed_deduplicated_read_preserves_existing_original(upload_client, storage):
    first = upload(upload_client).json()["results"][0]
    assert first.get("original_file_id")
    before = dict(storage.objects)
    storage.fail_read = True
    failed = upload(upload_client).json()["results"][0]
    assert failed["status"] == "Error" and not failed.get("original_file_id")
    assert storage.objects == before


@pytest.mark.asyncio
async def test_helper_deduplication_is_owned(upload_db, storage):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    limits = ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"}))
    ids = []
    for user in ("321", "999"):
        ids.append(
            await persist_original_image(
                user_id=user,
                filename="source.png",
                data=image_bytes(),
                mime_type="image/png",
                media_db=upload_db,
                storage=storage,
                limits=limits,
            )
        )
    assert ids[0][0] != ids[1][0]


@pytest.mark.asyncio
async def test_helper_rejects_trashed_duplicate(upload_db, storage):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    kwargs = {
        "user_id": "321",
        "filename": "source.png",
        "data": image_bytes(),
        "mime_type": "image/png",
        "media_db": upload_db,
        "storage": storage,
        "limits": ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
    }
    media_id, _ = await persist_original_image(**kwargs)
    upload_db.mark_as_trash(media_id)
    before = dict(storage.objects)
    with pytest.raises(ImageSearchError):
        await persist_original_image(**kwargs)
    assert storage.objects == before


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["store", "registration"])
async def test_cancelled_upload_settles_storage_and_compensates(upload_db, storage, monkeypatch, stage):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    reached, release = asyncio.Event(), asyncio.Event()
    original_store = storage.store
    original_stream = storage.retrieve_stream

    async def delayed_store(**kwargs):
        path = await original_store(**kwargs)
        if stage == "store":
            reached.set()
            await release.wait()
        return path

    async def delayed_stream(path):
        if stage == "registration":
            reached.set()
            await release.wait()
        async for chunk in original_stream(path):
            yield chunk

    monkeypatch.setattr(storage, "store", delayed_store)
    monkeypatch.setattr(storage, "retrieve_stream", delayed_stream)
    task = asyncio.create_task(
        persist_original_image(
            user_id="321",
            filename="source.png",
            data=image_bytes(),
            mime_type="image/png",
            media_db=upload_db,
            storage=storage,
            limits=ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
        )
    )
    await asyncio.wait_for(reached.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not storage.objects
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0
    assert upload_db.execute_query("SELECT count(*) AS n FROM MediaFiles WHERE deleted = 0").fetchone()["n"] == 0


@pytest.mark.asyncio
async def test_pending_deduplicated_upload_does_not_delete_creators_blob(upload_db, storage):
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    media_id, _, _ = MediaRepository(upload_db).add_media_with_keywords(
        url="local://image/creator",
        title="pending",
        media_type="image",
        content="",
        source_hash=hashlib.sha256(image_bytes()).hexdigest(),
        owner_user_id=321,
        chunks=[],
    )
    key = await storage.store(
        user_id="321", media_id=media_id, filename="creators.png", data=image_bytes(), mime_type="image/png"
    )
    with pytest.raises(ImageSearchError):
        await persist_original_image(
            user_id="321",
            filename="retry.png",
            data=image_bytes(),
            mime_type="image/png",
            media_db=upload_db,
            storage=storage,
            limits=ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
        )
    assert storage.objects[key] == image_bytes()
    assert upload_db.get_media_by_id(media_id) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["store", "cleanup"])
async def test_repeated_cancellation_owns_settlement_and_cleanup(upload_db, storage, monkeypatch, stage):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    stored, release_store = asyncio.Event(), asyncio.Event()
    deleting, release_delete = asyncio.Event(), asyncio.Event()
    original_store, original_delete = storage.store, storage.delete

    async def delayed_store(**kwargs):
        path = await original_store(**kwargs)
        stored.set()
        await release_store.wait()
        return path

    async def delayed_delete(path):
        deleting.set()
        await release_delete.wait()
        return await original_delete(path)

    monkeypatch.setattr(storage, "store", delayed_store)
    monkeypatch.setattr(storage, "delete", delayed_delete)
    task = asyncio.create_task(
        persist_original_image(
            user_id="321",
            filename="source.png",
            data=image_bytes(),
            mime_type="image/png",
            media_db=upload_db,
            storage=storage,
            limits=ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
        )
    )
    await asyncio.wait_for(stored.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    if stage == "cleanup":
        release_store.set()
        await asyncio.wait_for(deleting.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    try:
        assert not task.done(), "Repeated cancellation must not abandon owned work"
    finally:
        release_store.set()
        release_delete.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Let a broken implementation's detached task finish before closing its DB.
        await asyncio.sleep(0.01)
    assert not storage.objects
    assert upload_db.execute_query("SELECT count(*) AS n FROM Media WHERE deleted = 0").fetchone()["n"] == 0
    assert upload_db.execute_query("SELECT count(*) AS n FROM MediaFiles WHERE deleted = 0").fetchone()["n"] == 0


@pytest.mark.asyncio
async def test_readback_pending_original_is_not_published_to_duplicates(upload_db, storage, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    reached, release = asyncio.Event(), asyncio.Event()
    original_stream = storage.retrieve_stream
    reads = 0

    async def delayed_first_read(path):
        nonlocal reads
        reads += 1
        if reads == 1:
            reached.set()
            await release.wait()
        async for chunk in original_stream(path):
            yield chunk

    monkeypatch.setattr(storage, "retrieve_stream", delayed_first_read)
    kwargs = {
        "user_id": "321",
        "filename": "source.png",
        "data": image_bytes(),
        "mime_type": "image/png",
        "media_db": upload_db,
        "storage": storage,
        "limits": ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
    }
    creator = asyncio.create_task(persist_original_image(**kwargs))
    await asyncio.wait_for(reached.wait(), 2)
    try:
        with pytest.raises(ImageSearchError, match="Original image unavailable"):
            await persist_original_image(**kwargs)
        assert storage.objects, "Pending duplicate must preserve creator resources"
    finally:
        creator.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await creator
    assert not storage.objects


@pytest.mark.asyncio
async def test_cancellation_after_publication_preserves_adoptable_original(upload_db, storage, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    original_get = upload_db.get_media_file
    caller = None
    cancelled = False
    published_row = None

    def cancel_after_registration(*args, **kwargs):
        nonlocal cancelled, published_row
        row = original_get(*args, **kwargs)
        if row is not None and not cancelled:
            cancelled = True
            published_row = dict(row)
            caller.cancel()
        return row

    monkeypatch.setattr(upload_db, "get_media_file", cancel_after_registration)
    kwargs = {
        "user_id": "321",
        "filename": "source.png",
        "data": image_bytes(),
        "mime_type": "image/png",
        "media_db": upload_db,
        "storage": storage,
        "limits": ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
    }
    caller = asyncio.create_task(persist_original_image(**kwargs))
    with pytest.raises(asyncio.CancelledError):
        await caller
    monkeypatch.setattr(upload_db, "get_media_file", original_get)
    assert storage.objects.get(published_row["storage_path"]) == image_bytes()
    media_id, file_id = await persist_original_image(**kwargs)
    row = upload_db.get_media_file(media_id, "original")
    assert file_id == published_row["id"]
    assert row["id"] == file_id and storage.objects[row["storage_path"]] == image_bytes()


@pytest.mark.asyncio
async def test_storage_observability_omits_image_paths_and_exception_details(tmp_path, monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
    from tldw_Server_API.app.core.Storage.storage_interface import StorageError

    storage = FileSystemStorage(tmp_path)
    messages = []
    sink = logger.add(lambda message: messages.append(message.record["message"]))
    try:
        path = await storage.store("321", 987654, "private-source.png", image_bytes())
        await storage.get_size(path)
        await storage.compute_checksum(path)
        async for _ in storage.retrieve_stream(path):
            pass
        await storage.delete(path)

        async def fail(*args, **kwargs):
            raise OSError("SECRET backend detail")

        monkeypatch.setattr("aiofiles.os.makedirs", fail)
        with pytest.raises(StorageError):
            await storage.store("321", 987654, "private-source.png", image_bytes())
    finally:
        logger.remove(sink)
    logs = " ".join(messages)
    assert "private-source" not in logs and "987654" not in logs and "SECRET" not in logs


def test_image_restore_and_sync_refresh_leave_text_index_empty(upload_client, upload_db):
    image = upload(upload_client).json()["results"][0]
    media_id = image["db_id"]
    media = upload_db.get_media_by_id(media_id)
    assert upload_db.mark_as_trash(media_id)
    assert upload_db.restore_from_trash(media_id)
    with upload_db.transaction() as conn:
        upload_db.sync_refresh_fts_for_entity(
            conn, entity="Media", entity_uuid=media["uuid"], operation="update", payload={"title": "picture.png"}
        )
    matches = upload_db.execute_query("SELECT rowid FROM media_fts WHERE media_fts MATCH ?", ("picture",)).fetchall()
    assert matches == []


def test_uploaded_image_first_content_edit_creates_searchable_text(upload_client, upload_db):
    media_id = upload(upload_client).json()["results"][0]["db_id"]
    upload_db.apply_media_item_update(media_id=media_id, fields={"content": "Zebra description"})
    matches = upload_db.execute_query("SELECT rowid FROM media_fts WHERE media_fts MATCH ?", ("Zebra",)).fetchall()
    assert [row["rowid"] for row in matches] == [media_id]


def test_document_content_still_has_text_index(upload_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
    from tldw_Server_API.app.core.Monitoring import topic_monitoring_service

    monkeypatch.setattr(
        topic_monitoring_service,
        "get_topic_monitoring_service",
        lambda: SimpleNamespace(schedule_evaluate_and_alert=lambda **kwargs: None),
    )

    media_id, _, _ = MediaRepository(upload_db).add_media_with_keywords(
        title="Document", media_type="document", content="Zebra research"
    )
    matches = upload_db.execute_query("SELECT rowid FROM media_fts WHERE media_fts MATCH ?", ("Zebra",)).fetchall()
    assert [row["rowid"] for row in matches] == [media_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["store", "read", "db"])
async def test_failed_postgres_upload_retires_only_its_new_image(pg_restricted_backend, storage, monkeypatch, failure):
    """PostgreSQL cleanup must respect row visibility and preserve earlier originals."""
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Ingestion_Media_Processing.image_upload import persist_original_image

    with scoped_context(user_id=321, org_ids=[], team_ids=[], is_admin=False):
        db = create_media_database(db_path=":memory:", client_id="321", backend=pg_restricted_backend)
        try:
            async def save(color):
                return await persist_original_image(
                    user_id="321",
                    filename="source.png",
                    data=image_bytes(color),
                    mime_type="image/png",
                    media_db=db,
                    storage=storage,
                    limits=ImageLimits(3 * 1024 * 1024, 16_000_000, frozenset({"image/png"})),
                )

            original = await save("red")
            before = dict(storage.objects)
            with monkeypatch.context() as failing:
                if failure == "db":
                    def refuse(*args, **kwargs):
                        raise RuntimeError("registration failed")

                    failing.setattr(db, "insert_media_file", refuse)
                else:
                    failing.setattr(storage, f"fail_{failure}", True)
                with pytest.raises(ImageSearchError, match="storage unavailable"):
                    await save("blue")
            assert storage.objects == before
            assert await save("red") == original
            # A stranded row would make this retry look like an unfinished duplicate.
            assert (await save("blue"))[0] != original[0]
        finally:
            db.close_connection()


def test_failed_upload_cleanup_requires_both_creator_url_and_owner(upload_db):
    """A different upload or owner cannot compensate a pending original."""
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository

    repo = MediaRepository(upload_db)
    url = "local://image/creator"
    media_id, _, _ = repo.add_media_with_keywords(
        url=url,
        title="pending",
        media_type="image",
        content="",
        source_hash=hashlib.sha256(image_bytes()).hexdigest(),
        owner_user_id=321,
        chunks=[],
    )
    for candidate, owner in ((url, 999), ("local://image/other", 321)):
        repo.compensate_original_image_creation(media_id=media_id, creation_url=candidate, owner_user_id=owner)
        assert upload_db.get_media_by_id(media_id) is not None
    repo.compensate_original_image_creation(media_id=media_id, creation_url=url, owner_user_id=321)
    assert upload_db.get_media_by_id(media_id) is None


def test_upload_accepts_storage_iterator_without_optional_aclose(upload_client, storage, monkeypatch):
    """StorageBackend promises an async iterator, including ones without a resource handle."""
    class Chunks:
        def __init__(self, data: bytes) -> None:
            self.parts = iter((data[:8], data[8:]))

        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            part = next(self.parts, None)
            if part is None:
                raise StopAsyncIteration
            return part

    monkeypatch.setattr(storage, "retrieve_stream", lambda path: Chunks(storage.objects[path]))
    result = upload(upload_client).json()["results"][0]
    assert result["status"] == "Success"
    assert list(storage.objects.values()) == [image_bytes()]
