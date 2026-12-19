"""Exercise actual retained upload admission with independent AuthNZ and Media stores."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException

from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.Ingestion_Media_Processing import input_sourcing, persistence
from tldw_Server_API.app.services import storage_quota_service
from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_MIB = 1024 * 1024
_DENIED = "Original file not stored: storage quota exceeded"


@pytest.fixture
async def sqlite_pool(tmp_path):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        yield pool
    finally:
        await pool.close()


@pytest.fixture
def ingest_case(request):
    """Select the isolated AuthNZ store before entering the async fixture."""
    return request.getfixturevalue(request.param)


@pytest.fixture
async def upload_case(ingest_case, tmp_path, monkeypatch, request):
    """Use real files, quota admission and MediaFiles with synthetic document processing."""
    media_type = getattr(request, "param", "pdf")
    suffix = {"audio": "mp3", "video": "mp4", "pdf": "pdf", "specialized": "dat"}[media_type]
    pool = ingest_case
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "files"))
    async def get_pool():
        return pool

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    ledger = ResourceDailyLedger(pool)
    await ledger.initialize()
    monkeypatch.setattr(persistence, "_media_ingestion_daily_ledger", ledger)
    uid = await new_quota_user(pool, used_mb=99)
    quota = storage_quota_service.StorageQuotaService(pool)
    await quota.set_user_quota(uid, 100)
    db = create_media_database(db_path=str(tmp_path / "media.db"), client_id=str(uid))
    ids = [
        db.add_media_with_keywords(
            title=f"Test {i}", content=f"Contents {i}", media_type=media_type, url=f"file:///{i}.{suffix}",
        )[0]
        for i in range(3)
    ]

    async def save(files, temp_dir, **kwargs):
        saved = []
        for index, size in files:
            source = Path(temp_dir) / f"{index}.{suffix}"
            source.write_bytes(b"x" * size)
            saved.append({"path": source, "original_filename": source.name})
        return saved, []

    async def process(*, item_input_ref, processing_source, **kwargs):
        return {
            "status": "Success", "db_id": ids[int(Path(processing_source).stem)], "media_type": "pdf",
            "input_ref": item_input_ref, "processing_source": processing_source,
        }

    async def process_batch(*, uploaded_file_paths: list[str], **kwargs) -> list[dict]:
        """Return the processed rows in upload order without invoking a transcoder."""
        return [
            {
                "status": "Success", "db_id": ids[index], "media_type": media_type,
                "input_ref": Path(source).name, "processing_source": source,
            }
            for index, source in enumerate(uploaded_file_paths)
        ]

    async def submit(*items, keep_original_file=True):
        response = await persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=SimpleNamespace(
                media_type=media_type, urls=[], keep_original_file=keep_original_file, perform_chunking=False,
                perform_analysis=False, generate_embeddings=False,
            ),
            files=list(items), db=db, current_user=SimpleNamespace(id=uid),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        )
        return json.loads(response.body)["results"]

    async def charged(*, unrelated_mb=99):
        info = await storage_quota_service.StorageQuotaService(pool).check_quota(uid, 0)
        return int((info[1]["legacy_usage_mb"] - unrelated_mb) * _MIB)

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", save)
    monkeypatch.setattr(persistence, "process_document_like_item", process)
    monkeypatch.setattr(persistence, "process_batch_media", process_batch)
    monkeypatch.setattr(persistence, "sync_media_add_results_to_collections", lambda *a, **kw: None)
    monkeypatch.setattr(storage_quota_service, "_quota_service", quota)
    try:
        yield SimpleNamespace(
            submit=submit, suffix=suffix, db=db, ids=ids, charged=charged, quota=quota, uid=uid, storage=Storage.get_storage_backend(),
        )
    finally:
        db.close_connection()
        Storage.reset_storage_backend()


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
@pytest.mark.parametrize("upload_case", ["pdf", "audio", "video"], indirect=True)
async def test_retained_batch_charges_active_originals_and_continues_after_denial(upload_case):
    case = upload_case
    first, rejected, last = await case.submit((0, 3 * _MIB // 4), (1, _MIB // 2), (2, _MIB // 4))
    assert first["original_file_stored"] and last["original_file_stored"]
    # Processing succeeded but the requested original was not retained.
    assert rejected["status"] == "Warning"
    assert rejected["original_file_stored"] is False
    assert _DENIED in rejected["warnings"]
    assert case.db.get_media_file(case.ids[1]) is None
    assert await case.charged() == _MIB
    assert sum(p.stat().st_size for p in case.storage.base_path.rglob(f"*.{case.suffix}")) == _MIB


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
async def test_retained_requests_serialize_and_replacements_charge_only_active_bytes(upload_case):
    case = upload_case
    size = 3 * _MIB // 4
    outcomes = await asyncio.gather(case.submit((0, size)), case.submit((1, size)))
    accepted = [i for i, result in enumerate(outcomes) if result[0].get("original_file_stored")]
    assert len(accepted) == 1
    assert await case.charged() == size
    for updated_size in (size, _MIB, 127, 127):
        result, = await case.submit((accepted[0], updated_size))
        assert result["original_file_stored"]
        assert await case.charged() == updated_size
    denied, = await case.submit((accepted[0], _MIB + 1))
    assert _DENIED in denied["warnings"]
    assert await case.charged() == 127


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
async def test_failed_original_storage_and_metadata_leave_only_the_previous_charge(upload_case, monkeypatch):
    case = upload_case
    await case.submit((0, 17))
    original = case.db.get_media_file(case.ids[0])

    async def failed_write(*args, **kwargs):
        raise OSError("write failed")

    def failed_insert(**kwargs):
        raise RuntimeError("insert failed")

    for owner, name, fault in (
        (case.storage, "store", failed_write),
        (case.db, "insert_media_file", failed_insert),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, fault)
            failed, = await case.submit((0, 31))
            assert failed["original_file_stored"] is False
        assert await case.charged() == 17
        assert case.db.get_media_file(case.ids[0]) == original
        assert [p.stat().st_size for p in case.storage.base_path.rglob("*.pdf")] == [17]

    insert = case.db.insert_media_file

    def lose_acknowledgement(**kwargs):
        insert(**kwargs)
        raise RuntimeError("metadata acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(case.db, "insert_media_file", lose_acknowledgement)
        recovered, = await case.submit((0, 31))
        assert recovered["original_file_stored"]
    assert await case.charged() == 31
    assert [p.stat().st_size for p in case.storage.base_path.rglob("*.pdf")] == [31]
    await case.submit((0, 31))
    assert await case.charged() == 31


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
async def test_recalculation_preserves_retained_original_once_and_refreshes_warm_readers(upload_case, tmp_path):
    case = upload_case
    observer = storage_quota_service.StorageQuotaService(case.quota.db_pool)
    await observer.check_quota(case.uid, 0)
    await case.submit((0, 101))
    _, info = await observer.check_quota(case.uid, 0)
    assert round(info["legacy_usage_mb"] * _MIB) == 99 * _MIB + 101
    symlink_root = tmp_path / "storage-link"
    symlink_root.symlink_to(case.storage.base_path, target_is_directory=True)
    for root in (tmp_path / "user-data", case.storage.base_path, symlink_root):
        case.quota.settings = SimpleNamespace(USER_DATA_BASE_PATH=root, CHROMADB_BASE_PATH="")
        report = await case.quota.calculate_user_storage(case.uid, update_database=True)
        assert report["total_bytes"] == 101
        assert await case.charged(unrelated_mb=0) == 101


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
async def test_unaccounted_original_reconciles_even_when_next_admission_is_denied(upload_case):
    """Model a crash between the Media commit and the AuthNZ commit."""
    case = upload_case
    key = await case.storage.store(str(case.uid), case.ids[0], "original.pdf", b"x" * _MIB)
    case.db.insert_media_file(case.ids[0], "original", key, file_size=_MIB)
    denied, = await case.submit((1, 1))
    assert _DENIED in denied["warnings"]
    assert await case.charged() == _MIB
    smaller, = await case.submit((0, 50))
    assert smaller["original_file_stored"]
    assert await case.charged() == 50


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
async def test_transient_upload_still_checks_total_before_processing(upload_case) -> None:
    """Without retention there is no later per-item storage admission."""
    with pytest.raises(HTTPException) as denied:
        await upload_case.submit((0, _MIB), (1, 1), keep_original_file=False)
    assert denied.value.status_code == 413


@pytest.mark.parametrize("ingest_case", ["sqlite_pool", "test_db_pool"], indirect=True)
@pytest.mark.parametrize("upload_case", ["specialized"], indirect=True)
async def test_retention_alone_does_not_exempt_a_specialized_upload_from_quota(upload_case) -> None:
    """An upload outside the per-file registration path still needs a storage check."""
    with pytest.raises(HTTPException) as denied:
        await upload_case.submit((0, _MIB), (1, 1))
    assert denied.value.status_code == 413
    assert upload_case.db.get_media_file(upload_case.ids[0]) is None
