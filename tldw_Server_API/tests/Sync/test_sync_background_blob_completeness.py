"""Background status counts resolvable attachment references, including shared blobs."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.models import SyncBlobObjectCreate
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _client_for_service
from tldw_Server_API.tests.Sync.test_sync_v2_store import _attachment, _dataset, _device

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SyncV2Store]:
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        db = SyncDatabase(backend=DatabaseBackendFactory.create_backend(config))
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        sync = SyncV2Store(db)
        sync.upsert_device(_device())
        sync.enroll_dataset(_dataset())
        yield sync
    finally:
        db.backend.get_pool().close_all()


def _reference(store: SyncV2Store, key: str, digest: str) -> None:
    store.store_attachment(_attachment(attachment_id=key, object_id=key, payload_hash="sha256:" + digest * 64))


def _blob(store: SyncV2Store, key: str, digest: str, *, dataset: str = "dataset-1") -> None:
    store.complete_blob_upload(
        SyncBlobObjectCreate(
            blob_id=f"{dataset}-{digest}",
            dataset_id=dataset,
            owner_user_id="user-1",
            attachment_id=key,
            payload_hash="sha256:" + digest * 64,
            content_type="application/octet-stream",
            size_bytes=512,
            storage_backend="local_fs",
            storage_key=f"blobs/{dataset}/{digest}.blob",
        )
    )


def _summary(store: SyncV2Store) -> dict[str, int]:
    (result,) = store.summarize_background_domains("dataset-1", "device-1", domains=["attachment.ref"])
    completeness: dict[str, int] = result.blob_completeness
    return completeness


def test_background_status_counts_shared_blob_once_per_reference(store: SyncV2Store) -> None:
    _reference(store, "first", "a")
    _reference(store, "second", "a")
    _blob(store, "first", "a")
    service = SyncV2Service(store=store, adapters=SyncAdapterRegistry())
    with _client_for_service(service) as client:
        response = client.get(
            "/api/v1/sync/background-status", params={"dataset_id": "dataset-1", "device_id": "device-1"}
        )
    assert response.status_code == 200
    assert response.json()["restore_completeness"] == "metadata_ready"
    status = next(item for item in response.json()["domains"] if item["domain"] == "attachment.ref")
    assert status["blob_completeness"] == {"required_blob_count": 2, "available_blob_count": 2, "missing_blob_count": 0}


def test_background_status_ignores_orphans_and_counts_each_match_once(store: SyncV2Store) -> None:
    _blob(store, "orphan", "f")
    assert _summary(store) == {}
    refs = {"direct": "1", "both": "b", "absent": "c", "deleted": "d", "shared": "b"}
    for key, digest in refs.items():
        _reference(store, key, digest)
    _blob(store, "direct", "a")
    _blob(store, "both", "b")
    _blob(store, "both", "2")
    _blob(store, "deleted", "d")
    with store.db.backend.transaction() as conn:
        store.db.fence_blob_object_deleting("dataset-1", "dataset-1-d", connection=conn)
        store.db.finalize_blob_object_deleted("dataset-1", "dataset-1-d", connection=conn)
    store.enroll_dataset(_dataset(dataset_id="dataset-2"))
    _blob(store, "absent", "c", dataset="dataset-2")
    resolved = {key for key in refs if store.get_blob_object("dataset-1", attachment_id=key)}
    assert resolved == {"direct", "both", "shared"}
    assert _summary(store) == {
        "required_blob_count": len(refs),
        "available_blob_count": len(resolved),
        "missing_blob_count": len(refs) - len(resolved),
    }


def test_background_status_does_not_count_reserved_notes_attachment_ids(store: SyncV2Store) -> None:
    _reference(store, "retired", "a")
    _blob(store, "retired", "a")
    store.db.execute(
        """INSERT INTO sync_notes_purge_attachment_ids
           (dataset_id, attachment_id, owner_id, note_id, incarnation, purge_id, managed_bytes)
           VALUES ('dataset-1', 'retired', 'user-1', 'note', 'v1', 'purge', '[]')""",
    )
    assert store.get_blob_object("dataset-1", attachment_id="retired") is None
    assert _summary(store)["missing_blob_count"] == 1


def test_background_status_executes_constant_queries(store: SyncV2Store, monkeypatch: pytest.MonkeyPatch) -> None:
    _reference(store, "first", "a")
    _blob(store, "first", "a")
    queries: list[str] = []
    execute = store.db.execute

    def record(statement: str, *args: Any, **kwargs: Any) -> Any:
        queries.append(statement)
        return execute(statement, *args, **kwargs)

    monkeypatch.setattr(store.db, "execute", record)
    _summary(store)
    first = len(queries)
    for index in range(64):
        _reference(store, f"ref-{index}", "a")
    queries.clear()
    summary = _summary(store)
    assert len(queries) == first
    assert sum("sync_attachments" in statement for statement in queries) == 1
    assert summary["available_blob_count"] == 65


@pytest.mark.parametrize("same_timestamp", [False, True], ids=["latest", "timestamp-tie"])
def test_latest_product_upload_takes_precedence_over_legacy_matches(store: SyncV2Store, same_timestamp: bool) -> None:
    """An old available object cannot satisfy a retired product upload."""
    _reference(store, "product", "a")
    _blob(store, "product", "a")
    _blob(store, "other", "b")
    for index, digest in enumerate(("a", "b"), 1):
        timestamp = f"2026-01-0{1 if same_timestamp else index}T00:00:00Z"
        store.db.execute(
            """INSERT INTO sync_blob_upload_sessions (
                   upload_id, dataset_id, owner_user_id, attachment_id, domain, entity_id,
                   content_type, size_bytes, payload_hash, chunk_size, chunk_count,
                   reserved_quota_bytes, status, blob_id, created_at, updated_at
               ) VALUES (?, 'dataset-1', 'user-1', 'product', 'chat.message', 'message',
                         'application/octet-stream', 512, ?, 512, 1, 0, 'complete', ?, ?, ?)""",
            (
                f"upload-{index}",
                "sha256:" + digest * 64,
                f"dataset-1-{digest}",
                timestamp,
                timestamp,
            ),
        )
    selected = store.get_blob_object("dataset-1", attachment_id="product")
    assert selected is not None and selected.blob_id == "dataset-1-b"
    assert _summary(store) == {"required_blob_count": 1, "available_blob_count": 1, "missing_blob_count": 0}
    with store.db.backend.transaction() as conn:
        store.db.fence_blob_object_deleting("dataset-1", "dataset-1-b", connection=conn)
    assert store.get_blob_object("dataset-1", attachment_id="product") is None
    assert _summary(store)["missing_blob_count"] == 1

    # A completed upload with no blob identity must not resolve another row.
    store.db.execute("UPDATE sync_blob_upload_sessions SET blob_id = NULL WHERE upload_id = 'upload-2'")
    assert store.get_blob_object("dataset-1", attachment_id="product") is None
    assert _summary(store)["missing_blob_count"] == 1


def test_deletion_marker_excludes_blob_even_with_stale_available_status(store: SyncV2Store) -> None:
    _reference(store, "stale", "a")
    _blob(store, "stale", "a")
    store.db.execute(
        "UPDATE sync_blob_objects SET deleted_at = ? WHERE blob_id = ?",
        ("2026-01-01T00:00:00Z", "dataset-1-a"),
    )
    assert store.get_blob_object("dataset-1", attachment_id="stale") is None
    assert store.get_blob_object("dataset-1", attachment_id="stale", include_unavailable=True) is not None
    assert _summary(store)["missing_blob_count"] == 1
