"""Bounded M2 upload status and reusable download layouts on native stores."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.sync_v2_models import SyncBlobUploadCreateRequest
from tldw_Server_API.app.core.DB_Management import Sync_DB
from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore, SyncBlobStoreError
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync_Contracts.models import SyncBlobChunkCreate
from tldw_Server_API.tests.Sync.test_sync_v2_upload_idempotency import _complete, _create
from tldw_Server_API.tests.Sync.test_sync_v2_upload_idempotency import service as service


def _digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


@pytest.mark.parametrize(("size", "count"), [(0, 2), (3, 4), (65_537, 65_537)])
def test_upload_request_rejects_excess_or_unsupported_chunks(size: int, count: int) -> None:
    with pytest.raises(ValidationError, match="chunk_count"):
        SyncBlobUploadCreateRequest.model_validate(
            {
                "dataset_id": "dataset",
                "domain": "notes.note",
                "object_id": "note",
                "attachment_id": "attachment",
                "content_type": "text/plain",
                "payload_hash": _digest(bytes(size)),
                "size_bytes": size,
                "chunk_size": 1,
                "chunk_count": count,
            }
        )


def test_admission_reads_no_bitmap_and_explicit_status_is_linear(service, monkeypatch):
    data = b"abcd"
    session = service.create_blob_upload_session(
        user_id="one",
        device_id="one",
        dataset_id="dataset",
        domain="workspaces.source_ref",
        entity_id="file",
        attachment_id="file",
        content_type="text/plain",
        payload_hash=_digest(data),
        size_bytes=len(data),
        chunk_size=1,
        chunk_count=4,
    )
    scope = {"user_id": "one", "dataset_id": "dataset", "upload_id": session.upload_id}
    queries: list[str] = []
    execute = service.store.db.execute

    def trace(query, *args, **kwargs):
        sql = " ".join(query.lower().split())
        if sql.startswith("select") and "from sync_blob_" in sql:
            queries.append(sql)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(service.store.db, "execute", trace)
    visited: list[int] = []

    def count_members(values=()):
        if isinstance(values, list):
            visited.extend(values)
        return set(values)

    for index in [2, 0, 2, 3, 1]:
        chunk = data[index : index + 1]
        service.upload_blob_chunk(
            **scope, chunk_index=index, offset_bytes=index, chunk_payload=chunk, chunk_hash=_digest(chunk)
        )
        assert all("from sync_blob_chunks" not in sql or "chunk_index =" in sql for sql in queries)
        assert all("select * from sync_blob_upload_sessions" not in sql for sql in queries)
        queries.clear()
        if index == 0:
            with monkeypatch.context() as patch:
                patch.setattr(Sync_DB, "set", count_members, raising=False)
                sparse = service.get_blob_upload_session(**scope)
            assert (sparse.uploaded_chunks, sparse.missing_chunks) == ([0, 2], [1, 3])
            assert len(visited) <= 2
            assert sum("from sync_blob_upload_sessions" in sql for sql in queries) == 1
            queries.clear()
    full = service.get_blob_upload_session(**scope)
    assert (full.uploaded_chunks, full.missing_chunks) == ([0, 1, 2, 3], [])


def test_store_rejects_incorrect_chunk_lengths_without_blocking_retry(service):
    data = b"abcde"
    session = service.create_blob_upload_session(
        user_id="one",
        device_id="one",
        dataset_id="dataset",
        domain="workspaces.source_ref",
        entity_id="file",
        attachment_id="file",
        content_type="text/plain",
        payload_hash=_digest(data),
        size_bytes=len(data),
        chunk_size=3,
        chunk_count=2,
    )
    scope = {"user_id": "one", "dataset_id": "dataset", "upload_id": session.upload_id}
    for index, invalid in enumerate((b"ab", b"def")):
        with pytest.raises(SyncStoreError, match="chunk size"):
            service.store.record_blob_chunk(
                SyncBlobChunkCreate(
                    upload_id=session.upload_id,
                    dataset_id=session.dataset_id,
                    chunk_index=index,
                    offset_bytes=index * session.chunk_size,
                    size_bytes=len(invalid),
                    chunk_hash=_digest(invalid),
                    storage_key=f"uploads/{session.upload_id}/{index}.part",
                )
            )
    status = service.get_blob_upload_session(**scope)
    assert (status.status, status.missing_chunks) == ("created", [0, 1])
    for index, valid in enumerate((b"abc", b"de")):
        service.upload_blob_chunk(
            **scope,
            chunk_index=index,
            offset_bytes=index * session.chunk_size,
            chunk_payload=valid,
            chunk_hash=_digest(valid),
        )
    assert service.complete_blob_upload(**scope).payload_hash == session.payload_hash


def test_oversize_stored_layout_fails_before_reading_indexes(service, monkeypatch):
    session = _create(service)
    db = service.store.db
    db.execute(
        "UPDATE sync_blob_upload_sessions SET chunk_size=1, chunk_count=65537, size_bytes=65537 WHERE upload_id=?",
        (session.upload_id,),
    )

    def reject_scan(*args, **kwargs):
        pytest.fail("invalid layout must be rejected before loading its chunk indexes")

    monkeypatch.setattr(db, "_blob_chunk_indexes", reject_scan)
    with pytest.raises(SyncStoreError, match="chunk count"):
        service.get_blob_upload_session(user_id="one", dataset_id="dataset", upload_id=session.upload_id)


def test_manifest_reuses_verified_layout_across_requests_and_rechecks_content(service, monkeypatch):
    data = b"abcdefgh"
    blob = _complete(service, _create(service, data=data), data)
    path = service.blob_store.resolve_storage_key(blob.storage_key)
    scope = {"user_id": "one", "dataset_id": "dataset", "attachment_id": "file"}
    first = service.blob_download_manifest(**scope, chunk_size=3)
    assert first.payload_hash == _digest(data)
    assert [(c.offset_bytes, c.size_bytes, c.chunk_hash) for c in first.chunks] == [
        (0, 3, _digest(b"abc")),
        (3, 3, _digest(b"def")),
        (6, 2, _digest(b"gh")),
    ]
    service.blob_store = LocalSyncBlobStore(service.blob_store.root)
    with monkeypatch.context() as patch:

        def reject_open(*args, **kwargs):
            pytest.fail("the same immutable layout must not re-read the blob")

        patch.setattr(Path, "open", reject_open)
        patch.setattr(os, "open", reject_open)
        assert service.blob_download_manifest(**scope, chunk_size=3) == first
        with pytest.raises(SyncStoreError):
            service.blob_download_manifest(**{**scope, "user_id": "other"}, chunk_size=3)

    other = service.blob_download_manifest(**scope, chunk_size=4)
    assert [c.chunk_hash for c in other.chunks] == [_digest(b"abcd"), _digest(b"efgh")]
    assert service.read_blob_bytes(**scope, offset=3, size=3) == b"def"

    before = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"12345678")
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(path)
    with pytest.raises(SyncStoreError, match="integrity"):
        service.blob_download_manifest(**scope, chunk_size=3)


def test_manifest_invalidates_same_size_in_place_edits(service):
    data = b"abcdefgh"
    blob = _complete(service, _create(service, data=data), data)
    path = service.blob_store.resolve_storage_key(blob.storage_key)
    scope = {"user_id": "one", "dataset_id": "dataset", "attachment_id": "file"}
    manifest = service.blob_download_manifest(**scope)
    assert [c.chunk_hash for c in manifest.chunks] == [_digest(data)]
    before = path.stat()
    path.write_bytes(b"12345678")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    with pytest.raises(SyncStoreError, match="integrity"):
        service.blob_download_manifest(**scope)


def test_manifest_boundary_allows_exactly_65536_chunks(tmp_path: Path) -> None:
    store = LocalSyncBlobStore(tmp_path)
    payload = b"x" * 65_536
    path = store.resolve_storage_key("payload")
    path.write_bytes(payload)
    hashes = store.manifest_chunk_hashes(
        "payload", payload_hash=_digest(payload), expected_size=len(payload), chunk_size=1
    )
    assert sum(1 for _ in hashes) == 65_536


def test_manifest_rejects_non_file_before_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = LocalSyncBlobStore(tmp_path)
    path = store.resolve_storage_key("directory")
    path.mkdir()

    def reject_open(*args, **kwargs):
        pytest.fail("only regular files may be opened for hashing")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", reject_open)
        with pytest.raises(SyncBlobStoreError):
            list(
                store.manifest_chunk_hashes(
                    "directory", payload_hash=_digest(b""), expected_size=path.stat().st_size, chunk_size=64
                )
            )


def test_manifest_detects_replacement_during_descriptor_generation(tmp_path: Path) -> None:
    store = LocalSyncBlobStore(tmp_path)
    path = store.resolve_storage_key("payload")
    path.write_bytes(b"abcd")
    hashes = store.manifest_chunk_hashes("payload", payload_hash=_digest(b"abcd"), expected_size=4, chunk_size=2)
    assert next(hashes) == _digest(b"ab")
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"efgh")
    replacement.replace(path)
    with pytest.raises(SyncBlobStoreError, match="changed"):
        list(hashes)


def test_upload_admission_rejects_another_workspace_member(service):
    session = _create(service, device=None)
    with pytest.raises(SyncStoreError, match="not found"):
        service.upload_blob_chunk(
            user_id="two",
            dataset_id="dataset",
            upload_id=session.upload_id,
            chunk_index=0,
            offset_bytes=0,
            chunk_payload=b"abcd",
            chunk_hash=session.payload_hash,
        )
    assert service.store.get_blob_chunk(session.upload_id, 0) is None
