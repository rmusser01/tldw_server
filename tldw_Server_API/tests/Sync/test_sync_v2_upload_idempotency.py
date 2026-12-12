"""Service-level upload reservations and upgrades on the two native Sync stores."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management import Sync_DB
from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore
from tldw_Server_API.app.core.Sync.v2.errors import SyncIdempotencyConflictError, SyncStoreError
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_workspace_blobs import _ready_encryption


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def service(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SyncV2Service]:
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        db = SyncDatabase(backend=DatabaseBackendFactory.create_backend(config))
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        sync = SyncV2Service(
            store=SyncV2Store(db),
            adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="workspaces.source_ref")]),
            blob_store=LocalSyncBlobStore(tmp_path / "blobs"),
            settings=SyncV2Settings(supports_attachments=True, server_trusted_encryption=_ready_encryption()),
            workspace_access_checker=lambda user, workspace, permission: (
                user in {"one", "two"} and workspace == "workspace" and permission == "sync"
            ),
        )
        for user in ("one", "two"):
            sync.register_device(user_id=user, device_id=user, display_name=user, client_type="chatbook")
        sync.enroll_dataset(
            user_id="one",
            dataset_id="dataset",
            scope_type="workspace",
            workspace_id="workspace",
            domains=["workspaces.source_ref"],
        )
        sync.enroll_dataset(
            user_id="one",
            dataset_id="second",
            scope_type="workspace",
            workspace_id="workspace",
            domains=["workspaces.source_ref"],
        )
        yield sync
    finally:
        db.backend.get_pool().close_all()


def _create(
    service, *, user="one", dataset="dataset", device=None, key="key", name="file", data=b"abcd", metadata=None
):
    return service.create_blob_upload_session(
        user_id=user,
        device_id=device,
        dataset_id=dataset,
        domain="workspaces.source_ref",
        entity_id=name,
        attachment_id=name,
        content_type="text/plain",
        size_bytes=len(data),
        payload_hash="sha256:" + sha256(data).hexdigest(),
        chunk_size=len(data),
        chunk_count=1,
        idempotency_key=key,
        metadata=metadata,
    )


def _complete(service, session, data):
    service.upload_blob_chunk(
        user_id=session.owner_user_id,
        dataset_id=session.dataset_id,
        upload_id=session.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=data,
        chunk_hash=session.payload_hash,
    )
    return service.complete_blob_upload(
        user_id=session.owner_user_id, dataset_id=session.dataset_id, upload_id=session.upload_id
    )


@pytest.mark.parametrize("device", [None, "one"])
def test_concurrent_retries_replay_one_reservation_even_at_capacity(
    service,
    monkeypatch,
    device,
):
    service.settings = replace(service.settings, user_blob_quota_bytes=4, max_active_blob_uploads=1)
    # Both service calls finish the preflight before either enters the store.
    rendezvous = Barrier(2, timeout=10)
    factory = service.id_factory

    def concurrent_id(prefix):
        rendezvous.wait()
        return factory(prefix)

    with monkeypatch.context() as scoped:
        scoped.setattr(service, "id_factory", concurrent_id)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(_create, service, device=device) for _ in range(2)]
            first, replay = [future.result(timeout=20) for future in futures]

    assert first.upload_id == replay.upload_id == _create(service, device=device).upload_id
    quota = service.store.summarize_blob_quota("one", dataset_id="dataset")
    assert (quota.active_upload_count, quota.reserved_blob_bytes) == (1, 4)
    with pytest.raises(SyncIdempotencyConflictError):
        _create(service, device=device, name="another")
    with pytest.raises(SyncStoreError, match="quota exceeded"):
        _create(service, device=device, key="another")
    blob = _complete(service, first, b"abcd")
    completed = _create(service, device=device)
    assert (completed.status, completed.blob_id) == ("complete", blob.blob_id)


def test_concurrent_different_keys_cannot_reserve_the_last_slot_twice(service, monkeypatch):
    service.settings = replace(service.settings, max_active_blob_uploads=1)
    rendezvous = Barrier(2, timeout=10)
    factory = service.id_factory

    def concurrent_id(prefix):
        rendezvous.wait()
        return factory(prefix)

    monkeypatch.setattr(service, "id_factory", concurrent_id)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_create, service, key=key) for key in ("a", "b")]
        errors = [future.exception(timeout=20) for future in futures]
    assert errors.count(None) == 1
    assert any(isinstance(error, SyncStoreError) and "active upload limit" in str(error) for error in errors)
    assert service.store.summarize_blob_quota("one").active_upload_count == 1


def test_key_is_scoped_to_workspace_member_and_optional_registered_device(service):
    uploads = [
        _create(service, user=user, device=device)
        for user, device in (("one", None), ("two", None), ("one", "one"), ("two", "two"))
    ]
    assert len({upload.upload_id for upload in uploads}) == 4
    for upload in uploads:
        assert _create(service, user=upload.owner_user_id, device=upload.device_id) == upload
    with pytest.raises(SyncStoreError, match="not accessible"):
        _create(service, user="two", device="one")
    with pytest.raises(SyncStoreError, match="not found"):
        service.get_blob_upload_session(user_id="two", dataset_id="dataset", upload_id=uploads[0].upload_id)
    assert _create(service, key=None).upload_id != _create(service, key=None).upload_id
    assert _create(service, key="").upload_id == _create(service, key="").upload_id
    assert _create(service, dataset="second").upload_id != uploads[0].upload_id


def test_upgrade_releases_duplicate_reservations_and_preserves_completed_uploads(service):
    db = service.store.db
    completed = _create(service, key="first")
    first_blob = _complete(service, completed, b"abcd")
    other = _create(service, key="second", name="other", data=b"efgh")
    second_blob = _complete(service, other, b"efgh")
    pending = _create(service, key="pending")
    active = _create(service, key="active")
    expired = _create(service, key="expired")
    redundant = _create(service, key="redundant")
    elsewhere = _create(service, user="two", key="pending")
    service.upload_blob_chunk(
        user_id="one",
        dataset_id="dataset",
        upload_id=redundant.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=b"abcd",
        chunk_hash=redundant.payload_hash,
    )
    staging = service.blob_store.root / "_uploads" / redundant.upload_id / "0.part"
    assert staging.exists()

    # Restore the exact nullable constraint behavior from before the partial index.
    with db.backend.transaction() as conn:
        db.execute("DROP INDEX uq_sync_blob_upload_sessions_owner_key_without_device", connection=conn)
        db.execute("UPDATE sync_blob_upload_sessions SET reserved_quota_bytes = size_bytes", connection=conn)
        db.execute(
            "UPDATE sync_blob_upload_sessions SET created_at = '1999-01-01' WHERE upload_id = ?",
            (pending.upload_id,),
            connection=conn,
        )
        db.execute(
            "UPDATE sync_blob_upload_sessions SET idempotency_key = 'pending' WHERE upload_id IN (?, ?)",
            (completed.upload_id, other.upload_id),
            connection=conn,
        )
        db.execute(
            "UPDATE sync_blob_upload_sessions SET idempotency_key = 'active' WHERE upload_id IN (?, ?)",
            (expired.upload_id, redundant.upload_id),
            connection=conn,
        )
        db.execute(
            "UPDATE sync_blob_upload_sessions SET created_at = '2000-01-01', expires_at = '2001-01-01' "
            "WHERE upload_id = ?",
            (expired.upload_id,),
            connection=conn,
        )
    SyncDatabase(backend=db.backend)
    assert _create(service, key="active").upload_id == active.upload_id
    assert _create(service, key="pending").upload_id == completed.upload_id
    assert _create(service, user="two", key="pending").upload_id == elsewhere.upload_id
    usage = service.store.summarize_blob_quota("one")
    assert (usage.active_upload_count, usage.reserved_blob_bytes) == (1, 4)
    service.retention_compact(
        user_id="one",
        dataset_id="dataset",
        confirm=True,
        apply_envelope_compaction=False,
        apply_tombstone_prune=False,
        apply_binding_release=False,
        apply_blob_gc=True,
    )
    assert not staging.exists()

    for duplicate in (pending, redundant, expired):
        assert service.store.get_blob_upload_session(duplicate.upload_id).status == "expired"
    for upload, blob in ((completed, first_blob), (other, second_blob)):
        saved = service.store.get_blob_upload_session(upload.upload_id)
        assert (saved.status, saved.blob_id, saved.missing_chunks) == ("complete", blob.blob_id, [])
        assert (
            service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=upload.upload_id).blob_id
            == blob.blob_id
        )
    usage = service.store.summarize_blob_quota("one")
    assert (usage.active_upload_count, usage.reserved_blob_bytes) == (1, 4)
    # Reopening a migrated database carries the same canonical mappings.
    SyncDatabase(backend=db.backend)
    assert _create(service, key="pending").blob_id == first_blob.blob_id
    with pytest.raises(UniqueConstraintError):
        db.execute(
            "UPDATE sync_blob_upload_sessions SET idempotency_key = 'active' WHERE upload_id = ?",
            (redundant.upload_id,),
        )


def _inline(service, *, user="one", dataset="dataset", name="file", data=b"abcd"):
    return service.store_attachment(
        user_id=user,
        dataset_id=dataset,
        domain="workspaces.source_ref",
        entity_id=name,
        attachment_id=name,
        content_type="text/plain",
        size_bytes=len(data),
        payload_ciphertext=data.decode(),
        payload_hash="sha256:" + sha256(data).hexdigest(),
    )


@pytest.mark.parametrize("mode", ["chunked", "inline"])
def test_blob_cap_applies_before_writing_either_transfer_mode(service, mode):
    service.settings = replace(service.settings, max_blob_bytes=3, max_attachment_bytes=8)
    with pytest.raises(SyncStoreError, match="size limit"):
        (_create if mode == "chunked" else _inline)(service)
    assert service.store.summarize_blob_quota("one").used_blob_bytes == 0
    assert not any(path.is_file() for path in service.blob_store.root.rglob("*"))


def test_owner_quota_shares_inline_and_resumable_bytes_across_datasets(service):
    service.settings = replace(service.settings, user_blob_quota_bytes=4)
    upload = _create(service)
    with pytest.raises(SyncStoreError, match="quota exceeded"):
        _inline(service, dataset="second", data=b"x")
    _inline(service, user="two", dataset="second", name="other-member")
    service.cancel_blob_upload(user_id="one", dataset_id="dataset", upload_id=upload.upload_id)
    inline = _inline(service, dataset="second", data=b"efgh")
    assert inline.stored is True
    assert _inline(service, dataset="second", data=b"efgh").stored is False
    assert (
        _inline(service, dataset="second", name="alias", data=b"efgh").metadata["blob_id"] == inline.metadata["blob_id"]
    )
    with pytest.raises(SyncStoreError, match="quota exceeded"):
        _create(service, key="new", data=b"x")
    reuse = _create(service, dataset="second", data=b"efgh")
    assert _complete(service, reuse, b"efgh").blob_id == inline.metadata["blob_id"]
    for user in ("one", "two"):
        usage = service.store.summarize_blob_quota(user)
        assert (usage.used_blob_bytes, usage.reserved_blob_bytes, usage.active_upload_count) == (4, 0, 0)


@pytest.mark.parametrize("first,second", [(_create, _create), (_inline, _create), (_inline, _inline)])
def test_racing_datasets_admit_one_owner_allocation(service, monkeypatch, first, second):
    service.settings = replace(service.settings, user_blob_quota_bytes=4)
    start = Barrier(2, timeout=10)
    require_dataset = service._require_blob_dataset

    def admitted_to_dataset(**kwargs):
        dataset = require_dataset(**kwargs)
        start.wait()
        return dataset

    monkeypatch.setattr(service, "_require_blob_dataset", admitted_to_dataset)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(first, service, dataset="dataset"),
            executor.submit(second, service, dataset="second"),
        ]
        errors = [future.exception(timeout=20) for future in futures]
    assert errors.count(None) == 1
    assert any(isinstance(error, SyncStoreError) and "quota exceeded" in str(error) for error in errors)
    usage = service.store.summarize_blob_quota("one")
    assert usage.used_blob_bytes + usage.reserved_blob_bytes == 4


def test_conflicting_inline_attachment_rolls_back_the_new_blob_and_charge(service):
    service.settings = replace(service.settings, user_blob_quota_bytes=8)
    _inline(service)
    with pytest.raises(SyncIdempotencyConflictError):
        _inline(service, data=b"efgh")
    assert service.store.summarize_blob_quota("one").used_blob_bytes == 4
    digest = "sha256:" + sha256(b"efgh").hexdigest()
    assert not service.blob_store.resolve_storage_key(service.blob_store.legacy_storage_key(digest)).exists()
    assert not any(path.is_file() for path in (service.blob_store.root / "_uploads").rglob("*"))


@pytest.mark.parametrize("inline_first", [False, True])
def test_simultaneous_completion_only_transitions_the_requested_upload(service, monkeypatch, inline_first):
    first = _create(service, key="first")
    second = _create(service, key="second")
    inline = _inline(service) if inline_first else None
    for upload in (first, second):
        assert service.store.get_blob_upload_session(upload.upload_id).status == "created"
    service.upload_blob_chunk(
        user_id="one",
        dataset_id="dataset",
        upload_id=second.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=b"abcd",
        chunk_hash=second.payload_hash,
    )
    real_guard = service.store.blob_write_guard
    start = Barrier(2, timeout=10)

    def both_ready(*args):
        start.wait()
        return real_guard(*args)

    def finish():
        return service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=second.upload_id)

    with monkeypatch.context() as scoped:
        scoped.setattr(service.store, "blob_write_guard", both_ready)
        with ThreadPoolExecutor(max_workers=2) as executor:
            completions = [executor.submit(finish) for _ in range(2)]
            first_blob, second_blob = [future.result(timeout=20) for future in completions]
            assert first_blob.blob_id == second_blob.blob_id
    if inline is not None:
        assert first_blob.blob_id == inline.metadata["blob_id"]
    assert not (service.blob_store.root / "_uploads" / second.upload_id).exists()
    assert finish().blob_id == first_blob.blob_id
    assert service.store.get_blob_upload_session(first.upload_id).status == "created"
    usage = service.store.summarize_blob_quota("one")
    assert (usage.used_blob_bytes, usage.reserved_blob_bytes, usage.active_upload_count) == (4, 4, 1)


@pytest.mark.parametrize("terminal", ["cancelled", "past_deadline"])
def test_terminal_session_cannot_publish_even_with_staged_chunks(service, terminal):
    upload = _create(service)
    service.upload_blob_chunk(
        user_id="one",
        dataset_id="dataset",
        upload_id=upload.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=b"abcd",
        chunk_hash=upload.payload_hash,
    )
    if terminal == "cancelled":
        service.store.cancel_blob_upload_session(upload.upload_id, dataset_id="dataset")
    else:
        service.store.db.execute(
            "UPDATE sync_blob_upload_sessions SET expires_at = '2000-01-01' WHERE upload_id = ?",
            (upload.upload_id,),
        )
    with pytest.raises(SyncStoreError, match="not active|expired"):
        service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=upload.upload_id)
    usage = service.store.summarize_blob_quota("one")
    assert (usage.used_blob_bytes, usage.reserved_blob_bytes) == (0, 0)
    assert not service.blob_store.resolve_storage_key(
        service.blob_store.legacy_storage_key(upload.payload_hash)
    ).exists()


def test_inline_cleanup_failure_preserves_the_commit_and_original_write_error(service, monkeypatch):
    def cannot_discard(_upload_id):
        raise OSError("staging unavailable")

    with monkeypatch.context() as transient:
        transient.setattr(service.blob_store, "discard_upload", cannot_discard)
        upload = _inline(service)
    assert upload.stored and not _inline(service).stored
    assert not any(path.is_file() for path in (service.blob_store.root / "_uploads").rglob("*"))

    def cannot_write(**_kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(service.blob_store, "write_upload_chunk", cannot_write)
    monkeypatch.setattr(service.blob_store, "discard_upload", cannot_discard)
    with pytest.raises(OSError, match="write failed"):
        _inline(service, name="other", data=b"efgh")
    assert service.store.summarize_blob_quota("one").used_blob_bytes == 4
    key = service.blob_store.legacy_storage_key("sha256:" + sha256(b"abcd").hexdigest())
    assert service.blob_store.read_blob(key) == b"abcd"


def test_reuse_rechecks_owner_quota_when_previously_charged_content_is_deleted(service):
    service.settings = replace(service.settings, user_blob_quota_bytes=4)
    _inline(service)
    reuse = _create(service)
    assert service.store.summarize_blob_quota("one").reserved_blob_bytes == 0
    service.store.db.execute(
        "UPDATE sync_blob_objects SET status = 'deleted' WHERE dataset_id = ? AND payload_hash = ?",
        ("dataset", reuse.payload_hash),
    )
    other = _create(service, dataset="second", data=b"efgh")
    with pytest.raises(SyncStoreError, match="quota exceeded"):
        _complete(service, reuse, b"abcd")
    assert service.store.get_blob_upload_session(reuse.upload_id).status == "uploading"
    service.cancel_blob_upload(user_id="one", dataset_id="second", upload_id=other.upload_id)
    service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=reuse.upload_id)
    assert service.store.summarize_blob_quota("one").used_blob_bytes == 4


def test_retry_distinguishes_json_metadata_types_but_ignores_field_order(service):
    first = _create(service, metadata={"tags": [{"allow": True, "version": 1}]})
    replay = _create(service, metadata={"tags": [{"version": 1, "allow": True}]})
    assert replay.upload_id == first.upload_id
    with pytest.raises(SyncIdempotencyConflictError):
        _create(service, metadata={"tags": [{"version": 1, "allow": 1}]})


def test_completion_retry_reclaims_staged_bytes_after_transient_cleanup_failure(service, monkeypatch):
    session = _create(service)
    with monkeypatch.context() as patched:

        def busy(_upload_id):
            raise OSError("busy")

        patched.setattr(service.blob_store, "discard_upload", busy)
        blob = _complete(service, session, b"abcd")
    staging = service.blob_store.root / "_uploads" / session.upload_id
    assert staging.exists()
    replay = service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=session.upload_id)
    assert replay.blob_id == blob.blob_id and not staging.exists()
    with pytest.raises(SyncStoreError, match="not accepting chunks"):
        service.upload_blob_chunk(
            user_id="one",
            dataset_id="dataset",
            upload_id=session.upload_id,
            chunk_index=0,
            offset_bytes=0,
            chunk_payload=b"abcd",
            chunk_hash=session.payload_hash,
        )
    assert not staging.exists()


@pytest.mark.parametrize("service", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_expiry_committed_while_completion_is_in_flight_wins(service, monkeypatch):
    service.settings = replace(service.settings, user_blob_quota_bytes=4)
    session = _create(service)
    service.upload_blob_chunk(
        user_id="one",
        dataset_id="dataset",
        upload_id=session.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=b"abcd",
        chunk_hash=session.payload_hash,
    )
    db = service.store.db
    admit = db._admit_blob_bytes
    with ThreadPoolExecutor(max_workers=1) as executor:

        def reap_after_active_read(*args, **kwargs):
            with monkeypatch.context() as clock:
                clock.setattr(Sync_DB, "utcnow_iso", lambda: "2099-01-01T00:00:00+00:00")
                expired = executor.submit(db.expire_blob_upload_sessions, dataset_id="dataset").result(timeout=10)
            assert expired == [session.upload_id]
            return admit(*args, **kwargs)

        monkeypatch.setattr(db, "_admit_blob_bytes", reap_after_active_read)
        with pytest.raises(SyncStoreError, match="no longer active"):
            service.complete_blob_upload(user_id="one", dataset_id="dataset", upload_id=session.upload_id)
    assert db.get_blob_upload_session(session.upload_id).status == "expired"
    assert db.summarize_blob_quota("one").used_blob_bytes == 0
