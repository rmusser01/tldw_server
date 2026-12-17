"""Concurrent captures of one original share an owner-bound upload."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event, current_thread
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Infrastructure import distributed_lock
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.media_originals import enable_domain
from tldw_Server_API.app.core.Sync.v2.product_blobs import publish_product_blob
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _ready_encryption


@pytest.fixture
def publication(tmp_path, monkeypatch):
    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "library"))
    db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    service = SyncV2Service(
        store=SyncV2Store(db),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="media.item", supported_adapter_versions={1})]),
        blob_store=LocalSyncBlobStore(tmp_path / "blobs"),
        settings=SyncV2Settings(
            supported_domains=["media.item"], supports_attachments=True, server_trusted_encryption=_ready_encryption()
        ),
    )
    try:
        profile = service.bootstrap_profile(
            user_id="101",
            mode="server_frontend",
            device_id="device",
            device_name="Chatbook",
            requested_domains=["media.item"],
        )
        enable_domain(service, "101", profile.active_dataset_id, "device")
        data = b"native original\x00\xff"
        binding = {
            "user_id": "101",
            "dataset_id": profile.active_dataset_id,
            "domain": "media.item",
            "entity_id": str(uuid4()),
            "attachment_id": str(uuid4()),
            "content_type": "application/octet-stream",
            "size_bytes": len(data),
            "payload_hash": "sha256:" + hashlib.sha256(data).hexdigest(),
        }
        yield service, data, binding
    finally:
        db.backend.get_pool().close_all()


@pytest.mark.parametrize("stage", ["chunk", "completion"])
def test_concurrent_captures_reuse_the_verified_blob(publication, monkeypatch, stage):
    service, data, binding = publication
    paused, peer_progress = Event(), Event()
    lock = distributed_lock._acquire_platform_file_lock

    def observe_contention(fd):
        try:
            lock(fd)
        except OSError:
            if current_thread().name.startswith("peer"):
                peer_progress.set()
            raise

    monkeypatch.setattr(distributed_lock, "_acquire_platform_file_lock", observe_contention)
    target, method = (
        (service.store, "get_blob_upload_admission") if stage == "chunk" else (service, "get_blob_upload_session")
    )
    original = getattr(target, method)

    def read_session(*args, **kwargs):
        result = original(*args, **kwargs)
        if current_thread().name.startswith("first") and not paused.is_set():
            paused.set()
            # Let the peer finish first if it can access this session.
            # A serialized peer waits for the first publication instead.
            assert peer_progress.wait(20)
        return result

    monkeypatch.setattr(target, method, read_session)
    with (
        ThreadPoolExecutor(1, thread_name_prefix="first") as left,
        ThreadPoolExecutor(1, thread_name_prefix="peer") as right,
    ):
        first = left.submit(publish_product_blob, service, BytesIO(data), **binding)
        first.add_done_callback(lambda _: paused.set())
        assert paused.wait(20)
        if first.done():
            first.result()
            pytest.fail("publication did not reach the selected stage")
        peer = right.submit(publish_product_blob, service, BytesIO(data), **binding)
        peer.add_done_callback(lambda _: peer_progress.set())
        a, b = first.result(timeout=20), peer.result(timeout=20)
    assert a.blob_id == b.blob_id
    assert service.blob_store.resolve_storage_key(a.storage_key).read_bytes() == data
    with pytest.raises(SyncStoreError, match="digest"):
        publish_product_blob(service, BytesIO(b"x" * len(data)), **binding)
