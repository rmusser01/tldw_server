"""Repeat accepted metadata history without changing the projection or its receipts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.materializers.attachment_refs import AttachmentRefMaterializer
from tldw_Server_API.app.core.Sync.v2.materializers.media_metadata import MediaMetadataMaterializer
from tldw_Server_API.app.core.Sync.v2.materializers.source_cache import SourceCacheMaterializer
from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate, SyncDomain, SyncEnvelope, SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

pytestmark = pytest.mark.integration
MATERIALIZERS = {
    "media.item": MediaMetadataMaterializer(),
    "source_cache.entry": SourceCacheMaterializer(),
    "attachment.ref": AttachmentRefMaterializer(),
}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def service(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SyncV2Service]:
    """Replay accepted envelopes from a real database without adapter preflight."""
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = SyncDatabase(backend=backend)
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.sqlite")
    store = SyncV2Store(db)
    try:
        store.enroll_dataset(SyncDatasetCreate(dataset_id="ds", owner_user_id="owner", domains=list(MATERIALIZERS)))
        adapters = SyncAdapterRegistry(
            [StaticSyncAdapter(domain=domain, supported_adapter_versions={1}) for domain in MATERIALIZERS]
        )
        yield SyncV2Service(store=store, adapters=adapters, materializers=MATERIALIZERS)
    finally:
        db.backend.get_pool().close_all()


def _append(store: SyncV2Store, domain: SyncDomain, *, explicit: bool, delete: bool = False) -> SyncEnvelope:
    """Append a new accepted envelope based on the last projected revision."""
    previous = store.get_object_state("ds", domain, "item")
    sequence = 1 if previous is None else previous.object_revision + 1
    digest = f"sha256:version-{sequence}"
    payload = {
        "media.item": {"media_id": "item", "media_type": "video", "title": "Lecture"},
        "source_cache.entry": {"source_id": "item", "content_hash": digest},
        "attachment.ref": {
            "attachment_id": "item",
            "parent_domain": "notes.note",
            "parent_object_id": "note-1",
            "content_type": "image/png",
            "size_bytes": 512,
            "payload_hash": digest,
            "availability": "client_local",
        },
    }[domain]
    return store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id="ds",
            client_envelope_id=f"env-{sequence}",
            device_id="device-1",
            client_sequence=sequence,
            domain=domain,
            operation="tombstone" if delete else "upsert",
            object_id="item",
            object_revision=sequence if explicit else None,
            payload=payload,
            payload_hash=digest,
            base_object_revision=previous.object_revision if previous else None,
            base_server_cursor=previous.latest_server_cursor if previous else None,
            base_object_hash=previous.object_hash if previous else None,
        )
    )


@pytest.mark.parametrize("domain", MATERIALIZERS)
@pytest.mark.parametrize("explicit", [False, True], ids=["inferred", "explicit"])
def test_repair_preserves_applied_metadata_history(service: SyncV2Service, domain: SyncDomain, explicit: bool) -> None:
    store = service.store
    first = _append(store, domain, explicit=explicit)
    # A journal restored without object state can already carry an applied receipt.
    assert first.server_cursor is not None
    store.mark_envelope_apply_status(first.server_cursor, apply_status="applied")
    assert store.get_object_state("ds", domain, "item") is None
    assert service.repair(user_id="owner", dataset_id="ds", domains=[domain]).applied_count == 1
    deleted = _append(store, domain, explicit=explicit, delete=True)
    assert (
        service.repair(
            user_id="owner", dataset_id="ds", domains=[domain], since_cursor=first.server_cursor
        ).applied_count
        == 1
    )
    before = store.get_object_state("ds", domain, "item")
    assert before is not None and before.deleted and before.object_revision == 2
    assert before.object_hash == first.payload_hash and before.latest_server_cursor == deleted.server_cursor
    # Recover an interrupted receipt without allocating another inferred revision.
    assert deleted.server_cursor is not None
    store.mark_envelope_apply_status(deleted.server_cursor, apply_status="failed", apply_error_code="interrupted")
    recovered = service.repair(user_id="owner", dataset_id="ds", domains=[domain], failed_only=True)
    assert recovered.applied_count == 1 and recovered.failed_count == 0
    assert store.get_object_state("ds", domain, "item") == before
    history = store.list_accepted_envelopes_for_replay("ds")
    assert [item.object_revision for item in history] == ([1, 2] if explicit else [None, None])
    assert [item.apply_status for item in history] == ["applied", "applied"]

    for _ in range(2):
        replay = service.repair(user_id="owner", dataset_id="ds", domains=[domain])
        assert (replay.applied_count, replay.conflict_count, replay.failed_count) == (2, 0, 0)
        assert store.list_conflicts("ds") == []
        assert store.list_accepted_envelopes_for_replay("ds") == history
        assert store.get_object_state("ds", domain, "item") == before


@pytest.mark.parametrize(
    "domain,prefix",
    [("media.item", "media_metadata"), ("source_cache.entry", "source_cache"), ("attachment.ref", "attachment_ref")],
)
def test_new_hash_conflict_survives_repair(service: SyncV2Service, domain: SyncDomain, prefix: str) -> None:
    store = service.store
    _append(store, domain, explicit=True)
    assert service.repair(user_id="owner", dataset_id="ds", domains=[domain]).applied_count == 1
    before = store.get_object_state("ds", domain, "item")
    _append(store, domain, explicit=True)
    for _ in range(2):
        assert service.repair(user_id="owner", dataset_id="ds", domains=[domain]).conflict_count == 1
        assert [c.conflict_type for c in store.list_conflicts("ds")] == [f"{prefix}_hash_mismatch"]
        assert store.get_object_state("ds", domain, "item") == before


@pytest.mark.parametrize("domain", MATERIALIZERS)
def test_older_tombstone_cannot_delete_newer_projection(service: SyncV2Service, domain: SyncDomain) -> None:
    store = service.store
    _append(store, domain, explicit=True)
    assert service.repair(user_id="owner", dataset_id="ds", domains=[domain]).applied_count == 1
    previous = store.get_object_state("ds", domain, "item")
    assert previous is not None
    tombstone = _append(store, domain, explicit=True, delete=True)
    assert tombstone.server_cursor is not None
    newer = store.upsert_object_state(
        replace(
            previous, latest_server_cursor=tombstone.server_cursor + 1, object_revision=3, object_hash="sha256:newer"
        )
    )
    result = MATERIALIZERS[domain].apply(tombstone, store=store)
    assert result.status == "applied"
    assert store.get_object_state("ds", domain, "item") == newer
    assert store.list_accepted_envelopes_for_replay("ds")[-1].apply_status == "applied"
