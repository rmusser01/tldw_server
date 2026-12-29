from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.domain_adapters.notes import NotesDomainAdapter
from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelope, SyncEnvelopeCreate, SyncObjectState, SyncOperation
from tldw_Server_API.app.core.Sync.v2.security import (
    server_trusted_encryption_status_from_config,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncPushResult, SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store


def _ready_encryption():
    return server_trusted_encryption_status_from_config(
        mode="managed_storage",
        server_trusted_enabled=True,
        auth_mode="multi_user",
    )


@pytest.fixture()
def chacha_db(tmp_path: Path) -> CharactersRAGDB:
    return CharactersRAGDB(
        db_path=str(tmp_path / "ChaChaNotes.db"),
        client_id="server-user-1",
    )


@pytest.fixture()
def sync_store(tmp_path: Path) -> SyncV2Store:
    return SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"))


@pytest.fixture()
def sync_service(
    sync_store: SyncV2Store,
    chacha_db: CharactersRAGDB,
) -> SyncV2Service:
    registry = SyncAdapterRegistry(
        [StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1})]
    )
    service = SyncV2Service(
        store=sync_store,
        adapters=registry,
        materializers={"notes.note": NotesMaterializer(chacha_db)},
        clock=lambda: "2026-05-23T18:12:00+00:00",
        id_factory=lambda prefix: f"{prefix}-generated",
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    service.register_device(
        user_id="user-1",
        display_name="Laptop",
        client_type="chatbook",
        device_id="device-1",
    )
    service.enroll_dataset(
        user_id="user-1",
        dataset_id="dataset-1",
        domains=["notes.note"],
    )
    return service


def _note_envelope(
    *,
    client_envelope_id: str = "env-create",
    operation: SyncOperation = "upsert",
    object_id: str = "note-1",
    client_sequence: int = 1,
    base_server_cursor: int | None = None,
    base_object_revision: int | None = None,
    base_object_hash: str | None = None,
    object_revision: int = 1,
    payload: dict[str, object] | None = None,
    payload_hash: str = "sha256:note-v1",
    deleted: bool = False,
    routing_metadata: dict[str, object] | None = None,
) -> SyncEnvelopeCreate:
    return SyncEnvelopeCreate(
        dataset_id="dataset-1",
        client_envelope_id=client_envelope_id,
        domain="notes.note",
        operation=operation,
        object_id=object_id,
        device_id="device-1",
        client_sequence=client_sequence,
        schema_version=1,
        base_server_cursor=base_server_cursor,
        base_object_revision=base_object_revision,
        base_object_hash=base_object_hash,
        object_revision=object_revision,
        payload=(
            payload
            if payload is not None
            else {
                "title": "Trip notes",
                "content": "Packed outline and research links.",
            }
        ),
        payload_hash=payload_hash,
        created_at_client="2026-05-23T18:12:44+00:00",
        deleted=deleted,
        encryption_metadata={"policy": "server_trusted_v1"},
        routing_metadata=routing_metadata if routing_metadata is not None else {},
    )


def _push_one(
    service: SyncV2Service,
    envelope: SyncEnvelopeCreate,
):
    return service.push(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        envelopes=[envelope],
    )


def _push_one_through_materializer_conflict(
    service: SyncV2Service,
    envelope: SyncEnvelopeCreate,
    monkeypatch: pytest.MonkeyPatch,
):
    """Store accepted stale history only for focused product-conflict tests."""

    with monkeypatch.context() as scoped:
        scoped.setattr(
            service.store.db,
            "_require_expected_current_head",
            lambda *args, **kwargs: None,
        )
        return _push_one(service, envelope)


def test_clean_notes_note_upsert_creates_normal_chacha_note(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    result = _push_one(sync_service, _note_envelope())

    assert [item.client_envelope_id for item in result.accepted] == ["env-create"]
    assert result.conflicts == []
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Trip notes"
    assert note["content"] == "Packed outline and research links."
    assert note["client_id"] == chacha_db.client_id
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None
    assert state.object_revision == 1
    assert state.object_hash == "sha256:note-v1"
    assert state.deleted is False


def test_notes_note_upsert_preserves_exact_markdown_title_and_backlinks(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    conversation_id = chacha_db.add_conversation(
        {"id": "conversation-1", "title": "Source conversation"}
    )
    message_id = chacha_db.add_message(
        {
            "id": "message-1",
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Source message",
        }
    )
    exact_title = "  Unicode π note  "
    exact_content = "# Heading\n\n<link target> & 🧠\n\n[[Exact Target]]\n"

    result = _push_one(
        sync_service,
        _note_envelope(
            payload={
                "title": exact_title,
                "content": exact_content,
                "conversation_id": conversation_id,
                "message_id": message_id,
            }
        ),
    )

    assert [item.client_envelope_id for item in result.accepted] == ["env-create"]
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == exact_title
    assert note["content"] == exact_content
    assert note["conversation_id"] == "conversation-1"
    assert note["message_id"] == "message-1"


def test_exact_retry_of_applied_create_does_not_rematerialize_or_conflict(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    envelope = _note_envelope()
    _push_one(sync_service, envelope)
    before = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert before is not None

    result = _push_one(sync_service, envelope)

    assert [item.client_envelope_id for item in result.accepted] == ["env-create"]
    assert result.conflicts == []
    assert sync_service.store.list_conflicts("dataset-1") == []
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    assert [(item.client_envelope_id, item.apply_status) for item in stored] == [
        ("env-create", "applied")
    ]
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == before
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Trip notes"
    assert note["content"] == "Packed outline and research links."


def test_update_with_matching_base_updates_projection_and_object_state(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None

    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-update",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={
                "title": "Trip notes revised",
                "content": "Updated outline.",
            },
            payload_hash="sha256:note-v2",
        ),
    )

    assert [item.client_envelope_id for item in result.accepted] == ["env-update"]
    assert result.conflicts == []
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Trip notes revised"
    assert note["content"] == "Updated outline."
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None
    assert state.object_revision == 2
    assert state.object_hash == "sha256:note-v2"


def test_exact_retry_of_applied_update_does_not_rematerialize_or_conflict(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    update = _note_envelope(
        client_envelope_id="env-update",
        client_sequence=2,
        base_server_cursor=base.latest_server_cursor,
        base_object_revision=base.object_revision,
        base_object_hash=base.object_hash,
        object_revision=2,
        payload={
            "title": "Trip notes revised",
            "content": "Updated outline.",
        },
        payload_hash="sha256:note-v2",
    )
    _push_one(sync_service, update)
    before = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert before is not None

    result = _push_one(sync_service, update)

    assert [item.client_envelope_id for item in result.accepted] == ["env-update"]
    assert result.conflicts == []
    assert sync_service.store.list_conflicts("dataset-1") == []
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    assert sorted((item.client_envelope_id, item.apply_status) for item in stored) == [
        ("env-create", "applied"),
        ("env-update", "applied"),
    ]
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == before
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Trip notes revised"
    assert note["content"] == "Updated outline."


def test_server_pin_is_outside_the_sync_object_and_survives_materialized_upserts(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """NL-10 (decision 29): a pin publishes nothing and a synced edit or restore keeps it."""
    sync_service.adapters = SyncAdapterRegistry([NotesDomainAdapter()])
    _push_one(sync_service, _note_envelope())
    created = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert created is not None

    pinned_at = chacha_db.note_store.set_note_pinned("note-1", True)["pinned_at"]

    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == created
    assert len(sync_service.store.list_envelopes_for_entity("dataset-1", "notes.note", entity_id="note-1", limit=10)) == 1
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-update",
            client_sequence=2,
            base_server_cursor=created.latest_server_cursor,
            base_object_revision=created.object_revision,
            base_object_hash=created.object_hash,
            object_revision=2,
            payload={"title": "Trip notes revised", "content": "Updated outline."},
            payload_hash="sha256:note-v2",
        ),
    )
    updated = chacha_db.get_note_by_id("note-1")
    assert (updated["content"], updated["version"], updated["pinned_at"]) == ("Updated outline.", 2, pinned_at)

    edited = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-delete",
            client_sequence=3,
            operation="tombstone",
            base_server_cursor=edited.latest_server_cursor,
            base_object_revision=edited.object_revision,
            base_object_hash=edited.object_hash,
            object_revision=3,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:note-delete",
            deleted=True,
        ),
    )
    tombstone = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-restore",
            client_sequence=4,
            base_server_cursor=tombstone.latest_server_cursor,
            base_object_revision=tombstone.object_revision,
            base_object_hash=tombstone.object_hash,
            object_revision=4,
            payload={"title": "Restored", "content": "Back.", "conversation_id": None, "message_id": None},
            payload_hash="sha256:note-restored",
            routing_metadata={"restore_intent": True},
        ),
    )
    restored = chacha_db.get_note_by_id("note-1")
    assert (restored["title"], restored["version"], restored["pinned_at"]) == ("Restored", 4, pinned_at)


@pytest.mark.parametrize(
    ("base_revision", "base_hash"),
    [(1, "sha256:note-v1"), (2, "sha256:stale-hash")],
)
def test_stale_base_creates_whole_object_conflict_without_overwriting_projection(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    base_revision: int,
    base_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-update-current",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Server winner", "content": "Keep this body."},
            payload_hash="sha256:note-v2",
        ),
    )
    current = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert current is not None

    result = _push_one_through_materializer_conflict(
        sync_service,
        _note_envelope(
            client_envelope_id=f"env-stale-{base_revision}",
            client_sequence=3,
            base_server_cursor=current.latest_server_cursor,
            base_object_revision=base_revision,
            base_object_hash=base_hash,
            object_revision=3,
            payload={"title": "Stale edit", "content": "Do not apply."},
            payload_hash=f"sha256:stale-{base_revision}",
        ),
        monkeypatch,
    )

    assert result.accepted == []
    assert len(result.conflicts) == 1
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Server winner"
    assert note["content"] == "Keep this body."
    conflicts = sync_service.store.list_conflicts("dataset-1")
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == "whole_object_conflict"
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    conflicted = next(item for item in stored if item.client_envelope_id.startswith("env-stale"))
    assert conflicted.apply_status == "conflict"


def test_materialization_conflict_is_not_returned_by_normal_pull(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    sync_service.register_device(
        user_id="user-1",
        display_name="Tablet",
        client_type="chatbook",
        device_id="device-2",
    )
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-update-current",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Server winner", "content": "Keep this body."},
            payload_hash="sha256:note-v2",
        ),
    )

    stale = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-stale",
            client_sequence=3,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=3,
            payload={"title": "Stale edit", "content": "Do not apply."},
            payload_hash="sha256:stale-v3",
        ),
    )
    pulled = sync_service.pull(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-2",
        cursor=0,
        domains=["notes.note"],
    )

    assert stale.accepted == []
    assert [item.client_envelope_id for item in stale.conflicts] == ["env-stale"]
    assert [item.client_envelope_id for item in pulled.envelopes] == [
        "env-create",
        "env-update-current",
    ]
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Server winner"


def test_push_stop_on_conflict_rejects_remaining_envelopes(
    sync_service: SyncV2Service,
) -> None:
    _push_one(sync_service, _note_envelope())
    current = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert current is not None

    result = sync_service.push(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        stop_on_conflict=True,
        envelopes=[
            _note_envelope(
                client_envelope_id="env-stale",
                client_sequence=2,
                base_server_cursor=current.latest_server_cursor,
                base_object_revision=current.object_revision + 1,
                base_object_hash=current.object_hash,
                object_revision=2,
                payload={"title": "Stale", "content": "Do not apply."},
                payload_hash="sha256:stale",
            ),
            _note_envelope(
                client_envelope_id="env-after-conflict",
                object_id="note-2",
                client_sequence=3,
                object_revision=1,
                payload={"title": "Skipped", "content": "Should not be applied."},
                payload_hash="sha256:note-2",
            ),
        ],
    )

    assert [item.client_envelope_id for item in result.conflicts] == ["env-stale"]
    assert [(item.client_envelope_id, item.error_code) for item in result.rejected] == [
        ("env-after-conflict", "stopped_after_conflict")
    ]
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-2") is None


def test_pull_paginates_across_hidden_materialization_conflict(
    sync_service: SyncV2Service,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_service.register_device(
        user_id="user-1",
        display_name="Tablet",
        client_type="chatbook",
        device_id="device-2",
    )
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    stale = _push_one_through_materializer_conflict(
        sync_service,
        _note_envelope(
            client_envelope_id="env-stale",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor + 100,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Stale edit", "content": "Do not apply."},
            payload_hash="sha256:stale-v2",
        ),
        monkeypatch,
    )
    conflict = sync_service.store.list_conflicts("dataset-1")[0]
    sync_service.resolve_conflict(
        user_id="user-1",
        conflict_id=conflict.conflict_id,
        action="skip",
        resolved_by_device_id="device-1",
    )
    visible_update = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-update-current",
            client_sequence=3,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Server winner", "content": "Keep this body."},
            payload_hash="sha256:note-v2",
        ),
    )

    first_page = sync_service.pull(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-2",
        cursor=0,
        domains=["notes.note"],
        page_size=1,
    )
    second_page = sync_service.pull(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-2",
        cursor=first_page.next_cursor,
        domains=["notes.note"],
        page_size=1,
    )
    third_page = sync_service.pull(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-2",
        cursor=second_page.next_cursor,
        domains=["notes.note"],
        page_size=1,
    )

    assert [item.client_envelope_id for item in stale.conflicts] == ["env-stale"]
    assert [item.server_sequence for item in visible_update.accepted] == [3]
    assert [item.client_envelope_id for item in first_page.envelopes] == ["env-create"]
    assert first_page.has_more is True
    assert first_page.next_cursor == "2"
    assert [item.client_envelope_id for item in second_page.envelopes] == [
        "env-update-current"
    ]
    assert second_page.has_more is False
    assert second_page.next_cursor == "3"
    assert third_page.envelopes == []
    assert third_page.has_more is False
    assert third_page.next_cursor == "3"


def test_tombstone_soft_deletes_note_and_updates_object_state(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None

    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-delete",
            client_sequence=2,
            operation="tombstone",
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:note-delete",
            deleted=True,
        ),
    )

    assert [item.client_envelope_id for item in result.accepted] == ["env-delete"]
    assert chacha_db.get_note_by_id("note-1") is None
    deleted_note = chacha_db.get_note_by_id("note-1", include_deleted=True)
    assert deleted_note is not None
    assert bool(deleted_note["deleted"]) is True
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None
    assert state.deleted is True
    assert state.object_revision == 2


def test_exact_retry_of_applied_tombstone_does_not_rematerialize_or_conflict(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    tombstone = _note_envelope(
        client_envelope_id="env-delete",
        client_sequence=2,
        operation="tombstone",
        base_server_cursor=base.latest_server_cursor,
        base_object_revision=base.object_revision,
        base_object_hash=base.object_hash,
        object_revision=2,
        payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
        payload_hash="sha256:note-delete",
        deleted=True,
    )
    _push_one(sync_service, tombstone)
    before = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert before is not None

    result = _push_one(sync_service, tombstone)

    assert [item.client_envelope_id for item in result.accepted] == ["env-delete"]
    assert result.conflicts == []
    assert sync_service.store.list_conflicts("dataset-1") == []
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    assert sorted((item.client_envelope_id, item.apply_status) for item in stored) == [
        ("env-create", "applied"),
        ("env-delete", "applied"),
    ]
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == before
    assert chacha_db.get_note_by_id("note-1") is None
    deleted_note = chacha_db.get_note_by_id("note-1", include_deleted=True)
    assert deleted_note is not None
    assert bool(deleted_note["deleted"]) is True


def test_tombstoned_note_is_not_resurrected_by_stale_upsert(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-delete",
            client_sequence=2,
            operation="tombstone",
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:note-delete",
            deleted=True,
        ),
    )

    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-stale-resurrect",
            client_sequence=3,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Stale resurrect", "content": "Do not revive."},
            payload_hash="sha256:stale-resurrect",
        ),
    )

    assert result.accepted == []
    assert len(result.conflicts) == 1
    assert chacha_db.get_note_by_id("note-1") is None
    deleted_note = chacha_db.get_note_by_id("note-1", include_deleted=True)
    assert deleted_note is not None
    assert bool(deleted_note["deleted"]) is True


def test_restore_intent_upsert_against_current_tombstone_restores_note(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    sync_service.adapters = SyncAdapterRegistry([NotesDomainAdapter()])
    _push_one(sync_service, _note_envelope())
    created = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert created is not None
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-delete",
            client_sequence=2,
            operation="tombstone",
            base_server_cursor=created.latest_server_cursor,
            base_object_revision=created.object_revision,
            base_object_hash=created.object_hash,
            object_revision=2,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:note-delete",
            deleted=True,
        ),
    )
    tombstone = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert tombstone is not None
    assert tombstone.deleted is True

    restore = _note_envelope(
        client_envelope_id="env-restore",
        client_sequence=3,
        base_server_cursor=tombstone.latest_server_cursor,
        base_object_revision=tombstone.object_revision,
        base_object_hash=tombstone.object_hash,
        object_revision=3,
        payload={
            "title": "Restored note",
            "content": "Restored exactly.",
            "conversation_id": None,
            "message_id": None,
        },
        payload_hash="sha256:note-restored",
        routing_metadata={"restore_intent": True},
    )
    result = _push_one(sync_service, restore)
    replay = _push_one(sync_service, restore)

    assert [item.client_envelope_id for item in result.accepted] == ["env-restore"]
    assert result.conflicts == []
    assert [item.client_envelope_id for item in replay.accepted] == ["env-restore"]
    assert replay.rejected == []
    assert replay.conflicts == []
    restored = chacha_db.get_note_by_id("note-1")
    assert restored is not None
    assert restored["title"] == "Restored note"
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None
    assert state.deleted is False
    assert state.object_revision == 3


def test_ordinary_upsert_against_current_tombstone_does_not_restore_note(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    created = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert created is not None
    _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-delete",
            client_sequence=2,
            operation="tombstone",
            base_server_cursor=created.latest_server_cursor,
            base_object_revision=created.object_revision,
            base_object_hash=created.object_hash,
            object_revision=2,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:note-delete",
            deleted=True,
        ),
    )
    tombstone = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert tombstone is not None

    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-ordinary-after-delete",
            client_sequence=3,
            base_server_cursor=tombstone.latest_server_cursor,
            base_object_revision=tombstone.object_revision,
            base_object_hash=tombstone.object_hash,
            object_revision=3,
            payload={"title": "Ordinary update", "content": "Must stay deleted."},
            payload_hash="sha256:ordinary-after-delete",
        ),
    )

    assert result.accepted == []
    assert len(result.conflicts) == 1
    assert chacha_db.get_note_by_id("note-1") is None


def test_restore_intent_upsert_against_active_note_is_a_conflict(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    active = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert active is not None

    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-restore-active",
            client_sequence=2,
            base_server_cursor=active.latest_server_cursor,
            base_object_revision=active.object_revision,
            base_object_hash=active.object_hash,
            object_revision=2,
            payload={"title": "Must conflict", "content": "Already active."},
            payload_hash="sha256:restore-active",
            routing_metadata={"restore_intent": True},
        ),
    )

    assert result.accepted == []
    assert len(result.conflicts) == 1
    stored_note = chacha_db.get_note_by_id("note-1")
    assert stored_note is not None
    assert stored_note["title"] == "Trip notes"


def test_restore_intent_upsert_cannot_create_a_missing_note(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    result = _push_one(
        sync_service,
        _note_envelope(
            client_envelope_id="env-restore-missing",
            payload={"title": "Must conflict", "content": "No tombstone exists."},
            payload_hash="sha256:restore-missing",
            routing_metadata={"restore_intent": True},
        ),
    )

    assert result.accepted == []
    assert len(result.conflicts) == 1
    assert chacha_db.get_note_by_id("note-1", include_deleted=True) is None


def test_remote_ingestion_version_precondition_is_ignored(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    result = _push_one(
        sync_service,
        _note_envelope(
            routing_metadata={
                "source": "notes-ingestion",
                "origin": "server",
                "server_device_id": "server-origin",
                "server_owner_user_id": "server-user-1",
                "notes_ingestion_expected_product_version": 999,
            },
        ),
    )

    assert [item.client_envelope_id for item in result.accepted] == ["env-create"]
    stored_note = chacha_db.get_note_by_id("note-1")
    assert stored_note is not None
    assert stored_note["title"] == "Trip notes"


def test_apply_failure_marks_accepted_envelope_failed_and_replayable(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_projection(*args, **kwargs):
        raise RuntimeError("projection unavailable")

    monkeypatch.setattr(chacha_db, "upsert_note_from_sync", _fail_projection)

    result = _push_one(sync_service, _note_envelope())

    assert [item.client_envelope_id for item in result.accepted] == ["env-create"]
    failed = sync_service.store.list_failed_applies("dataset-1")
    assert [item.client_envelope_id for item in failed] == ["env-create"]
    assert failed[0].apply_error_code == "notes_projection_failed"
    replayable = sync_service.store.list_accepted_envelopes_for_replay("dataset-1")
    assert [item.client_envelope_id for item in replayable] == ["env-create"]


def test_exact_retry_of_failed_create_retries_materialization(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_upsert = chacha_db.upsert_note_from_sync
    attempts = 0

    def _fail_once_then_project(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("projection unavailable")
        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(chacha_db, "upsert_note_from_sync", _fail_once_then_project)
    envelope = _note_envelope()

    first = _push_one(sync_service, envelope)
    second = _push_one(sync_service, envelope)

    assert [item.client_envelope_id for item in first.accepted] == ["env-create"]
    assert [item.client_envelope_id for item in second.accepted] == ["env-create"]
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    assert [(item.client_envelope_id, item.apply_status) for item in stored] == [
        ("env-create", "applied")
    ]
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert attempts == 2


def test_exact_retry_after_object_state_update_and_failed_applied_mark_completes(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    update = _note_envelope(
        client_envelope_id="env-update",
        client_sequence=2,
        base_server_cursor=base.latest_server_cursor,
        base_object_revision=base.object_revision,
        base_object_hash=base.object_hash,
        object_revision=2,
        payload={
            "title": "Trip notes revised",
            "content": "Updated outline.",
        },
        payload_hash="sha256:note-v2",
    )
    original_mark = sync_service.store.mark_envelope_apply_status
    failed_once = False

    def _fail_first_applied_mark(server_cursor, *, apply_status, **kwargs):
        nonlocal failed_once
        if apply_status == "applied" and not failed_once:
            failed_once = True
            raise RuntimeError("apply status unavailable")
        return original_mark(server_cursor, apply_status=apply_status, **kwargs)

    monkeypatch.setattr(
        sync_service.store,
        "mark_envelope_apply_status",
        _fail_first_applied_mark,
    )

    first = _push_one(sync_service, update)
    second = _push_one(sync_service, update)

    assert [item.client_envelope_id for item in first.accepted] == ["env-update"]
    assert [item.client_envelope_id for item in second.accepted] == ["env-update"]
    assert first.conflicts == []
    assert second.conflicts == []
    assert sync_service.store.list_conflicts("dataset-1") == []
    stored = sync_service.store.list_envelopes_for_entity(
        "dataset-1",
        "notes.note",
        entity_id="note-1",
        limit=10,
    )
    assert sorted((item.client_envelope_id, item.apply_status) for item in stored) == [
        ("env-create", "applied"),
        ("env-update", "applied"),
    ]
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None
    assert state.object_revision == 2
    assert state.object_hash == "sha256:note-v2"
    note = chacha_db.get_note_by_id("note-1")
    assert note is not None
    assert note["title"] == "Trip notes revised"


@pytest.mark.parametrize("object_id", [None, "", 17])
@pytest.mark.parametrize("operation", ["upsert", "tombstone"])
def test_materializer_rejects_corrupt_stored_note_id_before_lookup(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    object_id,
    operation,
) -> None:
    _push_one(sync_service, _note_envelope())
    stored = sync_service.store.get_envelope_by_client_id("dataset-1", "env-create")
    assert stored is not None
    envelope = replace(stored, operation=operation)
    # Model construction rejects missing IDs; simulate a corrupted stored object explicitly.
    object.__setattr__(envelope, "object_id", object_id)
    before = chacha_db.get_note_by_id("note-1")
    state = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")

    def unexpected_access(*args, **kwargs):
        pytest.fail("Invalid note identity reached state or product access")

    monkeypatch.setattr(sync_service.store, "get_object_state", unexpected_access)
    monkeypatch.setattr(sync_service.store, "upsert_object_state", unexpected_access)
    monkeypatch.setattr(chacha_db, "upsert_note_from_sync", unexpected_access)
    monkeypatch.setattr(chacha_db, "tombstone_note_from_sync", unexpected_access)
    result = NotesMaterializer(chacha_db).apply(envelope, store=sync_service.store)
    assert result.status == "failed"
    assert result.message == "Stored notes.note envelope requires a non-empty string object ID"
    failed = sync_service.store.list_failed_applies("dataset-1")
    assert len(failed) == 1
    assert failed[0].apply_error_code == "notes_projection_failed"
    assert failed[0].apply_error_message == result.message
    assert chacha_db.get_note_by_id("note-1") == before
    monkeypatch.undo()
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == state


@pytest.mark.parametrize("object_id", [None, "", 17])
@pytest.mark.parametrize("operation", ["upsert", "tombstone"])
def test_direct_product_projection_rejects_corrupt_stored_note_id(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    object_id,
    operation,
) -> None:
    _push_one(sync_service, _note_envelope())
    stored = sync_service.store.get_envelope_by_client_id("dataset-1", "env-create")
    assert stored is not None
    envelope = replace(stored, operation=operation)
    object.__setattr__(envelope, "object_id", object_id)
    before = chacha_db.get_note_by_id("note-1")

    def unexpected_access(*args, **kwargs):
        pytest.fail("Invalid note identity reached product access")

    monkeypatch.setattr(chacha_db, "upsert_note_from_sync", unexpected_access)
    monkeypatch.setattr(chacha_db, "tombstone_note_from_sync", unexpected_access)
    with pytest.raises(ValueError, match="^Stored notes.note envelope requires a non-empty string object ID$"):
        NotesMaterializer(chacha_db).project_product(envelope, object_revision=2, conn=None)
    assert chacha_db.get_note_by_id("note-1") == before


def _successor(base: SyncObjectState, body: str, device: str = "device-1") -> SyncEnvelopeCreate:
    return replace(
        _note_envelope(
            client_envelope_id=f"edit-{body}",
            client_sequence=base.object_revision + 1,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=base.object_revision + 1,
            payload={"title": "Trip notes", "content": body},
            payload_hash=f"sha256:{body}",
        ),
        device_id=device,
    )


def _second_worker(tmp_path: Path, first: SyncV2Service) -> SyncV2Service:
    product = CharactersRAGDB(db_path=str(tmp_path / "ChaChaNotes.db"), client_id="server-user-1")
    return SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=first.adapters,
        materializers={"notes.note": NotesMaterializer(product)},
        settings=first.settings,
    )


def test_competing_note_workers_record_one_winner_and_one_conflict(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _push_one(sync_service, _note_envelope())
    store = sync_service.store
    base = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    second = _second_worker(tmp_path, sync_service)
    second.register_device(user_id="user-1", display_name="Phone", client_type="chatbook", device_id="device-2")
    ready = Barrier(2)
    insert = SyncV2Store.insert_envelope

    def synchronized_insert(worker_store: SyncV2Store, envelope: SyncEnvelopeCreate) -> SyncEnvelope:
        if envelope.status == "accepted":
            ready.wait(timeout=10)
        return insert(worker_store, envelope)

    monkeypatch.setattr(SyncV2Store, "insert_envelope", synchronized_insert)

    def push(worker: SyncV2Service, edit: SyncEnvelopeCreate) -> SyncPushResult:
        assert edit.device_id is not None
        return worker.push(user_id="user-1", dataset_id="dataset-1", device_id=edit.device_id, envelopes=[edit])

    edits = [_successor(base, "left"), _successor(base, "right", "device-2")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(push, [sync_service, second], edits))

    assert all(not result.rejected for result in results)
    (winner,) = [item for result in results for item in result.accepted]
    (loser,) = [item for result in results for item in result.conflicts]
    assert winner.apply_status == "applied"
    assert {winner.client_envelope_id, loser.client_envelope_id} == {"edit-left", "edit-right"}
    (conflict,) = store.list_conflicts("dataset-1")
    assert conflict.conflict_type == "whole_object_conflict"
    stored = store.get_envelope_by_server_cursor(winner.server_sequence)
    assert stored is not None and stored.apply_status == "applied"
    state = store.get_object_state("dataset-1", "notes.note", "note-1")
    note = chacha_db.get_note_by_id("note-1")
    assert state is not None and note is not None
    assert note["content"] == stored.payload["content"]
    assert state.object_hash == stored.payload_hash == f"sha256:{note['content']}"
    assert state.object_revision == note["version"] == 2
    assert state.latest_server_cursor == winner.server_sequence


@pytest.mark.parametrize("interrupt", ["product", "checkpoint"])
def test_note_worker_repair_recovers_one_projection_and_ignores_late_snapshot(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: str,
) -> None:
    _push_one(sync_service, _note_envelope())
    store = sync_service.store
    base = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("interrupted")

    with monkeypatch.context() as fault:
        if interrupt == "product":
            fault.setattr(chacha_db, "upsert_note_from_sync", fail)
        else:
            fault.setattr(store.db, "upsert_object_state", fail)
        _push_one(sync_service, _successor(base, "winner"))
    (snapshot,) = store.list_failed_applies("dataset-1")
    assert store.get_object_state("dataset-1", "notes.note", "note-1") == base
    before = chacha_db.get_note_by_id("note-1")
    assert before is not None and before["version"] == (1 if interrupt == "product" else 2)

    second = _second_worker(tmp_path, sync_service)
    result = second.repair(user_id="user-1", dataset_id="dataset-1", failed_only=True)
    assert result.applied_count == 1
    after = chacha_db.get_note_by_id("note-1")
    assert after is not None and after["content"] == "winner"
    if interrupt == "checkpoint":
        assert after["last_modified"] == before["last_modified"]
    state = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None and state.latest_server_cursor == snapshot.server_cursor
    assert state.object_hash == "sha256:winner"
    assert state.object_revision == after["version"] == 2

    _push_one(second, _successor(state, "later"))
    sync_service._materialize_envelope(snapshot)
    latest = chacha_db.get_note_by_id("note-1")
    assert latest is not None and latest["content"] == "later"
    assert snapshot.server_cursor is not None
    prior = store.get_envelope_by_server_cursor(snapshot.server_cursor)
    assert prior is not None and prior.apply_status == "applied"
    assert store.list_conflicts("dataset-1") == []


def test_note_worker_repair_does_not_revert_intervening_native_edit(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a Sync write already committed to the product DB before a lost checkpoint, repair completes the checkpoint without reverting a newer native edit."""
    _push_one(sync_service, _note_envelope())
    store = sync_service.store
    base = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint unavailable")

    with monkeypatch.context() as fault:
        fault.setattr(store.db, "upsert_object_state", fail)
        _push_one(sync_service, _successor(base, "winner"))
    chacha_db.update_note(note_id="note-1", update_data={"content": "newer"}, expected_version=2)
    result = sync_service.repair(user_id="user-1", dataset_id="dataset-1", failed_only=True)
    latest = chacha_db.get_note_by_id("note-1")
    assert latest is not None and latest["content"] == "newer" and latest["version"] == 3
    assert result.applied_count == 1
    assert result.conflict_count == 0
    state = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None and state.object_revision == 2 and state.object_hash == "sha256:winner"
    assert store.list_conflicts("dataset-1") == []


def test_pre_projection_native_edit_conflict_resolves_via_overwrite(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    """Divergent product writes record whole_object_conflict and resolve cleanly via action='overwrite'."""
    _push_one(sync_service, _note_envelope())
    store = sync_service.store
    base = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None

    chacha_db.update_note(note_id="note-1", update_data={"content": "local-diverge"}, expected_version=1)
    _push_one(sync_service, _successor(base, "peer-competing"))
    conflicts = store.list_conflicts("dataset-1")
    assert [item.conflict_type for item in conflicts] == ["whole_object_conflict"]
    local = chacha_db.get_note_by_id("note-1")
    assert local is not None and local["content"] == "local-diverge" and local["version"] == 2

    resolution_env = _note_envelope(
        client_envelope_id="env-resolve-overwrite",
        client_sequence=99,
        base_server_cursor=base.latest_server_cursor,
        base_object_revision=base.object_revision,
        base_object_hash=base.object_hash,
        object_revision=2,
        payload={"title": "Base", "content": "resolved-winner"},
        payload_hash="sha256:resolved-winner",
    )
    resolved = sync_service.resolve_conflict(
        user_id="user-1",
        dataset_id="dataset-1",
        conflict_id=conflicts[0].conflict_id,
        action="overwrite",
        resolution_envelope=resolution_env,
        resolved_by_device_id="device-1",
        notes="owner chose resolved-winner",
    )
    assert resolved.status == "resolved"
    after_resolve = chacha_db.get_note_by_id("note-1")
    assert after_resolve is not None and after_resolve["content"] == "resolved-winner" and after_resolve["version"] == 2
    state = store.get_object_state("dataset-1", "notes.note", "note-1")
    assert state is not None and state.object_revision == 2 and state.object_hash == "sha256:resolved-winner"

    # Subsequent peer edits succeed once the dataset is unblocked and versions are aligned.
    _push_one(sync_service, _successor(state, "after-resolve"))
    final_note = chacha_db.get_note_by_id("note-1")
    assert final_note is not None and final_note["content"] == "after-resolve" and final_note["version"] == 3


def test_peer_restore_after_satisfied_unheld_tombstone_and_offline_purge(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    """Peer restore_intent succeeds after §5.4 satisfied unheld tombstones unless the identity was purged."""
    store = sync_service.store

    # 1) Absent server row -> satisfied unheld tombstone -> peer restore succeeds
    tombstone_absent = _note_envelope(
        client_envelope_id="env-tomb-absent",
        client_sequence=10,
        object_id="note-absent",
        operation="tombstone",
        object_revision=1,
        payload={"deleted_at": "2026-05-23T18:01:00+00:00", "reason": "user_deleted"},
        payload_hash="sha256:tomb-absent",
        deleted=True,
    )
    _push_one(sync_service, tombstone_absent)
    tomb_state = store.get_object_state("dataset-1", "notes.note", "note-absent")
    assert tomb_state is not None and tomb_state.deleted is True
    assert chacha_db.get_note_by_id("note-absent", include_deleted=True) is None

    restore_absent = _note_envelope(
        client_envelope_id="env-restore-absent",
        client_sequence=11,
        object_id="note-absent",
        operation="upsert",
        base_server_cursor=tomb_state.latest_server_cursor,
        base_object_revision=tomb_state.object_revision,
        base_object_hash=tomb_state.object_hash,
        object_revision=2,
        payload={"title": "Restored", "content": "back from trash"},
        payload_hash="sha256:restored-absent",
        routing_metadata={"restore_intent": True},
    )
    _push_one(sync_service, restore_absent)
    restored = chacha_db.get_note_by_id("note-absent")
    assert restored is not None and restored["content"] == "back from trash" and restored["version"] == 2
    assert store.list_conflicts("dataset-1") == []

    # 2) Pre-Sync locally trashed row (version=2) -> satisfied tombstone (rev=1) -> peer restore succeeds
    chacha_db.add_note(title="Local", content="pre-sync", note_id="note-trashed")
    chacha_db.soft_delete_note(note_id="note-trashed", expected_version=1)
    tombstone_trashed = _note_envelope(
        client_envelope_id="env-tomb-trashed",
        client_sequence=12,
        object_id="note-trashed",
        operation="tombstone",
        object_revision=1,
        payload={"deleted_at": "2026-05-23T18:03:00+00:00", "reason": "user_deleted"},
        payload_hash="sha256:tomb-trashed",
        deleted=True,
    )
    _push_one(sync_service, tombstone_trashed)
    trashed_state = store.get_object_state("dataset-1", "notes.note", "note-trashed")
    assert trashed_state is not None and trashed_state.deleted is True
    restore_trashed = _note_envelope(
        client_envelope_id="env-restore-trashed",
        client_sequence=13,
        object_id="note-trashed",
        operation="upsert",
        base_server_cursor=trashed_state.latest_server_cursor,
        base_object_revision=trashed_state.object_revision,
        base_object_hash=trashed_state.object_hash,
        object_revision=2,
        payload={"title": "Restored Trashed", "content": "alive again"},
        payload_hash="sha256:restored-trashed",
        routing_metadata={"restore_intent": True},
    )
    _push_one(sync_service, restore_trashed)
    restored_trashed = chacha_db.get_note_by_id("note-trashed")
    assert restored_trashed is not None and restored_trashed["content"] == "alive again"

    # 3) Offline purged identity blocks peer restore after satisfied tombstone
    tombstone_purged = _note_envelope(
        client_envelope_id="env-tomb-purged",
        client_sequence=14,
        object_id="note-purged",
        operation="tombstone",
        object_revision=1,
        payload={"deleted_at": "2026-05-23T18:05:00+00:00", "reason": "user_deleted"},
        payload_hash="sha256:tomb-purged",
        deleted=True,
    )
    _push_one(sync_service, tombstone_purged)
    purged_state = store.get_object_state("dataset-1", "notes.note", "note-purged")
    assert purged_state is not None
    with chacha_db.transaction() as conn:
        conn.execute(
            "INSERT INTO notes_purged_identities(owner_user_id, note_id, dataset_id, incarnation, purge_id) VALUES (?, ?, ?, ?, ?)",
            (chacha_db.client_id, "note-purged", "dataset-1", "inc-1", "purge-1"),
        )
    restore_purged = _note_envelope(
        client_envelope_id="env-restore-purged",
        client_sequence=15,
        object_id="note-purged",
        operation="upsert",
        base_server_cursor=purged_state.latest_server_cursor,
        base_object_revision=purged_state.object_revision,
        base_object_hash=purged_state.object_hash,
        object_revision=2,
        payload={"title": "Cannot Resurrect", "content": "blocked"},
        payload_hash="sha256:restore-purged",
        routing_metadata={"restore_intent": True},
    )
    _push_one(sync_service, restore_purged)
    assert chacha_db.get_note_by_id("note-purged", include_deleted=True) is None
    assert [item.conflict_type for item in store.list_conflicts("dataset-1")] == ["whole_object_conflict"]


def test_same_version_replacement_note_blocks_peer_edit(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    """A same-version replacement note after hard_delete must not be silently overwritten by a peer edit."""
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    chacha_db.note_store.delete_note("note-1", hard_delete=True)
    chacha_db.add_note(title="Replacement", content="brand-new-local", note_id="note-1")

    _push_one(sync_service, _successor(base, "peer-overwrite"))

    row = chacha_db.get_note_by_id("note-1")
    assert row is not None and row["title"] == "Replacement" and row["content"] == "brand-new-local"
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == base
    assert [item.conflict_type for item in sync_service.store.list_conflicts("dataset-1")] == ["whole_object_conflict"]


def test_same_version_trash_with_changed_content_cannot_accept_a_peer_edit(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _note_envelope())
    base = sync_service.store.get_object_state("dataset-1", "notes.note", "note-1")
    assert base is not None
    chacha_db.soft_delete_note(note_id="note-1", expected_version=base.object_revision)
    with chacha_db.transaction() as conn:
        conn.execute("UPDATE notes SET content = ? WHERE id = ?", ("replacement", "note-1"))

    _push_one(sync_service, _successor(base, "peer"))

    row = chacha_db.get_note_by_id("note-1", include_deleted=True)
    assert row is not None and row["deleted"] and row["content"] == "replacement"
    assert sync_service.store.get_object_state("dataset-1", "notes.note", "note-1") == base
    assert [item.conflict_type for item in sync_service.store.list_conflicts("dataset-1")] == ["whole_object_conflict"]
