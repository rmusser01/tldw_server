"""Sync chat materialization and local authority boundary regressions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chat.assistant_startup import AssistantStartup, encode_assistant_startup
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Persona.conversation_admission import PersonaAdmissionError, require_current_persona
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.materializers.chat import (
    ChatConversationMaterializer,
    ChatMessageMaterializer,
)
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.security import (
    server_trusted_encryption_status_from_config,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    SyncServerOriginMaterializationError,
    capture_server_origin_mutation,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.DB_Management.test_conversation_assistant_startup import db_factory as db_factory


def _ready_encryption():
    return server_trusted_encryption_status_from_config(
        mode="managed_storage",
        server_trusted_enabled=True,
        auth_mode="multi_user",
    )


@pytest.fixture()
def chacha_db(tmp_path: Path, request: pytest.FixtureRequest):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if getattr(request, "param", None) == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id="server-user-1", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


@pytest.fixture()
def sync_store(tmp_path: Path) -> SyncV2Store:
    return SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"))


@pytest.fixture()
def sync_service(
    sync_store: SyncV2Store,
    chacha_db: CharactersRAGDB,
) -> SyncV2Service:
    registry = SyncAdapterRegistry(
        [
            StaticSyncAdapter(domain="chat.conversation", supported_adapter_versions={1}),
            StaticSyncAdapter(domain="chat.message", supported_adapter_versions={1}),
        ]
    )
    service = SyncV2Service(
        store=sync_store,
        adapters=registry,
        materializers={
            "chat.conversation": ChatConversationMaterializer(chacha_db),
            "chat.message": ChatMessageMaterializer(chacha_db),
        },
        clock=lambda: "2026-05-23T18:12:00+00:00",
        id_factory=lambda prefix: f"{prefix}-generated",
        settings=SyncV2Settings(
            supported_domains=["chat.conversation", "chat.message"],
            operations={
                "chat.conversation": ["upsert", "tombstone"],
                "chat.message": ["append", "tombstone"],
            },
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
        domains=["chat.conversation", "chat.message"],
    )
    return service


def _conversation_envelope(**overrides) -> SyncEnvelopeCreate:
    payload = {
        "dataset_id": "dataset-1",
        "client_envelope_id": "env-conv-create",
        "domain": "chat.conversation",
        "operation": "upsert",
        "object_id": "conv-1",
        "device_id": "device-1",
        "client_sequence": 1,
        "schema_version": 1,
        "object_revision": 1,
        "payload": {
            "title": "Planning chat",
            "assistant_kind": "persona",
            "assistant_id": "sync-assistant",
            "state": "active",
        },
        "payload_hash": "sha256:conv-v1",
        "created_at_client": "2026-05-23T18:12:44+00:00",
        "deleted": False,
        "encryption_metadata": {"policy": "server_trusted_v1"},
    }
    payload.update(overrides)
    return SyncEnvelopeCreate(**payload)


def _message_envelope(**overrides) -> SyncEnvelopeCreate:
    payload = {
        "dataset_id": "dataset-1",
        "client_envelope_id": "env-msg-create",
        "domain": "chat.message",
        "operation": "append",
        "object_id": "msg-1",
        "device_id": "device-1",
        "client_sequence": 2,
        "schema_version": 1,
        "object_revision": 1,
        "payload": {
            "conversation_id": "conv-1",
            "sender": "user",
            "content": "First synced message",
            "timestamp": "2026-05-23T18:13:00+00:00",
        },
        "payload_hash": "sha256:msg-v1",
        "created_at_client": "2026-05-23T18:13:00+00:00",
        "deleted": False,
        "encryption_metadata": {"policy": "server_trusted_v1"},
    }
    payload.update(overrides)
    return SyncEnvelopeCreate(**payload)


def _push_one(service: SyncV2Service, envelope: SyncEnvelopeCreate):
    return service.push(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        envelopes=[envelope],
    )


@pytest.mark.parametrize("key", ["assistant_startup", "assistant_startup_json"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("complete_identity", [False, True])
def test_sync_forged_origin_cannot_create_or_restore_local_authority(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, key: str, existing: bool, complete_identity: bool,
) -> None:
    """Only the actual resulting binding decides whether a preexisting origin survives."""
    origin = AssistantStartup(source="explicit")
    forged = AssistantStartup(source="workspace_default", workspace_id="remote-forged-origin", workspace_version=777)
    raw = None
    if existing:
        chacha_db.add_conversation(
            {"id": "conv-1", "assistant_kind": "persona", "assistant_id": "sync-assistant"},
            assistant_startup=origin,
        )
        raw = chacha_db.get_conversation_by_id("conv-1")["assistant_startup_json"]
    payload = {"title": "Remote", key: forged.model_dump() if key == "assistant_startup" else encode_assistant_startup(forged)}
    if complete_identity:
        payload.update(assistant_kind="persona", assistant_id="sync-assistant")
    result = _push_one(sync_service, _conversation_envelope(payload=payload))
    assert len(result.accepted) == 1
    row = chacha_db.get_conversation_by_id("conv-1")
    assert row["title"] == "Remote"
    assert row["assistant_startup_json"] == (raw if complete_identity else None)
    # A payload that names no assistant is stored as no assistant, never as a placeholder.
    assert (row["assistant_kind"], row["assistant_id"]) == (
        ("persona", "sync-assistant") if complete_identity else (None, None)
    )
    replay = _push_one(sync_service, _conversation_envelope(payload=payload))
    assert not replay.conflicts
    assert chacha_db.get_conversation_by_id("conv-1")["assistant_startup_json"] == (raw if complete_identity else None)


def test_upsert_without_an_assistant_keeps_an_existing_plain_conversation_plain(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB,
) -> None:
    """A rename that names no assistant leaves a plain chat plain."""
    chacha_db.add_conversation({"id": "conv-1", "character_id": None, "title": "Plain"})
    result = _push_one(sync_service, _conversation_envelope(payload={"title": "Renamed remotely"}))
    assert len(result.accepted) == 1
    row = chacha_db.get_conversation_by_id("conv-1")
    assert row["title"] == "Renamed remotely"
    assert (row["assistant_kind"], row["assistant_id"], row["character_id"]) == (None, None, None)


def test_upsert_without_an_assistant_creates_a_plain_conversation(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB,
) -> None:
    """A chat first seen through Sync with no assistant is a plain chat, not persona ``sync-v2`` (#3182).

    The placeholder named a persona that does not exist, so every request that
    checks the chat's persona answered 404 ``persona_not_found``.
    """
    result = _push_one(sync_service, _conversation_envelope(payload={"title": "From the laptop"}))

    assert [item.apply_status for item in result.accepted] == ["applied"]
    row = chacha_db.get_conversation_by_id("conv-1")
    assert (row["assistant_kind"], row["assistant_id"], row["character_id"]) == (None, None, None)
    assert row["persona_memory_mode"] is None
    assert require_current_persona(chacha_db, owner_id=chacha_db.owner_user_id, conversation=row) is None


def test_upsert_without_an_assistant_clears_a_placeholder_an_older_server_stored(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB,
) -> None:
    """A row that already holds the old placeholder becomes plain on its next upsert that names no assistant."""
    chacha_db.add_conversation({"id": "conv-1", "assistant_kind": "persona", "assistant_id": "sync-v2", "title": "Old"})
    with pytest.raises(PersonaAdmissionError) as stuck:
        require_current_persona(
            chacha_db, owner_id=chacha_db.owner_user_id, conversation=chacha_db.get_conversation_by_id("conv-1"),
        )
    assert stuck.value.code == "persona_not_found"

    result = _push_one(sync_service, _conversation_envelope(payload={"title": "Renamed remotely"}))

    assert [item.apply_status for item in result.accepted] == ["applied"]
    row = chacha_db.get_conversation_by_id("conv-1")
    assert row["title"] == "Renamed remotely"
    assert (row["assistant_kind"], row["assistant_id"], row["character_id"]) == (None, None, None)
    assert require_current_persona(chacha_db, owner_id=chacha_db.owner_user_id, conversation=row) is None


def test_upsert_that_names_an_assistant_is_stored_as_named(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB,
) -> None:
    """A named persona is kept as sent, even one this server does not know."""
    result = _push_one(
        sync_service,
        _conversation_envelope(payload={"title": "Named", "assistant_kind": "persona", "assistant_id": "sync-v2-custom"}),
    )

    assert [item.apply_status for item in result.accepted] == ["applied"]
    row = chacha_db.get_conversation_by_id("conv-1")
    assert (row["assistant_kind"], row["assistant_id"]) == ("persona", "sync-v2-custom")


@pytest.mark.parametrize("existing", [False, True], ids=["new-chat", "repaired-chat"])
def test_upsert_naming_the_retired_placeholder_is_stored_as_a_plain_chat(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, existing: bool,
) -> None:
    """The placeholder reached the log, so a payload can still carry it; it must not come back (#3182).

    A rename through the server API was built from the stored row, placeholder
    included. A device that received such an envelope echoes it, and a replay
    of the log meets it again. Read as a real persona it would undo the
    migration that cleared the stored rows.
    """
    if existing:
        chacha_db.add_conversation({"id": "conv-1", "character_id": None, "title": "Repaired"})
    payload = {"title": "Echoed", "assistant_kind": "persona", "assistant_id": "sync-v2", "persona_memory_mode": "read_only"}

    result = _push_one(sync_service, _conversation_envelope(payload=payload))

    assert [item.apply_status for item in result.accepted] == ["applied"]
    row = chacha_db.get_conversation_by_id("conv-1")
    assert row["title"] == "Echoed"
    assert (row["assistant_kind"], row["assistant_id"], row["character_id"], row["persona_memory_mode"]) == (
        None, None, None, None,
    )
    assert require_current_persona(chacha_db, owner_id=chacha_db.owner_user_id, conversation=row) is None


@pytest.mark.parametrize("profile_deleted", [False, True], ids=["live-persona", "deleted-persona"])
def test_upsert_naming_a_real_persona_with_the_placeholder_id_keeps_it(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, profile_deleted: bool,
) -> None:
    """An owner who has, or had, a persona with exactly that id is naming their own persona."""
    chacha_db.create_persona_profile(
        {"id": "sync-v2", "user_id": chacha_db.owner_user_id, "name": "Really mine", "deleted": profile_deleted}
    )
    payload = {"title": "Mine", "assistant_kind": "persona", "assistant_id": "sync-v2", "persona_memory_mode": "read_only"}

    result = _push_one(sync_service, _conversation_envelope(payload=payload))

    assert [item.apply_status for item in result.accepted] == ["applied"]
    row = chacha_db.get_conversation_by_id("conv-1")
    assert (row["assistant_kind"], row["assistant_id"], row["persona_memory_mode"]) == ("persona", "sync-v2", "read_only")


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


def test_chat_conversation_upsert_update_and_tombstone_project_to_chacha(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    create = _push_one(sync_service, _conversation_envelope())

    assert [item.client_envelope_id for item in create.accepted] == ["env-conv-create"]
    created = chacha_db.get_conversation_by_id("conv-1")
    assert created is not None
    assert created["title"] == "Planning chat"
    assert created["assistant_kind"] == "persona"
    assert created["assistant_id"] == "sync-assistant"
    assert created["client_id"] == chacha_db.client_id

    base = sync_service.store.get_object_state("dataset-1", "chat.conversation", "conv-1")
    assert base is not None
    update = _push_one(
        sync_service,
        _conversation_envelope(
            client_envelope_id="env-conv-update",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={
                "title": "Planning chat revised",
                "assistant_kind": "persona",
                "assistant_id": "sync-assistant",
                "state": "archived",
            },
            payload_hash="sha256:conv-v2",
        ),
    )

    assert [item.client_envelope_id for item in update.accepted] == ["env-conv-update"]
    updated = chacha_db.get_conversation_by_id("conv-1")
    assert updated is not None
    assert updated["title"] == "Planning chat revised"
    assert updated["state"] == "resolved"

    current = sync_service.store.get_object_state("dataset-1", "chat.conversation", "conv-1")
    assert current is not None
    tombstone = _push_one(
        sync_service,
        _conversation_envelope(
            client_envelope_id="env-conv-delete",
            client_sequence=3,
            operation="tombstone",
            base_server_cursor=current.latest_server_cursor,
            base_object_revision=current.object_revision,
            base_object_hash=current.object_hash,
            object_revision=3,
            payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:conv-delete",
            deleted=True,
        ),
    )

    assert [item.client_envelope_id for item in tombstone.accepted] == ["env-conv-delete"]
    assert chacha_db.get_conversation_by_id("conv-1") is None
    deleted = chacha_db.get_conversation_by_id("conv-1", include_deleted=True)
    assert deleted is not None
    assert bool(deleted["deleted"]) is True
    state = sync_service.store.get_object_state("dataset-1", "chat.conversation", "conv-1")
    assert state is not None
    assert state.deleted is True
    assert state.object_revision == 3


@pytest.mark.parametrize("operation", ["upsert", "held", "unheld"])
def test_chat_projection_busy_leaves_accepted_envelope_replayable(sync_service, db_factory, operation):
    product, blocker = db_factory(), db_factory()
    sync_service.materializers["chat.conversation"] = ChatConversationMaterializer(product)
    store = sync_service.store
    dataset, domain, chat_id = "dataset-1", "chat.conversation", "conv-1"

    envelope = _conversation_envelope()
    if operation == "held":
        assert [row.apply_status for row in _push_one(sync_service, envelope).accepted] == ["applied"]
    elif operation == "unheld":
        product.add_conversation({"id": chat_id, "title": "Local copy"})
    before = product.get_conversation_by_id(chat_id, include_deleted=True)
    state = store.get_object_state(dataset, domain, chat_id)
    if operation != "upsert":
        envelope = _conversation_envelope(
            client_envelope_id="env-delete", client_sequence=2, operation="tombstone", deleted=True,
            payload={}, payload_hash="sha256:delete", object_revision=2,
            base_server_cursor=state.latest_server_cursor if state else None,
            base_object_revision=state.object_revision if state else None,
            base_object_hash=state.object_hash if state else None,
        )

    if product.backend_type.value == "postgresql":
        with product.transaction() as conn:
            conn.execute("SET lock_timeout = '100ms'")
    else:
        product.get_connection().execute("PRAGMA busy_timeout = 0")

    with blocker._keyword_publication():
        pushed = _push_one(sync_service, envelope)
        assert not pushed.conflicts and not pushed.rejected
        assert [(item.apply_status, item.apply_error_code) for item in pushed.accepted] == [
            ("failed", "sync_projection_busy"),
        ]
        assert store.get_object_state(dataset, domain, chat_id) == state
        assert product.get_conversation_by_id(chat_id, include_deleted=True) == before

    replayed = _push_one(sync_service, envelope)
    assert [(item.server_sequence, item.apply_status) for item in replayed.accepted] == [
        (pushed.accepted[0].server_sequence, "applied"),
    ]
    stored = next(
        item for item in store.list_envelopes_for_entity(dataset, domain, entity_id=chat_id, limit=10)
        if item.client_envelope_id == envelope.client_envelope_id
    )
    assert (stored.object_id, stored.payload, stored.payload_hash) == (chat_id, envelope.payload, envelope.payload_hash)
    state = store.get_object_state(dataset, domain, chat_id)
    assert (state.latest_server_cursor, state.object_revision, state.deleted) == (
        stored.server_cursor, envelope.object_revision, envelope.deleted,
    )
    projected = product.get_conversation_by_id(chat_id, include_deleted=True)
    assert (projected["version"], bool(projected["deleted"])) == (envelope.object_revision, envelope.deleted)


@pytest.mark.parametrize("operation", ["upsert", "held", "unheld", "protected"])
def test_server_origin_chat_capture_preserves_outcome_after_committed_cleanup_fault(
    sync_service, chacha_db, monkeypatch, operation,
):
    profile = sync_service.bootstrap_profile(
        user_id="user-1", mode="server_frontend", device_id="frontend-device",
        requested_domains=["chat.conversation", "chat.message"],
    )
    assert profile.active_dataset_id is not None
    chat_id = "capture-chat"

    def capture(mutation):
        return capture_server_origin_mutation(
            sync_service, user_id="user-1", domain="chat.conversation", operation=mutation,
            object_id=chat_id, payload={"title": "Captured"} if mutation == "upsert" else {}, source="server_api",
        )

    if operation == "held":
        assert capture("upsert").envelope.apply_status == "applied"
    elif operation in {"unheld", "protected"}:
        chacha_db.add_conversation({"id": chat_id, "title": "Local copy"})
        if operation == "protected":
            with chacha_db.transaction() as conn:
                conn.execute("UPDATE conversations SET native_bundle_json = ? WHERE id = ?", ("{}", chat_id))

    raw = chacha_db.get_connection()
    refresh = raw._refresh_publication_authorizer
    faults = []

    def fail_committed_cleanup():
        admission = raw._publication_control
        if admission.native_outcome == "committed":
            faults.append(admission.native_outcome)
            raise RuntimeError("controlled checkout cleanup failure")
        refresh()

    monkeypatch.setattr(raw, "_refresh_publication_authorizer", fail_committed_cleanup)
    if operation == "protected":
        with pytest.raises(SyncServerOriginMaterializationError) as capture_error:
            capture("tombstone")
        assert capture_error.value.envelope.apply_status == "conflict"
    else:
        captured = capture("upsert" if operation == "upsert" else "tombstone")
        assert captured.envelope.apply_status == "applied"

    assert faults == ["committed"] and chacha_db.get_connection() is not raw
    row = chacha_db.get_conversation_by_id(chat_id, include_deleted=True)
    state = sync_service.store.get_object_state(profile.active_dataset_id, "chat.conversation", chat_id)
    if operation == "protected":
        assert state is None
        assert (row["native_bundle_json"], bool(row["deleted"])) == ("{}", False)
    else:
        assert (state.latest_server_cursor, state.object_revision, state.deleted) == (
            captured.envelope.server_cursor, row["version"], operation != "upsert",
        )
        assert bool(row["deleted"]) is state.deleted


def test_stale_conversation_base_conflicts_without_overwriting_projection(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    base = sync_service.store.get_object_state("dataset-1", "chat.conversation", "conv-1")
    assert base is not None
    _push_one(
        sync_service,
        _conversation_envelope(
            client_envelope_id="env-conv-current",
            client_sequence=2,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"title": "Server winner", "assistant_kind": "persona", "assistant_id": "sync-assistant"},
            payload_hash="sha256:conv-current",
        ),
    )

    stale = _push_one_through_materializer_conflict(
        sync_service,
        _conversation_envelope(
            client_envelope_id="env-conv-stale",
            client_sequence=3,
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=3,
            payload={"title": "Stale edit", "assistant_kind": "persona", "assistant_id": "sync-assistant"},
            payload_hash="sha256:conv-stale",
        ),
        monkeypatch,
    )

    assert stale.accepted == []
    assert [item.client_envelope_id for item in stale.conflicts] == ["env-conv-stale"]
    conversation = chacha_db.get_conversation_by_id("conv-1")
    assert conversation is not None
    assert conversation["title"] == "Server winner"
    conflicts = sync_service.store.list_conflicts("dataset-1")
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == "whole_object_conflict"


def test_chat_message_append_dedupes_same_payload_and_conflicts_divergent_stable_id(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    first = _push_one(sync_service, _message_envelope())

    assert [item.client_envelope_id for item in first.accepted] == ["env-msg-create"]
    stored = chacha_db.get_message_by_id("msg-1")
    assert stored is not None
    assert stored["conversation_id"] == "conv-1"
    assert stored["content"] == "First synced message"
    metadata = chacha_db.get_message_metadata("msg-1")
    assert metadata is not None
    assert metadata["extra"]["sync_v2"]["stable_message_id"] == "msg-1"
    assert metadata["extra"]["sync_v2"]["payload_hash"] == "sha256:msg-v1"

    duplicate = _push_one_through_materializer_conflict(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-duplicate",
            client_sequence=3,
        ),
        monkeypatch,
    )

    assert [item.client_envelope_id for item in duplicate.accepted] == ["env-msg-duplicate"]
    assert chacha_db.count_messages_for_conversation("conv-1", include_deleted=True) == 1

    divergent = _push_one_through_materializer_conflict(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-divergent",
            client_sequence=4,
            payload={
                "conversation_id": "conv-1",
                "sender": "assistant",
                "content": "Conflicting synced message",
                "timestamp": "2026-05-23T18:14:00+00:00",
            },
            payload_hash="sha256:msg-v2",
        ),
        monkeypatch,
    )

    assert divergent.accepted == []
    assert [item.client_envelope_id for item in divergent.conflicts] == ["env-msg-divergent"]
    versions = chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)
    assert len(versions) == 2
    assert {item["content"] for item in versions} == {
        "First synced message",
        "Conflicting synced message",
    }
    assert any(item["id"] != "msg-1" for item in versions)
    conflicts = sync_service.store.list_conflicts("dataset-1")
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == "message_stable_id_conflict"
    assert conflicts[0].metadata["stable_message_id"] == "msg-1"


def test_divergent_message_conflicts_even_when_existing_metadata_is_missing(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _push_one(sync_service, _message_envelope())
    base = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert base is not None
    chacha_db.execute_query("DELETE FROM message_metadata WHERE message_id = ?", ("msg-1",), commit=True)

    divergent = _push_one_through_materializer_conflict(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-divergent-missing-meta",
            client_sequence=4,
            payload={
                "conversation_id": "conv-1",
                "sender": "assistant",
                "content": "Conflicting synced message",
                "timestamp": "2026-05-23T18:14:00+00:00",
            },
            payload_hash="sha256:msg-v2",
        ),
        monkeypatch,
    )

    assert divergent.accepted == []
    assert [item.client_envelope_id for item in divergent.conflicts] == [
        "env-msg-divergent-missing-meta"
    ]
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") == base
    versions = chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)
    assert len(versions) == 2
    assert any(item["id"] == "msg-1" for item in versions)
    assert any(item["id"] != "msg-1" for item in versions)


def test_message_metadata_write_failure_is_replayable_without_duplicate_rows(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata failure rolls back the message; retry inserts exactly one complete row."""
    _push_one(sync_service, _conversation_envelope())

    monkeypatch.setattr(chacha_db.message_store, "set_message_metadata_extra", lambda *args, **kwargs: False)
    first_attempt = _push_one(sync_service, _message_envelope())
    monkeypatch.undo()

    assert [item.client_envelope_id for item in first_attempt.accepted] == ["env-msg-create"]
    stored_envelope = next(
        item
        for item in sync_service.store.list_envelopes_for_entity(
            "dataset-1",
            "chat.message",
            entity_id="msg-1",
            limit=10,
        )
        if item.client_envelope_id == "env-msg-create"
    )
    assert stored_envelope.apply_status == "failed"
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") is None
    assert chacha_db.get_message_by_id("msg-1") is None
    assert chacha_db.count_messages_for_conversation("conv-1", include_deleted=True) == 0
    assert chacha_db.get_message_metadata("msg-1") is None

    retry = _push_one(sync_service, _message_envelope())

    assert [item.client_envelope_id for item in retry.accepted] == ["env-msg-create"]
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") is not None
    assert chacha_db.count_messages_for_conversation("conv-1", include_deleted=True) == 1
    metadata = chacha_db.get_message_metadata("msg-1")
    assert metadata is not None
    assert metadata["extra"]["sync_v2"]["payload_hash"] == "sha256:msg-v1"


def test_metadata_missing_physical_id_fallback_does_not_adopt_unrelated_local_message(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    chacha_db.add_message(
        {
            "id": "msg-1",
            "conversation_id": "conv-1",
            "sender": "assistant",
            "content": "Unrelated local message with the same physical ID",
            "timestamp": "2026-05-23T18:12:00+00:00",
        }
    )

    result = _push_one(sync_service, _message_envelope())

    assert result.accepted == []
    assert [item.client_envelope_id for item in result.conflicts] == ["env-msg-create"]
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") is None
    assert chacha_db.get_message_metadata("msg-1") is None
    versions = chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)
    assert len(versions) == 2
    assert any(item["content"] == "Unrelated local message with the same physical ID" for item in versions)
    assert any(item["content"] == "First synced message" for item in versions)


def test_retry_after_failed_message_conflict_status_keeps_conflict(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _push_one(sync_service, _message_envelope())
    base = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert base is not None

    original_mark = sync_service.store.mark_envelope_apply_status
    failed_once = False

    def _fail_first_conflict_mark(server_cursor: int, **kwargs):
        nonlocal failed_once
        if kwargs.get("apply_status") == "conflict" and not failed_once:
            failed_once = True
            raise RuntimeError("simulated conflict status failure")
        return original_mark(server_cursor, **kwargs)

    divergent = _message_envelope(
        client_envelope_id="env-msg-divergent",
        client_sequence=4,
        payload={
            "conversation_id": "conv-1",
            "sender": "assistant",
            "content": "Conflicting synced message",
            "timestamp": "2026-05-23T18:14:00+00:00",
        },
        payload_hash="sha256:msg-v2",
    )

    monkeypatch.setattr(sync_service.store, "mark_envelope_apply_status", _fail_first_conflict_mark)
    monkeypatch.setattr(
        sync_service.store.db,
        "_require_expected_current_head",
        lambda *args, **kwargs: None,
    )
    first_attempt = _push_one(sync_service, divergent)
    monkeypatch.undo()

    assert [item.client_envelope_id for item in first_attempt.accepted] == ["env-msg-divergent"]
    stored_envelope = next(
        item
        for item in sync_service.store.list_envelopes_for_entity(
            "dataset-1",
            "chat.message",
            entity_id="msg-1",
            limit=10,
        )
        if item.client_envelope_id == "env-msg-divergent"
    )
    assert stored_envelope.apply_status == "failed"
    assert len(chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)) == 2

    retry = _push_one(sync_service, divergent)

    assert retry.accepted == []
    assert [item.client_envelope_id for item in retry.conflicts] == ["env-msg-divergent"]
    conflicts = sync_service.store.list_conflicts("dataset-1")
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == "message_stable_id_conflict"
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") == base


def test_message_tombstone_soft_deletes_message_without_deleting_conversation(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _append_and_tombstone_message(sync_service, chacha_db)


def _append_and_tombstone_message(sync_service: SyncV2Service, chacha_db: CharactersRAGDB) -> None:
    """Apply the real envelopes and validate the resulting projection and conversation."""
    _push_one(sync_service, _message_envelope())
    base = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert base is not None

    result = _push_one(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-delete",
            client_sequence=3,
            operation="tombstone",
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"conversation_id": "conv-1", "deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:msg-delete",
            deleted=True,
        ),
    )

    assert [item.client_envelope_id for item in result.accepted] == ["env-msg-delete"]
    assert chacha_db.get_message_by_id("msg-1") is None
    deleted_message = chacha_db.get_message_by_id("msg-1", include_deleted=True)
    assert deleted_message is not None
    assert bool(deleted_message["deleted"]) is True
    conversation = chacha_db.get_conversation_by_id("conv-1")
    assert conversation is not None
    assert bool(conversation["deleted"]) is False


def test_message_tombstone_requires_matching_base_state(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _push_one(sync_service, _message_envelope())

    result = _push_one_through_materializer_conflict(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-delete-missing-base",
            client_sequence=3,
            operation="tombstone",
            object_revision=2,
            payload={"conversation_id": "conv-1", "deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:msg-delete",
            deleted=True,
        ),
        monkeypatch,
    )

    assert result.accepted == []
    assert [item.client_envelope_id for item in result.conflicts] == [
        "env-msg-delete-missing-base"
    ]
    assert chacha_db.get_message_by_id("msg-1") is not None
    conflicts = sync_service.store.list_conflicts("dataset-1")
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == "message_base_conflict"


def test_message_tombstone_deletes_canonical_projection_when_conflict_sorts_first(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _push_one(
        sync_service,
        _message_envelope(
            payload={
                "conversation_id": "conv-1",
                "sender": "user",
                "content": "Canonical synced message",
                "timestamp": "2026-05-23T10:00:00+00:00",
            },
        ),
    )
    base = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert base is not None
    _push_one_through_materializer_conflict(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-divergent-earlier",
            client_sequence=3,
            payload={
                "conversation_id": "conv-1",
                "sender": "assistant",
                "content": "Earlier conflicting message",
                "timestamp": "2026-05-23T09:00:00+00:00",
            },
            payload_hash="sha256:msg-v2",
        ),
        monkeypatch,
    )
    versions_before = chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)
    assert len(versions_before) == 2
    assert versions_before[0]["content"] == "Earlier conflicting message"
    conflict = sync_service.store.list_conflicts("dataset-1")[0]
    sync_service.resolve_conflict(
        user_id="user-1",
        conflict_id=conflict.conflict_id,
        action="skip",
        resolved_by_device_id="device-1",
    )

    tombstone = _push_one(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-delete-after-conflict",
            client_sequence=4,
            operation="tombstone",
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"conversation_id": "conv-1", "deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:msg-delete",
            deleted=True,
        ),
    )

    assert [item.client_envelope_id for item in tombstone.accepted] == [
        "env-msg-delete-after-conflict"
    ]
    assert chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=False) == []
    versions_after = chacha_db.get_messages_by_sync_stable_id("msg-1", include_deleted=True)
    assert len(versions_after) == 2
    assert all(bool(item["deleted"]) is True for item in versions_after)


def test_message_append_after_tombstone_conflicts_without_resurrecting_state(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _push_one(sync_service, _conversation_envelope())
    _push_one(sync_service, _message_envelope())
    base = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert base is not None
    _push_one(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-delete",
            client_sequence=3,
            operation="tombstone",
            base_server_cursor=base.latest_server_cursor,
            base_object_revision=base.object_revision,
            base_object_hash=base.object_hash,
            object_revision=2,
            payload={"conversation_id": "conv-1", "deleted_at": "2026-05-23T18:35:00+00:00"},
            payload_hash="sha256:msg-delete",
            deleted=True,
        ),
    )
    deleted_state = sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1")
    assert deleted_state is not None
    assert deleted_state.deleted is True

    duplicate_old_append = _push_one(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-stale-append",
            client_sequence=4,
        ),
    )

    assert duplicate_old_append.accepted == []
    assert [item.client_envelope_id for item in duplicate_old_append.conflicts] == [
        "env-msg-stale-append"
    ]
    assert chacha_db.get_message_by_id("msg-1") is None
    assert sync_service.store.get_object_state("dataset-1", "chat.message", "msg-1") == deleted_state


def test_chat_materialization_conflict_is_hidden_from_normal_pull(
    sync_service: SyncV2Service,
) -> None:
    sync_service.register_device(
        user_id="user-1",
        display_name="Tablet",
        client_type="chatbook",
        device_id="device-2",
    )
    _push_one(sync_service, _conversation_envelope())
    _push_one(sync_service, _message_envelope())
    _push_one(
        sync_service,
        _message_envelope(
            client_envelope_id="env-msg-divergent",
            client_sequence=3,
            payload={
                "conversation_id": "conv-1",
                "sender": "assistant",
                "content": "Conflicting synced message",
                "timestamp": "2026-05-23T18:14:00+00:00",
            },
            payload_hash="sha256:msg-v2",
        ),
    )

    pulled = sync_service.pull(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-2",
        cursor=0,
        domains=["chat.conversation", "chat.message"],
    )

    assert [item.client_envelope_id for item in pulled.envelopes] == [
        "env-conv-create",
        "env-msg-create",
    ]


def test_sync_admission_shaped_payload_never_creates_native_authority(sync_service, chacha_db):
    """Actual v2 materialization cannot manufacture local history acceptance."""
    _push_one(sync_service, _conversation_envelope())
    envelope = _message_envelope()
    forged = {"version": 1, "interpretation": {"kind": "parent_graph_v1"}, "admission": {"selection_digest": "forged"}}
    payload = {**envelope.payload, "history_admission_json": forged,
               "metadata_extra": {"tldw_history_admission_v1": forged}}
    _push_one(sync_service, _message_envelope(payload=payload))
    with chacha_db.transaction() as conn:
        rows = conn.execute("SELECT history_admission_json FROM messages WHERE conversation_id = 'conv-1'").fetchall()
    assert rows and all(row["history_admission_json"] is None for row in rows)
    assert chacha_db.get_conversation_history_snapshot("conv-1", owner_client_id=chacha_db.client_id).nodes


@pytest.mark.parametrize("chacha_db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("size", [100, 1000])
def test_sync_projection_reads_only_matching_payloads(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """A new projection and its tombstone never transfer unrelated primary images."""
    _push_one(sync_service, _conversation_envelope())
    image = b"x" * 2048
    chacha_db.execute_many(
        "INSERT INTO messages(id, conversation_id, sender, content, image_data, image_mime_type, client_id) "
        "VALUES (?, 'conv-1', 'user', 'unrelated', ?, 'image/png', ?)",
        [(f"older-{n}", image, chacha_db.client_id) for n in range(size)],
        commit=True,
    )
    chacha_db.execute_many(
        "INSERT INTO message_metadata(message_id, extra_json) VALUES (?, ?)",
        [(f"older-{n}", json.dumps({"sync_v2": {"stable_message_id": f"other-{n}"}})) for n in range(size)],
        commit=True,
    )
    transfers = []
    plans = []
    postgres = chacha_db.backend_type.value == "postgresql"
    if size == 1000 and postgres:
        chacha_db.execute_query("ANALYZE messages", commit=True)
        chacha_db.execute_query("ANALYZE message_metadata", commit=True)
    execute = chacha_db.execute_query

    def trace(query, params=None, **kwargs):
        cursor = execute(query, params, **kwargs)
        fields = [column[0] for column in cursor.description or ()]
        if {"extra_json", "image_data", "id"} <= set(fields):
            rows = cursor.fetchall()
            transfers.append([row["id"] for row in rows])
            if size == 1000:
                prefix = "EXPLAIN " if postgres else "EXPLAIN QUERY PLAN "
                explain = execute(prefix + query, params).fetchall()
                plans.append(" ".join(str(dict(row)) for row in explain))
            return SimpleNamespace(description=cursor.description, fetchall=lambda: rows)
        return cursor

    monkeypatch.setattr(chacha_db, "execute_query", trace)
    _append_and_tombstone_message(sync_service, chacha_db)
    assert transfers == [[], ["msg-1"]]
    for plan in plans:
        assert "idx_message_metadata_sync_stable" in plan, plan
        assert "Seq Scan on messages" not in plan and "SCAN m " not in plan, plan
        assert "Seq Scan on message_metadata" not in plan and "SCAN mm " not in plan, plan
