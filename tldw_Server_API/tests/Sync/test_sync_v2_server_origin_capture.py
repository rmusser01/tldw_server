from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as chat_sessions_endpoint
from tldw_Server_API.app.api.v1.endpoints import character_messages as messages_endpoint
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import (
    SyncMaterializationPredecessorError,
    SyncStoreError,
)
from tldw_Server_API.app.core.Sync.v2.materializers import (
    ChatConversationMaterializer,
    ChatMessageMaterializer,
    MaterializationResult,
    NotesMaterializer,
)
from tldw_Server_API.app.core.Sync.v2.models import (
    M1_SYNC_DOMAINS,
    M1_SYNC_OPERATIONS,
    SyncConflictCreate,
    SyncEnvelope,
    SyncEnvelopeCreate,
)
from tldw_Server_API.app.core.Sync.v2.security import (
    server_trusted_encryption_status_from_config,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE,
    SERVER_ORIGIN_DEVICE_ID,
    SyncServerOriginIdempotencyConflictError,
    SyncServerOriginMaterializationError,
    SyncServerOriginMutationNotSupportedError,
    capture_server_origin_mutation,
    server_origin_object_id,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store


def _ready_encryption():
    return server_trusted_encryption_status_from_config(
        mode="managed_storage",
        server_trusted_enabled=True,
        auth_mode="multi_user",
    )


class _OrderAssertingNotesMaterializer(NotesMaterializer):
    def apply(self, envelope: SyncEnvelope, *, store: SyncV2Store) -> MaterializationResult:
        stored = store.list_envelopes_after(
            envelope.dataset_id,
            0,
            domains=[envelope.domain],
            limit=10,
        )
        assert stored[-1].client_envelope_id == envelope.client_envelope_id
        if envelope.base_server_cursor is None:
            assert self.note_db.get_note_by_id(envelope.object_id) is None
        return super().apply(envelope, store=store)


class _FailingApplyMaterializer:
    domain = "notes.note"

    def apply(self, envelope: SyncEnvelope, *, store: SyncV2Store) -> MaterializationResult:
        raise RuntimeError("raw content must not leak")


class _ConflictingApplyMaterializer:
    domain = "notes.note"

    def apply(self, envelope: SyncEnvelope, *, store: SyncV2Store) -> MaterializationResult:
        assert envelope.server_cursor is not None
        store.mark_envelope_apply_status(
            envelope.server_cursor,
            apply_status="conflict",
            apply_error_code="whole_object_conflict",
            apply_error_message="server-origin conflict after append",
        )
        return MaterializationResult(
            status="conflict",
            error_code="whole_object_conflict",
            message="server-origin conflict after append",
        )


class _FailingInsertStore(SyncV2Store):
    def insert_envelope(self, envelope):
        raise SyncStoreError("append is unavailable")


class _NoopRateLimiter:
    async def check_user_rate_limit(self, user_id: int, endpoint: str, role: str = "user"):
        return True, {}


class _NoopCharacterRateLimiter:
    async def check_rate_limit(self, user_id, operation):
        return None

    async def check_chat_limit(self, user_id, current_chat_count):
        return None

    async def check_message_send_rate(self, user_id):
        return None

    async def check_message_limit(self, chat_id, message_count):
        return None


def _notes_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service | None,
) -> TestClient:
    app = FastAPI()
    app.include_router(notes_endpoint.router, prefix="/api/v1/notes")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id="user-1", username="user-1", is_admin=True)

    app.dependency_overrides[notes_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[notes_endpoint.get_request_user] = _user_override
    app.dependency_overrides[notes_endpoint.get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    return TestClient(app)


def _chat_messages_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service | None,
) -> TestClient:
    app = FastAPI()
    app.include_router(chat_sessions_endpoint.router, prefix="/api/v1/chats")
    app.include_router(messages_endpoint.router, prefix="/api/v1")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id="user-1", username="user-1", is_admin=True)

    app.dependency_overrides[chat_sessions_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[messages_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[chat_sessions_endpoint.get_request_user] = _user_override
    app.dependency_overrides[messages_endpoint.get_request_user] = _user_override
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    return TestClient(app)


@pytest.fixture()
def chacha_db(tmp_path: Path) -> CharactersRAGDB:
    return CharactersRAGDB(
        db_path=str(tmp_path / "ChaChaNotes.db"),
        client_id="user-1",
    )


@pytest.fixture()
def sync_service(tmp_path: Path, chacha_db: CharactersRAGDB) -> SyncV2Service:
    registry = SyncAdapterRegistry(
        [
            StaticSyncAdapter(domain=domain, supported_adapter_versions={1, 2} if domain == "notes.note" else {1})
            for domain in M1_SYNC_DOMAINS
        ]
    )
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=registry,
        materializers={
            "chat.conversation": ChatConversationMaterializer(chacha_db),
            "chat.message": ChatMessageMaterializer(chacha_db),
            "notes.note": _OrderAssertingNotesMaterializer(chacha_db),
        },
        clock=lambda: "2026-05-23T18:12:00+00:00",
        id_factory=lambda prefix: f"{prefix}-generated",
        settings=SyncV2Settings(
            pull_token_signing_secret="synthetic-f3-test-signing-key",
            supported_domains=list(M1_SYNC_DOMAINS),
            operations={domain: list(operations) for domain, operations in M1_SYNC_OPERATIONS.items()},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        device_name="Server frontend",
    )
    service.register_device(
        user_id="user-1",
        display_name="Offline laptop",
        client_type="chatbook",
        device_id="offline-device",
        capabilities={
            "supported_adapter_versions": {
                domain: [1, 2] if domain == "notes.note" else [1] for domain in M1_SYNC_DOMAINS
            }
        },
    )
    return service


def test_note_create_appends_server_origin_envelope_before_projection_and_pulls(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    result = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="notes.note",
        operation="upsert",
        object_id="note-server-1",
        payload={"title": "Server note", "content": "Created through normal Notes API."},
        source="server_api",
    )

    note = chacha_db.get_note_by_id("note-server-1")
    assert note is not None
    assert note["title"] == "Server note"
    assert note["client_id"] == chacha_db.client_id
    assert result.envelope.domain == "notes.note"
    assert result.envelope.device_id == SERVER_ORIGIN_DEVICE_ID
    assert result.envelope.encryption_metadata["policy"] == "server_trusted_v1"
    assert result.envelope.routing_metadata["source"] == "server_api"
    assert "Server note" not in str(result.envelope.routing_metadata)

    pulled = sync_service.pull(
        user_id="user-1",
        dataset_id=result.dataset.dataset_id,
        device_id="offline-device",
        cursor=None,
        domains=["notes.note"],
    )
    assert [item.client_envelope_id for item in pulled.envelopes] == [
        result.envelope.client_envelope_id
    ]


def test_server_origin_capture_uses_repointed_head_after_conflict_skip(
    sync_service: SyncV2Service,
) -> None:
    baseline = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="notes.note",
        operation="upsert",
        object_id="note-after-skip",
        payload={"title": "Baseline", "content": "Projected"},
        source="server_api",
    ).envelope
    source = sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=baseline.dataset_id,
            client_envelope_id="env-server-conflict",
            domain="notes.note",
            operation="upsert",
            object_id="note-after-skip",
            device_id="offline-device",
            client_sequence=1,
            base_server_cursor=baseline.server_cursor,
            base_object_revision=baseline.object_revision,
            base_object_hash=baseline.payload_hash,
            object_revision=(baseline.object_revision or 0) + 1,
            payload={"title": "Conflict", "content": "Never projected"},
            payload_hash="sha256:server-conflict",
            encryption_metadata={"policy": "server_trusted_v1"},
            status="accepted",
        )
    )
    source = sync_service.store.mark_envelope_apply_status(
        source.server_cursor,
        apply_status="conflict",
        apply_error_code="projection_conflict",
    )
    conflict = sync_service.store.insert_conflict(
        SyncConflictCreate(
            conflict_id="conflict-server-origin",
            dataset_id=source.dataset_id,
            domain=source.domain,
            entity_id=source.object_id,
            conflict_type="projection_conflict",
            local_envelope_id=source.client_envelope_id,
            server_sequence=source.server_cursor,
        )
    )
    sync_service.resolve_conflict(
        user_id="user-1",
        dataset_id=source.dataset_id,
        conflict_id=conflict.conflict_id,
        action="skip",
        resolved_by_device_id="frontend-device",
    )

    successor = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="notes.note",
        operation="upsert",
        object_id="note-after-skip",
        payload={"title": "Successor", "content": "Uses projected baseline"},
        source="server_api",
    ).envelope

    assert successor.apply_status == "applied"
    assert successor.base_server_cursor == baseline.server_cursor


def test_server_origin_capture_does_not_queue_behind_unresolved_accepted_conflict(
    sync_service: SyncV2Service,
) -> None:
    dataset = next(
        item
        for item in sync_service.store.list_datasets_for_user("user-1")
        if item.metadata.get("default_personal") is True
    )
    source = sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=dataset.dataset_id,
            client_envelope_id="env-server-unresolved",
            domain="notes.note",
            operation="upsert",
            object_id="note-unresolved",
            device_id="offline-device",
            client_sequence=1,
            object_revision=1,
            payload={"title": "Conflict", "content": "Never projected"},
            payload_hash="sha256:server-unresolved",
            encryption_metadata={"policy": "server_trusted_v1"},
            status="accepted",
        )
    )
    source = sync_service.store.mark_envelope_apply_status(
        source.server_cursor,
        apply_status="conflict",
        apply_error_code="projection_conflict",
    )
    sync_service.store.insert_conflict(
        SyncConflictCreate(
            conflict_id="conflict-server-unresolved",
            dataset_id=source.dataset_id,
            domain=source.domain,
            entity_id=source.object_id,
            conflict_type="projection_conflict",
            local_envelope_id=source.client_envelope_id,
            server_sequence=source.server_cursor,
        )
    )

    with pytest.raises(SyncMaterializationPredecessorError):
        capture_server_origin_mutation(
            sync_service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-must-not-queue",
            payload={"title": "Later", "content": "Blocked"},
            source="server_api",
        )

    accepted = sync_service.store.list_envelopes_after(
        dataset.dataset_id,
        0,
        status="accepted",
    )
    assert [item.client_envelope_id for item in accepted] == [
        "env-server-unresolved"
    ]


def test_server_origin_capture_rejects_client_private_dataset_before_append(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    private_dataset = replace(dataset, encryption_policy="client_private_v1")
    monkeypatch.setattr(
        sync_service.store,
        "list_datasets_for_user",
        lambda user_id: [private_dataset] if user_id == "user-1" else [],
    )

    def fail_insert(envelope):
        raise AssertionError("client-private server-origin mutation must not append")

    monkeypatch.setattr(sync_service.store, "insert_envelope", fail_insert)

    with pytest.raises(SyncServerOriginMutationNotSupportedError) as exc_info:
        capture_server_origin_mutation(
            sync_service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-client-private",
            payload={
                "title": "Private",
                "content": "The server cannot re-encrypt this opaque field.",
            },
            source="server_frontend",
        )

    assert exc_info.value.dataset.dataset_id == dataset.dataset_id
    assert exc_info.value.error_code == CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE
    assert chacha_db.get_note_by_id("note-client-private") is None
    assert sync_service.store.list_envelopes_after(
        dataset.dataset_id,
        0,
        domains=["notes.note"],
        limit=10,
    ) == []


def test_chat_conversation_and_message_server_origin_envelopes_are_materialized(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    conversation = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="chat.conversation",
        operation="upsert",
        object_id="chat-server-1",
        payload={
            "title": "Server chat",
            "assistant_kind": "persona",
            "assistant_id": "assistant-1",
            "scope_type": "global",
        },
        source="server_frontend",
    )
    message = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="chat.message",
        operation="append",
        object_id="message-server-1",
        parent_id="chat-server-1",
        payload={
            "conversation_id": "chat-server-1",
            "sender": "user",
            "content": "Hello from the server API.",
        },
        source="server_frontend",
    )

    stored_conversation = chacha_db.get_conversation_by_id("chat-server-1")
    assert stored_conversation is not None
    assert stored_conversation["client_id"] == chacha_db.client_id
    assert chacha_db.get_message_by_id("message-server-1") is not None
    pulled = sync_service.pull(
        user_id="user-1",
        dataset_id=conversation.dataset.dataset_id,
        device_id="offline-device",
        cursor=None,
        domains=["chat.conversation", "chat.message"],
    )
    assert [(item.domain, item.object_id) for item in pulled.envelopes] == [
        ("chat.conversation", "chat-server-1"),
        ("chat.message", "message-server-1"),
    ]
    assert message.envelope.parent_id == "chat-server-1"


def test_chat_message_idempotency_replays_when_only_payload_timestamp_drifts(
    sync_service: SyncV2Service,
) -> None:
    capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="chat.conversation",
        operation="upsert",
        object_id="chat-idempotent-timestamp",
        payload={
            "title": "Timestamp retry chat",
            "assistant_kind": "persona",
            "assistant_id": "assistant-1",
            "scope_type": "global",
        },
        source="server_api",
    )
    stable_key = "server_api:chat.message:append:timestamp-retry"
    first = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="chat.message",
        operation="append",
        object_id="message-idempotent-timestamp",
        parent_id="chat-idempotent-timestamp",
        payload={
            "conversation_id": "chat-idempotent-timestamp",
            "parent_message_id": None,
            "sender": "user",
            "content": "Same message.",
            "timestamp": "2026-05-23T18:12:00+00:00",
            "client_id": "user-1",
        },
        source="server_api",
        stable_key=stable_key,
    )

    second = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="chat.message",
        operation="append",
        object_id="message-idempotent-timestamp",
        parent_id="chat-idempotent-timestamp",
        payload={
            "conversation_id": "chat-idempotent-timestamp",
            "parent_message_id": None,
            "sender": "user",
            "content": "Same message.",
            "timestamp": "2026-05-23T18:13:00+00:00",
            "client_id": "user-1",
        },
        source="server_api",
        stable_key=stable_key,
    )

    assert second.envelope.server_cursor == first.envelope.server_cursor
    dataset_id = first.dataset.dataset_id
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.message"],
        limit=10,
    )
    assert len(envelopes) == 1
    assert envelopes[0].payload["timestamp"] == "2026-05-23T18:12:00+00:00"

    for changed_payload in (
        {
            "conversation_id": "chat-idempotent-timestamp",
            "parent_message_id": None,
            "sender": "user",
            "content": "Different message.",
            "timestamp": "2026-05-23T18:14:00+00:00",
            "client_id": "user-1",
        },
        {
            "conversation_id": "chat-idempotent-timestamp",
            "parent_message_id": None,
            "sender": "assistant",
            "content": "Same message.",
            "timestamp": "2026-05-23T18:14:00+00:00",
            "client_id": "user-1",
        },
        {
            "conversation_id": "other-chat",
            "parent_message_id": None,
            "sender": "user",
            "content": "Same message.",
            "timestamp": "2026-05-23T18:14:00+00:00",
            "client_id": "user-1",
        },
    ):
        with pytest.raises(SyncServerOriginIdempotencyConflictError):
            capture_server_origin_mutation(
                sync_service,
                user_id="user-1",
                domain="chat.message",
                operation="append",
                object_id="message-idempotent-timestamp",
                parent_id=str(changed_payload["conversation_id"]),
                payload=changed_payload,
                source="server_api",
                stable_key=stable_key,
            )


def test_append_failure_prevents_server_projection(tmp_path: Path, chacha_db: CharactersRAGDB) -> None:
    service = SyncV2Service(
        store=_FailingInsertStore(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1, 2})]),
        materializers={"notes.note": NotesMaterializer(chacha_db)},
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        requested_domains=["notes.note"],
    )

    with pytest.raises(SyncStoreError):
        capture_server_origin_mutation(
            service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-no-log",
            payload={"title": "No log", "content": "Should not project."},
            source="server_api",
        )

    assert chacha_db.get_note_by_id("note-no-log") is None


def test_materialization_failure_leaves_replayable_failed_envelope_and_profile_status(
    tmp_path: Path,
    chacha_db: CharactersRAGDB,
) -> None:
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1, 2})]),
        materializers={"notes.note": _FailingApplyMaterializer()},
        clock=lambda: "2026-05-23T18:12:00+00:00",
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    profile = service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        requested_domains=["notes.note"],
    )

    with pytest.raises(SyncServerOriginMaterializationError):
        capture_server_origin_mutation(
            service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-failed-apply",
            payload={"title": "Failed", "content": "Projection fails."},
            source="server_api",
        )

    envelopes = service.store.list_envelopes_after(
        profile.active_dataset_id or "",
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.status, item.apply_status, item.apply_error_code) for item in envelopes] == [
        ("accepted", "failed", "sync_projection_failed")
    ]
    assert "RuntimeError" in (envelopes[0].apply_error_message or "")
    assert chacha_db.get_note_by_id("note-failed-apply") is None

    status = service.profile_status(user_id="user-1", dataset_id=profile.active_dataset_id or "")
    domains = {item.domain: item for item in status.domain_status}
    assert domains["notes.note"].failed_apply_count == 1
    assert domains["notes.note"].last_apply_status == "failed"


def test_server_origin_capture_without_materializer_does_not_report_pending_success(
    tmp_path: Path,
) -> None:
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1, 2})]),
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        requested_domains=["notes.note"],
    )

    with pytest.raises(SyncServerOriginMaterializationError) as exc_info:
        capture_server_origin_mutation(
            service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-pending-apply",
            payload={"title": "Pending", "content": "No materializer."},
            source="server_api",
            stable_key="pending-capture",
        )

    assert exc_info.value.envelope.apply_status == "pending"


@pytest.mark.parametrize("initial_apply_status", ["pending", "failed"])
def test_server_origin_capture_retries_legacy_nonapplied_idempotent_envelope(
    tmp_path: Path,
    chacha_db: CharactersRAGDB,
    initial_apply_status: str,
) -> None:
    initial_materializers = (
        {}
        if initial_apply_status == "pending"
        else {"notes.note": _FailingApplyMaterializer()}
    )
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1, 2})]),
        materializers=initial_materializers,
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        requested_domains=["notes.note"],
    )
    kwargs = {
        "user_id": "user-1",
        "domain": "notes.note",
        "operation": "upsert",
        "object_id": "note-legacy-retry",
        "payload": {"title": "Retry", "content": "Legacy non-applied capture."},
        "source": "server_api",
        "stable_key": "legacy-retry",
    }
    with pytest.raises(SyncServerOriginMaterializationError):
        capture_server_origin_mutation(service, **kwargs)
    initial = service.store.list_envelopes_after(
        service.profile(user_id="user-1").active_dataset_id or "",
        0,
        domains=["notes.note"],
        limit=1,
    )[0]
    assert initial.apply_status == initial_apply_status
    service.materializers["notes.note"] = NotesMaterializer(chacha_db)

    retried = capture_server_origin_mutation(service, **kwargs)

    assert retried.envelope.apply_status == "applied"
    assert chacha_db.get_note_by_id("note-legacy-retry") is not None


def test_materialization_conflict_reports_accepted_conflict_envelope(tmp_path: Path) -> None:
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain="notes.note", supported_adapter_versions={1, 2})]),
        materializers={"notes.note": _ConflictingApplyMaterializer()},
        settings=SyncV2Settings(
            supported_domains=["notes.note"],
            operations={"notes.note": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )
    profile = service.bootstrap_profile(
        user_id="user-1",
        mode="server_frontend",
        device_id="frontend-device",
        requested_domains=["notes.note"],
    )

    with pytest.raises(SyncServerOriginMaterializationError) as exc_info:
        capture_server_origin_mutation(
            service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id="note-conflict",
            payload={"title": "Conflict", "content": "Projection conflicts."},
            source="server_api",
        )

    assert exc_info.value.envelope.status == "accepted"
    assert exc_info.value.envelope.apply_status == "conflict"
    assert exc_info.value.envelope.server_cursor is not None
    envelopes = service.store.list_envelopes_after(
        profile.active_dataset_id or "",
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.status, item.apply_status, item.apply_error_code) for item in envelopes] == [
        ("accepted", "conflict", "whole_object_conflict")
    ]


def test_normal_notes_create_api_routes_personal_write_through_sync_when_active(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    conversation_id = chacha_db.add_conversation(
        {"id": "note-api-conversation", "title": "Source conversation"}
    )
    message_id = chacha_db.add_message(
        {
            "id": "note-api-message",
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "Source message",
        }
    )

    response = client.post(
        "/api/v1/notes/",
        json={
            "id": "note-api-1",
            "title": "API note",
            "content": "Created through the normal Notes API.",
            "conversation_id": conversation_id,
            "message_id": message_id,
        },
    )

    assert response.status_code == 201
    assert chacha_db.get_note_by_id("note-api-1")["client_id"] == "user-1"
    update_response = client.put(
        "/api/v1/notes/note-api-1",
        headers={"expected-version": str(response.json()["version"])},
        json={"title": "API note renamed", "content": "Updated content."},
    )
    assert update_response.status_code == 200
    assert chacha_db.get_note_by_id("note-api-1")["client_id"] == "user-1"
    patch_response = client.patch(
        "/api/v1/notes/note-api-1",
        headers={"expected-version": str(update_response.json()["version"])},
        json={"content": "Patched content."},
    )
    assert patch_response.status_code == 200
    assert chacha_db.get_note_by_id("note-api-1")["client_id"] == "user-1"
    delete_response = client.delete(
        "/api/v1/notes/note-api-1",
        headers={"expected-version": str(patch_response.json()["version"])},
    )
    assert delete_response.status_code == 204
    assert chacha_db.get_note_by_id("note-api-1", include_deleted=True)["client_id"] == "user-1"
    envelopes = sync_service.store.list_envelopes_after(
        sync_service.profile(user_id="user-1").active_dataset_id or "",
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.domain, item.object_id, item.device_id, item.apply_status) for item in envelopes] == [
        ("notes.note", "note-api-1", SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("notes.note", "note-api-1", SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("notes.note", "note-api-1", SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("notes.note", "note-api-1", SERVER_ORIGIN_DEVICE_ID, "applied"),
    ]
    assert [item.payload for item in envelopes[:3]] == [
        {
            "title": "API note",
            "content": "Created through the normal Notes API.",
            "conversation_id": conversation_id,
            "message_id": message_id,
            "content_language": None,
        },
        {
            "title": "API note renamed",
            "content": "Updated content.",
            "conversation_id": conversation_id,
            "message_id": message_id,
            "content_language": None,
        },
        {
            "title": "API note renamed",
            "content": "Patched content.",
            "conversation_id": conversation_id,
            "message_id": message_id,
            "content_language": None,
        },
    ]
    assert envelopes[3].payload == {
        "deleted_at": "2026-05-23T18:12:00+00:00",
        "reason": "user_deleted",
    }
    assert all(item.routing_metadata["server_owner_user_id"] == "user-1" for item in envelopes)


def test_normal_notes_create_api_reports_client_private_server_frontend_limitation(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    private_dataset = replace(dataset, encryption_policy="client_private_v1")
    monkeypatch.setattr(
        sync_service.store,
        "list_datasets_for_user",
        lambda user_id: [private_dataset] if user_id == "user-1" else [],
    )
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)

    response = client.post(
        "/api/v1/notes/",
        json={
            "id": "note-api-client-private",
            "title": "API private",
            "content": "This cannot be accepted through server-origin capture.",
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE
    assert chacha_db.get_note_by_id("note-api-client-private") is None
    assert sync_service.store.list_envelopes_after(
        dataset.dataset_id,
        0,
        domains=["notes.note"],
        limit=10,
    ) == []


def test_normal_chat_create_api_reports_client_private_server_frontend_limitation(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    private_dataset = replace(dataset, encryption_policy="client_private_v1")
    monkeypatch.setattr(
        sync_service.store,
        "list_datasets_for_user",
        lambda user_id: [private_dataset] if user_id == "user-1" else [],
    )
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    idempotency_key = "client-private-chat-create"
    expected_chat_id = server_origin_object_id("chat.conversation", idempotency_key)
    assert expected_chat_id is not None

    response = client.post(
        "/api/v1/chats/",
        headers={"Idempotency-Key": idempotency_key},
        json={"character_id": character_id, "title": "API private chat"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE
    assert chacha_db.get_conversation_by_id(expected_chat_id) is None
    assert sync_service.store.list_envelopes_after(
        dataset.dataset_id,
        0,
        domains=["chat.conversation"],
        limit=10,
    ) == []


def test_normal_chat_message_api_reports_client_private_server_frontend_limitation(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    conversation_id = chacha_db.add_conversation(
        {
            "id": "chat-existing-private",
            "character_id": character_id,
            "title": "Existing direct chat",
            "client_id": "user-1",
        }
    )
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    private_dataset = replace(dataset, encryption_policy="client_private_v1")
    monkeypatch.setattr(
        sync_service.store,
        "list_datasets_for_user",
        lambda user_id: [private_dataset] if user_id == "user-1" else [],
    )
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    idempotency_key = "client-private-message-create"
    expected_message_id = server_origin_object_id("chat.message", idempotency_key)
    assert expected_message_id is not None

    response = client.post(
        f"/api/v1/chats/{conversation_id}/messages",
        headers={"Idempotency-Key": idempotency_key},
        json={"role": "user", "content": "This message cannot be server-origin captured."},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["error_code"] == CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE
    assert chacha_db.get_message_by_id(expected_message_id) is None
    assert chacha_db.get_messages_for_conversation(conversation_id) == []
    assert sync_service.store.list_envelopes_after(
        dataset.dataset_id,
        0,
        domains=["chat.message"],
        limit=10,
    ) == []


def test_active_sync_m1_only_note_keywords_fail_closed_without_direct_mutation(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)

    create_with_keywords = client.post(
        "/api/v1/notes/",
        json={
            "id": "note-keywords-create",
            "title": "Keywords",
            "content": "Rejected while sync is active.",
            "keywords": ["alpha"],
        },
    )
    assert create_with_keywords.status_code == 409
    assert (
        create_with_keywords.json()["detail"]["error_code"]
        == "notes_organization_sync_domains_incomplete"
    )
    assert chacha_db.get_note_by_id("note-keywords-create") is None
    assert sync_service.store.list_envelopes_after(
        sync_service.profile(user_id="user-1").active_dataset_id or "",
        0,
        domains=["notes.note"],
        limit=10,
    ) == []

def test_inactive_sync_note_keywords_keep_existing_direct_behavior(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=None)

    response = client.post(
        "/api/v1/notes/",
        json={
            "id": "note-keywords-direct",
            "title": "Direct keywords",
            "content": "Inactive sync still supports keywords.",
            "keywords": ["direct"],
        },
    )

    assert response.status_code == 201
    assert [item["keyword"] for item in chacha_db.get_keywords_for_note("note-keywords-direct")] == ["direct"]


def test_inactive_sync_note_create_ignores_idempotency_key_for_direct_id_generation(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=None)
    idempotency_key = "inactive-note-retry"

    response = client.post(
        "/api/v1/notes/",
        headers={"Idempotency-Key": idempotency_key},
        json={
            "title": "Direct note",
            "content": "Inactive Sync keeps direct create behavior.",
        },
    )

    assert response.status_code == 201
    assert response.json()["id"] != server_origin_object_id("notes.note", idempotency_key)
    assert chacha_db.get_note_by_id(response.json()["id"]) is not None


def test_active_sync_note_restore_appends_canonical_restore_intent_upsert(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    create_response = client.post(
        "/api/v1/notes/",
        json={"id": "note-restore-active", "title": "Restore", "content": "Delete me."},
    )
    assert create_response.status_code == 201
    delete_response = client.delete(
        "/api/v1/notes/note-restore-active",
        headers={"expected-version": str(create_response.json()["version"])},
    )
    assert delete_response.status_code == 204
    deleted_note = chacha_db.get_note_by_id("note-restore-active", include_deleted=True)
    assert deleted_note["deleted"] in (1, True)
    stale_restore_response = client.post(
        "/api/v1/notes/note-restore-active/restore",
        params={"expected_version": deleted_note["version"] - 1},
    )

    assert stale_restore_response.status_code == 409
    assert stale_restore_response.json()["detail"]["error_code"] == (
        "sync_server_origin_restore_conflict"
    )

    restore_response = client.post(
        "/api/v1/notes/note-restore-active/restore",
        params={"expected_version": deleted_note["version"]},
    )

    assert restore_response.status_code == 200
    assert restore_response.json()["deleted"] is False
    restored_note = chacha_db.get_note_by_id("note-restore-active", include_deleted=True)
    assert restored_note["deleted"] in (0, False)
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.operation, item.object_id) for item in envelopes] == [
        ("upsert", "note-restore-active"),
        ("tombstone", "note-restore-active"),
        ("upsert", "note-restore-active"),
    ]
    restore_envelope = envelopes[-1]
    assert restore_envelope.routing_metadata["restore_intent"] is True
    assert restore_envelope.payload == {
        "content_language": None,
        "title": "Restore",
        "content": "Delete me.",
        "conversation_id": None,
        "message_id": None,
    }
    state = sync_service.store.get_object_state(dataset_id, "notes.note", "note-restore-active")
    assert state is not None
    assert state.deleted is False
    assert state.object_revision == 3

    retry_response = client.post(
        "/api/v1/notes/note-restore-active/restore",
        params={"expected_version": deleted_note["version"]},
    )

    assert retry_response.status_code == 409
    assert retry_response.json()["detail"]["error_code"] == "sync_server_origin_restore_conflict"
    assert len(
        sync_service.store.list_envelopes_after(
            dataset_id,
            0,
            domains=["notes.note"],
            limit=10,
        )
    ) == 3


def test_inactive_sync_note_restore_keeps_existing_direct_behavior(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=None)
    create_response = client.post(
        "/api/v1/notes/",
        json={"id": "note-restore-direct", "title": "Restore", "content": "Direct restore."},
    )
    assert create_response.status_code == 201
    delete_response = client.delete(
        "/api/v1/notes/note-restore-direct",
        headers={"expected-version": str(create_response.json()["version"])},
    )
    assert delete_response.status_code == 204
    deleted_note = chacha_db.get_note_by_id("note-restore-direct", include_deleted=True)
    assert deleted_note["deleted"] in (1, True)

    restore_response = client.post(
        "/api/v1/notes/note-restore-direct/restore",
        params={"expected_version": deleted_note["version"]},
    )

    assert restore_response.status_code == 200
    assert restore_response.json()["deleted"] is False
    assert chacha_db.get_note_by_id("note-restore-direct", include_deleted=True)["deleted"] in (0, False)


def test_active_sync_wikilink_rewrite_and_undo_are_captured_as_server_origin_upserts(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Updating ``[[Old title]]`` links after a rename (#3110) must not bypass active Sync."""

    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    for note_id, title, content in (
        ("note-renamed", "Old title", "The renamed note."),
        ("note-linker", "Linker", "See [[Old title]]."),
        ("note-stale", "Stale linker", "Also [[Old title]]."),
    ):
        created = client.post("/api/v1/notes/", json={"id": note_id, "title": title, "content": content})
        assert created.status_code == 201, created.text
    renamed = client.put(
        "/api/v1/notes/note-renamed", json={"title": "New title"}, headers={"expected-version": "1"}
    )
    assert renamed.status_code == 200, renamed.text
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""

    def note_envelopes(object_id: str) -> list[SyncEnvelope]:
        envelopes = sync_service.store.list_envelopes_after(dataset_id, 0, domains=["notes.note"], limit=50)
        return [envelope for envelope in envelopes if envelope.object_id == object_id]

    referrers = client.post(
        "/api/v1/notes/wikilinks/referrers",
        json={"title": "Old title", "exclude_note_id": "note-renamed", "unresolved_only": True},
    )
    assert referrers.status_code == 200, referrers.text
    targets = {note["id"]: note["version"] for note in referrers.json()["notes"]}
    assert set(targets) == {"note-linker", "note-stale"}
    # One linking note changes after the count.
    edited = client.put(
        "/api/v1/notes/note-stale",
        json={"content": "Edited: [[Old title]]."},
        headers={"expected-version": str(targets["note-stale"])},
    )
    assert edited.status_code == 200, edited.text
    stale_envelopes_before = len(note_envelopes("note-stale"))

    rewrite = client.post(
        "/api/v1/notes/wikilinks/rewrite",
        json={
            "note_id": "note-renamed",
            "old_title": "Old title",
            "notes": [{"id": note_id, "expected_version": version} for note_id, version in targets.items()],
        },
    )

    assert rewrite.status_code == 200, rewrite.text
    results = {result["id"]: result for result in rewrite.json()["results"]}
    assert results["note-linker"]["status"] == "updated"
    assert results["note-stale"]["status"] == "skipped_conflict"
    assert chacha_db.get_note_by_id("note-linker")["content"] == "See [[New title]]."
    assert chacha_db.get_note_by_id("note-stale")["content"] == "Edited: [[Old title]]."
    assert len(note_envelopes("note-stale")) == stale_envelopes_before
    linker_envelopes = note_envelopes("note-linker")
    assert [envelope.operation for envelope in linker_envelopes] == ["upsert", "upsert"]
    assert linker_envelopes[-1].payload == {
        "title": "Linker",
        "content": "See [[New title]].",
        "content_language": None,
        "conversation_id": None,
        "message_id": None,
    }

    undo = client.post(
        "/api/v1/notes/wikilinks/rewrite/undo",
        json={
            "old_title": "Old title",
            "replacement": rewrite.json()["replacement"],
            "notes": [
                {
                    "id": "note-linker",
                    "expected_version": results["note-linker"]["version"],
                    "replacements": results["note-linker"]["replacements"],
                }
            ],
        },
    )

    assert undo.status_code == 200, undo.text
    assert [result["status"] for result in undo.json()["results"]] == ["restored"]
    assert chacha_db.get_note_by_id("note-linker")["content"] == "See [[Old title]]."
    linker_envelopes = note_envelopes("note-linker")
    assert [envelope.operation for envelope in linker_envelopes] == ["upsert", "upsert", "upsert"]
    assert linker_envelopes[-1].payload["content"] == "See [[Old title]]."


def test_active_sync_note_create_idempotency_key_replays_and_rejects_conflicts(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    payload = {"title": "Retryable note", "content": "Created once."}
    headers = {"Idempotency-Key": "note-create-retry"}

    first = client.post("/api/v1/notes/", headers=headers, json=payload)
    second = client.post("/api/v1/notes/", headers=headers, json=payload)

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["id"] == first.json()["id"]
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.operation, item.object_id) for item in envelopes] == [
        ("upsert", first.json()["id"])
    ]

    conflict = client.post(
        "/api/v1/notes/",
        headers=headers,
        json={"title": "Retryable note", "content": "Different content."},
    )

    assert conflict.status_code == 409
    assert conflict.json()["detail"]["error_code"] == "sync_server_origin_idempotency_conflict"
    assert len(
        sync_service.store.list_envelopes_after(dataset_id, 0, domains=["notes.note"], limit=10)
    ) == 1


@pytest.mark.parametrize("tagged_first", [False, True])
def test_incomplete_sync_import_refuses_all_files_before_writing(
    monkeypatch: pytest.MonkeyPatch, sync_service: SyncV2Service, chacha_db: CharactersRAGDB, tagged_first: bool,
) -> None:
    """Changing the file order or retrying must never leave a partial import."""
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    activity = []
    monkeypatch.setattr(
        notes_endpoint, "record_companion_activity_events_bulk", lambda **kw: activity.extend(kw["events"]),
    )
    tagged = {"title": "Tagged", "keywords": ["topic"]}
    plain = {"title": "Plain"}
    items = [
        {"format": "json", "content": json.dumps(note)}
        for note in ([tagged, plain] if tagged_first else [plain, tagged])
    ]
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id
    for _ in range(2):
        response = client.post("/api/v1/notes/import", json={"items": items})
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["error_code"] == "notes_organization_sync_domains_incomplete"
        assert chacha_db.count_notes() == 0
        assert sync_service.store.list_envelopes_after(dataset_id, 0) == []
        assert activity == []


def test_active_sync_m1_only_import_bulk_and_keyword_links_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)

    row = {"id": "import-sync-1", "title": "Imported", "content": "Via import."}
    for imported in (row, {**row, "keywords": ["beta"]}):
        import_response = client.post(
            "/api/v1/notes/import",
            json={
                "duplicate_strategy": "overwrite",
                "items": [{"format": "json", "content": json.dumps([imported])}],
            },
        )
        assert import_response.status_code == 409
        assert import_response.json()["detail"]["error_code"] == "notes_organization_sync_domains_incomplete"
        assert chacha_db.get_note_by_id("import-sync-1") is None

    bulk_response = client.post(
        "/api/v1/notes/bulk",
        json={"notes": [{"id": "bulk-sync-1", "title": "Bulk", "content": "Via bulk."}]},
    )
    assert bulk_response.status_code == 200
    assert bulk_response.json()["created_count"] == 1
    assert chacha_db.get_note_by_id("bulk-sync-1")["client_id"] == "user-1"

    bulk_organization = client.post(
        "/api/v1/notes/bulk",
        json={
            "notes": [
                {
                    "id": "bulk-keyword-reject",
                    "title": "Bulk keywords",
                    "content": "Rejected.",
                    "keywords": ["beta"],
                }
            ]
        },
    )
    assert bulk_organization.status_code == 207
    assert bulk_organization.json()["created_count"] == 0
    assert bulk_organization.json()["failed_count"] == 1
    assert chacha_db.get_note_by_id("bulk-keyword-reject") is None

    direct_client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=None)
    direct_response = direct_client.post(
        "/api/v1/notes/",
        json={"id": "link-target", "title": "Link target", "content": "Fixture note."},
    )
    assert direct_response.status_code == 201
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    keyword_id = chacha_db.add_keyword("linked")
    assert keyword_id is not None
    link_response = client.post(f"/api/v1/notes/link-target/keywords/{keyword_id}")
    assert link_response.status_code == 409
    assert (
        link_response.json()["detail"]["error_code"]
        == "notes_organization_sync_domains_incomplete"
    )
    assert chacha_db.get_keywords_for_note("link-target") == []
    chacha_db.link_note_to_keyword("link-target", keyword_id)
    unlink_response = client.delete(f"/api/v1/notes/link-target/keywords/{keyword_id}")
    assert unlink_response.status_code == 409
    assert (
        unlink_response.json()["detail"]["error_code"]
        == "notes_organization_sync_domains_incomplete"
    )
    assert [item["keyword"] for item in chacha_db.get_keywords_for_note("link-target")] == ["linked"]

    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["notes.note"],
        limit=10,
    )
    assert [(item.operation, item.object_id) for item in envelopes] == [
        ("upsert", "bulk-sync-1")
    ]


def test_normal_chat_and_message_apis_route_personal_writes_through_sync_when_active(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    app = FastAPI()
    app.include_router(chat_sessions_endpoint.router, prefix="/api/v1/chats")
    app.include_router(messages_endpoint.router, prefix="/api/v1")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id="user-1", username="user-1", is_admin=True)

    app.dependency_overrides[chat_sessions_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[messages_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[chat_sessions_endpoint.get_request_user] = _user_override
    app.dependency_overrides[messages_endpoint.get_request_user] = _user_override
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    client = TestClient(app)

    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "API chat"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    update_response = client.put(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
        json={"title": "API chat renamed"},
    )
    assert update_response.status_code == 200
    message_response = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        json={"role": "user", "content": "Hello from the normal message API."},
    )

    assert message_response.status_code == 201
    message_id = message_response.json()["id"]
    message_delete = client.delete(
        f"/api/v1/messages/{message_id}",
        params={"expected_version": message_response.json()["version"]},
    )
    assert message_delete.status_code == 204
    chat_delete = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": update_response.json()["version"]},
    )
    assert chat_delete.status_code == 204
    envelopes = sync_service.store.list_envelopes_after(
        sync_service.profile(user_id="user-1").active_dataset_id or "",
        0,
        domains=["chat.conversation", "chat.message"],
        limit=10,
    )
    assert [
        (item.domain, item.operation, item.object_id, item.device_id, item.apply_status)
        for item in envelopes
    ] == [
        ("chat.conversation", "upsert", chat_id, SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("chat.conversation", "upsert", chat_id, SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("chat.message", "append", message_id, SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("chat.message", "tombstone", message_id, SERVER_ORIGIN_DEVICE_ID, "applied"),
        ("chat.conversation", "tombstone", chat_id, SERVER_ORIGIN_DEVICE_ID, "applied"),
    ]


def test_workspace_chat_api_write_stays_direct_when_sync_active(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Workspace Assistant"})
    assert character_id is not None
    app = FastAPI()
    app.include_router(chat_sessions_endpoint.router, prefix="/api/v1/chats")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id="user-1", username="user-1", is_admin=True)

    app.dependency_overrides[chat_sessions_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[chat_sessions_endpoint.get_request_user] = _user_override
    # The conversation write is left REAL. This test used to fake add_conversation and
    # get_conversation_by_id into a dict, which worked while the workspace-scoped path
    # returned before touching the database. It now takes the direct branch through
    # create_character_conversation -- which is exactly what "stays direct" means and
    # what this test asserts -- and that writes participant rows keyed on the
    # conversation, so a conversation that exists only in a dict fails the foreign key.
    # Letting the real write happen is both simpler and a truer test of the branch.
    # Workspace-scoped creation now resolves Workspace Persona defaults first, and
    # Workspaces/assistant_defaults.py:19-21 answers 404 when the workspace does not
    # exist. This test predates that check and posted workspace_id="workspace-1"
    # without ever creating it, so it failed with "Workspace not found" rather than
    # exercising its actual subject. A real row is inserted rather than a faked
    # get_workspace, because conversations.workspace_id is a FOREIGN KEY -- stubbing
    # the lookup alone gets past the 404 and then fails the constraint. The request
    # carries character_id, so resolve_new_conversation_assistant returns early and no
    # Persona default is consulted.
    with chacha_db.transaction() as conn:
        conn.execute(
            "INSERT INTO workspaces (id, name) VALUES (?, ?)",
            ("workspace-1", "Workspace"),
        )
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )

    response = TestClient(app).post(
        "/api/v1/chats/",
        json={
            "character_id": character_id,
            "title": "Workspace chat",
            "scope_type": "workspace",
            "workspace_id": "workspace-1",
        },
    )

    assert response.status_code == 201
    envelopes = sync_service.store.list_envelopes_after(
        sync_service.profile(user_id="user-1").active_dataset_id or "",
        0,
        domains=["chat.conversation"],
        limit=10,
    )
    assert envelopes == []
    assert chacha_db.get_conversation_by_id(response.json()["id"]) is not None


def test_active_sync_chat_delete_tombstones_child_messages_before_conversation(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    app = FastAPI()
    app.include_router(chat_sessions_endpoint.router, prefix="/api/v1/chats")
    app.include_router(messages_endpoint.router, prefix="/api/v1")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id="user-1", username="user-1", is_admin=True)

    app.dependency_overrides[chat_sessions_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[messages_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[chat_sessions_endpoint.get_request_user] = _user_override
    app.dependency_overrides[messages_endpoint.get_request_user] = _user_override
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    monkeypatch.setattr(
        chat_sessions_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    monkeypatch.setattr(
        messages_endpoint,
        "get_character_rate_limiter",
        lambda: _NoopCharacterRateLimiter(),
    )
    client = TestClient(app)

    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Delete chat"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    first_message = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        json={"role": "user", "content": "First message."},
    )
    second_message = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        json={"role": "assistant", "content": "Second message."},
    )
    assert first_message.status_code == 201
    assert second_message.status_code == 201
    message_ids = [first_message.json()["id"], second_message.json()["id"]]

    delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
    )

    assert delete_response.status_code == 204
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    for message_id in message_ids:
        assert chacha_db.get_message_by_id(message_id, include_deleted=True)["deleted"] in (1, True)
        state = sync_service.store.get_object_state(dataset_id, "chat.message", message_id)
        assert state is not None
        assert state.deleted is True
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.message", "chat.conversation"],
        limit=20,
    )
    assert [
        (item.domain, item.operation, item.object_id)
        for item in envelopes
    ] == [
        ("chat.conversation", "upsert", chat_id),
        ("chat.message", "append", message_ids[0]),
        ("chat.message", "append", message_ids[1]),
        ("chat.message", "tombstone", message_ids[0]),
        ("chat.message", "tombstone", message_ids[1]),
        ("chat.conversation", "tombstone", chat_id),
    ]
    pulled = sync_service.pull(
        user_id="user-1",
        dataset_id=dataset_id,
        device_id="offline-device",
        cursor=None,
        domains=["chat.message"],
    )
    assert [
        (item.operation, item.object_id)
        for item in pulled.envelopes
        if item.operation == "tombstone"
    ] == [
        ("tombstone", message_ids[0]),
        ("tombstone", message_ids[1]),
    ]


def test_active_sync_chat_restore_is_rejected_without_direct_projection_write(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Restore blocked"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
    )
    assert delete_response.status_code == 204
    deleted_conversation = chacha_db.get_conversation_by_id(chat_id, include_deleted=True)
    assert deleted_conversation["deleted"] in (1, True)

    restore_response = client.post(
        f"/api/v1/chats/{chat_id}/restore",
        params={"expected_version": deleted_conversation["version"]},
    )

    assert restore_response.status_code == 400
    assert restore_response.json()["detail"]["error_code"] == "sync_v2_chat_restore_not_supported"
    assert chacha_db.get_conversation_by_id(chat_id, include_deleted=True)["deleted"] in (1, True)
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.conversation"],
        limit=10,
    )
    assert [(item.operation, item.object_id) for item in envelopes] == [
        ("upsert", chat_id),
        ("tombstone", chat_id),
    ]


def test_inactive_sync_chat_restore_keeps_existing_direct_behavior(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=None)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Direct restore"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
    )
    assert delete_response.status_code == 204
    deleted_conversation = chacha_db.get_conversation_by_id(chat_id, include_deleted=True)
    assert deleted_conversation["deleted"] in (1, True)

    restore_response = client.post(
        f"/api/v1/chats/{chat_id}/restore",
        params={"expected_version": deleted_conversation["version"]},
    )

    assert restore_response.status_code == 200
    assert restore_response.json()["id"] == chat_id
    assert chacha_db.get_conversation_by_id(chat_id, include_deleted=True)["deleted"] in (0, False)


def test_active_sync_chat_hard_delete_is_rejected_without_removing_projection(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Hard delete blocked"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
    )
    assert delete_response.status_code == 204
    deleted_conversation = chacha_db.get_conversation_by_id(chat_id, include_deleted=True)
    assert deleted_conversation["deleted"] in (1, True)

    stale_version_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"hard_delete": True, "expected_version": deleted_conversation["version"] + 1},
    )
    assert stale_version_response.status_code == 409

    hard_delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"hard_delete": True, "expected_version": deleted_conversation["version"]},
    )

    assert hard_delete_response.status_code == 400
    assert hard_delete_response.json()["detail"]["error_code"] == "sync_v2_chat_hard_delete_not_supported"
    assert chacha_db.get_conversation_by_id(chat_id, include_deleted=True)["deleted"] in (1, True)
    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.conversation"],
        limit=10,
    )
    assert [(item.operation, item.object_id) for item in envelopes] == [
        ("upsert", chat_id),
        ("tombstone", chat_id),
    ]


def test_inactive_sync_chat_hard_delete_keeps_existing_direct_behavior(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=None)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Direct hard delete"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"expected_version": chat_response.json()["version"]},
    )
    assert delete_response.status_code == 204
    deleted_conversation = chacha_db.get_conversation_by_id(chat_id, include_deleted=True)
    assert deleted_conversation["deleted"] in (1, True)

    hard_delete_response = client.delete(
        f"/api/v1/chats/{chat_id}",
        params={"hard_delete": True, "expected_version": deleted_conversation["version"]},
    )

    assert hard_delete_response.status_code == 204
    assert chacha_db.get_conversation_by_id(chat_id, include_deleted=True) is None


def test_active_sync_chat_and_message_create_idempotency_keys_are_replayable(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)

    chat_payload = {"character_id": character_id, "title": "Retryable chat"}
    chat_headers = {"Idempotency-Key": "chat-create-retry"}
    first_chat = client.post("/api/v1/chats/", headers=chat_headers, json=chat_payload)
    second_chat = client.post("/api/v1/chats/", headers=chat_headers, json=chat_payload)

    assert first_chat.status_code == 201
    assert second_chat.status_code == 201
    assert second_chat.json()["id"] == first_chat.json()["id"]
    chat_conflict = client.post(
        "/api/v1/chats/",
        headers=chat_headers,
        json={"character_id": character_id, "title": "Different title"},
    )
    assert chat_conflict.status_code == 409
    assert chat_conflict.json()["detail"]["error_code"] == "sync_server_origin_idempotency_conflict"

    chat_id = first_chat.json()["id"]
    message_headers = {"Idempotency-Key": "message-create-retry"}
    message_payload = {"role": "user", "content": "Created once."}
    first_message = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        headers=message_headers,
        json=message_payload,
    )
    second_message = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        headers=message_headers,
        json=message_payload,
    )
    assert first_message.status_code == 201
    assert second_message.status_code == 201
    assert second_message.json()["id"] == first_message.json()["id"]
    message_conflict = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        headers=message_headers,
        json={"role": "user", "content": "Different content."},
    )
    assert message_conflict.status_code == 409
    assert message_conflict.json()["detail"]["error_code"] == "sync_server_origin_idempotency_conflict"

    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.conversation", "chat.message"],
        limit=10,
    )
    assert [(item.domain, item.operation, item.object_id) for item in envelopes] == [
        ("chat.conversation", "upsert", chat_id),
        ("chat.message", "append", first_message.json()["id"]),
    ]


def test_active_sync_chat_completion_persist_flows_are_rejected_before_direct_writes(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Persist blocked"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]

    completion_response = client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        json={"append_user_message": "Hello", "save_to_db": True, "stream": False},
    )
    assert completion_response.status_code == 400
    assert completion_response.json()["detail"]["error_code"] == "sync_v2_chat_completion_persist_not_supported"

    persist_response = client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": "Streamed reply."},
    )
    assert persist_response.status_code == 400
    assert persist_response.json()["detail"]["error_code"] == "sync_v2_chat_completion_persist_not_supported"

    dataset_id = sync_service.profile(user_id="user-1").active_dataset_id or ""
    envelopes = sync_service.store.list_envelopes_after(
        dataset_id,
        0,
        domains=["chat.conversation", "chat.message"],
        limit=10,
    )
    assert [(item.domain, item.operation) for item in envelopes] == [
        ("chat.conversation", "upsert")
    ]
    assert chacha_db.get_messages_for_conversation(chat_id) == []


def test_active_sync_message_edit_is_rejected_before_direct_write(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id = chacha_db.add_character_card({"name": "Assistant"})
    assert character_id is not None
    client = _chat_messages_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    chat_response = client.post(
        "/api/v1/chats/",
        json={"character_id": character_id, "title": "Edit blocked"},
    )
    assert chat_response.status_code == 201
    chat_id = chat_response.json()["id"]
    message_response = client.post(
        f"/api/v1/chats/{chat_id}/messages",
        json={"role": "user", "content": "Original."},
    )
    assert message_response.status_code == 201
    message_id = message_response.json()["id"]

    edit_response = client.put(
        f"/api/v1/messages/{message_id}",
        params={"expected_version": message_response.json()["version"]},
        json={"content": "Edited."},
    )

    assert edit_response.status_code == 400
    assert edit_response.json()["detail"]["error_code"] == "sync_v2_message_edit_not_supported"
    assert chacha_db.get_message_by_id(message_id)["content"] == "Original."


@pytest.mark.parametrize("method", ["put", "patch"])
@pytest.mark.parametrize("change", [{"content_language": "yaml"}, {"title": "Concurrent"}])
def test_note_capture_rechecks_language_before_durable_append(
    method: str,
    change: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """A canonical write after route preflight must not leave a lossy envelope."""
    client = _notes_app(monkeypatch, chacha_db=chacha_db, sync_service=sync_service)
    created = client.post(
        "/api/v1/notes/",
        json={"id": "language-race", "title": "Config", "content": "original"},
    )
    assert created.status_code == 201, created.text
    # Establish that the same legacy null-language update path succeeds.
    control = client.put(
        "/api/v1/notes/language-race",
        json={"title": "Control"},
        headers={"expected-version": "1"},
    )
    assert control.status_code == 200, control.text
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    before = sync_service.store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    original_capture = notes_endpoint.capture_server_origin_mutation
    writer = CharactersRAGDB(chacha_db.db_path_str, client_id="user-1")

    def interleave(*args, **kwargs):
        writer.update_note("language-race", change, expected_version=2)
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(notes_endpoint, "capture_server_origin_mutation", interleave)
    try:
        rejected = getattr(client, method)(
            "/api/v1/notes/language-race",
            json={"title": "Must not persist"},
            headers={"expected-version": "2"},
        )
        assert rejected.status_code == 409
        current = writer.get_note_by_id("language-race")
        assert (current["title"], current["content_language"], current["version"]) == (
            change.get("title", "Control"),
            change.get("content_language"),
            3,
        )
        assert sync_service.store.list_envelopes_after(dataset.dataset_id, 0, limit=100) == before
    finally:
        writer.close_connection()


@pytest.mark.parametrize("capture_path", ["batch", "inbound"])
def test_notes_admission_gate_covers_batch_and_inbound(
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    capture_path: str,
) -> None:
    from tldw_Server_API.app.core.Sync.v2.server_origin import canonical_payload_hash
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        ServerOriginMutationStep,
        capture_server_origin_mutation_batch,
    )

    initial = capture_server_origin_mutation(
        sync_service,
        user_id="user-1",
        domain="notes.note",
        operation="upsert",
        object_id="admission-note",
        payload={"title": "Config", "content": "original"},
        source="server_api",
    ).envelope

    def submit(title: str, key: str):
        payload = {"title": title, "content": "original"}
        if capture_path == "batch":
            return capture_server_origin_mutation_batch(
                service=sync_service,
                user_id="user-1",
                source="server_api",
                idempotency_key=key,
                steps=[
                    ServerOriginMutationStep(
                        domain="notes.note", operation="upsert", object_id="admission-note", payload=payload
                    )
                ],
            )
        head = sync_service.store.get_current_head(initial.dataset_id, "notes.note", "admission-note")
        payload_hash, payload_size = canonical_payload_hash(payload)
        return sync_service.push(
            user_id="user-1",
            dataset_id=initial.dataset_id,
            device_id="offline-device",
            envelopes=[
                SyncEnvelopeCreate(
                    dataset_id=initial.dataset_id,
                    client_envelope_id=key,
                    domain="notes.note",
                    operation="upsert",
                    object_id="admission-note",
                    device_id="offline-device",
                    payload=payload,
                    payload_hash=payload_hash,
                    payload_size_bytes=payload_size,
                    base_server_cursor=head.server_cursor,
                    base_object_revision=head.object_revision,
                    base_object_hash=head.payload_hash,
                    object_revision=head.object_revision + 1,
                )
            ],
        )

    control = submit("Control", "null-language-control")
    if capture_path == "inbound":
        assert control.accepted and not control.rejected
    assert chacha_db.get_note_by_id("admission-note")["title"] == "Control"
    chacha_db.update_note("admission-note", {"content_language": "yaml"}, expected_version=2)
    before = sync_service.store.list_envelopes_after(initial.dataset_id, 0, limit=100)
    if capture_path == "batch":
        with pytest.raises(SyncStoreError):
            submit("Must not persist", "language-batch")
    else:
        result = submit("Must not persist", "language-inbound")
        assert result.rejected and not result.accepted
        assert result.rejected[0].error_code == "notes_sync_admission_rejected"
    current = chacha_db.get_note_by_id("admission-note")
    assert (current["title"], current["content_language"], current["version"]) == ("Control", "yaml", 3)
    assert sync_service.store.list_envelopes_after(initial.dataset_id, 0, limit=100) == before


def test_notes_admission_preserves_durable_batch_failure_and_applied_prefix(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        ServerOriginMutationStep,
        capture_server_origin_mutation_batch,
    )

    for note_id in ("prefix-note", "failed-note"):
        capture_server_origin_mutation(
            sync_service,
            user_id="user-1",
            domain="notes.note",
            operation="upsert",
            object_id=note_id,
            payload={"title": "Before", "content": "source"},
            source="server_api",
        )
    sync_service.materializers["notes.note"] = NotesMaterializer(chacha_db)
    materializer_type = NotesMaterializer
    apply = materializer_type.apply

    def fail_second(self, envelope, *, store):
        if envelope.object_id == "failed-note":
            raise RuntimeError("synthetic projection failure")
        return apply(self, envelope, store=store)

    with monkeypatch.context() as patch:
        patch.setattr(materializer_type, "apply", fail_second)
        with pytest.raises(SyncStoreError):
            capture_server_origin_mutation_batch(
                service=sync_service,
                user_id="user-1",
                source="server_api",
                idempotency_key="durable-prefix",
                steps=[
                    ServerOriginMutationStep(
                        domain="notes.note",
                        operation="upsert",
                        object_id=note_id,
                        payload={"title": "After", "content": "source"},
                        expected_product_version=1,
                    )
                    for note_id in ("prefix-note", "failed-note")
                ],
            )
    assert chacha_db.get_note_by_id("prefix-note")["title"] == "After"
    assert chacha_db.get_note_by_id("failed-note")["title"] == "Before"
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    envelopes = sync_service.store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    assert len(envelopes) == 4
    assert [item.apply_status for item in envelopes[-2:]] == ["applied", "failed"]
