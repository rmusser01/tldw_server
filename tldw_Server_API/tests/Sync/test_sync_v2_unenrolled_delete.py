"""Deleting a chat row Sync v2 never saw, with an active profile (#3181).

A row is *enrolled* when the owner's dataset holds Sync history for it. Rows that
predate the profile, rows written by a path that publishes nothing, and rows whose
capture was lost have none. Deleting such a row used to append a tombstone the
chat materializer rejected (``message_base_conflict`` / ``missing_server_message``),
which left an unresolved projection conflict and made every later Sync-routed
write for the user fail with 503.

The rule under test:

* a row with no Sync history is deleted directly, exactly as without a profile;
* the server then publishes a tombstone of it that carries the id and no
  content, recorded as already applied (owner decision Q8, 2026-10-19), so a
  device that holds a copy outside Sync deletes it too, and one that never had
  the row applies it as a no-op;
* nothing is published while another conflict blocks the dataset, and the
  direct delete still works;
* the id-only tombstone is recorded in the outbox in the delete's own
  transaction (owner decision 35, #3182), so a delete that could not publish
  (the dataset was blocked, or Sync failed after the delete) is published by
  the outbox drain once Sync can take it; one that published at once leaves a
  record the drain drops;
* a row with Sync history is still tombstoned through the log and reaches the
  other devices;
* a dataset already blocked by the old behaviour recovers on the next
  server-origin write.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.errors import SyncMaterializationPredecessorError, SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import (
    SyncConflictCreate,
    SyncEnvelope,
    SyncEnvelopeCreate,
)
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult, drain_sync_outbox
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    SERVER_ORIGIN_DEVICE_ID,
    AppliedServerOriginObject,
    SyncServerOriginMutationNotSupportedError,
    canonical_payload_hash,
    capture_server_origin_mutation,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncPushResult, SyncV2Service
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import (
    CHAT_ID,
    INPUT_ID,
    REPLY_ID,
    USER,
    _active_profile,
    _admit,
    _block_dataset,
    _client,
    _create_chat,
    _dataset_id,
    _log,
    _pull,
    _selection,
    _send_turn,
)
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import chacha_db as chacha_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import client as client
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import projection_db as projection_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import sync_service as sync_service

pytestmark = pytest.mark.integration

LEGACY_CHAT = "legacy-chat"
LEGACY_QUESTION = "legacy-question"
LEGACY_ANSWER = "legacy-answer"


def _legacy_chat(db: CharactersRAGDB, chat_id: str = LEGACY_CHAT, messages: tuple[str, ...] = ()) -> None:
    """Write a chat the way a path that publishes nothing does: owner rows, no envelope, no object state."""
    db.add_conversation({"id": chat_id, "character_id": None, "title": "Before the profile", "client_id": USER})
    for message_id in messages:
        _legacy_message(db, message_id, chat_id)


def _legacy_message(db: CharactersRAGDB, message_id: str, chat_id: str, sender: str = "user") -> None:
    db.add_message({"id": message_id, "conversation_id": chat_id, "sender": sender, "content": f"{message_id} text"})


def _is_deleted(db: CharactersRAGDB, message_id: str) -> bool:
    return bool(db.get_message_by_id(message_id, include_deleted=True)["deleted"])


def _delete_message(client: TestClient, db: CharactersRAGDB, message_id: str):
    version = db.get_message_by_id(message_id)["version"]
    return client.delete(f"/api/v1/messages/{message_id}", params={"expected_version": version})


def _delete_chat(client: TestClient, db: CharactersRAGDB, chat_id: str):
    version = db.get_conversation_by_id(chat_id)["version"]
    return client.delete(f"/api/v1/chats/{chat_id}", params={"expected_version": version})


def _blocker(service: SyncV2Service):
    return service.store.get_unresolved_materialization_conflict(_dataset_id(service))


@pytest.fixture()
def replica(tmp_path: Path) -> Iterator[tuple[SyncV2Service, CharactersRAGDB]]:
    """Another replica that runs the server's own projection: its own Sync store and chat database."""
    database = CharactersRAGDB(db_path=str(tmp_path / "replica" / "ChaChaNotes.db"), client_id=USER)
    projection = CharactersRAGDB(db_path=database.db_path_str, client_id=USER)
    try:
        service = _active_profile(SyncDatabase(sqlite_path=tmp_path / "replica" / "Sync_v2.db"), projection)
        yield service, database
    finally:
        projection.close_all_connections()
        database.close_all_connections()


def _deliver(replica_service: SyncV2Service, envelopes: list[SyncEnvelope]) -> SyncPushResult:
    """Hand pulled envelopes to the replica, which projects them under its own rules."""
    dataset_id = _dataset_id(replica_service)
    return replica_service.push(
        user_id=USER,
        dataset_id=dataset_id,
        device_id="offline-device",
        envelopes=[
            SyncEnvelopeCreate(
                dataset_id=dataset_id,
                client_envelope_id=f"replica-{item.client_envelope_id}",
                domain=item.domain,
                operation=item.operation,
                object_id=item.object_id,
                device_id="offline-device",
                client_sequence=index,
                object_revision=item.object_revision,
                parent_id=item.parent_id,
                payload=dict(item.payload),
                payload_hash=item.payload_hash,
                deleted=item.deleted,
                encryption_metadata={"policy": "server_trusted_v1"},
            )
            for index, item in enumerate(envelopes, start=1)
        ],
    )


def _outbox(db: CharactersRAGDB) -> list[tuple[str, str, str, str]]:
    """Every outbox row of the owner, failed ones too, in sequence order: domain, id, kind and state."""
    rows = db.execute_query(
        "SELECT object_domain, object_id, kind, state FROM sync_outbox WHERE owner_id = ? ORDER BY seq",
        (USER,),
    ).fetchall()
    return [(row["object_domain"], row["object_id"], row["kind"], row["state"]) for row in rows]


def _drain(db: CharactersRAGDB, service: SyncV2Service) -> SyncOutboxDrainResult:
    """One outbox drain pass for the owner, as the push/pull hook and the sweep run it."""
    return drain_sync_outbox(db, user_id=USER, sync_service=service, limit=50)


def _resolve_blocker(service: SyncV2Service) -> None:
    """A reviewer resolves the conflict that blocks the dataset."""
    blocker = _blocker(service)
    service.resolve_conflict(user_id=USER, conflict_id=blocker.conflict_id, dataset_id=_dataset_id(service), action="skip")
    assert _blocker(service) is None


def _has_sync_history(service: SyncV2Service, domain: str, object_id: str) -> bool:
    dataset_id = _dataset_id(service)
    return (
        service.store.get_current_head(dataset_id, domain, object_id) is not None
        or service.store.get_object_state(dataset_id, domain, object_id) is not None
    )


def _apply_to_replica(replica: CharactersRAGDB, envelopes: list[SyncEnvelope]) -> None:
    """Project pulled chat envelopes, tombstones included, the way another device would.

    A tombstone with no base names a row the server never published; the
    device applies it under the satisfied rule (§5.4), as the materializer does.
    """
    for envelope in envelopes:
        payload = envelope.payload
        key = (envelope.domain, envelope.operation)
        revision = envelope.object_revision or 1
        if key == ("chat.conversation", "upsert"):
            replica.upsert_conversation_from_sync(
                conversation_id=envelope.object_id,
                title=payload.get("title"),
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                object_hash=envelope.payload_hash or "",
                state=payload.get("state"),
                source=payload.get("source"),
            )
        elif key == ("chat.message", "append"):
            replica.append_message_from_sync(
                stable_message_id=envelope.object_id,
                conversation_id=payload["conversation_id"],
                sender=payload["sender"],
                content=payload.get("content"),
                timestamp=payload.get("timestamp"),
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                payload_hash=envelope.payload_hash or "",
                parent_message_id=payload.get("parent_message_id"),
            )
        elif key == ("chat.message", "tombstone") and envelope.base_object_hash is None:
            replica.tombstone_unsynced_message_from_sync(
                stable_message_id=envelope.object_id,
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                object_hash=envelope.payload_hash or "",
            )
        elif key == ("chat.message", "tombstone"):
            replica.tombstone_message_from_sync(
                stable_message_id=envelope.object_id,
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                object_hash=envelope.base_object_hash or "",
            )
        elif key == ("chat.conversation", "tombstone") and envelope.base_object_hash is None:
            replica.tombstone_unsynced_conversation_from_sync(
                conversation_id=envelope.object_id,
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                object_hash=envelope.payload_hash or "",
            )
        elif key == ("chat.conversation", "tombstone"):
            replica.tombstone_conversation_from_sync(
                conversation_id=envelope.object_id,
                sync_client_id=str(replica.client_id),
                object_revision=revision,
                object_hash=envelope.payload_hash or "",
            )
        else:
            raise AssertionError(f"unexpected envelope {envelope.domain}/{envelope.operation}")


def _id_only_tombstones(service: SyncV2Service) -> list[tuple[str, str, dict[str, object]]]:
    """The id-only tombstones the server published for rows it deleted directly."""
    return [
        (item.domain, item.object_id, dict(item.payload))
        for item in _pull(service)
        if item.operation == "tombstone" and item.base_object_hash is None and item.device_id == SERVER_ORIGIN_DEVICE_ID
    ]


def _message_tombstone_payload(message_id: str, chat_id: str) -> dict[str, object]:
    return {"id": message_id, "deleted": True, "conversation_id": chat_id, "client_id": USER, "owner_user_id": USER}


def _chat_tombstone_payload(chat_id: str) -> dict[str, object]:
    return {"id": chat_id, "deleted": True, "client_id": USER, "owner_user_id": USER}


def _leave_the_old_bug_behind(service: SyncV2Service, message_id: str, chat_id: str) -> SyncEnvelope:
    """Leave what the delete routes left before the fix: the blocked dataset of #3181.

    That is the server's own tombstone of a row Sync never saw, accepted, with
    ``apply_status = conflict`` and an unresolved projection conflict. It is
    stored directly, because projecting such a tombstone no longer rejects it.
    """
    dataset_id = _dataset_id(service)
    payload: dict[str, object] = {
        "id": message_id,
        "deleted": True,
        "conversation_id": chat_id,
        "client_id": USER,
        "owner_user_id": USER,
    }
    payload_hash, payload_size = canonical_payload_hash(payload)
    stranded = service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=dataset_id,
            client_envelope_id=f"server-origin-stranded-{message_id}",
            domain="chat.message",
            operation="tombstone",
            object_id=message_id,
            device_id=SERVER_ORIGIN_DEVICE_ID,
            client_sequence=None,
            object_revision=1,
            parent_id=chat_id,
            payload=payload,
            payload_hash=payload_hash,
            payload_size_bytes=payload_size,
            deleted=True,
            encryption_metadata={"policy": "server_trusted_v1"},
            routing_metadata={"source": "server_api", "origin": "server", "server_device_id": SERVER_ORIGIN_DEVICE_ID},
            status="accepted",
        )
    )
    stranded = service.store.mark_envelope_apply_status(
        stranded.server_cursor,
        apply_status="conflict",
        apply_error_code="message_base_conflict",
        apply_error_message="chat.message tombstone requires an existing server message base state",
    )
    service.store.insert_conflict(
        SyncConflictCreate(
            conflict_id=f"conflict-stranded-{message_id}",
            dataset_id=dataset_id,
            domain="chat.message",
            entity_id=message_id,
            conflict_type="message_base_conflict",
            local_envelope_id=stranded.client_envelope_id,
            server_sequence=stranded.server_cursor,
            metadata={"reason": "missing_server_message"},
        )
    )
    blocker = _blocker(service)
    assert blocker is not None and blocker.metadata["reason"] == "missing_server_message"
    return stranded


# ---------------------------------------------------------------------------
# A row Sync never saw is deleted directly, and an id-only tombstone is published
# ---------------------------------------------------------------------------


def test_deleting_a_message_sync_never_saw_deletes_it_and_publishes_an_id_only_tombstone(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))

    deleted = _delete_message(client, chacha_db, LEGACY_QUESTION)

    assert deleted.status_code == 204, deleted.text
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert not _is_deleted(chacha_db, LEGACY_ANSWER)
    assert _log(sync_service) == [("chat.message", "tombstone", LEGACY_QUESTION, "applied")]
    assert sync_service.store.list_conflicts(_dataset_id(sync_service)) == []
    assert _blocker(sync_service) is None
    state = sync_service.store.get_object_state(_dataset_id(sync_service), "chat.message", LEGACY_QUESTION)
    assert (state.deleted, state.object_revision) == (True, 1)
    (tombstone,) = _pull(sync_service)
    assert (tombstone.device_id, tombstone.parent_id, tombstone.object_revision, tombstone.base_server_cursor) == (
        SERVER_ORIGIN_DEVICE_ID, LEGACY_CHAT, 1, None,
    )
    # The id, never the content.
    assert tombstone.payload == _message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT)
    assert tombstone.routing_metadata["server_owner_user_id"] == USER


def test_the_dataset_still_takes_writes_after_deleting_a_message_sync_never_saw(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The dataset-blocking half of #3181: every later Sync-routed write must still succeed."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    assert _delete_message(client, chacha_db, LEGACY_QUESTION).status_code == 204

    created = client.post("/api/v1/chats/", json={"title": "After the delete"})
    assert created.status_code == 201, created.text
    sent = client.post(f"/api/v1/chats/{created.json()['id']}/messages", json={"role": "user", "content": "still works"})
    assert sent.status_code == 201, sent.text
    reference = _send_turn(client)

    assert reference["input_message_id"] == INPUT_ID
    assert _blocker(sync_service) is None
    assert {item[3] for item in _log(sync_service)} == {"applied"}


def test_deleting_a_chat_sync_never_saw_publishes_id_only_tombstones_messages_first(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Every row is deleted directly and then published by id: the messages, then the chat."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT, include_deleted=True)["deleted"] in (1, True)
    assert _is_deleted(chacha_db, LEGACY_QUESTION) and _is_deleted(chacha_db, LEGACY_ANSWER)
    assert _id_only_tombstones(sync_service) == [
        ("chat.message", LEGACY_QUESTION, _message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT)),
        ("chat.message", LEGACY_ANSWER, _message_tombstone_payload(LEGACY_ANSWER, LEGACY_CHAT)),
        ("chat.conversation", LEGACY_CHAT, _chat_tombstone_payload(LEGACY_CHAT)),
    ]
    assert {item[3] for item in _log(sync_service)} == {"applied"}
    assert sync_service.store.list_conflicts(_dataset_id(sync_service)) == []
    assert sync_service.store.get_object_state(_dataset_id(sync_service), "chat.conversation", LEGACY_CHAT).deleted
    # Each direct delete recorded its tombstone in the outbox (decision 35); they were published at
    # once, so the drain finds them and publishes nothing twice.
    published = _log(sync_service)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=3)
    assert _log(sync_service) == published
    assert _outbox(chacha_db) == []
    # The dataset is still healthy.
    assert client.post("/api/v1/chats/", json={"title": "After the delete"}).status_code == 201


@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_deleting_an_empty_chat_sync_never_saw_publishes_only_the_chat(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_failure: bool,
) -> None:
    _legacy_chat(chacha_db)
    if cleanup_failure:
        publication = chacha_db._keyword_publication

        @contextmanager
        def fail_after_commit():
            monkeypatch.setattr(chacha_db, "_keyword_publication", publication)
            with publication() as conn:
                yield conn
            raise KeywordPublicationCommittedCleanupError("discarded checkout")

        monkeypatch.setattr(chacha_db, "_keyword_publication", fail_after_commit)

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _outbox(chacha_db) == [("chat.conversation", LEGACY_CHAT, "tombstone", "pending")]
    assert _log(sync_service) == [("chat.conversation", "tombstone", LEGACY_CHAT, "applied")]


def test_a_message_whose_capture_was_lost_can_be_deleted(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The window between the owner commit and the Sync commit leaves a row with no Sync history."""
    assert _create_chat(client).status_code == 201
    selection = _selection(client, CHAT_ID)
    original_insert = SyncDatabase.insert_envelope

    def failing_insert(self, envelope, **kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", failing_insert)
    assert _admit(client, CHAT_ID, selection).status_code == 503
    monkeypatch.setattr(SyncDatabase, "insert_envelope", original_insert)
    assert chacha_db.get_message_by_id(INPUT_ID) is not None
    before = _log(sync_service)

    deleted = _delete_message(client, chacha_db, INPUT_ID)

    assert deleted.status_code == 204, deleted.text
    assert _is_deleted(chacha_db, INPUT_ID)
    assert _log(sync_service) == [*before, ("chat.message", "tombstone", INPUT_ID, "applied")]
    assert _blocker(sync_service) is None


# ---------------------------------------------------------------------------
# A chat with both kinds of row
# ---------------------------------------------------------------------------


def test_deleting_a_published_chat_with_rows_sync_never_saw_tombstones_only_the_published_rows(
    tmp_path: Path,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The chat and one turn are in the log; a later unpublished save is not."""
    _send_turn(client)
    _legacy_message(chacha_db, "unpublished-save", CHAT_ID, sender="assistant")
    replica = CharactersRAGDB(db_path=str(tmp_path / "replica" / "ChaChaNotes.db"), client_id="offline-device")
    try:
        _apply_to_replica(replica, _pull(sync_service))
        assert [row["id"] for row in replica.get_messages_for_conversation(CHAT_ID)] == [INPUT_ID, REPLY_ID]

        deleted = _delete_chat(client, chacha_db, CHAT_ID)

        assert deleted.status_code == 204, deleted.text
        assert _log(sync_service)[3:] == [
            ("chat.message", "tombstone", "unpublished-save", "applied"),
            ("chat.message", "tombstone", INPUT_ID, "applied"),
            ("chat.message", "tombstone", REPLY_ID, "applied"),
            ("chat.conversation", "tombstone", CHAT_ID, "applied"),
        ]
        assert sync_service.store.list_conflicts(_dataset_id(sync_service)) == []
        for message_id in (INPUT_ID, REPLY_ID, "unpublished-save"):
            assert _is_deleted(chacha_db, message_id)
        assert _id_only_tombstones(sync_service) == [
            ("chat.message", "unpublished-save", _message_tombstone_payload("unpublished-save", CHAT_ID)),
        ]
        assert chacha_db.get_conversation_by_id(CHAT_ID) is None
        # Only the row deleted directly is recorded in the outbox; the log tombstoned the others.
        assert _outbox(chacha_db) == [("chat.message", "unpublished-save", "tombstone", "pending")]

        # The other device receives the deletes, and the one of a row it never had is a no-op.
        _apply_to_replica(replica, _pull(sync_service)[3:])
        assert replica.get_conversation_by_id(CHAT_ID) is None
        assert replica.get_messages_for_conversation(CHAT_ID) == []
    finally:
        replica.close_all_connections()
    assert client.post("/api/v1/chats/", json={"title": "After the delete"}).status_code == 201


def test_deleting_a_chat_sync_never_saw_with_a_published_message_publishes_the_rest_by_id(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """A chat that predates the profile, continued under it: the old rows follow by id, the chat last."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    sent = client.post(f"/api/v1/chats/{LEGACY_CHAT}/messages", json={"role": "user", "content": "sent under the profile"})
    assert sent.status_code == 201, sent.text
    published_id = sent.json()["id"]
    assert _log(sync_service) == [("chat.message", "append", published_id, "applied")]

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert _log(sync_service) == [
        ("chat.message", "append", published_id, "applied"),
        ("chat.message", "tombstone", LEGACY_QUESTION, "applied"),
        ("chat.message", "tombstone", published_id, "applied"),
        ("chat.conversation", "tombstone", LEGACY_CHAT, "applied"),
    ]
    assert sync_service.store.list_conflicts(_dataset_id(sync_service)) == []
    assert _is_deleted(chacha_db, LEGACY_QUESTION) and _is_deleted(chacha_db, published_id)
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert client.post("/api/v1/chats/", json={"title": "After the delete"}).status_code == 201


def test_deleting_one_unpublished_message_leaves_its_published_neighbours_alone(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _send_turn(client)
    _legacy_message(chacha_db, "unpublished-save", CHAT_ID, sender="assistant")
    before = _log(sync_service)

    deleted = _delete_message(client, chacha_db, "unpublished-save")

    assert deleted.status_code == 204, deleted.text
    assert _is_deleted(chacha_db, "unpublished-save")
    assert not _is_deleted(chacha_db, INPUT_ID) and not _is_deleted(chacha_db, REPLY_ID)
    assert _log(sync_service) == [*before, ("chat.message", "tombstone", "unpublished-save", "applied")]
    # The chat is enrolled, so its row is not touched outside the log.
    state = sync_service.store.get_object_state(_dataset_id(sync_service), "chat.conversation", CHAT_ID)
    assert chacha_db.get_conversation_by_id(CHAT_ID)["version"] == state.object_revision


# ---------------------------------------------------------------------------
# A published row is still tombstoned through the log
# ---------------------------------------------------------------------------


def test_deleting_a_published_message_still_tombstones_it_and_reaches_a_second_device(
    tmp_path: Path,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _send_turn(client)
    replica = CharactersRAGDB(db_path=str(tmp_path / "replica" / "ChaChaNotes.db"), client_id="offline-device")
    try:
        _apply_to_replica(replica, _pull(sync_service))

        deleted = _delete_message(client, chacha_db, REPLY_ID)

        assert deleted.status_code == 204, deleted.text
        assert _log(sync_service)[3:] == [("chat.message", "tombstone", REPLY_ID, "applied")]
        tombstone = _pull(sync_service)[-1]
        assert (tombstone.operation, tombstone.object_id, tombstone.device_id) == (
            "tombstone", REPLY_ID, SERVER_ORIGIN_DEVICE_ID,
        )
        assert sync_service.store.get_object_state(_dataset_id(sync_service), "chat.message", REPLY_ID).deleted
        assert _is_deleted(chacha_db, REPLY_ID)

        _apply_to_replica(replica, [tombstone])
        assert [row["id"] for row in replica.get_messages_for_conversation(CHAT_ID)] == [INPUT_ID]
    finally:
        replica.close_all_connections()


def test_a_message_whose_envelope_is_not_applied_yet_is_not_deleted_directly(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """A device may already hold a row whose append is accepted but not projected: it is not "never seen"."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    dataset_id = _dataset_id(sync_service)
    sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=dataset_id,
            client_envelope_id="env-pending-append",
            domain="chat.message",
            operation="append",
            object_id=LEGACY_QUESTION,
            device_id="offline-device",
            client_sequence=1,
            object_revision=1,
            parent_id=LEGACY_CHAT,
            payload={"conversation_id": LEGACY_CHAT, "sender": "user", "content": "pending"},
            payload_hash="sha256:pending-append",
            encryption_metadata={"policy": "server_trusted_v1"},
            status="accepted",
        )
    )
    before = _log(sync_service)

    refused = _delete_message(client, chacha_db, LEGACY_QUESTION)

    assert refused.status_code == 503, refused.text
    assert not _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _log(sync_service) == before
    assert _blocker(sync_service) is None


def test_a_row_sync_never_saw_is_deleted_while_another_conflict_blocks_the_dataset_and_published_once_it_is_resolved(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """An unrelated unresolved conflict does not stop a direct delete; its tombstone waits for the conflict.

    Before decision 35 the tombstone was never published, so a device that kept
    a copy outside Sync kept it for good. Now the delete records it in the
    outbox, and the drain publishes it once the dataset is unblocked.
    """
    _send_turn(client)
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _block_dataset(sync_service)
    before = _log(sync_service)

    direct = _delete_message(client, chacha_db, LEGACY_QUESTION)
    published = _delete_message(client, chacha_db, REPLY_ID)

    assert direct.status_code == 204, direct.text
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert not _has_sync_history(sync_service, "chat.message", LEGACY_QUESTION)
    # A published row needs a tombstone, which the blocked dataset cannot take.
    assert published.status_code == 503, published.text
    assert published.json()["detail"]["error_code"] == "sync_server_origin_append_failed"
    assert not _is_deleted(chacha_db, REPLY_ID)
    assert _log(sync_service) == before
    assert _blocker(sync_service).conflict_id == "conflict-unresolved"
    assert _outbox(chacha_db) == [("chat.message", LEGACY_QUESTION, "tombstone", "pending")]

    # Nothing is published while the dataset stays blocked.
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(pending=1)
    assert _log(sync_service) == before

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=1)

    assert _log(sync_service)[-1] == ("chat.message", "tombstone", LEGACY_QUESTION, "applied")
    assert _id_only_tombstones(sync_service) == [
        ("chat.message", LEGACY_QUESTION, _message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT)),
    ]
    tombstone = sync_service.store.get_current_head(_dataset_id(sync_service), "chat.message", LEGACY_QUESTION)
    assert (tombstone.parent_id, tombstone.object_revision, tombstone.base_server_cursor) == (LEGACY_CHAT, 1, None)
    assert _outbox(chacha_db) == []


def test_a_direct_message_delete_whose_tombstone_sync_could_not_record_is_published_by_the_next_drain(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Sync fails after the direct delete: the user's delete still succeeds, and the tombstone is not lost."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    original_insert = SyncDatabase.insert_envelope

    def failing_insert(self, envelope, **kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", failing_insert)

    deleted = _delete_message(client, chacha_db, LEGACY_QUESTION)

    assert deleted.status_code == 204, deleted.text
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == [("chat.message", LEGACY_QUESTION, "tombstone", "pending")]

    monkeypatch.setattr(SyncDatabase, "insert_envelope", original_insert)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=1)

    assert _log(sync_service) == [("chat.message", "tombstone", LEGACY_QUESTION, "applied")]
    assert _id_only_tombstones(sync_service) == [
        ("chat.message", LEGACY_QUESTION, _message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT)),
    ]
    assert _outbox(chacha_db) == []


def test_a_direct_message_delete_that_published_at_once_leaves_only_a_record_the_drain_drops(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The record is written before the Sync commit can be known; the drain finds the tombstone and publishes nothing."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    assert _delete_message(client, chacha_db, LEGACY_QUESTION).status_code == 204
    published = _log(sync_service)
    assert published == [("chat.message", "tombstone", LEGACY_QUESTION, "applied")]

    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=1)

    assert _log(sync_service) == published
    assert _outbox(chacha_db) == []


# The owner database's errors an outbox write can raise. ChaChaNotes' InputError is a
# ValueError, not a CharactersRAGDBError (Wave 12 review c4).
_OUTBOX_WRITE_ERRORS = [
    pytest.param(CharactersRAGDBError("outbox is unavailable"), id="database_error"),
    pytest.param(InputError("A chat.message outbox row needs its conversation_id."), id="input_error"),
]


@pytest.mark.parametrize("error", _OUTBOX_WRITE_ERRORS)
def test_a_direct_message_delete_and_its_outbox_record_commit_together(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    error: Exception,
) -> None:
    """The record is written in the delete's own transaction: if it cannot be written, the delete rolls back."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))

    def failing_enqueue(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(chacha_db.sync_outbox, "enqueue", failing_enqueue)

    refused = _delete_message(client, chacha_db, LEGACY_QUESTION)

    assert refused.status_code == 500, refused.text
    # The outbox is a ChaChaNotes table written with the delete, not a Sync call: the
    # error is the owner database's, and never claims that Sync failed. An InputError
    # here describes the server's own write, not the request, so it is no 400 either.
    assert refused.json()["detail"] == "Failed to delete message"
    assert not _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_a_direct_message_delete_that_loses_to_a_concurrent_edit_answers_409(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """A stale version found by the delete itself is the owner database's conflict, as without Sync."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))

    def changed_meanwhile(*_args, **_kwargs):
        raise ConflictError("the message changed since it was read")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade.remove_message_from_conversation",
        changed_meanwhile,
    )

    refused = _delete_message(client, chacha_db, LEGACY_QUESTION)

    assert refused.status_code == 409, refused.text
    assert not _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_a_direct_chat_delete_while_blocked_is_published_by_id_once_the_conflict_is_resolved(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    """The visible change of decision 35: a device that kept the chat outside Sync now deletes it too.

    The messages come first, then the chat, as when the route publishes at once.
    """
    replica_service, replica_db = replica
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    _legacy_chat(replica_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    _block_dataset(sync_service)
    before = _log(sync_service)

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _is_deleted(chacha_db, LEGACY_QUESTION) and _is_deleted(chacha_db, LEGACY_ANSWER)
    assert _log(sync_service) == before
    assert _outbox(chacha_db) == [
        ("chat.message", LEGACY_QUESTION, "tombstone", "pending"),
        ("chat.message", LEGACY_ANSWER, "tombstone", "pending"),
        ("chat.conversation", LEGACY_CHAT, "tombstone", "pending"),
    ]
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(pending=3)
    assert _log(sync_service) == before

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=3)

    assert _id_only_tombstones(sync_service) == [
        ("chat.message", LEGACY_QUESTION, _message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT)),
        ("chat.message", LEGACY_ANSWER, _message_tombstone_payload(LEGACY_ANSWER, LEGACY_CHAT)),
        ("chat.conversation", LEGACY_CHAT, _chat_tombstone_payload(LEGACY_CHAT)),
    ]
    assert _outbox(chacha_db) == []

    delivered = _deliver(replica_service, [item for item in _pull(sync_service) if item.operation == "tombstone"])

    assert delivered.conflicts == [] and delivered.rejected == []
    assert [item.apply_status for item in delivered.accepted] == ["applied", "applied", "applied"]
    assert _is_deleted(replica_db, LEGACY_QUESTION) and _is_deleted(replica_db, LEGACY_ANSWER)
    assert replica_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _blocker(replica_service) is None


def test_a_direct_chat_delete_whose_tombstones_sync_could_not_record_is_published_by_the_next_drain(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Sync fails after each direct delete: the chat is still deleted, and its tombstones wait in the outbox."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    original_insert = SyncDatabase.insert_envelope

    def failing_insert(self, envelope, **kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", failing_insert)

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _is_deleted(chacha_db, LEGACY_QUESTION) and _is_deleted(chacha_db, LEGACY_ANSWER)
    assert _log(sync_service) == []
    assert [row[:3] for row in _outbox(chacha_db)] == [
        ("chat.message", LEGACY_QUESTION, "tombstone"),
        ("chat.message", LEGACY_ANSWER, "tombstone"),
        ("chat.conversation", LEGACY_CHAT, "tombstone"),
    ]

    monkeypatch.setattr(SyncDatabase, "insert_envelope", original_insert)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=3)

    assert _log(sync_service) == [
        ("chat.message", "tombstone", LEGACY_QUESTION, "applied"),
        ("chat.message", "tombstone", LEGACY_ANSWER, "applied"),
        ("chat.conversation", "tombstone", LEGACY_CHAT, "applied"),
    ]
    assert _outbox(chacha_db) == []


def test_a_direct_chat_delete_whose_chat_record_cannot_be_written_keeps_the_chat(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The chat step and its record are one transaction: if the record cannot be written, the chat stays.

    Its messages were deleted by the step before, which committed (see the
    two-transaction test below).
    """
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    real = chacha_db.sync_outbox.enqueue

    def chat_record_fails(conn, **kwargs):
        if kwargs["domain"] == "chat.conversation":
            raise CharactersRAGDBError("outbox is unavailable")
        return real(conn, **kwargs)

    monkeypatch.setattr(chacha_db.sync_outbox, "enqueue", chat_record_fails)

    refused = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert refused.status_code == 500, refused.text
    assert refused.json()["detail"] == "Failed to delete chat session"
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is not None
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _log(sync_service) == [("chat.message", "tombstone", LEGACY_QUESTION, "applied")]
    assert _outbox(chacha_db) == [("chat.message", LEGACY_QUESTION, "tombstone", "pending")]


def _outbox_seq(db: CharactersRAGDB) -> dict[tuple[str, str], int]:
    """Each outbox row's sequence, keyed by domain and id."""
    rows = db.execute_query(
        "SELECT object_domain, object_id, seq FROM sync_outbox WHERE owner_id = ? ORDER BY seq", (USER,)
    ).fetchall()
    return {(row["object_domain"], row["object_id"]): int(row["seq"]) for row in rows}


def _fail_the_chat_step_once(monkeypatch: pytest.MonkeyPatch, db: CharactersRAGDB, failure: str) -> None:
    """Make the chat step of a direct chat delete fail once, after its messages step committed."""
    if failure == "sync":
        # The chat step's own fence call is the second one; Sync is unavailable by then.
        target = "tldw_Server_API.app.api.v1.endpoints.character_chat_sessions.delete_unenrolled_server_origin_objects"
        real = server_origin.delete_unenrolled_server_origin_objects
        calls: list[int] = []

        def fence_lost(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                monkeypatch.setattr(target, real)
                raise SyncStoreError("Sync projection fence is unavailable")
            return real(*args, **kwargs)

        monkeypatch.setattr(target, fence_lost)
        return
    real_delete = db.soft_delete_conversation
    # Not "database is locked": the Sync fence reads that message as its own lock timeout (503).
    error = ConflictError("the chat changed since it was read") if failure == "conflict" else CharactersRAGDBError(
        "disk I/O error"
    )

    def fails_once(*args, **kwargs):
        monkeypatch.setattr(db, "soft_delete_conversation", real_delete)
        raise error

    monkeypatch.setattr(db, "soft_delete_conversation", fails_once)


@pytest.mark.parametrize("blocked", [False, True], ids=["unblocked", "blocked"])
@pytest.mark.parametrize(("failure", "status_code"), [("conflict", 409), ("database", 500), ("sync", 503)])
def test_a_chat_step_that_fails_after_the_messages_step_leaves_the_messages_deleted_and_a_retry_finishes(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    blocked: bool,
    failure: str,
    status_code: int,
) -> None:
    """Pins Wave 12 review c3, which predates Wave 12: a direct chat delete is two owner transactions.

    The messages, with their outbox records, commit first; the chat, with its
    record, second. When the chat step fails, the messages stay deleted, with
    their tombstones published (or queued while the dataset is blocked), the
    chat stays live, and the client gets the chat step's error. Nothing is
    lost: retrying the delete deletes the chat, and its record gets a later
    sequence than its messages', so the drain publishes it after them.
    """
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    if blocked:
        _block_dataset(sync_service)
    before = _log(sync_service)
    message_tombstones = [
        ("chat.message", "tombstone", LEGACY_QUESTION, "applied"),
        ("chat.message", "tombstone", LEGACY_ANSWER, "applied"),
    ]
    _fail_the_chat_step_once(monkeypatch, chacha_db, failure)

    refused = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert refused.status_code == status_code, refused.text
    assert _is_deleted(chacha_db, LEGACY_QUESTION) and _is_deleted(chacha_db, LEGACY_ANSWER)
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is not None
    assert _log(sync_service) == (before if blocked else [*before, *message_tombstones])
    assert _outbox(chacha_db) == [
        ("chat.message", LEGACY_QUESTION, "tombstone", "pending"),
        ("chat.message", LEGACY_ANSWER, "tombstone", "pending"),
    ]

    retried = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert retried.status_code == 204, retried.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    seq = _outbox_seq(chacha_db)
    assert list(seq) == [
        ("chat.message", LEGACY_QUESTION),
        ("chat.message", LEGACY_ANSWER),
        ("chat.conversation", LEGACY_CHAT),
    ]
    assert seq["chat.conversation", LEGACY_CHAT] > max(seq["chat.message", LEGACY_QUESTION], seq["chat.message", LEGACY_ANSWER])
    chat_tombstone = ("chat.conversation", "tombstone", LEGACY_CHAT, "applied")
    if blocked:
        assert _log(sync_service) == before
        _resolve_blocker(sync_service)
        assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=3)
    else:
        assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=3)
    assert _log(sync_service)[-3:] == [*message_tombstones, chat_tombstone]
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("error", _OUTBOX_WRITE_ERRORS)
def test_a_direct_chat_delete_whose_message_records_cannot_be_written_deletes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    error: Exception,
) -> None:
    """The messages and their records are one transaction; its failure is the owner database's, not Sync's."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))

    def failing_enqueue(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(chacha_db.sync_outbox, "enqueue", failing_enqueue)

    refused = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert refused.status_code == 500, refused.text
    assert refused.json()["detail"] == "Failed to delete chat session"
    assert not _is_deleted(chacha_db, LEGACY_QUESTION) and not _is_deleted(chacha_db, LEGACY_ANSWER)
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is not None
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_a_blocked_dataset_refuses_a_chat_delete_that_needs_tombstones_before_deleting_anything(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The unpublished rows are not deleted on their own when the published ones cannot be."""
    _send_turn(client)
    _legacy_message(chacha_db, "unpublished-save", CHAT_ID, sender="assistant")
    _block_dataset(sync_service)
    before = _log(sync_service)

    refused = _delete_chat(client, chacha_db, CHAT_ID)

    assert refused.status_code == 503, refused.text
    assert refused.json()["detail"]["error_code"] == "sync_server_origin_append_failed"
    for message_id in (INPUT_ID, REPLY_ID, "unpublished-save"):
        assert not _is_deleted(chacha_db, message_id)
    assert chacha_db.get_conversation_by_id(CHAT_ID) is not None
    assert _log(sync_service) == before


def test_a_stale_message_version_deletes_none_of_a_chat_sync_never_saw(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The direct message deletes of one chat delete are one transaction."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    original = chacha_db.get_messages_for_conversation

    def stale_second_message(*args, **kwargs):
        rows = original(*args, **kwargs)
        for row in rows:
            if row["id"] == LEGACY_ANSWER:
                row["version"] = 7
        return rows

    monkeypatch.setattr(chacha_db, "get_messages_for_conversation", stale_second_message)

    refused = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert refused.status_code == 409, refused.text
    assert not _is_deleted(chacha_db, LEGACY_QUESTION) and not _is_deleted(chacha_db, LEGACY_ANSWER)
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is not None
    assert _log(sync_service) == []
    assert _blocker(sync_service) is None
    # The outbox records roll back with the deletes they describe.
    assert _outbox(chacha_db) == []


def test_version_mismatch_still_refuses_before_any_delete(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))

    stale_message = client.delete(f"/api/v1/messages/{LEGACY_QUESTION}", params={"expected_version": 7})
    stale_chat = client.delete(f"/api/v1/chats/{LEGACY_CHAT}", params={"expected_version": 7})

    assert stale_message.status_code == 409, stale_message.text
    assert stale_chat.status_code == 409, stale_chat.text
    assert not _is_deleted(chacha_db, LEGACY_QUESTION)
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is not None
    assert _log(sync_service) == []


# ---------------------------------------------------------------------------
# After a direct delete
# ---------------------------------------------------------------------------


def test_retrying_the_lost_admission_after_its_row_was_deleted_is_refused_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The retry that would have published the row finds it deleted: the owner refuses, nothing is recorded."""
    assert _create_chat(client).status_code == 201
    selection = _selection(client, CHAT_ID)
    original_insert = SyncDatabase.insert_envelope

    def failing_insert(self, envelope, **kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", failing_insert)
    assert _admit(client, CHAT_ID, selection).status_code == 503
    monkeypatch.setattr(SyncDatabase, "insert_envelope", original_insert)
    assert _delete_message(client, chacha_db, INPUT_ID).status_code == 204
    before = _log(sync_service)

    retried = _admit(client, CHAT_ID, selection)

    assert retried.status_code == 409, retried.text
    assert retried.json()["detail"]["status"] == "stale_selection"
    assert _log(sync_service) == before
    assert _blocker(sync_service) is None
    assert client.post("/api/v1/chats/", json={"title": "After the retry"}).status_code == 201


def test_a_device_that_later_publishes_its_own_copy_of_a_directly_deleted_row_is_told_it_was_deleted(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """A device can hold a row under the same id without Sync. Its append now meets the published delete.

    Before the id-only tombstone, the server's delete was not in the log, so the
    device's later append enrolled the message for every other device while the
    server row stayed deleted (§5.2, route 2). Now the tombstone is the object's
    head: the append is a push conflict, which blocks nothing, and the device
    pulls the delete instead.
    """
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    assert _delete_message(client, chacha_db, LEGACY_QUESTION).status_code == 204
    dataset_id = _dataset_id(sync_service)

    pushed = sync_service.push(
        user_id=USER,
        dataset_id=dataset_id,
        device_id="offline-device",
        envelopes=[
            SyncEnvelopeCreate(
                dataset_id=dataset_id,
                client_envelope_id="env-device-own-copy",
                domain="chat.message",
                operation="append",
                object_id=LEGACY_QUESTION,
                device_id="offline-device",
                client_sequence=1,
                object_revision=1,
                parent_id=LEGACY_CHAT,
                payload={"conversation_id": LEGACY_CHAT, "sender": "user", "content": f"{LEGACY_QUESTION} text"},
                payload_hash="sha256:device-own-copy",
                encryption_metadata={"policy": "server_trusted_v1"},
            )
        ],
    )

    assert pushed.accepted == [] and pushed.rejected == []
    assert [item.client_envelope_id for item in pushed.conflicts] == ["env-device-own-copy"]
    assert _blocker(sync_service) is None
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert sync_service.store.get_object_state(dataset_id, "chat.message", LEGACY_QUESTION).deleted is True
    assert [(item.operation, item.object_id) for item in _pull(sync_service)] == [("tombstone", LEGACY_QUESTION)]
    assert client.post("/api/v1/chats/", json={"title": "After the push"}).status_code == 201


def test_a_row_another_dataset_of_the_owner_holds_is_not_published_by_id(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """The id-only tombstone is for rows Sync never saw. This one came from another dataset (§5.2, route 3).

    The default dataset has no history for it, so the route still deletes it
    directly, as before. But a replica that holds the row through the other
    dataset would read a tombstone of it in the default dataset as one that is
    not its to apply, and record a conflict there. So nothing is published.
    """
    sync_service.enroll_dataset(user_id=USER, dataset_id="second-dataset", domains=["chat.conversation", "chat.message"])
    pushed = sync_service.push(
        user_id=USER,
        dataset_id="second-dataset",
        device_id="offline-device",
        envelopes=[
            SyncEnvelopeCreate(
                dataset_id="second-dataset",
                client_envelope_id="env-second-chat",
                domain="chat.conversation",
                operation="upsert",
                object_id="second-chat",
                device_id="offline-device",
                client_sequence=1,
                object_revision=1,
                payload={"title": "From the other dataset"},
                payload_hash="sha256:second-chat",
                encryption_metadata={"policy": "server_trusted_v1"},
            ),
            SyncEnvelopeCreate(
                dataset_id="second-dataset",
                client_envelope_id="env-second-message",
                domain="chat.message",
                operation="append",
                object_id="second-message",
                device_id="offline-device",
                client_sequence=2,
                object_revision=1,
                parent_id="second-chat",
                payload={"conversation_id": "second-chat", "sender": "user", "content": "held by the other dataset"},
                payload_hash="sha256:second-message",
                encryption_metadata={"policy": "server_trusted_v1"},
            ),
        ],
    )
    assert [item.apply_status for item in pushed.accepted] == ["applied", "applied"], (pushed.rejected, pushed.conflicts)

    deleted = _delete_message(client, chacha_db, "second-message")

    assert deleted.status_code == 204, deleted.text
    assert _is_deleted(chacha_db, "second-message")
    assert _log(sync_service) == []
    assert not _has_sync_history(sync_service, "chat.message", "second-message")
    assert _blocker(sync_service) is None
    # The outbox record of the delete is dropped by the drain, not published (Q9).
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=1)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_deleting_the_row_again_publishes_nothing_twice(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    version = chacha_db.get_message_by_id(LEGACY_QUESTION)["version"]
    assert client.delete(f"/api/v1/messages/{LEGACY_QUESTION}", params={"expected_version": version}).status_code == 204
    before = _log(sync_service)

    again = client.delete(f"/api/v1/messages/{LEGACY_QUESTION}", params={"expected_version": version})

    assert again.status_code == 404, again.text
    assert _log(sync_service) == before == [("chat.message", "tombstone", LEGACY_QUESTION, "applied")]


def test_a_device_that_never_had_the_row_applies_the_id_only_tombstone_as_a_no_op(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    replica_service, replica_db = replica
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    assert _delete_chat(client, chacha_db, LEGACY_CHAT).status_code == 204

    delivered = _deliver(replica_service, _pull(sync_service))

    assert delivered.conflicts == [] and delivered.rejected == []
    assert [item.apply_status for item in delivered.accepted] == ["applied", "applied"]
    assert replica_db.get_message_by_id(LEGACY_QUESTION, include_deleted=True) is None
    assert replica_db.get_conversation_by_id(LEGACY_CHAT, include_deleted=True) is None
    assert _blocker(replica_service) is None


def test_a_device_that_kept_a_copy_deletes_it_when_the_id_only_tombstone_arrives(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    """The point of publishing: both sides held the chat outside Sync, and both end without it."""
    replica_service, replica_db = replica
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _legacy_chat(replica_db, messages=(LEGACY_QUESTION,))
    assert _delete_chat(client, chacha_db, LEGACY_CHAT).status_code == 204

    delivered = _deliver(replica_service, _pull(sync_service))

    assert delivered.conflicts == []
    assert [item.apply_status for item in delivered.accepted] == ["applied", "applied"]
    assert _is_deleted(replica_db, LEGACY_QUESTION)
    assert replica_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _blocker(replica_service) is None


# ---------------------------------------------------------------------------
# A dataset already blocked by the old behaviour
# ---------------------------------------------------------------------------


def test_a_dataset_blocked_by_the_old_delete_recovers_on_the_next_write(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    stranded = _leave_the_old_bug_behind(sync_service, LEGACY_QUESTION, LEGACY_CHAT)
    conflict_id = _blocker(sync_service).conflict_id

    created = client.post("/api/v1/chats/", json={"title": "After the block"})

    assert created.status_code == 201, created.text
    assert _blocker(sync_service) is None
    conflict = sync_service.store.get_conflict(conflict_id)
    assert (conflict.status, conflict.resolution_action, conflict.resolution_notes) == (
        "dismissed", "skip", server_origin.STRANDED_TOMBSTONE_RESOLUTION_NOTE,
    )
    superseded = sync_service.store.get_envelope_by_server_cursor(stranded.server_cursor)
    assert (superseded.apply_status, superseded.apply_error_code) == ("superseded", "sync_conflict_skipped")
    # The stranded tombstone was never delivered, and the row it named is untouched.
    assert [item.object_id for item in _pull(sync_service)] == [created.json()["id"]]
    assert not _is_deleted(chacha_db, LEGACY_QUESTION)
    assert not _has_sync_history(sync_service, "chat.message", LEGACY_QUESTION)

    # The delete that caused the block now works.
    assert _delete_message(client, chacha_db, LEGACY_QUESTION).status_code == 204
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    assert _blocker(sync_service) is None


def test_a_blocked_dataset_recovers_when_the_stranded_delete_is_retried(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _send_turn(client)
    _legacy_message(chacha_db, "unpublished-save", CHAT_ID, sender="assistant")
    _leave_the_old_bug_behind(sync_service, "unpublished-save", CHAT_ID)

    retried = _delete_message(client, chacha_db, "unpublished-save")

    assert retried.status_code == 204, retried.text
    assert _is_deleted(chacha_db, "unpublished-save")
    assert _blocker(sync_service) is None
    # A published neighbour can be tombstoned again.
    assert _delete_message(client, chacha_db, REPLY_ID).status_code == 204
    assert _log(sync_service)[-1] == ("chat.message", "tombstone", REPLY_ID, "applied")


def test_a_blocked_dataset_recovers_for_a_versioned_history_write(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    assert _create_chat(client).status_code == 201
    selection = _selection(client, CHAT_ID)
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _leave_the_old_bug_behind(sync_service, LEGACY_QUESTION, LEGACY_CHAT)

    admitted = _admit(client, CHAT_ID, selection)

    assert admitted.status_code == 201, admitted.text
    assert _blocker(sync_service) is None
    assert _log(sync_service)[-1] == ("chat.message", "append", INPUT_ID, "applied")


def test_recovery_leaves_every_other_conflict_for_review(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Only a tombstone of a message with no Sync state is settled.

    A device's stranded tombstone is applied instead of dismissed; that is in
    test_sync_v2_satisfied_tombstone.py.
    """
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _block_dataset(sync_service)

    refused = client.post("/api/v1/chats/", json={"title": "Still blocked"})

    assert refused.status_code == 503, refused.text
    assert refused.json()["detail"]["error_code"] == "sync_server_origin_append_failed"
    blocker = _blocker(sync_service)
    assert (blocker.conflict_id, blocker.status) == ("conflict-unresolved", "unresolved")


# ---------------------------------------------------------------------------
# The helper
# ---------------------------------------------------------------------------


def _objects(*ids: str) -> list[tuple[Any, str]]:
    return [("chat.message", message_id) for message_id in ids]


def test_helper_deletes_what_has_no_history_and_returns_what_has(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    _send_turn(client)
    deleted: list[list[tuple[Any, str]]] = []

    enrolled = server_origin.delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=_objects("never-seen-one", INPUT_ID, "never-seen-two", REPLY_ID),
        delete=lambda objects: deleted.append(list(objects)),
    )

    assert enrolled == _objects(INPUT_ID, REPLY_ID)
    assert deleted == [_objects("never-seen-one", "never-seen-two")]


def _tombstone(message_id: str, chat_id: str = CHAT_ID) -> AppliedServerOriginObject:
    return AppliedServerOriginObject(
        domain="chat.message",
        operation="tombstone",
        object_id=message_id,
        parent_id=chat_id,
        payload=_message_tombstone_payload(message_id, chat_id),
    )


def test_helper_publishes_the_tombstones_of_what_it_deleted_directly(
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    """Only rows ``delete`` removed are published; an enrolled row is left to the caller's tombstone."""
    _send_turn(client)
    before = _log(sync_service)

    enrolled = server_origin.delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=_objects("never-seen", INPUT_ID),
        delete=lambda _objects: None,
        tombstones=[_tombstone("never-seen"), _tombstone(INPUT_ID)],
    )

    assert enrolled == _objects(INPUT_ID)
    assert _log(sync_service) == [*before, ("chat.message", "tombstone", "never-seen", "applied")]
    published = sync_service.store.get_current_head(_dataset_id(sync_service), "chat.message", "never-seen")
    assert (published.device_id, published.object_revision, published.base_object_hash) == (
        SERVER_ORIGIN_DEVICE_ID, 1, None,
    )
    assert published.routing_metadata["server_owner_user_id"] == USER
    assert sync_service.store.get_object_state(_dataset_id(sync_service), "chat.message", INPUT_ID).deleted is False


def test_helper_publishes_nothing_twice(sync_service: SyncV2Service) -> None:
    """A second call finds the published tombstone, so the object is enrolled and nothing is deleted directly."""
    deleted: list[list[tuple[Any, str]]] = []

    def delete(objects):
        deleted.append(list(objects))

    for _attempt in range(2):
        enrolled = server_origin.delete_unenrolled_server_origin_objects(
            sync_service,
            user_id=USER,
            objects=_objects("never-seen"),
            delete=delete,
            tombstones=[_tombstone("never-seen")],
        )

    assert deleted == [_objects("never-seen")]
    assert enrolled == _objects("never-seen")
    assert _log(sync_service) == [("chat.message", "tombstone", "never-seen", "applied")]


def test_helper_deletes_but_publishes_nothing_while_another_conflict_blocks_the_dataset(
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    _send_turn(client)
    _block_dataset(sync_service)
    before = _log(sync_service)
    deleted: list[list[tuple[Any, str]]] = []

    enrolled = server_origin.delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=_objects("never-seen"),
        delete=lambda objects: deleted.append(list(objects)),
        tombstones=[_tombstone("never-seen")],
    )

    assert enrolled == []
    assert deleted == [_objects("never-seen")]
    assert _log(sync_service) == before
    assert not _has_sync_history(sync_service, "chat.message", "never-seen")


def test_helper_keeps_a_committed_delete_when_its_tombstone_cannot_be_published(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    """The rows are already deleted; a failed publication is logged, not reported as a failed delete."""
    deleted: list[list[tuple[Any, str]]] = []

    def failing_insert(self, envelope, **kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", failing_insert)

    enrolled = server_origin.delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=_objects("never-seen"),
        delete=lambda objects: deleted.append(list(objects)),
        tombstones=[_tombstone("never-seen")],
    )

    assert enrolled == []
    assert deleted == [_objects("never-seen")]
    assert not _has_sync_history(sync_service, "chat.message", "never-seen")


def test_helper_refuses_a_tombstone_that_is_not_an_id_only_delete(sync_service: SyncV2Service) -> None:
    def no_delete(_objects):
        raise AssertionError("refused before any delete")

    with pytest.raises(SyncStoreError):
        server_origin.delete_unenrolled_server_origin_objects(
            sync_service,
            user_id=USER,
            objects=_objects("never-seen"),
            delete=no_delete,
            tombstones=[
                AppliedServerOriginObject(
                    domain="chat.message",
                    operation="append",
                    object_id="never-seen",
                    payload={"conversation_id": CHAT_ID, "sender": "user", "content": "not a delete"},
                )
            ],
        )


def test_helper_does_not_call_delete_when_everything_is_published(
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    _send_turn(client)

    def no_delete(_objects):
        raise AssertionError("nothing here is unpublished")

    assert server_origin.delete_unenrolled_server_origin_objects(
        sync_service, user_id=USER, objects=_objects(INPUT_ID), delete=no_delete,
    ) == _objects(INPUT_ID)


def test_helper_refuses_before_any_delete_when_a_needed_tombstone_is_blocked(
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    _send_turn(client)
    _block_dataset(sync_service)

    def no_delete(_objects):
        raise AssertionError("the request is refused as a whole")

    with pytest.raises(SyncMaterializationPredecessorError) as raised:
        server_origin.delete_unenrolled_server_origin_objects(
            sync_service, user_id=USER, objects=_objects("never-seen", INPUT_ID), delete=no_delete,
        )
    assert raised.value.conflict_id == "conflict-unresolved"


def test_helper_passes_the_owner_delete_error_through(sync_service: SyncV2Service) -> None:
    class OwnerRefusal(Exception):
        pass

    def refuse(_objects):
        raise OwnerRefusal("stale version")

    with pytest.raises(OwnerRefusal):
        server_origin.delete_unenrolled_server_origin_objects(
            sync_service, user_id=USER, objects=_objects("never-seen"), delete=refuse,
        )
    assert _log(sync_service) == []


def test_helper_reports_an_unavailable_fence_before_any_delete(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
) -> None:
    def no_delete(_objects):
        raise AssertionError("no delete without the fence")

    def busy(self, keys, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(SyncDatabase, "materialization_transaction", busy)

    with pytest.raises(SyncStoreError):
        server_origin.delete_unenrolled_server_origin_objects(
            sync_service, user_id=USER, objects=_objects("never-seen"), delete=no_delete,
        )


def test_helper_keeps_a_committed_delete_when_the_fence_fails_to_commit(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    sync_service: SyncV2Service,
) -> None:
    """The fence recorded nothing, so a delete that is already committed is not reported as failed."""
    _send_turn(client)
    deleted: list[list[tuple[Any, str]]] = []
    original = SyncDatabase.materialization_transaction

    @contextmanager
    def failing_commit(self, keys, **kwargs):
        with original(self, keys, **kwargs) as connection:
            yield connection
        raise RuntimeError("commit failed")

    monkeypatch.setattr(SyncDatabase, "materialization_transaction", failing_commit)

    enrolled = server_origin.delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=_objects("never-seen", INPUT_ID),
        delete=lambda objects: deleted.append(list(objects)),
    )

    assert deleted == [_objects("never-seen")]
    assert enrolled == _objects(INPUT_ID)


def test_a_failed_recovery_reports_the_original_refusal(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Recovery is best effort: when it cannot run, the write is refused as a blocked dataset, not as a crash."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _leave_the_old_bug_behind(sync_service, LEGACY_QUESTION, LEGACY_CHAT)

    def unavailable(self, dataset_id):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(SyncDatabase, "conflict_resolution_transaction", unavailable)

    with pytest.raises(SyncMaterializationPredecessorError):
        capture_server_origin_mutation(
            sync_service,
            user_id=USER,
            domain="chat.conversation",
            operation="upsert",
            object_id="chat-after-the-block",
            payload={"title": "Still blocked"},
            source="server_api",
        )
    assert _blocker(sync_service) is not None


def test_helper_refuses_a_client_private_dataset_before_any_delete(
    monkeypatch: pytest.MonkeyPatch,
    sync_service: SyncV2Service,
) -> None:
    """A dataset the server front end may not write is refused as for every other server-origin write."""

    def no_delete(_objects):
        raise AssertionError("no delete for a dataset the server may not write")

    monkeypatch.setattr(server_origin, "server_frontend_mutation_enabled_for_policy", lambda _policy: False)

    with pytest.raises(SyncServerOriginMutationNotSupportedError):
        server_origin.delete_unenrolled_server_origin_objects(
            sync_service, user_id=USER, objects=_objects("never-seen"), delete=no_delete,
        )


# ---------------------------------------------------------------------------
# Without Sync v2
# ---------------------------------------------------------------------------


def test_without_sync_v2_deletes_behave_as_before(
    monkeypatch: pytest.MonkeyPatch,
    chacha_db: CharactersRAGDB,
) -> None:
    """No profile: the same direct deletes as ever, and the Sync store is never opened."""
    inactive = _client(monkeypatch, chacha_db, None)

    def no_sync_access(*_args, **_kwargs):
        raise AssertionError("an inactive Sync profile must not be touched")

    for name in ("insert_envelope", "upsert_object_state", "materialization_transaction", "get_current_head"):
        monkeypatch.setattr(SyncDatabase, name, no_sync_access)
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    chat_version = chacha_db.get_conversation_by_id(LEGACY_CHAT)["version"]

    deleted_message = _delete_message(inactive, chacha_db, LEGACY_QUESTION)

    assert deleted_message.status_code == 204, deleted_message.text
    assert _is_deleted(chacha_db, LEGACY_QUESTION)
    # Without a profile the message delete also bumps its conversation.
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT)["version"] == chat_version + 1

    deleted_chat = _delete_chat(inactive, chacha_db, LEGACY_CHAT)

    assert deleted_chat.status_code == 204, deleted_chat.text
    assert chacha_db.get_conversation_by_id(LEGACY_CHAT) is None
    # Without a profile, Trash flags only the conversation (CS-N2, #3154): its messages
    # keep their own deleted flag, so Restore brings the transcript back as it was.
    assert not _is_deleted(chacha_db, LEGACY_ANSWER)
    # Nothing is recorded for Sync either.
    assert _outbox(chacha_db) == []
