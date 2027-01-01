"""The Sync v2 outbox drain (#3182, Wave 12 lane 12B; sync doc §4.2).

A save outside the log (the unversioned ``/chat/completions`` save, and later
the direct deletes of decision 35) records in its own ChaChaNotes transaction
that an object still has to be published. The drain publishes each such object
as the envelope a routed write emits: a first-revision ``server-origin``
envelope, accepted and already applied, with object state, read back from the
stored row. No materializer runs, so the owner's rows are never rewritten.

Three commits are involved, and each gap is covered here:

1. the owner's row and its outbox row (one ChaChaNotes transaction);
2. the Sync record, inside the dataset projection fence;
3. the delete of the outbox row.

Between 1 and 2 the row may be deleted (it is then published by id only,
#3198) or published by a routed write (the outbox row is dropped). If 2 is
lost, the rows stay pending and the next drain publishes them. If 3 is lost,
the next drain finds the history and drops the rows. A tombstone that upgrades
a create between 2 and 3 survives and is published next.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _conversation_sync_payload
from tldw_Server_API.app.api.v1.endpoints.character_messages import _applied_message_object
from tldw_Server_API.app.core.Chat.sync_outbox_arming import SyncOutboxArming
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.backends.base import TransientContentionError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import outbox as outbox_module
from tldw_Server_API.app.core.Sync.v2.adapters import AdapterDeferred, AdapterRejected
from tldw_Server_API.app.core.Sync.v2.chat_payloads import (
    conversation_sync_payload,
    message_sync_payload,
    message_tombstone_payload,
)
from tldw_Server_API.app.core.Sync.v2.errors import SyncMaterializationBusyError, SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelope, SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.outbox import (
    SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS,
    SYNC_OUTBOX_FAIL_MIN_AGE,
    SYNC_OUTBOX_FAILED_RETENTION,
    SYNC_OUTBOX_TRANSIENT_ERROR,
    SYNC_OUTBOX_TRANSIENT_FAIL_AFTER,
    SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS,
    SyncOutboxDrainResult,
    drain_sync_outbox,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    PARENT_NOT_PUBLISHED_CODE,
    SERVER_ORIGIN_DEVICE_ID,
    AppliedServerOriginObject,
    canonical_payload_hash,
    delete_unenrolled_server_origin_objects,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.app.core.Sync_Contracts.manual_products import PRODUCT_SELECTIONS
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import (
    USER,
    _active_profile,
    _block_dataset,
    _dataset_id,
    _pull,
)
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _apply_to_replica as _apply_appends
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import chacha_db as chacha_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import projection_db as projection_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import sync_service as sync_service
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import (
    LEGACY_CHAT,
    LEGACY_QUESTION,
    _blocker,
    _deliver,
    _leave_the_old_bug_behind,
    _legacy_chat,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import replica as replica

pytestmark = pytest.mark.integration

CHAT = "outbox-chat"
SYSTEM = "outbox-system"
QUESTION = "outbox-question"
ANSWER = "outbox-answer"
TURN = [CHAT, SYSTEM, QUESTION, ANSWER]
DOMAINS = ["chat.conversation", "chat.message", "notes.note"]


# ---------------------------------------------------------------------------
# Helpers: what lane 12C's save writes, and what the log and the outbox hold
# ---------------------------------------------------------------------------


def _save_chat(db: CharactersRAGDB, chat_id: str = CHAT, *, enqueue: bool = True, **fields: Any) -> str:
    """Create a chat and its outbox row in one transaction, as the completion save does."""
    with db.transaction() as conn:
        db.add_conversation({"id": chat_id, "title": "Saved by a completion", "client_id": USER, **fields}, conn=conn)
        if enqueue:
            db.sync_outbox.enqueue(conn, owner_id=USER, domain="chat.conversation", object_id=chat_id)
    return chat_id


def _save_message(
    db: CharactersRAGDB,
    message_id: str,
    *,
    chat_id: str = CHAT,
    sender: str = "user",
    parent: str | None = None,
    enqueue: bool = True,
    **fields: Any,
) -> str:
    """Save a message and its outbox row in one transaction, as the completion save does."""
    with db.transaction() as conn:
        db.add_message(
            {
                "id": message_id,
                "conversation_id": chat_id,
                "sender": sender,
                "content": f"{message_id} text",
                "parent_message_id": parent,
                **fields,
            },
            conn=conn,
        )
        if enqueue:
            db.sync_outbox.enqueue(
                conn, owner_id=USER, domain="chat.message", object_id=message_id, conversation_id=chat_id
            )
    return message_id


def _save_turn(db: CharactersRAGDB) -> None:
    """A completion's turn: the chat, its system row, the question and the answer."""
    _save_chat(db)
    _save_message(db, SYSTEM, sender="system")
    _save_message(db, QUESTION, sender="user", parent=SYSTEM)
    _save_message(db, ANSWER, sender="assistant", parent=QUESTION)


def _enqueue_tombstone(db: CharactersRAGDB, domain: str, object_id: str, payload: dict[str, object], **kwargs: Any) -> None:
    with db.transaction() as conn:
        db.sync_outbox.enqueue(conn, owner_id=USER, domain=domain, object_id=object_id, tombstone_payload=payload, **kwargs)


def _drain(db: CharactersRAGDB, service: SyncV2Service | None, limit: int = 50) -> SyncOutboxDrainResult:
    return drain_sync_outbox(db, user_id=USER, sync_service=service, limit=limit)


def _result(published: int = 0, dropped: int = 0, failed: int = 0, pending: int = 0) -> SyncOutboxDrainResult:
    return SyncOutboxDrainResult(published=published, dropped=dropped, failed=failed, pending=pending)


def _envelopes(service: SyncV2Service) -> list[SyncEnvelope]:
    return service.store.list_envelopes_after(_dataset_id(service), 0, domains=DOMAINS, limit=200)


def _log(service: SyncV2Service) -> list[tuple[str, str, str, str]]:
    return [(item.domain, item.operation, item.object_id, item.apply_status) for item in _envelopes(service)]


def _published_turn() -> list[tuple[str, str, str, str]]:
    return [
        ("chat.conversation", "upsert", CHAT, "applied"),
        ("chat.message", "append", SYSTEM, "applied"),
        ("chat.message", "append", QUESTION, "applied"),
        ("chat.message", "append", ANSWER, "applied"),
    ]


def _outbox(db: CharactersRAGDB) -> list[dict[str, Any]]:
    """Every outbox row of the owner, failed ones too, in sequence order."""
    rows = db.execute_query(
        "SELECT object_domain, object_id, kind, state, attempts, last_error_code FROM sync_outbox "
        "WHERE owner_id = ? ORDER BY seq",
        (USER,),
    ).fetchall()
    return [dict(row) for row in rows]


def _outbox_ids(db: CharactersRAGDB) -> list[str]:
    return [row["object_id"] for row in _outbox(db)]


def _state(service: SyncV2Service, domain: str, object_id: str):
    return service.store.get_object_state(_dataset_id(service), domain, object_id)


def _resolve_blocker(service: SyncV2Service) -> None:
    blocker = _blocker(service)
    service.resolve_conflict(
        user_id=USER, conflict_id=blocker.conflict_id, dataset_id=_dataset_id(service), action="skip"
    )
    assert _blocker(service) is None


@contextmanager
def _patched(target: Any, name: str, replacement: Callable[..., Any]) -> Iterator[None]:
    original = getattr(target, name)
    setattr(target, name, replacement)
    try:
        yield
    finally:
        setattr(target, name, original)


# ---------------------------------------------------------------------------
# Publication
# ---------------------------------------------------------------------------


def test_a_saved_turn_publishes_as_applied_server_origin_envelopes_in_outbox_order(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    assert _log(sync_service) == []  # gap 1-2: saved, not published yet
    assert _outbox_ids(chacha_db) == TURN

    result = _drain(chacha_db, sync_service)

    assert result == _result(published=4)
    assert _log(sync_service) == _published_turn()
    for envelope in _envelopes(sync_service):
        assert envelope.device_id == SERVER_ORIGIN_DEVICE_ID
        assert envelope.status == "accepted"
        assert (envelope.object_revision, envelope.base_server_cursor, envelope.base_object_hash) == (1, None, None)
        assert envelope.routing_metadata["source"] == "sync_outbox"
        assert envelope.routing_metadata["server_owner_user_id"] == USER
        state = _state(sync_service, envelope.domain, envelope.object_id)
        assert (state.object_revision, state.object_hash, state.latest_server_cursor, state.deleted) == (
            1,
            envelope.payload_hash,
            envelope.server_cursor,
            False,
        )
    messages = [item for item in _envelopes(sync_service) if item.domain == "chat.message"]
    assert {item.parent_id for item in messages} == {CHAT}
    assert _outbox(chacha_db) == []
    assert _blocker(sync_service) is None


def test_the_payloads_are_the_ones_the_routed_builders_produce(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    _drain(chacha_db, sync_service)

    conversation, *messages = _envelopes(sync_service)
    stored_chat = chacha_db.get_conversation_by_id(CHAT)
    assert conversation.payload == conversation_sync_payload(stored_chat) == _conversation_sync_payload(stored_chat)
    assert conversation.payload["scope_type"] == "global"
    for envelope in messages:
        stored = chacha_db.get_message_by_id(envelope.object_id)
        assert envelope.payload == message_sync_payload(stored, USER)
        assert envelope.payload == _applied_message_object(chacha_db, envelope.object_id, USER, _dataset_id(sync_service)).payload
    assert [item.payload["parent_message_id"] for item in messages] == [None, SYSTEM, QUESTION]
    assert [item.payload["sender"] for item in messages] == ["system", "user", "assistant"]


def test_a_message_is_published_as_its_stored_text_without_image_bytes(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Owner decision 34: rows M1 cannot fully carry go as text; image bytes stay on the server."""
    _save_chat(chacha_db)
    _save_message(chacha_db, QUESTION, content="what is this?", image_data=b"\x89PNG-bytes", image_mime_type="image/png")
    _save_message(chacha_db, ANSWER, sender="tool", content='{"result": 42}', parent=QUESTION)

    assert _drain(chacha_db, sync_service) == _result(published=3)

    _conversation, question, tool = _envelopes(sync_service)
    assert question.payload["content"] == "what is this?"
    assert "image" not in str(question.payload)
    assert (tool.payload["sender"], tool.payload["content"]) == ("tool", '{"result": 42}')


def test_a_second_device_pulls_and_applies_the_turn(
    tmp_path: Path, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    _drain(chacha_db, sync_service)

    pulled = _pull(sync_service)

    assert [(item.domain, item.operation, item.object_id) for item in pulled] == [
        (domain, operation, object_id) for domain, operation, object_id, _status in _published_turn()
    ]
    device = CharactersRAGDB(db_path=str(tmp_path / "device" / "ChaChaNotes.db"), client_id="offline-device")
    try:
        _apply_appends(device, pulled)
        assert device.get_conversation_by_id(CHAT)["title"] == "Saved by a completion"
        fields = ("id", "conversation_id", "parent_message_id", "sender", "content", "timestamp")
        assert [{key: row[key] for key in fields} for row in device.get_messages_for_conversation(CHAT)] == [
            {key: row[key] for key in fields} for row in chacha_db.get_messages_for_conversation(CHAT)
        ]
    finally:
        device.close_all_connections()


def test_repair_leaves_the_owners_rows_untouched(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    """No materializer ran and none rewrites the rows on replay: no ``sync_v2`` metadata is stamped."""
    _save_turn(chacha_db)
    _drain(chacha_db, sync_service)
    chat_before = chacha_db.get_conversation_by_id(CHAT)
    messages_before = [chacha_db.get_message_by_id(message_id) for message_id in TURN[1:]]

    report = sync_service.repair(
        user_id=USER, dataset_id=_dataset_id(sync_service), domains=["chat.conversation", "chat.message"]
    )

    assert (report.applied_count, report.failed_count, report.conflict_count) == (4, 0, 0)
    assert chacha_db.get_conversation_by_id(CHAT) == chat_before
    assert [chacha_db.get_message_by_id(message_id) for message_id in TURN[1:]] == messages_before
    assert [chacha_db.get_message_metadata(message_id) for message_id in TURN[1:]] == [None, None, None]
    assert chacha_db.count_messages_for_conversation(CHAT) == 3


def test_the_limit_bounds_a_pass_and_the_next_pass_goes_on_in_order(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    assert _drain(chacha_db, sync_service, limit=2) == _result(published=2)
    assert _log(sync_service) == _published_turn()[:2]
    assert _outbox_ids(chacha_db) == [QUESTION, ANSWER]

    assert _drain(chacha_db, sync_service, limit=2) == _result(published=2)
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


def test_an_empty_outbox_is_a_no_op(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    assert _drain(chacha_db, sync_service) == _result()
    assert _log(sync_service) == []


# ---------------------------------------------------------------------------
# Idempotency, and the gaps between the three commits
# ---------------------------------------------------------------------------


def _queue_edit(db: CharactersRAGDB, title: str | None = None) -> None:
    with db.transaction() as conn:
        if title:
            current = db.conversation_store.get_conversation_by_id(CHAT)
            assert current
            assert db.conversation_store.update_conversation(CHAT, {"title": title}, current["version"])
        db.sync_outbox.enqueue(conn, owner_id=USER, domain="chat.conversation", object_id=CHAT, kind="update")


def _check_update_revisions(db: CharactersRAGDB, service: SyncV2Service) -> None:
    _save_chat(db)
    assert _drain(db, service) == _result(published=1)
    for title in ("First edit", "Second edit", "First edit"):
        _queue_edit(db, title)
        assert _drain(db, service) == _result(published=1)
        _queue_edit(db)
        assert _drain(db, service) == _result(dropped=1)
    entries = _envelopes(service)
    assert [item.object_revision for item in entries] == [1, 2, 3, 4]
    assert len({item.client_envelope_id for item in entries}) == 4
    assert len({item.stable_key for item in entries}) == 4
    for prior, entry in zip(entries[:-1], entries[1:], strict=True):
        assert entry.apply_status == "applied"
        assert entry.base_server_cursor == prior.server_cursor
        assert entry.base_object_revision == prior.object_revision
        assert entry.base_object_hash == prior.payload_hash
    assert entries[-1].payload["title"] == "First edit"
    assert _outbox(db) == []


def test_update_revisions(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _check_update_revisions(chacha_db, sync_service)


def test_update_does_not_enroll_unseen_chat(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_chat(chacha_db, enqueue=False)
    _queue_edit(chacha_db, "Changed legacy title")
    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    assert _outbox(chacha_db) == []
    assert _log(sync_service) == []


@pytest.mark.parametrize("first_kind", ["create", "update"])
def test_edit_between_publish_and_settlement_survives(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, first_kind: str
) -> None:
    _save_chat(chacha_db)
    if first_kind == "update":
        _drain(chacha_db, sync_service)
        _queue_edit(chacha_db, "Earlier")
    settle = outbox_module._settle

    def settle_after_edit(*args: Any, **kwargs: Any) -> SyncOutboxDrainResult:
        _queue_edit(chacha_db, "Later")
        return settle(*args, **kwargs)

    with _patched(outbox_module, "_settle", settle_after_edit):
        assert _drain(chacha_db, sync_service) == _result(published=1)
    assert _outbox_ids(chacha_db) == [CHAT]
    assert _drain(chacha_db, sync_service) == _result(published=1)
    assert _envelopes(sync_service)[-1].payload["title"] == "Later"
    assert _outbox(chacha_db) == []


def test_device_upsert_before_update_drain_keeps_the_device_value(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The pending row names the current state; it cannot replay a superseded edit."""
    _save_chat(chacha_db)
    _drain(chacha_db, sync_service)
    prior, = _envelopes(sync_service)
    _queue_edit(chacha_db, "Local title")
    payload = {**prior.payload, "title": "From the device"}
    pushed = sync_service.push(
        user_id=USER,
        dataset_id=_dataset_id(sync_service),
        device_id="offline-device",
        envelopes=[
            SyncEnvelopeCreate(
                dataset_id=prior.dataset_id,
                client_envelope_id="device-replace",
                domain="chat.conversation",
                operation="upsert",
                object_id=CHAT,
                device_id="offline-device",
                client_sequence=1,
                base_server_cursor=prior.server_cursor,
                base_object_revision=prior.object_revision,
                base_object_hash=prior.payload_hash,
                object_revision=2,
                payload=payload,
                payload_hash=canonical_payload_hash(payload)[0],
                encryption_metadata={"policy": "server_trusted_v1"},
            )
        ],
    )
    assert [item.apply_status for item in pushed.accepted] == ["applied"]
    assert chacha_db.get_conversation_by_id(CHAT)["title"] == "From the device"
    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    assert _outbox(chacha_db) == []
    assert len(_log(sync_service)) == 2


@pytest.mark.parametrize("already_synced", [False, True])
def test_completion_and_patch_keep_both_intents(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, already_synced: bool
) -> None:
    _save_chat(chacha_db, enqueue=already_synced)
    if already_synced:
        assert _drain(chacha_db, sync_service) == _result(published=1)
        _found_chat_save(chacha_db, QUESTION)
        _queue_edit(chacha_db, "Revised")
    else:
        _queue_edit(chacha_db, "Revised")
        _found_chat_save(chacha_db, QUESTION)
    assert _drain(chacha_db, sync_service) == _result(published=2)
    chat, message = _envelopes(sync_service)[-2:]
    assert (chat.object_id, chat.payload["title"], message.parent_id) == (CHAT, "Revised", CHAT)
    assert chat.object_revision == (2 if already_synced else 1)
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("claim_during_read", [False, True])
def test_update_does_not_cross_dataset_boundaries(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, claim_during_read: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_chat(chacha_db)
    assert _drain(chacha_db, sync_service) == _result(published=1)
    sync_service.enroll_dataset(user_id=USER, dataset_id="other", domains=["chat.conversation", "chat.message"])
    sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id="other", client_envelope_id="other-chat",
            domain="chat.conversation", operation="upsert", object_id=CHAT, device_id="offline-device",
            client_sequence=1, object_revision=1, payload={"title": "Other"}, payload_hash="sha256:other",
            encryption_metadata={"policy": "server_trusted_v1"}, status="accepted",
        )
    )
    _queue_edit(chacha_db, "Not for the default dataset")
    if claim_during_read:
        # Model a second dataset becoming visible between the initial scan
        # and the product read, without relying on thread scheduling.
        store = chacha_db.conversation_store
        read = store.get_conversation_by_id
        datasets = SyncV2Store.list_datasets_for_user
        visible = False

        def project_then_read(*args: Any, **kwargs: Any) -> Any:
            nonlocal visible
            visible = True
            return read(*args, **kwargs)

        def list_visible(active: SyncV2Store, owner_id: str) -> list[Any]:
            return [d for d in datasets(active, owner_id) if visible or d.dataset_id != "other"]

        monkeypatch.setattr(store, "get_conversation_by_id", project_then_read)
        monkeypatch.setattr(SyncV2Store, "list_datasets_for_user", list_visible)
    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    if claim_during_read:
        assert visible
    assert _state(sync_service, "chat.conversation", CHAT).object_revision == 1
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("deleted", [False, True])
def test_update_waits_for_applied_history(chacha_db: CharactersRAGDB, sync_service: SyncV2Service, deleted: bool) -> None:
    _save_chat(chacha_db, enqueue=False)
    sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=_dataset_id(sync_service), client_envelope_id="env-unapplied",
            domain="chat.conversation", operation="tombstone" if deleted else "upsert", deleted=deleted,
            object_id=CHAT, device_id="offline-device", client_sequence=1, object_revision=1,
            payload={"id": CHAT} if deleted else {"title": "remote"}, payload_hash="sha256:pending",
            encryption_metadata={"policy": "server_trusted_v1"}, status="accepted",
        )
    )
    _queue_edit(chacha_db)
    assert _drain(chacha_db, sync_service) == _result(pending=1)
    assert _outbox(chacha_db)[0]["last_error_code"] == "sync_object_history_not_applied"
    assert len(_log(sync_service)) == 1


def test_update_waits_for_conflict_and_survives_lost_delete(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_chat(chacha_db)
    _drain(chacha_db, sync_service)
    _block_dataset(sync_service)
    _queue_edit(chacha_db, "Changed while blocked")
    assert _drain(chacha_db, sync_service) == _result(pending=1)
    _resolve_blocker(sync_service)

    def lost_delete(*_args: Any, **_kwargs: Any) -> int:
        raise CharactersRAGDBError("Lost outbox delete")

    with _patched(chacha_db.sync_outbox, "delete", lost_delete):
        assert _drain(chacha_db, sync_service) == _result(published=1)
    assert _outbox_ids(chacha_db) == [CHAT]
    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    assert _state(sync_service, "chat.conversation", CHAT).object_revision == 2
    assert _outbox(chacha_db) == []


def test_a_second_drain_publishes_nothing(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_turn(chacha_db)
    _drain(chacha_db, sync_service)

    assert _drain(chacha_db, sync_service) == _result()
    assert _log(sync_service) == _published_turn()


def test_a_row_whose_object_already_has_history_is_dropped_without_publishing(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    _drain(chacha_db, sync_service)
    for object_id in TURN:
        with chacha_db.transaction() as conn:
            domain = "chat.conversation" if object_id == CHAT else "chat.message"
            chacha_db.sync_outbox.enqueue(
                conn, owner_id=USER, domain=domain, object_id=object_id, conversation_id=None if object_id == CHAT else CHAT
            )

    assert _drain(chacha_db, sync_service) == _result(dropped=4)
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_lost_sync_commit_leaves_the_rows_pending_and_the_next_drain_publishes_them(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Gap 2: the Sync transaction fails after recording the objects, so it records none of them."""
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    _save_turn(chacha_db)
    original = SyncDatabase.materialization_transaction

    @contextmanager
    def failing_commit(self, keys, **kwargs):
        with original(self, keys, **kwargs) as connection:
            yield connection
            raise DatabaseError("SQLite transaction commit failed")

    with _patched(SyncDatabase, "materialization_transaction", failing_commit):
        result = _drain(chacha_db, sync_service)

    assert result == _result(pending=4)
    assert _log(sync_service) == []
    assert all(_state(sync_service, "chat.message", object_id) is None for object_id in TURN[1:])
    first, *rest = _outbox(chacha_db)
    assert (first["object_id"], first["state"], first["attempts"]) == (CHAT, "pending", 1)
    assert first["last_error_code"]
    assert [(row["state"], row["attempts"]) for row in rest] == [("pending", 0)] * 3

    assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_lost_outbox_delete_is_cleaned_up_by_the_next_drain(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Gap 3: the Sync record committed and the outbox delete did not."""
    _save_turn(chacha_db)

    def lost_delete(*_args: Any, **_kwargs: Any) -> int:
        raise CharactersRAGDBError("ChaChaNotes write failed")

    with _patched(chacha_db.sync_outbox, "delete", lost_delete):
        assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service) == _published_turn()
    assert _outbox_ids(chacha_db) == TURN

    assert _drain(chacha_db, sync_service) == _result(dropped=4)
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_tombstone_that_upgrades_a_create_between_the_sync_commit_and_the_outbox_delete_is_published_next(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The kind guard keeps the tombstone; its object now has a live head, which the next drain tombstones."""
    _save_turn(chacha_db)
    real_delete = chacha_db.sync_outbox.delete
    tombstone = message_tombstone_payload(ANSWER, CHAT, USER)

    def delete_after_a_direct_delete(owner_id: str, seqs: Any, **guards: Any) -> int:
        # The owner deletes the answer between commits 2 and 3, and the delete records its tombstone.
        if chacha_db.get_message_by_id(ANSWER) is not None:
            with chacha_db.transaction() as conn:
                chacha_db.soft_delete_message(ANSWER, 1, conn=conn)
                chacha_db.sync_outbox.enqueue(
                    conn,
                    owner_id=USER,
                    domain="chat.message",
                    object_id=ANSWER,
                    conversation_id=CHAT,
                    tombstone_payload=tombstone,
                )
        return real_delete(owner_id, seqs, **guards)

    with _patched(chacha_db.sync_outbox, "delete", delete_after_a_direct_delete):
        assert _drain(chacha_db, sync_service) == _result(published=4)
    assert [(row["object_id"], row["kind"], row["state"]) for row in _outbox(chacha_db)] == [
        (ANSWER, "tombstone", "pending")
    ]

    assert _drain(chacha_db, sync_service) == _result(published=1)

    assert _log(sync_service) == [*_published_turn(), ("chat.message", "tombstone", ANSWER, "applied")]
    append, deleted = [item for item in _envelopes(sync_service) if item.object_id == ANSWER]
    assert (deleted.base_server_cursor, deleted.base_object_revision, deleted.base_object_hash) == (
        append.server_cursor,
        1,
        append.payload_hash,
    )
    assert (deleted.object_revision, deleted.parent_id, deleted.payload) == (2, CHAT, tombstone)
    state = _state(sync_service, "chat.message", ANSWER)
    assert (state.object_revision, state.deleted, state.latest_server_cursor) == (2, True, deleted.server_cursor)
    assert _outbox(chacha_db) == []
    assert _blocker(sync_service) is None


def test_two_overlapping_drains_publish_each_object_once(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The second drain runs completely while the first holds rows it already listed."""
    _save_turn(chacha_db)
    real_list = chacha_db.sync_outbox.list_pending
    overlapped: list[SyncOutboxDrainResult] = []

    def list_then_let_another_drain_run(owner_id: str, limit: int):
        rows = real_list(owner_id, limit)
        if not overlapped:
            overlapped.append(SyncOutboxDrainResult(0, 0, 0, 0))
            with _patched(chacha_db.sync_outbox, "list_pending", real_list):
                overlapped[0] = _drain(chacha_db, sync_service)
        return rows

    with _patched(chacha_db.sync_outbox, "list_pending", list_then_let_another_drain_run):
        first = _drain(chacha_db, sync_service)

    assert overlapped == [_result(published=4)]
    assert first == _result(dropped=4)
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


def test_two_concurrent_drains_publish_each_object_once(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    start = threading.Barrier(2)
    errors: list[BaseException] = []

    def drain() -> None:
        try:
            start.wait()
            _drain(chacha_db, sync_service)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=drain) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    _drain(chacha_db, sync_service)  # whatever a busy fence left pending
    assert _log(sync_service) == _published_turn()
    assert _outbox(chacha_db) == []


# ---------------------------------------------------------------------------
# Blocked, busy and failing (Q8: a save never waits on Sync)
# ---------------------------------------------------------------------------


def test_a_blocked_dataset_publishes_nothing_until_the_conflict_is_resolved(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    _block_dataset(sync_service)
    before = _log(sync_service)

    assert _drain(chacha_db, sync_service) == _result(pending=4)
    assert _drain(chacha_db, sync_service) == _result(pending=4)

    assert _log(sync_service) == before
    first, *rest = _outbox(chacha_db)
    assert (first["object_id"], first["state"], first["attempts"], first["last_error_code"]) == (
        CHAT,
        "pending",
        2,
        "sync_projection_predecessor_unresolved",
    )
    assert [row["attempts"] for row in rest] == [0, 0, 0]

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service)[len(before) :] == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_blocked_dataset_still_drops_rows_that_need_nothing_new(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Rows before the first one that needs new history settle; the pass stops there."""
    _save_chat(chacha_db)
    _save_message(chacha_db, QUESTION)
    _drain(chacha_db, sync_service)
    with chacha_db.transaction() as conn:
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="chat.conversation", object_id=CHAT)
    _save_message(chacha_db, ANSWER, sender="assistant", parent=QUESTION)
    _block_dataset(sync_service)

    assert _drain(chacha_db, sync_service) == _result(dropped=1, pending=1)
    assert _outbox_ids(chacha_db) == [ANSWER]


def test_a_stranded_server_tombstone_is_settled_before_publishing(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _leave_the_old_bug_behind(sync_service, LEGACY_QUESTION, LEGACY_CHAT)
    assert _blocker(sync_service) is not None
    _save_turn(chacha_db)

    assert _drain(chacha_db, sync_service) == _result(published=4)

    assert _blocker(sync_service) is None
    assert [entry for entry in _log(sync_service) if entry[2] in TURN] == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_busy_fence_leaves_the_rows_pending(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_turn(chacha_db)

    @contextmanager
    def busy(self, keys, **kwargs):
        raise SyncMaterializationBusyError()
        yield  # pragma: no cover

    with _patched(SyncDatabase, "materialization_transaction", busy):
        assert _drain(chacha_db, sync_service) == _result(pending=4)

    assert _log(sync_service) == []
    assert [(row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (1, "sync_projection_busy"),
        (0, None),
        (0, None),
        (0, None),
    ]
    assert _drain(chacha_db, sync_service) == _result(published=4)


def test_a_sync_store_that_cannot_be_read_leaves_the_rows_pending(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    def outage(_user_id: str, **_kwargs: Any):
        raise RuntimeError("Sync store unavailable")

    monkeypatch.setattr(sync_service.store, "list_datasets_for_user", outage)

    assert _drain(chacha_db, sync_service) == _result(pending=4)
    assert [row["attempts"] for row in _outbox(chacha_db)] == [1, 0, 0, 0]
    assert all(row["state"] == "pending" for row in _outbox(chacha_db))


def _client_private(monkeypatch: pytest.MonkeyPatch, service: SyncV2Service) -> None:
    private = replace(service.store.list_datasets_for_user(USER)[0], encryption_policy="client_private_v1")
    monkeypatch.setattr(service.store, "list_datasets_for_user", lambda user_id, **_kwargs: [private])


def _not_enrolling(monkeypatch: pytest.MonkeyPatch, service: SyncV2Service, domain: str) -> None:
    dataset = service.store.list_datasets_for_user(USER)[0]
    narrowed = replace(dataset, domains=[enrolled for enrolled in dataset.domains if enrolled != domain])
    monkeypatch.setattr(service.store, "list_datasets_for_user", lambda user_id, **_kwargs: [narrowed])


@pytest.mark.parametrize("chat_selected", [True, False], ids=["chat-only", "notes-only"])
def test_only_the_selected_product_drains_even_when_another_product_heads_the_queue(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service, chat_selected: bool
) -> None:
    """The home schema has all domains; a device's selection covers only the product it chose."""
    dataset = sync_service.store.list_datasets_for_user(USER)[0]
    selected = DOMAINS[:2] if chat_selected else ["notes.note"]
    metadata = {**dataset.metadata, PRODUCT_SELECTIONS: {"frontend-device": selected}}
    selected_home = replace(dataset, metadata=metadata)
    monkeypatch.setattr(sync_service.store, "list_datasets_for_user", lambda *_a, **_kw: [selected_home])
    if not chat_selected:
        _save_turn(chacha_db)
    payload = {"deleted_at": "2026-12-11T10:00:00+00:00", "reason": "user_purged"}
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", payload)
    if chat_selected:
        _save_turn(chacha_db)

    expected = TURN if chat_selected else ["purged-note"]
    for _ in expected:
        assert _drain(chacha_db, sync_service, limit=1) == _result(published=1)
    assert [item.object_id for item in _envelopes(sync_service)] == expected
    assert _outbox_ids(chacha_db) == (["purged-note"] if chat_selected else TURN)


def test_pre_selection_notes_only_profile_does_not_drain_unselected_chat(
    tmp_path: Path, chacha_db: CharactersRAGDB, projection_db: CharactersRAGDB
) -> None:
    """A pre-PRODUCT_SELECTIONS Notes-only profile keeps Notes draining without publishing unselected Chat rows."""
    notes_only_service = _active_profile(
        SyncDatabase(sqlite_path=tmp_path / "Sync_v2_notes_only.db"),
        projection_db,
        requested_domains=["notes.note"],
    )
    dataset = notes_only_service.store.list_datasets_for_user(USER)[0]
    assert PRODUCT_SELECTIONS not in dataset.metadata
    _save_turn(chacha_db)
    payload = {"deleted_at": "2026-12-11T10:00:00+00:00", "reason": "user_purged"}
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", payload)

    assert _drain(chacha_db, notes_only_service) == _result(published=1)
    assert [item.object_id for item in _envelopes(notes_only_service)] == ["purged-note"]
    assert _outbox_ids(chacha_db) == TURN


def test_partial_chat_selections_on_separate_devices_do_not_combine(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    dataset = sync_service.store.list_datasets_for_user(USER)[0]
    receipts = {"frontend-device": ["chat.conversation"], "offline-device": ["chat.message"]}
    home = replace(dataset, metadata={**dataset.metadata, PRODUCT_SELECTIONS: receipts})
    monkeypatch.setattr(sync_service.store, "list_datasets_for_user", lambda *_a, **_kw: [home])
    _save_turn(chacha_db)
    assert _drain(chacha_db, sync_service) == _result()
    assert _outbox_ids(chacha_db) == TURN
    assert _log(sync_service) == []


def test_unavailable_product_selection_does_not_charge_an_unrelated_row(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    def unavailable(_user_id: str) -> None:
        raise SyncStoreError("device selection unavailable")

    dataset = sync_service.store.list_datasets_for_user(USER)[0]
    home = replace(dataset, metadata={**dataset.metadata, PRODUCT_SELECTIONS: {"frontend-device": DOMAINS[:2]}})
    monkeypatch.setattr(sync_service.store, "list_datasets_for_user", lambda *_a, **_kw: [home])
    monkeypatch.setattr(sync_service.store, "list_devices_for_user", unavailable)
    _enqueue_tombstone(chacha_db, "notes.note", "deferred-note", {"reason": "user_purged"})
    _save_turn(chacha_db)
    before = _outbox(chacha_db)
    _drain(chacha_db, sync_service)
    assert _outbox(chacha_db) == before


def test_notes_restore_barrier_precedes_dropping_a_tombstone_on_a_replaced_home(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    def mismatched(*_args: Any) -> None:
        raise SyncStoreError("restored Notes home does not match")

    _not_enrolling(monkeypatch, sync_service, "notes.note")
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", {"reason": "user_purged"})
    _save_turn(chacha_db)
    with monkeypatch.context() as patch:
        patch.setattr(sync_service, "notes_deletion_home", SimpleNamespace(require_default_selection=mismatched))
        _drain(chacha_db, sync_service)
    assert _outbox_ids(chacha_db) == ["purged-note"]
    assert [item.object_id for item in _envelopes(sync_service)] == TURN


def test_rows_a_client_private_dataset_can_never_take_are_dropped_and_do_not_pile_up(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The server can never write such a dataset, so waiting cannot help and keeping them only grows the table.

    Kept as failed, every saved turn of such an owner stayed in the outbox for good.
    """
    _client_private(monkeypatch, sync_service)
    for turn in range(3):
        _save_chat(chacha_db, f"private-chat-{turn}")
        _save_message(chacha_db, f"private-question-{turn}", chat_id=f"private-chat-{turn}")
        _save_message(
            chacha_db,
            f"private-answer-{turn}",
            chat_id=f"private-chat-{turn}",
            sender="assistant",
            parent=f"private-question-{turn}",
        )

        assert _drain(chacha_db, sync_service) == _result(dropped=3)
        assert _outbox(chacha_db) == []

    assert _log(sync_service) == []


def test_a_domain_that_is_not_enrolled_drops_its_rows_and_later_rows_go_on(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    _not_enrolling(monkeypatch, sync_service, "chat.conversation")

    assert _drain(chacha_db, sync_service) == _result(published=3, dropped=1)

    assert _log(sync_service) == _published_turn()[1:]
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("dataset", ["client_private", "notes_not_enrolled"])
def test_a_note_purge_tombstone_the_dataset_can_never_take_is_dropped(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service, dataset: str
) -> None:
    """The Trash purge records its tombstone whatever the dataset; the drain drops what it can never publish."""
    if dataset == "client_private":
        _client_private(monkeypatch, sync_service)
    else:
        _not_enrolling(monkeypatch, sync_service, "notes.note")
    payload = {"deleted_at": "2026-12-11T10:00:00+00:00", "reason": "user_purged"}
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", payload)

    assert _drain(chacha_db, sync_service) == _result(dropped=1)

    assert _outbox(chacha_db) == []
    assert _log(sync_service) == []


def test_a_failed_row_is_deleted_once_it_has_been_kept_past_the_retention(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Failed rows are kept for diagnosis, not for ever: the drain deletes those failed before the retention."""
    for note_id in ("old-note", "recent-note"):
        with chacha_db.transaction() as conn:
            chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="notes.note", object_id=note_id)
    assert _drain(chacha_db, sync_service) == _result(failed=2)  # a note create is never published
    now = datetime.now(timezone.utc)
    for note_id, age in (("old-note", SYNC_OUTBOX_FAILED_RETENTION + timedelta(hours=1)),
                         ("recent-note", SYNC_OUTBOX_FAILED_RETENTION - timedelta(hours=1))):
        failed_at = (now - age).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with chacha_db.transaction() as conn:
            conn.execute(
                "UPDATE sync_outbox SET last_attempt_at = ? WHERE owner_id = ? AND object_id = ?",
                (failed_at, USER, note_id),
            )

    assert _drain(chacha_db, sync_service) == _result()

    assert [(row["object_id"], row["state"]) for row in _outbox(chacha_db)] == [("recent-note", "failed")]


def test_an_adapter_refusal_marks_the_row_failed_and_later_rows_go_on(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    evaluate = sync_service._evaluate_envelope

    def refuse_the_question(dataset, envelope: SyncEnvelopeCreate, **kwargs: Any):
        if envelope.object_id == QUESTION:
            return AdapterRejected(
                client_envelope_id=envelope.client_envelope_id, error_code="chat_payload_invalid", message="no"
            )
        return evaluate(dataset, envelope, **kwargs)

    monkeypatch.setattr(sync_service, "_evaluate_envelope", refuse_the_question)

    assert _drain(chacha_db, sync_service) == _result(published=3, failed=1)

    assert [entry[2] for entry in _log(sync_service)] == [CHAT, SYSTEM, ANSWER]
    assert [(row["object_id"], row["state"], row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (QUESTION, "failed", 1, "chat_payload_invalid")
    ]


def test_an_adapter_that_asks_to_retry_stops_the_pass_and_keeps_what_went_before(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    evaluate = sync_service._evaluate_envelope
    defer = [True]

    def defer_the_question(dataset, envelope: SyncEnvelopeCreate, **kwargs: Any):
        if envelope.object_id == QUESTION and defer[0]:
            return AdapterDeferred(client_envelope_id=envelope.client_envelope_id, message="later")
        return evaluate(dataset, envelope, **kwargs)

    monkeypatch.setattr(sync_service, "_evaluate_envelope", defer_the_question)

    assert _drain(chacha_db, sync_service) == _result(published=2, pending=2)
    assert _log(sync_service) == _published_turn()[:2]
    assert [(row["object_id"], row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (QUESTION, 1, "sync_adapter_deferred"),
        (ANSWER, 0, None),
    ]

    defer[0] = False
    assert _drain(chacha_db, sync_service) == _result(published=2)
    assert _log(sync_service) == _published_turn()


def test_a_stored_row_that_cannot_be_read_publishes_nothing_of_the_pass(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The Sync transaction is all or nothing: rows read before the failure are not published either."""
    _save_turn(chacha_db)
    read = chacha_db.message_store.get_message_by_id

    def unreadable_answer(message_id: str, *args: Any, **kwargs: Any):
        if message_id == ANSWER:
            raise CharactersRAGDBError("ChaChaNotes read failed")
        return read(message_id, *args, **kwargs)

    monkeypatch.setattr(chacha_db.message_store, "get_message_by_id", unreadable_answer)
    assert _drain(chacha_db, sync_service) == _result(pending=4)
    assert _log(sync_service) == []
    # The attempt is counted on the row that raised, not on the first row of the pass; a database that did not
    # answer is no fault of the row, so it is recorded as such.
    assert [(row["object_id"], row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (CHAT, 0, None),
        (SYSTEM, 0, None),
        (QUESTION, 0, None),
        (ANSWER, 1, SYNC_OUTBOX_TRANSIENT_ERROR),
    ]

    monkeypatch.setattr(chacha_db.message_store, "get_message_by_id", read)
    assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service) == _published_turn()


def _age_outbox(db: CharactersRAGDB) -> None:
    """Make every outbox row older than the age a row needs before the drain gives up on it."""
    created = (datetime.now(timezone.utc) - SYNC_OUTBOX_FAIL_MIN_AGE - timedelta(minutes=5)).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")
    with db.transaction() as conn:
        conn.execute("UPDATE sync_outbox SET created_at = ? WHERE owner_id = ?", (created, USER))


def _set_attempts(db: CharactersRAGDB, object_id: str, attempts: int, error_code: str) -> None:
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET attempts = ?, last_error_code = ? WHERE owner_id = ? AND object_id = ?",
            (attempts, error_code, USER, object_id),
        )


def _unpublishable(monkeypatch: pytest.MonkeyPatch, object_id: str) -> None:
    """Make one stored row raise, every time, when Sync builds what it publishes: an error of the row's own."""

    def payload_of(builder: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        def build(row: dict[str, Any], *args: Any) -> dict[str, Any]:
            if row["id"] == object_id:
                raise ValueError("the stored row has no payload Sync can publish")
            return builder(row, *args)

        return build

    monkeypatch.setattr(outbox_module, "conversation_sync_payload", payload_of(outbox_module.conversation_sync_payload))
    monkeypatch.setattr(outbox_module, "message_sync_payload", payload_of(outbox_module.message_sync_payload))


def test_a_row_that_fails_the_same_way_pass_after_pass_is_failed_so_the_rows_after_it_go_on(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """A deterministic error used to hold the owner's whole queue for good."""
    _save_turn(chacha_db)
    _age_outbox(chacha_db)
    _unpublishable(monkeypatch, QUESTION)
    for attempt in range(1, SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS):
        assert _drain(chacha_db, sync_service) == _result(pending=4)
        [question] = [row for row in _outbox(chacha_db) if row["object_id"] == QUESTION]
        assert (question["state"], question["attempts"]) == ("pending", attempt)

    assert _drain(chacha_db, sync_service) == _result(failed=1, pending=3)
    [question] = [row for row in _outbox(chacha_db) if row["object_id"] == QUESTION]
    assert (question["state"], question["attempts"], question["last_error_code"]) == (
        "failed",
        SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS,
        "ValueError",
    )

    assert _drain(chacha_db, sync_service) == _result(published=3)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, SYSTEM, ANSWER]


def test_a_row_queued_less_than_the_minimum_age_is_not_failed_however_often_it_failed(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """A row saved a minute ago may meet a passing error many times when devices pull often."""
    _save_turn(chacha_db)
    _set_attempts(chacha_db, QUESTION, SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS * 5, "ValueError")
    _unpublishable(monkeypatch, QUESTION)

    assert _drain(chacha_db, sync_service) == _result(pending=4)
    assert {row["state"] for row in _outbox(chacha_db)} == {"pending"}


@pytest.mark.parametrize("failure", ["sync_unreachable", "fence_busy", "dataset_blocked"])
def test_a_failure_that_is_not_the_rows_own_never_fails_it(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service, failure: str
) -> None:
    """An outage, a busy fence or a conflict that blocks the dataset waits as long as it lasts.

    Failing the first row each time instead would fail the owner's rows one
    after another while Sync is down or the conflict waits for review.
    """
    _save_turn(chacha_db)
    _age_outbox(chacha_db)
    if failure == "sync_unreachable":
        code = "RuntimeError"

        def outage(_user_id: str, **_kwargs: Any):
            raise RuntimeError("Sync store unavailable")

        monkeypatch.setattr(sync_service.store, "list_datasets_for_user", outage)
    elif failure == "fence_busy":
        code = "sync_projection_busy"

        @contextmanager
        def busy(self, keys, **kwargs):
            raise SyncMaterializationBusyError()
            yield  # pragma: no cover

        monkeypatch.setattr(SyncDatabase, "materialization_transaction", busy)
    else:
        code = "sync_projection_predecessor_unresolved"
        _block_dataset(sync_service)
    _set_attempts(chacha_db, CHAT, SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS * 5, code)

    assert _drain(chacha_db, sync_service) == _result(pending=4)

    first = _outbox(chacha_db)[0]
    assert (first["object_id"], first["state"], first["attempts"], first["last_error_code"]) == (
        CHAT,
        "pending",
        SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS * 5 + 1,
        code,
    )


def _sync_read_failing(cause: BaseException) -> Callable[[], BaseException]:
    def error() -> BaseException:
        failure = SyncStoreError("Sync read failed")
        failure.__cause__ = cause
        return failure

    return error


_INFRASTRUCTURE_FAILURES: dict[str, Callable[[], BaseException]] = {
    "lock_timeout": _sync_read_failing(TransientContentionError("PostgreSQL query execution failed")),
    "dropped_connection": _sync_read_failing(ConnectionResetError("server closed the connection unexpectedly")),
    "backend_error": _sync_read_failing(BackendDatabaseError("PostgreSQL query execution failed")),
    "sqlite_error": _sync_read_failing(sqlite3.OperationalError("disk I/O error")),
    "timeout": lambda: TimeoutError("timed out"),
}


@pytest.mark.parametrize("failure", [*_INFRASTRUCTURE_FAILURES, "chachanotes_read"])
def test_a_database_or_network_failure_inside_the_fence_never_fails_the_row(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service, failure: str
) -> None:
    """It happened while publishing the chat, but it says nothing about the chat: the row waits as for an outage.

    It used to count as the chat's own error. After ten such drains on a row
    queued an hour, the chat was failed, never retried and deleted 30 days
    later, while its messages were published without it.
    """
    _save_turn(chacha_db)
    _age_outbox(chacha_db)
    outage = {"on": True}
    if failure == "chachanotes_read":
        read = chacha_db.conversation_store.get_conversation_by_id

        def unreadable(conversation_id: str, *args: Any, **kwargs: Any):
            if outage["on"] and conversation_id == CHAT:
                raise CharactersRAGDBError("Query execution failed: database is locked")
            return read(conversation_id, *args, **kwargs)

        monkeypatch.setattr(chacha_db.conversation_store, "get_conversation_by_id", unreadable)
    else:
        real = SyncV2Store.get_object_state

        def flaky(self: SyncV2Store, dataset_id: str, domain: str, object_id: str, *args: Any, **kwargs: Any):
            if outage["on"] and object_id == CHAT:
                raise _INFRASTRUCTURE_FAILURES[failure]()
            return real(self, dataset_id, domain, object_id, *args, **kwargs)

        monkeypatch.setattr(SyncV2Store, "get_object_state", flaky)

    for _ in range(SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS * 2):
        assert _drain(chacha_db, sync_service) == _result(pending=4)
    [chat] = [row for row in _outbox(chacha_db) if row["object_id"] == CHAT]
    assert (chat["state"], chat["attempts"], chat["last_error_code"]) == (
        "pending",
        SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS * 2,
        SYNC_OUTBOX_TRANSIENT_ERROR,
    )

    outage["on"] = False
    assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service) == _published_turn()


OTHER_CHAT = "outbox-other-chat"
OTHER_MESSAGE = "outbox-other-message"


def _failing_statement(monkeypatch: pytest.MonkeyPatch, object_id: str) -> dict[str, bool]:
    """Publishing ``object_id`` runs a statement the Sync store rejects the same way every time (malformed JSON).

    The backend raises it as the bare ``DatabaseError`` it raises for a lost
    connection or a full disk too.
    """
    failing = {"on": True}
    real = SyncV2Store.get_object_state

    def rejected(self: SyncV2Store, dataset_id: str, domain: str, object_id_: str, *args: Any, **kwargs: Any):
        if failing["on"] and object_id_ == object_id:
            self.db.execute("SELECT json_extract('not json', '$') AS v")
        return real(self, dataset_id, domain, object_id_, *args, **kwargs)

    monkeypatch.setattr(SyncV2Store, "get_object_state", rejected)
    return failing


def _rewind_error_streak(db: CharactersRAGDB, object_id: str, by: timedelta) -> None:
    """Time travel: the row's current run of the same error began ``by`` earlier than it did."""
    row = db.execute_query(
        "SELECT error_since FROM sync_outbox WHERE owner_id = ? AND object_id = ?", (USER, object_id)
    ).fetchone()
    since = datetime.fromisoformat(str(row["error_since"]).replace("Z", "+00:00")) - by
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET error_since = ? WHERE owner_id = ? AND object_id = ?",
            (since.isoformat(timespec="milliseconds").replace("+00:00", "Z"), USER, object_id),
        )


@pytest.fixture
def errors_logged() -> Iterator[list[str]]:
    """The drain's own ERROR-level messages (the backend logs each failed statement at ERROR too)."""
    messages: list[str] = []

    def sink(message: Any) -> None:
        if str(message).startswith("Sync outbox"):
            messages.append(str(message))

    sink_id = logger.add(sink, level="ERROR", format="{message}")
    yield messages
    logger.remove(sink_id)


def test_a_store_error_that_never_clears_fails_its_row_after_a_week_and_a_hundred_attempts(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service, errors_logged: list[str]
) -> None:
    """An error the drain cannot tell from an outage waits like one, but not for good.

    Both backends raise every statement error but integrity, permission and
    contention as the same bare ``DatabaseError``, so a deterministic one used
    to keep the row pending for ever, and with it every row of the owner.
    """
    _save_turn(chacha_db)
    _save_chat(chacha_db, OTHER_CHAT)
    _save_message(chacha_db, OTHER_MESSAGE, chat_id=OTHER_CHAT)
    _failing_statement(monkeypatch, QUESTION)

    for _ in range(SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS + 5):
        assert _drain(chacha_db, sync_service) == _result(pending=6)
    _rewind_error_streak(chacha_db, QUESTION, SYNC_OUTBOX_TRANSIENT_FAIL_AFTER - timedelta(hours=1))
    assert _drain(chacha_db, sync_service) == _result(pending=6), "a hundred attempts in under a week is an outage"
    assert errors_logged == []

    _rewind_error_streak(chacha_db, QUESTION, timedelta(hours=2))
    assert _drain(chacha_db, sync_service) == _result(failed=1, pending=5)

    [question] = [row for row in _outbox(chacha_db) if row["object_id"] == QUESTION]
    assert (question["state"], question["last_error_code"]) == ("failed", SYNC_OUTBOX_TRANSIENT_ERROR)
    assert len(errors_logged) == 1 and USER in errors_logged[0] and "DatabaseError" in errors_logged[0], errors_logged
    assert _drain(chacha_db, sync_service) == _result(published=5)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, SYSTEM, ANSWER, OTHER_CHAT, OTHER_MESSAGE]


def test_a_week_of_store_errors_in_fewer_than_a_hundred_attempts_never_fails_the_row(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Both bounds hold: a row an owner's rare exchanges retried for a week still waits."""
    _save_turn(chacha_db)
    failing = _failing_statement(monkeypatch, QUESTION)
    for _ in range(3):
        _drain(chacha_db, sync_service)
    _rewind_error_streak(chacha_db, QUESTION, SYNC_OUTBOX_TRANSIENT_FAIL_AFTER * 2)

    assert _drain(chacha_db, sync_service) == _result(pending=4)

    failing["on"] = False
    assert _drain(chacha_db, sync_service) == _result(published=4)


def test_another_error_starts_the_week_again(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The week counts from the first attempt of the current run of the same error."""
    _save_turn(chacha_db)
    _failing_statement(monkeypatch, QUESTION)
    _drain(chacha_db, sync_service)
    _rewind_error_streak(chacha_db, QUESTION, SYNC_OUTBOX_TRANSIENT_FAIL_AFTER * 2)
    _set_attempts(chacha_db, QUESTION, 1, "sync_projection_busy")

    _drain(chacha_db, sync_service)

    row = chacha_db.execute_query(
        "SELECT attempts, error_since, last_attempt_at FROM sync_outbox WHERE owner_id = ? AND object_id = ?",
        (USER, QUESTION),
    ).fetchone()
    assert (row["attempts"], row["error_since"]) == (1, row["last_attempt_at"])


def _refuse_chat(monkeypatch: pytest.MonkeyPatch, service: SyncV2Service, chat_id: str = CHAT) -> None:
    evaluate = service._evaluate_envelope

    def refuse(dataset, envelope: SyncEnvelopeCreate, **kwargs: Any):
        if envelope.object_id == chat_id:
            return AdapterRejected(
                client_envelope_id=envelope.client_envelope_id, error_code="chat_payload_invalid", message="no"
            )
        return evaluate(dataset, envelope, **kwargs)

    monkeypatch.setattr(service, "_evaluate_envelope", refuse)


def test_a_chat_the_adapter_refuses_takes_its_messages_with_it(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """A message never goes ahead of its chat: no device could apply it without the chat.

    The messages used to be published in the same pass as the refusal.
    Another chat goes on, and a message saved into the refused chat later is
    failed the same way.
    """
    _save_turn(chacha_db)
    _save_chat(chacha_db, OTHER_CHAT)
    _save_message(chacha_db, OTHER_MESSAGE, chat_id=OTHER_CHAT)
    _refuse_chat(monkeypatch, sync_service)

    assert _drain(chacha_db, sync_service) == _result(published=2, failed=4)

    assert [entry[2] for entry in _log(sync_service)] == [OTHER_CHAT, OTHER_MESSAGE]
    assert [(row["object_id"], row["state"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (CHAT, "failed", "chat_payload_invalid"),
        (SYSTEM, "failed", PARENT_NOT_PUBLISHED_CODE),
        (QUESTION, "failed", PARENT_NOT_PUBLISHED_CODE),
        (ANSWER, "failed", PARENT_NOT_PUBLISHED_CODE),
    ]

    _save_message(chacha_db, "outbox-later", sender="user", parent=ANSWER)
    assert _drain(chacha_db, sync_service) == _result(failed=1)
    assert [entry[2] for entry in _log(sync_service)] == [OTHER_CHAT, OTHER_MESSAGE]
    assert _outbox(chacha_db)[-1]["last_error_code"] == PARENT_NOT_PUBLISHED_CODE


def test_a_chat_failed_after_failing_the_same_way_takes_its_pending_messages_with_it(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The chat's messages are failed with it, those past this pass's limit too, so retention removes them together."""
    _save_turn(chacha_db)
    _save_chat(chacha_db, OTHER_CHAT)
    _save_message(chacha_db, OTHER_MESSAGE, chat_id=OTHER_CHAT)
    _age_outbox(chacha_db)
    _set_attempts(chacha_db, CHAT, SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS - 1, "ValueError")
    _unpublishable(monkeypatch, CHAT)

    assert _drain(chacha_db, sync_service, limit=2) == _result(failed=4)

    assert _log(sync_service) == []
    assert [(row["object_id"], row["state"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (CHAT, "failed", "ValueError"),
        (SYSTEM, "failed", PARENT_NOT_PUBLISHED_CODE),
        (QUESTION, "failed", PARENT_NOT_PUBLISHED_CODE),
        (ANSWER, "failed", PARENT_NOT_PUBLISHED_CODE),
        (OTHER_CHAT, "pending", None),
        (OTHER_MESSAGE, "pending", None),
    ]
    assert _drain(chacha_db, sync_service) == _result(published=2)
    assert [entry[2] for entry in _log(sync_service)] == [OTHER_CHAT, OTHER_MESSAGE]


def _found_chat_save(db: CharactersRAGDB, message_id: str, *, chat_row_written: bool = True) -> None:
    """A completion into a chat it found: the chat's row goes in under a savepoint, ahead of the message's."""
    arming = SyncOutboxArming(USER)
    arming.found_conversations.add(CHAT)
    enqueue = db.sync_outbox.enqueue

    def refuse_chat(conn: Any, **kwargs: Any) -> bool:
        if kwargs["domain"] == "chat.conversation":
            raise CharactersRAGDBError("the chat's outbox row could not be written")
        return enqueue(conn, **kwargs)

    with _patched(db.sync_outbox, "enqueue", enqueue if chat_row_written else refuse_chat), db.transaction() as conn:
        db.add_message({"id": message_id, "conversation_id": CHAT, "sender": "user", "content": "text"}, conn=conn)
        arming.enqueue_messages(db, conn, CHAT, [message_id])


def test_a_found_chat_whose_row_failure_ended_the_transaction_takes_the_message_with_it(
    chacha_db: CharactersRAGDB,
) -> None:
    """The savepoint cannot be rolled back to when SQLite already rolled back everything; the save fails whole."""
    _save_chat(chacha_db, enqueue=False)
    arming = SyncOutboxArming(USER)
    arming.found_conversations.add(CHAT)
    enqueue = chacha_db.sync_outbox.enqueue

    def full_disk(conn: Any, **kwargs: Any) -> bool:
        if kwargs["domain"] == "chat.conversation":
            conn.execute("ROLLBACK")  # what SQLite does by itself on SQLITE_FULL or SQLITE_IOERR
            raise CharactersRAGDBError("database or disk is full")
        return enqueue(conn, **kwargs)

    with pytest.raises((sqlite3.Error, CharactersRAGDBError)), _patched(chacha_db.sync_outbox, "enqueue", full_disk):
        with chacha_db.transaction() as conn:
            chacha_db.add_message({"id": "m1", "conversation_id": CHAT, "sender": "user", "content": "x"}, conn=conn)
            arming.enqueue_messages(chacha_db, conn, CHAT, ["m1"])

    assert _outbox(chacha_db) == []
    assert chacha_db.get_message_by_id("m1") is None


def test_a_message_failed_for_want_of_its_chat_is_published_with_the_chat_next_time(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The chat's own row was lost the first time; the next save into the chat writes it, and the hole closes.

    The first message was refused under the fence for want of its chat and
    kept as failed, never retried: the next drain published the chat and the
    second message, and every device had the chat without the first.
    """
    _save_chat(chacha_db, enqueue=False)
    _found_chat_save(chacha_db, "m1", chat_row_written=False)
    assert _drain(chacha_db, sync_service) == _result(failed=1)

    _found_chat_save(chacha_db, "m2")

    assert _drain(chacha_db, sync_service) == _result(published=3)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, "m1", "m2"]
    assert _outbox(chacha_db) == []


def test_a_message_queued_before_its_chat_is_published_after_it_in_the_same_pass(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """With no drain in between, the first message's row comes before its chat's: it still goes after the chat."""
    _save_chat(chacha_db, enqueue=False)
    _found_chat_save(chacha_db, "m1", chat_row_written=False)
    _found_chat_save(chacha_db, "m2")
    assert _outbox_ids(chacha_db) == ["m1", CHAT, "m2"]

    assert _drain(chacha_db, sync_service) == _result(published=3)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, "m1", "m2"]


def test_a_chat_found_already_published_reopens_its_messages_failed_for_want_of_it(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The chat reached Sync without reopening them (a drain from before this fix): its next row still does."""
    _save_chat(chacha_db, enqueue=False)
    _found_chat_save(chacha_db, "m1", chat_row_written=False)
    assert _drain(chacha_db, sync_service) == _result(failed=1)
    with chacha_db.transaction() as conn:
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="chat.conversation", object_id=CHAT)
    with _patched(chacha_db.sync_outbox, "reopen_failed_messages", lambda *_args, **_kwargs: 0):
        assert _drain(chacha_db, sync_service) == _result(published=1)
    _found_chat_save(chacha_db, "m2")

    assert _drain(chacha_db, sync_service) == _result(published=2, dropped=1)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, "m1", "m2"]
    assert _outbox(chacha_db) == []


def test_a_chat_sync_holds_as_object_state_without_a_head_takes_its_messages(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """A chat has history when Sync holds its head or its object state: the rule publishing the chat itself uses."""
    _save_chat(chacha_db)
    assert _drain(chacha_db, sync_service) == _result(published=1)
    _save_message(chacha_db, QUESTION)
    head = SyncV2Store.get_current_head

    def no_chat_head(self: SyncV2Store, dataset_id: str, domain: str, object_id: str, *args: Any, **kwargs: Any):
        if (domain, object_id) == ("chat.conversation", CHAT):
            return None
        return head(self, dataset_id, domain, object_id, *args, **kwargs)

    with _patched(SyncV2Store, "get_current_head", no_chat_head):
        assert _state(sync_service, "chat.conversation", CHAT) is not None
        assert _drain(chacha_db, sync_service) == _result(published=1)
    assert [entry[2] for entry in _log(sync_service)] == [CHAT, QUESTION]


def test_a_tombstone_row_whose_history_is_not_applied_waits_and_stops_the_pass(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """No tombstone can build on an envelope that has not applied, but it may apply later: the row waits.

    It used to be failed at once. Like any row that fails the same way pass
    after pass, it is failed once it has waited long enough, so the rows
    after it go on.
    """
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    sync_service.store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id=_dataset_id(sync_service),
            client_envelope_id="env-device-pending",
            domain="chat.message",
            operation="append",
            object_id=LEGACY_QUESTION,
            device_id="offline-device",
            client_sequence=1,
            object_revision=1,
            parent_id=LEGACY_CHAT,
            payload={"conversation_id": LEGACY_CHAT, "sender": "user", "content": "never applied"},
            payload_hash="sha256:pending",
            encryption_metadata={"policy": "server_trusted_v1"},
            status="accepted",
        )
    )
    with chacha_db.transaction() as conn:
        chacha_db.soft_delete_message(LEGACY_QUESTION, 1, conn=conn)
        chacha_db.sync_outbox.enqueue(
            conn,
            owner_id=USER,
            domain="chat.message",
            object_id=LEGACY_QUESTION,
            conversation_id=LEGACY_CHAT,
            tombstone_payload=message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT, USER),
        )
    note_payload = {"deleted_at": "2026-12-11T10:00:00+00:00", "reason": "user_purged"}
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", note_payload)
    before = _log(sync_service)

    assert _drain(chacha_db, sync_service) == _result(pending=2)

    assert _log(sync_service) == before
    assert [(row["object_id"], row["state"], row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        (LEGACY_QUESTION, "pending", 1, "sync_object_history_not_applied"),
        ("purged-note", "pending", 0, None),
    ]

    _age_outbox(chacha_db)
    _set_attempts(chacha_db, LEGACY_QUESTION, SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS - 1, "sync_object_history_not_applied")
    assert _drain(chacha_db, sync_service) == _result(failed=1, pending=1)
    assert _drain(chacha_db, sync_service) == _result(published=1)
    assert [entry[2] for entry in _log(sync_service)[len(before) :]] == ["purged-note"]
    assert [(row["object_id"], row["state"]) for row in _outbox(chacha_db)] == [(LEGACY_QUESTION, "failed")]


def test_an_owner_without_an_active_profile_has_their_rows_dropped(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    monkeypatch.setattr(sync_service.store, "list_datasets_for_user", lambda user_id, **_kwargs: [])

    assert _drain(chacha_db, sync_service) == _result(dropped=4)

    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_without_a_sync_service_the_rows_are_dropped(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    """The caller found no active profile for the owner (not a lookup failure)."""
    _save_turn(chacha_db)

    assert _drain(chacha_db, None) == _result(dropped=4)

    assert _outbox(chacha_db) == []
    assert _log(sync_service) == []


# ---------------------------------------------------------------------------
# Deletes (#3198, decision 35)
# ---------------------------------------------------------------------------


def test_a_row_deleted_before_its_drain_is_published_by_id_and_a_device_applies_it_as_a_no_op(
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    _save_turn(chacha_db)
    assert chacha_db.soft_delete_message(ANSWER, 1) is True  # deleted outside Sync, before the drain

    assert _drain(chacha_db, sync_service) == _result(published=4)

    assert _log(sync_service) == [*_published_turn()[:3], ("chat.message", "tombstone", ANSWER, "applied")]
    tombstone = _envelopes(sync_service)[-1]
    assert tombstone.payload == message_tombstone_payload(ANSWER, CHAT, USER)
    assert "content" not in tombstone.payload
    assert ANSWER + " text" not in str([item.payload for item in _envelopes(sync_service)])
    assert (tombstone.object_revision, tombstone.base_server_cursor, tombstone.parent_id) == (1, None, CHAT)
    assert _state(sync_service, "chat.message", ANSWER).deleted is True

    replica_service, replica_db = replica
    delivered = _deliver(replica_service, _pull(sync_service))
    assert [item.apply_status for item in delivered.accepted] == ["applied"] * 4, (
        delivered.rejected,
        delivered.conflicts,
    )
    assert replica_db.get_message_by_id(ANSWER, include_deleted=True) is None
    assert _blocker(replica_service) is None


def test_a_chat_deleted_before_its_drain_publishes_only_ids(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    assert chacha_db.soft_delete_conversation(CHAT, 1) is True

    assert _drain(chacha_db, sync_service) == _result(published=4)

    assert _log(sync_service) == [
        ("chat.conversation", "tombstone", CHAT, "applied"),
        ("chat.message", "tombstone", SYSTEM, "applied"),
        ("chat.message", "tombstone", QUESTION, "applied"),
        ("chat.message", "tombstone", ANSWER, "applied"),
    ]
    payloads = str([item.payload for item in _envelopes(sync_service)])
    assert "Saved by a completion" not in payloads
    assert " text" not in payloads


def test_a_row_a_routed_delete_already_tombstoned_is_dropped(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """The delete route published the id-only tombstone between the save and the drain; its content never goes."""
    _save_turn(chacha_db)
    delete_unenrolled_server_origin_objects(
        sync_service,
        user_id=USER,
        objects=[("chat.message", ANSWER)],
        delete=lambda _objects: chacha_db.soft_delete_message(ANSWER, 1),
        tombstones=[
            AppliedServerOriginObject(
                domain="chat.message",
                operation="tombstone",
                object_id=ANSWER,
                parent_id=CHAT,
                payload=message_tombstone_payload(ANSWER, CHAT, USER),
            )
        ],
    )

    assert _drain(chacha_db, sync_service) == _result(published=3, dropped=1)

    assert _log(sync_service) == [("chat.message", "tombstone", ANSWER, "applied"), *_published_turn()[:3]]
    assert _outbox(chacha_db) == []


def test_a_tombstone_row_of_an_object_sync_never_saw_is_published_with_its_own_payload(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Decision 35: a direct delete that could not publish (blocked, or Sync failed) left its tombstone here."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    payload = message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT, USER)
    with chacha_db.transaction() as conn:
        chacha_db.soft_delete_message(LEGACY_QUESTION, 1, conn=conn)
        chacha_db.sync_outbox.enqueue(
            conn,
            owner_id=USER,
            domain="chat.message",
            object_id=LEGACY_QUESTION,
            conversation_id=LEGACY_CHAT,
            tombstone_payload=payload,
        )

    assert _drain(chacha_db, sync_service) == _result(published=1)

    [tombstone] = _envelopes(sync_service)
    assert (tombstone.operation, tombstone.object_id, tombstone.parent_id, tombstone.payload) == (
        "tombstone",
        LEGACY_QUESTION,
        LEGACY_CHAT,
        payload,
    )
    assert tombstone.apply_status == "applied"
    assert _state(sync_service, "chat.message", LEGACY_QUESTION).deleted is True


def test_a_tombstone_row_whose_row_is_still_live_publishes_nothing(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """A delete never publishes a row the owner still holds; such a record is stale and goes."""
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION,))
    _enqueue_tombstone(
        chacha_db,
        "chat.message",
        LEGACY_QUESTION,
        message_tombstone_payload(LEGACY_QUESTION, LEGACY_CHAT, USER),
        conversation_id=LEGACY_CHAT,
    )

    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_a_note_purge_that_could_not_publish_is_published_by_id(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    payload = {"deleted_at": "2026-12-11T10:00:00+00:00", "reason": "user_purged"}
    _enqueue_tombstone(chacha_db, "notes.note", "purged-note", payload)

    assert _drain(chacha_db, sync_service) == _result(published=1)

    [tombstone] = _envelopes(sync_service)
    assert (tombstone.domain, tombstone.operation, tombstone.object_id, tombstone.payload) == (
        "notes.note",
        "tombstone",
        "purged-note",
        payload,
    )
    assert _state(sync_service, "notes.note", "purged-note").deleted is True


def test_duplicate_note_create_drops_only_that_row(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.Sync.v2.errors import SyncNoteAlreadyExistsError

    _save_chat(chacha_db)
    with chacha_db.transaction() as conn:
        chacha_db.note_store.add_note("Title", "Body", note_id="duplicate", conn=conn)
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="notes.note", object_id="duplicate")
    evaluate = sync_service._evaluate_envelope

    def duplicate(dataset, envelope, **kwargs):
        if envelope.domain == "notes.note":
            raise SyncNoteAlreadyExistsError()
        return evaluate(dataset, envelope, **kwargs)

    monkeypatch.setattr(sync_service, "_evaluate_envelope", duplicate)
    assert _drain(chacha_db, sync_service) == _result(dropped=1, pending=1)
    assert _outbox_ids(chacha_db) == [CHAT]
    assert _log(sync_service) == []
    assert _drain(chacha_db, sync_service) == _result(published=1)


def test_live_note_create_and_update(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    with chacha_db.transaction() as conn:
        chacha_db.note_store.add_note("Title", "Body", note_id="new-note", conn=conn)
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="notes.note", object_id="new-note")
    assert _drain(chacha_db, sync_service) == _result(published=1)
    with chacha_db.transaction() as conn:
        assert chacha_db.note_store.update_note("new-note", {"content": "Edit"}, 1, conn=conn)
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="notes.note", object_id="new-note", kind="update")
    assert _drain(chacha_db, sync_service) == _result(published=1)
    assert [(e.object_revision, e.payload["content"]) for e in _envelopes(sync_service)] == [(1, "Body"), (2, "Edit")]


def test_a_missing_note_create_row_is_kept_as_failed(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    """A missing note has no publishable payload; never invent its content."""
    with chacha_db.transaction() as conn:
        chacha_db.sync_outbox.enqueue(conn, owner_id=USER, domain="notes.note", object_id="note-1")

    assert _drain(chacha_db, sync_service) == _result(failed=1)
    assert [(row["state"], row["last_error_code"]) for row in _outbox(chacha_db)] == [
        ("failed", "sync_outbox_create_unsupported")
    ]
    assert _log(sync_service) == []


# ---------------------------------------------------------------------------
# What is never published
# ---------------------------------------------------------------------------


def test_a_message_in_a_chat_another_dataset_holds_is_not_published(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    """Q9: that chat's history belongs to the other dataset (§5.2, route 3)."""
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
            )
        ],
    )
    assert [item.apply_status for item in pushed.accepted] == ["applied"], (pushed.rejected, pushed.conflicts)
    _save_message(chacha_db, QUESTION, chat_id="second-chat")

    assert _drain(chacha_db, sync_service) == _result(dropped=1)

    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []
    assert chacha_db.get_message_by_id(QUESTION) is not None


def test_pending_edit_waits_for_chat_selection(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_chat(chacha_db)
    assert _drain(chacha_db, sync_service) == _result(published=1)
    _queue_edit(chacha_db, "Wait for selection")
    dataset = sync_service.store.list_datasets_for_user(USER)[0]
    metadata = {**dataset.metadata, PRODUCT_SELECTIONS: {"frontend-device": ["notes.note"]}}
    with monkeypatch.context() as patch:
        patch.setattr(sync_service.store, "list_datasets_for_user", lambda *_a, **_kw: [replace(dataset, metadata=metadata)])
        assert _drain(chacha_db, sync_service) == _result()
        assert _outbox_ids(chacha_db) == [CHAT]
        assert _state(sync_service, "chat.conversation", CHAT).object_revision == 1
    assert _drain(chacha_db, sync_service) == _result(published=1)
    assert _envelopes(sync_service)[-1].payload["title"] == "Wait for selection"


def test_private_document_after_edit_withholds_update(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_chat(chacha_db)
    assert _drain(chacha_db, sync_service) == _result(published=1)
    _queue_edit(chacha_db, "Never publish this title")
    store = chacha_db.conversation_store
    store.attach_document_chat(
        CHAT, owner_id=USER, media_uuid="private-media",
        expected_record=store.document_chat_record(chacha_db.get_conversation_by_id(CHAT)),
    )
    assert _drain(chacha_db, sync_service) == _result(dropped=1)
    assert _outbox(chacha_db) == []
    assert [entry.payload["title"] for entry in _envelopes(sync_service)] == ["Saved by a completion"]


def test_document_attached_after_admission_is_not_published(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_chat(chacha_db)
    _save_message(chacha_db, QUESTION)
    store = chacha_db.conversation_store
    store.attach_document_chat(
        CHAT, owner_id=USER, media_uuid="private-media",
        expected_record=store.document_chat_record(chacha_db.get_conversation_by_id(CHAT)),
    )
    assert _drain(chacha_db, sync_service) == _result(dropped=2)
    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_a_workspace_chat_is_never_published(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    chacha_db.workspace_store.upsert_workspace("outbox-workspace", "Outbox workspace")
    _save_chat(chacha_db, scope_type="workspace", workspace_id="outbox-workspace")
    _save_message(chacha_db, QUESTION)

    assert _drain(chacha_db, sync_service) == _result(dropped=2)

    assert _log(sync_service) == []
    assert _outbox(chacha_db) == []


def test_another_owners_rows_are_not_drained(chacha_db: CharactersRAGDB, sync_service: SyncV2Service) -> None:
    _save_turn(chacha_db)
    with chacha_db.transaction() as conn:
        chacha_db.sync_outbox.enqueue(conn, owner_id="user-2", domain="notes.note", object_id="their-note")

    assert _drain(chacha_db, sync_service) == _result(published=4)

    [theirs] = chacha_db.sync_outbox.list_pending("user-2", 10)
    assert (theirs["object_id"], theirs["attempts"]) == ("their-note", 0)
    assert _log(sync_service) == _published_turn()


def test_chat_drain_is_independent_of_notes_home(chacha_db, sync_service, monkeypatch):
    """A Notes ledger problem must neither block Chat nor bypass the Notes guard."""
    from tldw_Server_API.app.core.Sync.v2.server_origin import default_dataset_object_head, default_dataset_object_state

    def unavailable(*args):
        raise RuntimeError("Notes home offline")

    _save_turn(chacha_db)
    monkeypatch.setattr(sync_service, "notes_deletion_home", SimpleNamespace(require_default_selection=unavailable))
    assert _drain(chacha_db, sync_service) == _result(published=4)
    for read in (default_dataset_object_head, default_dataset_object_state):
        assert read(sync_service, user_id=USER, domain="chat.conversation", object_id=CHAT) is not None
        with pytest.raises(RuntimeError, match="Notes home offline"):
            read(sync_service, user_id=USER, domain="notes.note", object_id="note")
