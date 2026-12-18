"""A chat's id-only tombstones reach devices messages first, even over pending creates (#3182, decision 35).

A direct chat delete records each message's tombstone, then the chat's, in two
transactions. When the chat and its messages still had pending create rows (a
``/chat/completions`` save under a blocked dataset leaves them so), each
tombstone used to upgrade its create in place and keep its sequence: the chat
kept the first one, so the drain published the chat's tombstone before its
messages'. A device that held a copy then deleted the chat and failed every
message tombstone after it (``chat_projection_failed``), keeping the messages.

A tombstone now replaces a create under a new sequence, so it orders after
everything enqueued before it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import USER, _block_dataset, _pull
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import chacha_db as chacha_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import client as client
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import projection_db as projection_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import sync_service as sync_service
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import (
    LEGACY_ANSWER,
    LEGACY_CHAT,
    LEGACY_QUESTION,
    _blocker,
    _delete_chat,
    _deliver,
    _drain,
    _is_deleted,
    _legacy_chat,
    _outbox,
    _resolve_blocker,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import replica as replica

pytestmark = pytest.mark.integration

TOMBSTONES_IN_ORDER = [
    ("chat.message", LEGACY_QUESTION),
    ("chat.message", LEGACY_ANSWER),
    ("chat.conversation", LEGACY_CHAT),
]


def _enqueue_the_saved_turn(db: CharactersRAGDB) -> None:
    """The create rows a completion save leaves while the dataset cannot take them: the chat first."""
    with db.transaction() as conn:
        db.sync_outbox.enqueue(conn, owner_id=USER, domain="chat.conversation", object_id=LEGACY_CHAT)
        for message_id in (LEGACY_QUESTION, LEGACY_ANSWER):
            db.sync_outbox.enqueue(
                conn, owner_id=USER, domain="chat.message", object_id=message_id, conversation_id=LEGACY_CHAT
            )


def test_a_chat_deleted_over_its_pending_creates_publishes_its_messages_tombstones_first(
    client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    replica_service, replica_db = replica
    _legacy_chat(chacha_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))
    _legacy_chat(replica_db, messages=(LEGACY_QUESTION, LEGACY_ANSWER))  # a copy kept outside Sync
    _enqueue_the_saved_turn(chacha_db)
    _block_dataset(sync_service)

    deleted = _delete_chat(client, chacha_db, LEGACY_CHAT)

    assert deleted.status_code == 204, deleted.text
    assert [(domain, object_id) for domain, object_id, _, _ in _outbox(chacha_db)] == TOMBSTONES_IN_ORDER
    assert {kind for _, _, kind, _ in _outbox(chacha_db)} == {"tombstone"}

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=3)

    tombstones = [item for item in _pull(sync_service) if item.operation == "tombstone"]
    assert [(item.domain, item.object_id) for item in tombstones] == TOMBSTONES_IN_ORDER
    delivered = _deliver(replica_service, tombstones)
    assert delivered.conflicts == [] and delivered.rejected == []
    assert [item.apply_status for item in delivered.accepted] == ["applied", "applied", "applied"]
    assert _is_deleted(replica_db, LEGACY_QUESTION) and _is_deleted(replica_db, LEGACY_ANSWER)
    assert replica_db.get_conversation_by_id(LEGACY_CHAT) is None
    assert _blocker(replica_service) is None
