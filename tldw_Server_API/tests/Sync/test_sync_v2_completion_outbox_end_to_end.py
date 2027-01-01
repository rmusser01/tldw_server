"""A completion's saved turn reaches another Sync v2 device through the outbox (#3182, Wave 12 integration).

``POST /chat/completions`` with ``save_to_db`` and no history selection saves
the chat and its system, user and assistant rows itself. For an owner with an
active Sync v2 profile each saved row is enqueued in its own transaction
(lane 12C), the request drains the outbox after its last save (the inline
drain), and the drain publishes each row as the envelope a routed write emits
(lane 12B). Another device pulls those envelopes and applies them.

Everything here is real except the LLM provider and the profile lookup, which
returns the test's own Sync service. The device must end up with exactly the
server's turn: every row, once, in save order, with no gaps and no duplicates.
That must also hold when the inline drain never ran, when Sync failed during
it, and when its last commit (deleting the outbox rows) was lost: a later
drain then publishes what is missing and nothing twice.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME
from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Chat import sync_outbox_arming
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import outbox
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelope
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult, drain_sync_outbox
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _active_profile, _apply_to_replica
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import (
    OWNER,
    REPLY,
    _complete,
    _conversation_id,
    wait_for_inline_drain,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import provider as provider
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import sync_profile as sync_profile

pytestmark = pytest.mark.integration

DOMAINS = ["chat.conversation", "chat.message"]
SYSTEM_PROMPT = "Answer in one line."
DEVICE = "offline-device"


@pytest.fixture(params=["sqlite", "postgres"])
def owner_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[CharactersRAGDB, CharactersRAGDB]]:
    """The owner's ChaChaNotes database, and the Sync materializers' own handle on it.

    On PostgreSQL both run under a role that cannot bypass row-level security.
    They close only once no drain of the owner runs: the reply never waits for
    its inline drain, which may outlive the test.
    """
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        database = CharactersRAGDB(":memory:", client_id=OWNER, backend=backend)
        projection = CharactersRAGDB(":memory:", client_id=OWNER, backend=backend)
    else:
        database = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id=OWNER)
        projection = CharactersRAGDB(database.db_path_str, client_id=OWNER)
    database.add_character_card({"name": DEFAULT_CHARACTER_NAME, "system_prompt": "You are a helpful AI assistant."})
    try:
        yield database, projection
    finally:
        try:
            wait_for_inline_drain()
        finally:
            for handle in (projection, database):
                handle.close_all_connections()


@pytest.fixture
def chat_db(owner_db: tuple[CharactersRAGDB, CharactersRAGDB]) -> CharactersRAGDB:
    return owner_db[0]


@pytest.fixture
def sync_service(tmp_path: Path, owner_db: tuple[CharactersRAGDB, CharactersRAGDB]) -> SyncV2Service:
    """The owner's active profile: the server front end plus one registered Chatbook device."""
    return _active_profile(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"), owner_db[1], user_id=OWNER)


@pytest.fixture
def device(tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """The second device's own database, which it fills only from what it pulls."""
    database = CharactersRAGDB(tmp_path / "device" / "ChaChaNotes.db", client_id=OWNER)
    database.add_character_card({"name": DEFAULT_CHARACTER_NAME, "system_prompt": "You are a helpful AI assistant."})
    try:
        yield database
    finally:
        database.close_all_connections()


@pytest.fixture
def client(
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    provider: Any,
    sync_profile: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """The real chat routes over the owner's database; the profile lookup finds the owner's real Sync service."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    sync_profile.service = sync_service
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat_endpoint.router, prefix="/api/v1/chat")
    app.dependency_overrides[chat_endpoint.get_chacha_db_for_user] = lambda: chat_db
    with TestClient(app) as test_client:
        test_client.headers.update({"X-API-KEY": get_settings().SINGLE_USER_API_KEY})
        yield test_client


class _Device:
    """A second device: it pulls from its cursor and applies what it receives, in cursor order."""

    def __init__(self, service: SyncV2Service, database: CharactersRAGDB) -> None:
        self.service, self.database = service, database
        self.cursor = "0"
        self.received: list[SyncEnvelope] = []

    def pull(self) -> list[SyncEnvelope]:
        dataset_id = self.service.profile(user_id=OWNER).active_dataset_id or ""
        envelopes: list[SyncEnvelope] = []
        while True:
            page = self.service.pull(
                user_id=OWNER, dataset_id=dataset_id, device_id=DEVICE, cursor=self.cursor, domains=DOMAINS
            )
            envelopes += page.envelopes
            self.cursor = page.next_cursor or self.cursor
            if not page.has_more:
                break
        _apply_to_replica(self.database, envelopes)
        self.received += envelopes
        return envelopes


def _send(client: TestClient, *, stream: bool, content: str = "hello", **body: Any) -> str:
    """One saving completion with a system prompt; returns the chat it was saved in, once its inline drain ended."""
    response = _complete(
        client,
        stream=stream,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        **body,
    )
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    if not stream:
        assert response.json()["choices"][0]["message"]["content"] == REPLY
    return _conversation_id(response)


def _later_drain(chat_db: CharactersRAGDB, sync_service: SyncV2Service) -> SyncOutboxDrainResult:
    """The drain a later push, pull or sweep runs for the owner."""
    return drain_sync_outbox(chat_db, user_id=OWNER, sync_service=sync_service, limit=200)


def _server_turn(chat_db: CharactersRAGDB, conversation_id: str) -> list[tuple[str, str, str | None, str | None]]:
    rows = chat_db.get_messages_for_conversation(conversation_id, limit=100)
    return [(row["id"], row["sender"], row["content"], row["parent_message_id"]) for row in rows]


def _assert_the_device_holds_the_turn(device: _Device, chat_db: CharactersRAGDB, conversation_id: str) -> None:
    """No gaps, no duplicates: the device received the chat then every message once, and holds what the server holds."""
    server = _server_turn(chat_db, conversation_id)
    assert [sender for _, sender, _, _ in server] == ["system", "user", "assistant"]
    received = [(item.domain, item.operation, item.object_id) for item in device.received]
    assert received == [
        ("chat.conversation", "upsert", conversation_id),
        *(("chat.message", "append", message_id) for message_id, _, _, _ in server),
    ]
    assert all(item.apply_status == "applied" for item in device.received)
    assert device.database.get_conversation_by_id(conversation_id) is not None
    assert _server_turn(device.database, conversation_id) == server


def _outbox(chat_db: CharactersRAGDB) -> list[tuple[str, str, int, str | None]]:
    return [
        (row["domain"], row["object_id"], row["attempts"], row["last_error_code"])
        for row in chat_db.sync_outbox.list_pending(OWNER, 100)
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_the_inline_drain_brings_the_turn_to_another_device(
    client: TestClient, chat_db: CharactersRAGDB, sync_service: SyncV2Service, device: CharactersRAGDB, stream: bool
) -> None:
    conversation_id = _send(client, stream=stream)

    # The request published its own turn: nothing is left for a later drain.
    assert _outbox(chat_db) == []
    other = _Device(sync_service, device)
    other.pull()
    _assert_the_device_holds_the_turn(other, chat_db, conversation_id)

    # Later drains and pulls add nothing.
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult()
    assert other.pull() == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_chat_saved_before_the_profile_reaches_the_device_before_its_messages(
    client: TestClient, chat_db: CharactersRAGDB, sync_service: SyncV2Service, device: CharactersRAGDB, stream: bool
) -> None:
    """A chat Sync never published (saved before the profile, or by a writer outside Sync) is published with the turn.

    Without it the device would get messages for a chat it never received.
    """
    conversation_id = chat_db.add_conversation({"title": "Saved before Sync", "client_id": OWNER})
    assert _outbox(chat_db) == []

    assert _send(client, stream=stream, conversation_id=conversation_id) == conversation_id

    assert _outbox(chat_db) == []
    other = _Device(sync_service, device)
    other.pull()
    _assert_the_device_holds_the_turn(other, chat_db, conversation_id)
    # The next turn in the same chat publishes only its messages: the chat is already in the log.
    _send(client, stream=stream, content="and again", conversation_id=conversation_id)
    second = other.pull()
    assert second and {item.domain for item in second} == {"chat.message"}
    assert _server_turn(device, conversation_id) == _server_turn(chat_db, conversation_id)


@pytest.mark.parametrize("stream", [False, True])
def test_a_turn_whose_inline_drain_was_lost_is_published_by_the_next_drain(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    """The process stopped after the save, before the drain: the rows wait, and the next drain publishes them."""

    async def lost(_db: Any) -> None:
        return None

    with monkeypatch.context() as patch:
        patch.setattr(sync_outbox_arming, "drain_after_completion_save", lost)
        first = _send(client, stream=stream)
    assert [domain for domain, *_ in _outbox(chat_db)] == ["chat.conversation", "chat.message", "chat.message",
                                                           "chat.message"]
    other = _Device(sync_service, device)
    assert other.pull() == []

    # The next completion in the same chat drains inline, and publishes the earlier turn first.
    second = _send(client, stream=stream, content="and again", conversation_id=first)
    assert second == first
    assert _outbox(chat_db) == []
    other.pull()
    server = _server_turn(chat_db, first)
    senders = [sender for _, sender, _, _ in server]
    assert (senders.count("user"), senders.count("assistant")) == (2, 2)
    assert [item.object_id for item in other.received] == [first, *(message_id for message_id, *_ in server)]
    assert _server_turn(device, first) == server


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["sync_unavailable", "outbox_delete_lost"])
def test_a_turn_whose_inline_drain_failed_reaches_the_device_once(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    failure: str,
) -> None:
    """A Sync failure keeps the rows for a later drain; a lost outbox delete never publishes a row twice."""

    def sync_down(*_args: Any, **_kwargs: Any) -> Any:
        raise SyncStoreError("Sync store unavailable")

    def delete_lost(*_args: Any, **_kwargs: Any) -> int:
        raise CharactersRAGDBError("connection lost before the outbox delete")

    with monkeypatch.context() as patch:
        if failure == "sync_unavailable":
            patch.setattr(outbox, "publish_unpublished_server_origin_objects", sync_down)
        else:
            patch.setattr(chat_db.sync_outbox, "delete", delete_lost)
        conversation_id = _send(client, stream=stream)

    # The reply was not affected, and the rows the inline drain could not settle are still pending.
    pending = _outbox(chat_db)
    assert [object_id for _, object_id, _, _ in pending][0] == conversation_id
    assert len(pending) == 4
    other = _Device(sync_service, device)
    other.pull()
    if failure == "sync_unavailable":
        assert other.received == []
        assert pending[0][2] == 1 and pending[0][3]  # the attempt is counted on the row the pass stopped at
        assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(published=4)
        other.pull()
    else:
        # Sync committed the turn; only the outbox delete was lost. The next drain finds the history.
        assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(dropped=4)
        assert other.pull() == []
    assert _outbox(chat_db) == []
    _assert_the_device_holds_the_turn(other, chat_db, conversation_id)
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult()
    assert other.pull() == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_failure_leaves_the_question_for_the_next_drain(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    provider: Any,
    stream: bool,
) -> None:
    """The unanswered question is saved and enqueued; nothing drains inline, and the next drain publishes it."""
    conversation_id = _send(client, stream=stream)
    other = _Device(sync_service, device)
    other.pull()
    provider.replies = [HTTPException(502, "Provider failed")]
    failed = _complete(client, "still there?", stream=stream, conversation_id=conversation_id)
    assert failed.status_code == 502, failed.text
    # The chat is recorded again before the question; the drain finds it published and drops that row.
    [(chat_domain, chat_id, _, _), (domain, question_id, attempts, _)] = _outbox(chat_db)
    assert (chat_domain, chat_id) == ("chat.conversation", conversation_id)
    assert (domain, attempts) == ("chat.message", 0)
    assert other.pull() == []

    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(published=1, dropped=1)
    assert [item.object_id for item in other.pull()] == [question_id]
    assert _server_turn(device, conversation_id) == _server_turn(chat_db, conversation_id)
