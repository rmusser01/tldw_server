"""A completion's saved turn reaches another Sync v2 device through the outbox (#3182, Wave 12 integration).

``POST /chat/completions`` with ``save_to_db`` and no history selection saves
the chat and its system, user and assistant rows itself. For an owner with an
active Sync v2 profile each saved row is enqueued in its own transaction
(lane 12C), the request drains the outbox after its last save (the inline
drain), and the drain publishes each row as the envelope a routed write emits
(lane 12B). Another device pulls those envelopes and applies them.

With a native history selection, the found chat precedes the admitted
user/tool chain and the settled reply. The system prompt is request-local.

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
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME
from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Chat import sync_outbox_arming
from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
from tldw_Server_API.app.core.Chat.tool_auto_exec import ToolExecutionBatchResult, ToolExecutionRecord
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import outbox
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelope
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult, drain_sync_outbox
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Chat_NEW.integration.test_history_regeneration_api import events, image_part
from tldw_Server_API.tests.Sync import test_sync_v2_native_history_capture as native
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _active_profile, _apply_to_replica
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import (
    OWNER,
    REPLY,
    _complete,
    _conversation_id,
    _stream_tool_call,
    _text_reply,
    _tool_call_reply,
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


@pytest.fixture
def native_request(client: TestClient, chat_db: CharactersRAGDB) -> dict[str, Any]:
    """Capture a chat that has no previous Sync envelopes."""
    cid = chat_db.add_conversation({"title": "Saved before Sync", "client_id": OWNER})
    return {"conversation_id": cid, "tldw_history_selection_v1": native._selection(client, cid)}


@pytest.mark.parametrize("stream", [False, True])
def test_native_turn_reaches_another_device_in_admission_order(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
    stream: bool,
) -> None:
    cid = native_request["conversation_id"]
    response = _complete(client, stream=stream, **native_request)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    frames = events(response, stream)
    admission = next(frame["tldw_history_admission_v1"] for frame in frames if "tldw_history_admission_v1" in frame)
    question = admission["input_message_id"]
    reply = next(frame["tldw_message_id"] for frame in frames if "tldw_message_id" in frame)
    assert _server_turn(chat_db, cid) == [(question, "user", "hello", None), (reply, "assistant", REPLY, question)]
    assert _outbox(chat_db) == []
    other = _Device(sync_service, device)
    assert [(item.domain, item.operation, item.object_id) for item in other.pull()] == [
        ("chat.conversation", "upsert", cid),
        ("chat.message", "append", question),
        ("chat.message", "append", reply),
    ]
    assert all(
        item.apply_status == "applied" and item.routing_metadata["source"] == "sync_outbox" for item in other.received
    )
    assert _server_turn(device, cid) == _server_turn(chat_db, cid)
    repeated = _complete(client, stream=stream, **native_request)
    assert repeated.status_code == 409, repeated.text
    assert repeated.json()["detail"]["code"] == "selection_already_consumed"
    assert _outbox(chat_db) == []
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult()
    assert other.pull() == []


def test_native_truncation_metadata_survives_publication(
    client: TestClient, chat_db: CharactersRAGDB, sync_service: SyncV2Service,
    device: CharactersRAGDB, native_request: dict[str, Any], provider: Any,
) -> None:
    """Only the owner retains model and truncation markers; the device receives the saved text."""
    provider.replies = [[
        'data: {"choices":[{"delta":{"content":"Cut short"},"finish_reason":"length"}]}\n\n',
        "data: [DONE]\n\n",
    ]]
    response = _complete(client, stream=True, **native_request)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    reply = next(frame["tldw_message_id"] for frame in events(response, True) if "tldw_message_id" in frame)
    other = _Device(sync_service, device)
    assert other.pull()[-1].object_id == reply
    assert device.get_message_by_id(reply)["content"] == "Cut short"
    extra = chat_db.get_message_metadata(reply)["extra"]
    assert extra["generation_status"] == extra["finish_reason"] == "length"
    assert extra["model_id"] == "gpt-4o-mini"
    assert "generation_status" not in ((device.get_message_metadata(reply) or {}).get("extra") or {})


@pytest.mark.parametrize("failure", ["provider", "lost_drain"])
def test_native_input_chain_waits_for_the_next_drain(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
    provider: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Admission commits the whole chain even if the provider never returns an answer."""

    async def lost(_db: Any) -> None:
        return None

    cid = native_request["conversation_id"]
    if failure == "provider":
        provider.replies = [HTTPException(502, "Provider failed")]
    else:
        monkeypatch.setattr(sync_outbox_arming, "drain_after_completion_save", lost)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "look it up"},
        {"role": "tool", "content": "found it", "tool_call_id": "call-1"},
    ]
    response = _complete(client, messages=messages, **native_request)
    assert response.status_code == (502 if failure == "provider" else 200), response.text
    wait_for_inline_drain()
    rows = _server_turn(chat_db, cid)
    question, tool = rows[0][0], rows[1][0]
    expected = [(question, "user", "look it up", None), (tool, "tool", "found it", question)]
    if failure == "lost_drain":
        assert response.json()["tldw_history_admission_v1"]["input_message_id"] == tool
        expected.append((response.json()["tldw_message_id"], "assistant", REPLY, tool))
    assert rows == expected
    assert _outbox(chat_db) == [
        ("chat.conversation", cid, 0, None),
        *(("chat.message", mid, 0, None) for mid, *_ in rows),
    ]
    other = _Device(sync_service, device)
    assert other.pull() == []
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(published=1 + len(rows))
    assert [item.object_id for item in other.pull()] == [cid, *(mid for mid, *_ in rows)]
    assert _server_turn(device, cid) == rows
    assert _outbox(chat_db) == []


@pytest.mark.parametrize("stream", [False, True])
def test_native_tool_loop_publishes_every_settlement(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
    provider: Any,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    """Tool results and the follow-up answer settle against the same admitted input."""

    async def execute(**_kwargs: Any) -> ToolExecutionBatchResult:
        record = ToolExecutionRecord(tool_call_id="call-1", tool_name="notes.search", ok=True, content='{"ok":true}')
        return ToolExecutionBatchResult(
            requested_calls=1,
            processed_calls=1,
            execution_attempts=1,
            executed_calls=1,
            truncated=False,
            results=[record],
        )

    monkeypatch.setenv("CHAT_AUTO_EXECUTE_TOOLS", "1")
    monkeypatch.setenv("CHAT_TOOL_AUTO_CONTINUE_ONCE", "1")
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.tool_auto_exec.execute_assistant_tool_calls", execute)
    provider.replies = [_stream_tool_call()] if stream else [_tool_call_reply(), _text_reply(REPLY)]
    cid = native_request["conversation_id"]
    response = _complete(client, "find my notes", stream=stream, **native_request)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    rows = _server_turn(chat_db, cid)
    expected = ["user", "assistant", "tool"]
    if not stream:
        expected.append("assistant")
        assert rows[-1][2] == REPLY
    assert [sender for _, sender, *_ in rows] == expected
    assert all(parent == rows[0][0] for *_, parent in rows[1:])
    other = _Device(sync_service, device)
    assert [item.object_id for item in other.pull()] == [cid, *(mid for mid, *_ in rows)]
    assert _server_turn(device, cid) == rows
    assert _outbox(chat_db) == []


def test_native_admission_with_missing_input_id_rolls_back(
    client: TestClient, chat_db: CharactersRAGDB, native_request: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An insert without a usable ID cannot become an admission or an outbox row."""
    insert = chat_db.message_store.add_message

    def lose_id(*args: Any, **kwargs: Any) -> None:
        insert(*args, **kwargs)

    monkeypatch.setattr(chat_db.message_store, "add_message", lose_id)
    response = _complete(client, **native_request)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "message_not_found"
    assert _server_turn(chat_db, native_request["conversation_id"]) == []
    assert _outbox(chat_db) == []


@pytest.mark.parametrize("fail_at", ["admission", "settlement"])
def test_native_transaction_rolls_back_its_own_messages_and_outbox_rows(
    client: TestClient,
    chat_db: CharactersRAGDB,
    native_request: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    fail_at: str,
) -> None:
    """Force a rollback after enqueue; only the previously committed admission may survive."""
    enqueue = chat_db.sync_outbox.enqueue
    written: list[str] = []

    def enqueue_then_abort(conn: Any, **kwargs: Any) -> bool:
        result = enqueue(conn, **kwargs)
        if kwargs["domain"] == "chat.message":
            written.append(kwargs["object_id"])
            if len(written) == (1 if fail_at == "admission" else 2):
                raise HistorySelectionError("message_id_conflict")
        return result

    monkeypatch.setattr(chat_db.sync_outbox, "enqueue", enqueue_then_abort)
    response = _complete(client, **native_request)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "message_id_conflict"
    cid = native_request["conversation_id"]
    if fail_at == "admission":
        assert _server_turn(chat_db, cid) == []
        assert _outbox(chat_db) == []
    else:
        assert _server_turn(chat_db, cid) == [(written[0], "user", "hello", None)]
        assert _outbox(chat_db) == [("chat.conversation", cid, 0, None), ("chat.message", written[0], 0, None)]


def test_native_stale_selection_leaves_no_pending_chat_or_inputs(
    client: TestClient, chat_db: CharactersRAGDB, sync_service: SyncV2Service, device: CharactersRAGDB, provider: Any
) -> None:
    cid = chat_db.add_conversation({"title": "Changed after capture", "client_id": OWNER})
    mid = chat_db.add_message({"conversation_id": cid, "sender": "user", "content": "original"})
    selection = native._selection(client, cid, {"kind": "after_message", "message_id": mid})
    chat_db.update_message(mid, {"content": "changed"}, expected_version=1)
    response = _complete(client, conversation_id=cid, tldw_history_selection_v1=selection)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["status"] == "stale_selection"
    assert provider.calls == 0
    assert _server_turn(chat_db, cid) == [(mid, "user", "changed", None)]
    assert _outbox(chat_db) == []
    assert _Device(sync_service, device).pull() == []


@pytest.mark.parametrize("failure", ["blocked_dataset", "profile_lookup"])
def test_native_turn_survives_sync_unavailability(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
    sync_profile: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A conflicting device write or a transient profile failure defers publication, never settlement."""
    cid = native_request["conversation_id"]
    if failure == "blocked_dataset":
        # The conflict helper normally targets its own suite's multi-user principal.
        with monkeypatch.context() as patch:
            patch.setattr(native, "USER", OWNER)
            native._block_dataset(sync_service)
    else:
        sync_profile.error = SyncStoreError("Sync store unavailable")
    response = _complete(client, **native_request)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    body = response.json()
    question, reply = body["tldw_history_admission_v1"]["input_message_id"], body["tldw_message_id"]
    assert _server_turn(chat_db, cid) == [(question, "user", "hello", None), (reply, "assistant", REPLY, question)]
    pending = _outbox(chat_db)
    assert [mid for _, mid, *_ in pending] == [cid, question, reply]
    other = _Device(sync_service, device)
    assert other.pull() == []
    if failure == "blocked_dataset":
        assert pending[0][2:] == (1, "sync_projection_predecessor_unresolved")
        sync_service.resolve_conflict(
            user_id=OWNER,
            conflict_id="conflict-unresolved",
            dataset_id=sync_service.profile(user_id=OWNER).active_dataset_id,
            action="skip",
        )
    else:
        assert pending[0][2:] == (0, None)
        sync_profile.error = None
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(published=3)
    assert [item.object_id for item in other.pull()] == [cid, question, reply]
    assert _server_turn(device, cid) == _server_turn(chat_db, cid)
    assert _outbox(chat_db) == []


def test_native_settlement_can_replay_after_publication_without_duplicates(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publishing must not mutate the admission or reply state used to verify an exact replay."""

    def delete_lost(*_args: Any, **_kwargs: Any) -> int:
        raise CharactersRAGDBError("lost outbox delete")

    cid = native_request["conversation_id"]
    # The endpoint generates a fresh reply id per request. Record its exact settlement for replay.
    settle = Mock(wraps=chat_db.settle_history_admission)
    with monkeypatch.context() as patch:
        patch.setattr(chat_db, "settle_history_admission", settle)
        patch.setattr(chat_db.sync_outbox, "delete", delete_lost)
        response = _complete(client, **native_request)
        assert response.status_code == 200, response.text
        wait_for_inline_drain()
    question = response.json()["tldw_history_admission_v1"]["input_message_id"]
    reply = response.json()["tldw_message_id"]
    other = _Device(sync_service, device)
    assert [item.object_id for item in other.pull()] == [cid, question, reply]
    settle.assert_called_once()
    args, options = settle.call_args
    assert chat_db.settle_history_admission(*args, owner_key=options["owner_key"], owner_client_id=OWNER) == reply
    assert _later_drain(chat_db, sync_service) == SyncOutboxDrainResult(dropped=3)
    assert other.pull() == []
    assert _server_turn(device, cid) == _server_turn(chat_db, cid)
    assert _outbox(chat_db) == []


def test_native_image_stays_on_server_while_device_receives_text(
    client: TestClient,
    chat_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    device: CharactersRAGDB,
    native_request: dict[str, Any],
) -> None:
    cid = native_request["conversation_id"]
    content = [{"type": "text", "text": "Which color?"}, image_part("red", "high")]
    response = _complete(client, messages=[{"role": "user", "content": content}], **native_request)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    question = response.json()["tldw_history_admission_v1"]["input_message_id"]
    assert len(chat_db.get_message_images(question, strict=True)) == 1
    _, message, _ = _Device(sync_service, device).pull()
    assert message.object_id == question
    assert message.payload["content"] == "Which color?"
    assert set(message.payload) <= {
        "conversation_id",
        "parent_message_id",
        "sender",
        "content",
        "timestamp",
        "client_id",
        "ranking",
    }
    assert device.get_message_images(question, strict=True) == []
    assert _server_turn(device, cid) == _server_turn(chat_db, cid)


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
