"""The unversioned completion save records its rows in the Sync v2 outbox (#3182, Wave 12 lane 12C).

``POST /chat/completions`` with ``save_to_db`` and no history selection writes
the chat and its messages itself, with no Sync envelope, so before the outbox
Sync v2 devices never saw those turns (#3182 part 1). For an owner with an
active Sync v2 profile, every write of that save now records its object in the
ChaChaNotes outbox (``db.sync_outbox``) in the row's own transaction: the row
and its outbox row commit or roll back together. The drain (lane 12B)
publishes them later.

Nothing else changes. A workspace chat, an owner without a profile and a
saved-media analysis enqueue nothing, and Sync never fails the save
(decision 20, Q8): a failed profile lookup still saves and enqueues the rows,
and the drain decides.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME
from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Chat.tool_auto_exec import ToolExecutionBatchResult, ToolExecutionRecord
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreConfigurationError, SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import M1_SYNC_DOMAINS, SyncDataset
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import release_owner_drain, try_claim_owner_drain
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync_Contracts.manual_products import PRODUCT_SELECTIONS
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _capture, _selection

pytestmark = pytest.mark.integration

# The single-user principal; the ChaChaNotes tenant (and the PostgreSQL RLS user) is the same id.
OWNER = "1"
REPLY = "Saved reply"


def wait_for_inline_drain(owner_id: str = OWNER, timeout: float = 30.0) -> None:
    """Wait until no drain of the owner runs in this process.

    The reply starts its inline drain and goes out without waiting for it; the
    drain holds the owner's claim until it ends.
    """
    deadline = time.monotonic() + timeout
    while not try_claim_owner_drain(owner_id):
        assert time.monotonic() < deadline, f"a drain of owner {owner_id} is still running"
        time.sleep(0.02)
    release_owner_drain(owner_id)


@pytest.fixture(params=["sqlite", "postgres"])
def chat_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """The owner's ChaChaNotes database; on PostgreSQL under a role that cannot bypass RLS.

    It closes only once no drain of the owner runs: the reply never waits for
    its inline drain, which may outlive the test.
    """
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(tmp_path / "ChaChaNotes.db", client_id=OWNER, backend=backend)
    db.add_character_card({"name": DEFAULT_CHARACTER_NAME, "system_prompt": "You are a helpful AI assistant."})
    try:
        yield db
    finally:
        try:
            wait_for_inline_drain()
        finally:
            db.close_all_connections()


class _DefaultDatasetStore:
    """The Sync store of an owner whose profile is active: it holds the default personal dataset."""

    def __init__(self, *, policy: str = "server_trusted_v1") -> None:
        self.policy = policy
        self.selection = {}

    def list_devices_for_user(self, _user_id: str) -> list[SimpleNamespace]:
        """One active device has requested the default domains."""
        return [SimpleNamespace(
            device_id="enrolled", client_type="chatbook", status="active",
            capabilities={"requested_domains": list(M1_SYNC_DOMAINS)},
        )]

    def list_datasets_for_user(self, _user_id: str) -> list[SyncDataset]:
        return [
            SyncDataset(
                dataset_id="ds-default",
                owner_user_id=OWNER,
                scope_type="personal",
                encryption_policy=self.policy,
                domains=list(M1_SYNC_DOMAINS),
                workspace_id=None,
                metadata={"default_personal": True, "client_family": "chatbook", **self.selection},
                created_at="2026-12-11T00:00:00Z",
                updated_at="2026-12-11T00:00:00Z",
            )
        ]


def _profile_service(*, policy: str = "server_trusted_v1") -> SyncV2Service:
    """The owner's Sync service, as far as the save and its arming read it."""
    adapters = SyncAdapterRegistry(
        [StaticSyncAdapter(domain=domain, supported_adapter_versions={1}) for domain in M1_SYNC_DOMAINS]
    )
    return SyncV2Service(store=_DefaultDatasetStore(policy=policy), adapters=adapters)


@pytest.fixture
def sync_profile(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The owner's Sync v2 profile as the completion save looks it up: active unless a test changes it.

    The real lookup runs (``server_origin.get_active_server_origin_sync_service_for_user``);
    only the Sync factory it calls is faked. ``service`` may be set to a real service whose
    owner has a profile, or to ``None`` for an owner without one.
    """
    profile = SimpleNamespace(service=_profile_service(), error=None, lookups=[])

    def existing_service(user_id: str) -> Any:
        profile.lookups.append(user_id)
        if profile.error is not None:
            raise profile.error
        return profile.service

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.factory.existing_sync_v2_service_for_user", existing_service)
    return profile


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A provider that replays queued replies: a dict (non-stream), a list of SSE lines (stream) or an exception."""
    state = SimpleNamespace(replies=[], calls=0)

    def call(*_args: Any, **kwargs: Any) -> Any:
        state.calls += 1
        streaming = bool(kwargs.get("streaming") or kwargs.get("stream"))
        reply = state.replies.pop(0) if state.replies else (_stream_text(REPLY) if streaming else _text_reply(REPLY))
        if isinstance(reply, BaseException):
            raise reply
        return iter(reply) if isinstance(reply, list) else reply

    async def call_async(*args: Any, **kwargs: Any) -> Any:
        # The tool loop's follow-up turn.
        return call(*args, **kwargs)

    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call", call)
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call_async", call_async)
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", call)
    return state


@pytest.fixture
def client(chat_db: CharactersRAGDB, sync_profile: SimpleNamespace, provider: SimpleNamespace,
           monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The real chat routes over the owner's database; only the provider and the Sync lookup are faked."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    app = FastAPI()
    app.include_router(chat_endpoint.router, prefix="/api/v1/chat")
    app.dependency_overrides[chat_endpoint.get_chacha_db_for_user] = lambda: chat_db
    with TestClient(app) as test_client:
        test_client.headers.update({"X-API-KEY": get_settings().SINGLE_USER_API_KEY})
        yield test_client


def _text_reply(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-outbox",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


_TOOL_CALL = {"id": "call-1", "type": "function", "function": {"name": "notes.search", "arguments": "{}"}}


def _tool_call_reply() -> dict[str, Any]:
    reply = _text_reply("")
    reply["choices"][0]["message"] = {"role": "assistant", "content": None, "tool_calls": [_TOOL_CALL]}
    reply["choices"][0]["finish_reason"] = "tool_calls"
    return reply


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _stream_text(content: str) -> list[str]:
    return [
        _sse({"choices": [{"index": 0, "delta": {"content": content}}]}),
        _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]


def _stream_tool_call() -> list[str]:
    delta = {"tool_calls": [{"index": 0, **_TOOL_CALL}]}
    return [
        _sse({"choices": [{"index": 0, "delta": delta}]}),
        _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]\n\n",
    ]


def _complete(client: TestClient, content: str = "hello", *, stream: bool = False, path: str = "/api/v1/chat/completions",
              **body: Any):
    """Send one saving completion and read the whole response, streamed or not."""
    payload = {
        "api_provider": "openai",
        "model": "gpt-4o-mini",
        "save_to_db": True,
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
        **body,
    }
    return client.post(path, json=payload)


def _conversation_id(response) -> str:
    """The chat the completion saved into, from the JSON body or the stream's metadata event."""
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        for line in response.text.splitlines():
            if line.startswith("data: ") and line[6:] != "[DONE]":
                event = json.loads(line[6:])
                if event.get("tldw_conversation_id"):
                    return event["tldw_conversation_id"]
        raise AssertionError(f"no conversation id in the stream: {response.text}")
    return response.json()["tldw_conversation_id"]


def _outbox(db: CharactersRAGDB) -> list[tuple[str, str, str | None]]:
    """The owner's pending outbox rows in drain (sequence) order: ``(domain, object_id, conversation_id)``."""
    return [(row["domain"], row["object_id"], row["conversation_id"]) for row in db.sync_outbox.list_pending(OWNER, 100)]


def _rows(db: CharactersRAGDB, conversation_id: str) -> list[dict[str, Any]]:
    return db.get_messages_for_conversation(conversation_id, limit=100)


def _assert_every_row_enqueued(db: CharactersRAGDB, conversation_id: str) -> list[dict]:
    """The #3182 inversion: one outbox row per stored row, the chat once and first, each message naming its chat.

    The chat is enqueued whether the save created it or found it: a chat that
    existed may never have been published, and the drain drops one Sync has.
    """
    rows = _rows(db, conversation_id)
    outbox = _outbox(db)
    messages = [entry for entry in outbox if entry[0] == "chat.message"]
    assert sorted(object_id for _, object_id, _ in messages) == sorted(row["id"] for row in rows)
    assert {chat for _, _, chat in messages} == {conversation_id}
    chats = [entry for entry in outbox if entry[0] == "chat.conversation"]
    assert outbox[0] == ("chat.conversation", conversation_id, None)
    assert chats == [outbox[0]]
    return rows


@pytest.mark.parametrize("stream", [False, True])
def test_a_saved_turn_enqueues_its_chat_and_every_message(client, chat_db, sync_profile, stream: bool) -> None:
    """#3182 inverted: with an active profile, a save_to_db completion with no selection is no longer invisible."""
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    conversation_id = _conversation_id(response)
    rows = _assert_every_row_enqueued(chat_db, conversation_id)
    assert {row["sender"] for row in rows} >= {"user", "assistant"}
    # The finalizer's (or the non-stream) reply is among them.
    assert any(row["sender"] == "assistant" and row["content"] == REPLY for row in rows)
    assert sync_profile.lookups == [OWNER]


@pytest.mark.parametrize("stream", [False, True])
def test_tool_rows_and_the_tool_loop_reply_are_enqueued(client, chat_db, provider, monkeypatch, stream: bool) -> None:
    """The assistant tool-call row, the tool rows and (non-stream) the tool-loop reply each enqueue."""
    monkeypatch.setenv("CHAT_AUTO_EXECUTE_TOOLS", "1")
    monkeypatch.setenv("CHAT_TOOL_AUTO_CONTINUE_ONCE", "1")

    async def execute(**_kwargs: Any) -> ToolExecutionBatchResult:
        record = ToolExecutionRecord(tool_call_id="call-1", tool_name="notes.search", ok=True, content='{"ok":true}')
        return ToolExecutionBatchResult(
            requested_calls=1, processed_calls=1, execution_attempts=1, executed_calls=1, truncated=False, results=[record],
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.tool_auto_exec.execute_assistant_tool_calls", execute)
    provider.replies = [_stream_tool_call()] if stream else [_tool_call_reply(), _text_reply(REPLY)]

    response = _complete(client, "find my notes", stream=stream)
    assert response.status_code == 200, response.text
    rows = _assert_every_row_enqueued(chat_db, _conversation_id(response))
    assert [row["sender"] for row in rows].count("tool") == 1
    if not stream:
        assert any(row["sender"] == "assistant" and row["content"] == REPLY for row in rows)


@pytest.mark.parametrize("stream", [False, True])
def test_a_user_row_saved_before_a_provider_failure_stays_enqueued(client, chat_db, provider, stream: bool) -> None:
    """The unanswered-turn retry contract keeps the user row; its outbox row commits with it."""
    conversation_id = chat_db.add_conversation({"title": "Failed turn", "client_id": OWNER})
    provider.replies = [HTTPException(502, "Provider failed")]
    response = _complete(client, "still here?", stream=stream, conversation_id=conversation_id)
    assert response.status_code == 502, response.text
    rows = _assert_every_row_enqueued(chat_db, conversation_id)
    assert [row["content"] for row in rows if row["sender"] == "user"] == ["still here?"]
    assert all(row["sender"] != "assistant" for row in rows)


def test_the_retry_instruction_block_is_enqueued(client, chat_db, provider) -> None:
    """Retrying a failed turn with changed instructions saves a new system block; each of its rows enqueues."""
    conversation_id = chat_db.add_conversation({"title": "Retry", "client_id": OWNER})
    first = {"conversation_id": conversation_id, "metadata": {"tldw_client_message_id": "turn-1"}}
    provider.replies = [HTTPException(502, "Provider failed")]
    failed = _complete(client, "Original question", **first,
                       messages=[{"role": "system", "content": "Pirate"}, {"role": "user", "content": "Original question"}])
    assert failed.status_code == 502, failed.text
    before = {row["id"] for row in _rows(chat_db, conversation_id)}

    retried = _complete(
        client, conversation_id=conversation_id,
        metadata={"tldw_client_message_id": "turn-1", "tldw_retry_failed_turn": True},
        messages=[{"role": "system", "content": "Plain"}, {"role": "system", "content": "Be concise"},
                  {"role": "user", "content": "Original question"}],
    )
    assert retried.status_code == 200, retried.text
    rows = _assert_every_row_enqueued(chat_db, conversation_id)
    block = [row["content"] for row in rows if row["id"] not in before and row["sender"] == "system"]
    assert block == ["Plain", "Be concise"]
    assert [row["sender"] for row in rows].count("user") == 1


def test_selected_document_chat_cannot_publish_by_omitting_document_scope(client, chat_db, provider) -> None:
    """A linked document may be read, but not submitted as an ordinary Sync turn."""
    cid = chat_db.add_conversation({"title": "Private document", "client_id": OWNER})
    store = chat_db.conversation_store
    store.attach_document_chat(
        cid, owner_id=OWNER, media_uuid="private-media",
        expected_record=store.document_chat_record(chat_db.get_conversation_by_id(cid)),
    )
    capture = client.post(
        f"/api/v1/chat/conversations/{cid}/history/selection?include_native_completion=true",
        json={"purpose": "send", "view": _capture(client, cid).json()["view"]},
    )
    assert capture.json()["native_completion_v1"]["supported"] is False
    response = _complete(client, conversation_id=cid, tldw_history_selection_v1=_selection(client, cid))
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "sync_owner_unsupported"
    assert provider.calls == 0
    assert _rows(chat_db, cid) == []
    assert _outbox(chat_db) == []


@pytest.mark.parametrize("action", ["regenerate", "continue", "edit"])
def test_selected_reply_actions_enqueue_only_new_rows(client, chat_db, inline_drains, action: str) -> None:
    """Reuse existing input authority except when forking a protected edit."""
    cid = chat_db.add_conversation({"title": "Selected", "client_id": OWNER})
    initial = _complete(client, conversation_id=cid, tldw_history_selection_v1=_selection(client, cid))
    assert initial.status_code == 200, initial.text
    wait_for_inline_drain()
    question = initial.json()["tldw_history_admission_v1"]["input_message_id"]
    reply = initial.json()["tldw_message_id"]
    before = _outbox(chat_db)
    assert [row[1] for row in before] == [cid, question, reply]
    if action == "edit":
        cursor = {"kind": "before_message", "message_id": question}
        nodes = _capture(client, cid, cursor).json()["snapshot"]["nodes"]
        revision = next(node["revision"] for node in nodes if node["id"] == question)
        extra = {"tldw_history_edit_v1": {"version": 1, "message_id": question, "message_revision": revision}}
    else:
        cursor = {"kind": "after_message", "message_id": reply}
        extra = {"metadata": {f"tldw_{action}_from_message_id": reply}}
    response = _complete(
        client, "edited" if action == "edit" else "hello", conversation_id=cid, tldw_history_branch=True,
        tldw_history_selection_v1=_selection(client, cid, cursor), **extra,
    )
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    saved = response.json()["tldw_message_id"]
    parent = chat_db.get_message_by_id(saved)["parent_message_id"]
    assert (parent != question) == (action == "edit")
    assert [row[1] for row in _outbox(chat_db)[len(before):]] == ([parent, saved] if action == "edit" else [saved])
    _assert_every_row_enqueued(chat_db, cid)


def test_selected_retry_only_enqueues_the_reply(client, chat_db, inline_drains) -> None:
    cid = chat_db.add_conversation({"title": "Retry", "client_id": OWNER})
    question = chat_db.add_message({"conversation_id": cid, "sender": "user", "content": "retry me"})
    selection = _selection(client, cid, {"kind": "after_message", "message_id": question})
    response = _complete(client, stream=True, messages=[], conversation_id=cid, tldw_history_server_existing_input_v1=selection)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    [answer] = [row for row in _rows(chat_db, cid) if row["id"] != question]
    assert answer["parent_message_id"] == question
    assert _outbox(chat_db) == [("chat.conversation", cid, None), ("chat.message", answer["id"], cid)]


@pytest.mark.parametrize("failing", ["chat.conversation", "assistant"])
def test_a_row_whose_transaction_rolls_back_leaves_no_outbox_row(client, chat_db, monkeypatch, failing: str) -> None:
    """The outbox row is written in the row's own transaction: a failure after both rolls both back."""
    enqueue = chat_db.sync_outbox.enqueue
    failed: list[str] = []

    def enqueue_then_fail(conn: Any, **kwargs: Any) -> bool:
        written = enqueue(conn, **kwargs)
        sender = None
        if kwargs["domain"] == "chat.message":
            sender = conn.execute("SELECT sender FROM messages WHERE id = ?", (kwargs["object_id"],)).fetchone()["sender"]
        if not failed and failing in (kwargs["domain"], sender):
            failed.append(kwargs["object_id"])
            raise CharactersRAGDBError("the transaction fails after the outbox write")
        return written

    monkeypatch.setattr(chat_db.sync_outbox, "enqueue", enqueue_then_fail)
    response = _complete(client)
    assert response.status_code == 200, response.text
    conversation_id = _conversation_id(response)
    assert len(failed) == 1
    # Neither the failed row nor its outbox row survived; everything that did is enqueued once.
    assert failed[0] not in {object_id for _, object_id, _ in _outbox(chat_db)}
    rows = _assert_every_row_enqueued(chat_db, conversation_id)
    if failing == "assistant":
        assert chat_db.get_message_by_id(failed[0]) is None
        assert all(row["sender"] != "assistant" for row in rows)
    else:
        # The chat create rolled back and its retry created the chat the turn was saved in.
        assert chat_db.get_conversation_by_id(failed[0]) is None
        assert failed[0] != conversation_id


@pytest.mark.parametrize("stream", [False, True])
def test_a_chat_that_already_exists_is_enqueued_once_before_its_messages(client, chat_db, stream: bool) -> None:
    """A chat saved before the profile, or by a writer outside Sync, was never published: it goes before its messages.

    Once per request, not per row; a second request finds its row and adds none.
    """
    conversation_id = chat_db.add_conversation({"title": "Saved before Sync", "client_id": OWNER})
    for content in ("hello", "and again"):
        response = _complete(client, content, stream=stream, conversation_id=conversation_id)
        assert response.status_code == 200, response.text
    rows = _assert_every_row_enqueued(chat_db, conversation_id)
    assert [row["sender"] for row in rows].count("assistant") == 2


@pytest.mark.parametrize("failure", ["refused", "failed-in-the-transaction"])
def test_a_chat_whose_outbox_row_cannot_be_written_still_saves_the_turn(client, chat_db, monkeypatch, failure) -> None:
    """Recording the existing chat is bookkeeping: its failure never fails the save, nor its messages' rows.

    The chat's row goes into the first message's transaction, under a
    savepoint: on PostgreSQL a statement that fails there would otherwise
    abort the message's transaction with it.
    """
    conversation_id = chat_db.add_conversation({"title": "Saved before Sync", "client_id": OWNER})
    enqueue = chat_db.sync_outbox.enqueue

    def refuse_chats(conn: Any, **kwargs: Any) -> bool:
        if kwargs["domain"] == "chat.conversation":
            if failure == "failed-in-the-transaction":
                conn.execute("SELECT no_such_column FROM sync_outbox")
            raise CharactersRAGDBError("the outbox refused the chat row")
        return enqueue(conn, **kwargs)

    monkeypatch.setattr(chat_db.sync_outbox, "enqueue", refuse_chats)
    response = _complete(client, conversation_id=conversation_id)
    assert response.status_code == 200, response.text
    rows = _rows(chat_db, conversation_id)
    assert any(row["sender"] == "assistant" for row in rows)
    assert sorted(object_id for _, object_id, _ in _outbox(chat_db)) == sorted(row["id"] for row in rows)


def test_a_chat_found_again_keeps_its_earlier_outbox_row(client, chat_db) -> None:
    """Each save into a chat it found enqueues the chat, which keeps the row it has: its messages stay behind it."""
    conversation_id = chat_db.add_conversation({"title": "Saved before Sync", "client_id": OWNER})
    assert _complete(client, conversation_id=conversation_id).status_code == 200
    [first] = [row for row in chat_db.sync_outbox.list_pending(OWNER, 100) if row["domain"] == "chat.conversation"]

    assert _complete(client, "and again", conversation_id=conversation_id).status_code == 200

    pending = chat_db.sync_outbox.list_pending(OWNER, 100)
    assert [row["seq"] for row in pending if row["domain"] == "chat.conversation"] == [first["seq"]]
    assert pending[0]["seq"] == first["seq"]
    _assert_every_row_enqueued(chat_db, conversation_id)


def test_a_workspace_chat_enqueues_nothing(client, chat_db, sync_profile) -> None:
    """Workspace chats are never routed to Sync, so their saves are not enqueued and no profile is looked up."""
    chat_db.workspace_store.upsert_workspace("outbox-workspace", "Outbox Workspace")
    conversation_id = chat_db.add_conversation({
        "title": "Workspace", "client_id": OWNER, "scope_type": "workspace", "workspace_id": "outbox-workspace",
    })
    response = _complete(client, conversation_id=conversation_id)
    assert response.status_code == 200, response.text
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, conversation_id))
    assert _outbox(chat_db) == []
    assert sync_profile.lookups == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_workspace_chat_forked_into_a_new_chat_enqueues_the_new_chat(client, chat_db, sync_profile, stream: bool) -> None:
    """A save that cannot reuse a workspace chat's assistant forks it into a new global chat, which Sync must publish.

    The workspace chat itself stays unrouted: nothing of it is enqueued.
    """
    chat_db.workspace_store.upsert_workspace("outbox-workspace", "Outbox Workspace")
    other = chat_db.add_character_card({"name": "Another Assistant", "system_prompt": "You are terse."})
    workspace_chat = chat_db.add_conversation({
        "title": "Workspace", "client_id": OWNER, "character_id": other,
        "scope_type": "workspace", "workspace_id": "outbox-workspace",
    })

    default_character = chat_db.get_character_card_by_name(DEFAULT_CHARACTER_NAME)
    response = _complete(
        client, stream=stream, conversation_id=workspace_chat, character_id=str(default_character["id"])
    )

    assert response.status_code == 200, response.text
    forked = _conversation_id(response)
    assert forked != workspace_chat
    assert chat_db.get_conversation_by_id(forked)["scope_type"] == "global"
    assert _rows(chat_db, workspace_chat) == []
    rows = _assert_every_row_enqueued(chat_db, forked)
    assert any(row["sender"] == "assistant" for row in rows)
    assert workspace_chat not in {object_id for _, object_id, _ in _outbox(chat_db)}
    assert sync_profile.lookups == [OWNER]


@pytest.mark.parametrize("stream", [False, True])
def test_an_owner_without_a_profile_enqueues_nothing(client, chat_db, sync_profile, stream: bool) -> None:
    sync_profile.service = None
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, _conversation_id(response)))
    assert _outbox(chat_db) == []
    assert sync_profile.lookups == [OWNER]


def test_media_analysis_never_arms(client, chat_db, sync_profile, monkeypatch) -> None:
    """A saved-media analysis never saves and never looks up or enqueues for Sync, even if it asks to save."""

    async def media_db(_request: Any, _current_user: Any):
        yield object()

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps.get_media_db_for_user", media_db)
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.utils.media_analysis.read_saved_media_text",
        lambda _db, media_id, **_kwargs: "The saved transcript." if media_id == 42 else "",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.resolve_model_context_window", lambda *_: None)
    response = _complete(client, "Summarize it.", path="/api/v1/chat/completions/media/42")
    assert response.status_code == 200, response.text
    assert _outbox(chat_db) == []
    assert sync_profile.lookups == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_profile_lookup_still_saves_and_enqueues(client, chat_db, sync_profile, stream: bool) -> None:
    """Sync never fails the save (decision 20): a lookup that failed for now enqueues anyway, and the sweep decides."""
    sync_profile.error = SyncStoreError("sync store unavailable")
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    rows = _assert_every_row_enqueued(chat_db, _conversation_id(response))
    assert any(row["sender"] == "assistant" and row["content"] == REPLY for row in rows)


@pytest.mark.parametrize(
    "error",
    [
        SyncStoreConfigurationError("Sync v2 is configured with a shared store while running in multi-user mode."),
        RuntimeError("profile lookup failed"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_lookup_that_can_never_succeed_saves_and_enqueues_nothing(
    client, chat_db, sync_profile, error, stream: bool
) -> None:
    """Every later lookup, the sweep's too, fails the same way: armed rows would never drain, so none are written."""
    sync_profile.error = error
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, _conversation_id(response)))
    assert _outbox(chat_db) == []


def test_notes_only_selection_keeps_chat_local(client, chat_db, sync_profile) -> None:
    """A device requesting all domains can still decline the Chat product."""
    sync_profile.service.store.selection = {PRODUCT_SELECTIONS: {"enrolled": ["notes.note"]}}
    response = _complete(client)
    assert response.status_code == 200, response.text
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, _conversation_id(response)))
    assert _outbox(chat_db) == []


def test_a_client_private_dataset_enqueues_nothing(client, chat_db, sync_profile) -> None:
    """The server never publishes into a client-private dataset; the drain could only mark the rows failed."""
    sync_profile.service = _profile_service(policy="client_private_v1")
    response = _complete(client)
    assert response.status_code == 200, response.text
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, _conversation_id(response)))
    assert _outbox(chat_db) == []


# ---------------------------------------------------------------------------
# The inline drain, after the request's last save (Wave 12 integration)
# ---------------------------------------------------------------------------


@pytest.fixture
def inline_drains(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each inline drain the request starts, with the owner's outbox as it stood then."""
    seen: list[dict[str, Any]] = []

    def drain(db: CharactersRAGDB, *, user_id: str, sync_service: object, limit: int) -> None:
        seen.append({"user_id": user_id, "sync_service": sync_service, "limit": limit, "outbox": _outbox(db)})

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.outbox_drainer.drain_sync_outbox", drain)
    return seen


@pytest.fixture
def slow_drain(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """An inline drain held at a gate, as a busy projection fence holds one; a push or pull would wait 10 s for it."""
    state = SimpleNamespace(gate=threading.Event(), started=threading.Event())

    def drain(_db: CharactersRAGDB, *, user_id: str, sync_service: object, limit: int) -> None:
        state.started.set()
        state.gate.wait(60)

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.outbox_drainer.drain_sync_outbox", drain)
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", "10")
    yield state
    state.gate.set()


@pytest.fixture
def closing_order() -> Iterator[list[str]]:
    """What happened at the end of a test, as seen by a fixture set up before ``chat_db`` and so torn down after it."""
    events: list[str] = []
    yield events
    assert events == ["the drain ended", "the database closed"]


@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
def test_a_drain_the_test_left_running_ends_before_its_database_closes(
    closing_order: list[str], chat_db: CharactersRAGDB
) -> None:
    """The reply never waits for its inline drain, so the drain may outlive the test; the database outlives the drain."""
    close = chat_db.close_all_connections

    def closing() -> None:
        closing_order.append("the database closed")
        close()

    chat_db.close_all_connections = closing  # type: ignore[method-assign]  # Record when the test database closes relative to the background drain.
    assert try_claim_owner_drain(OWNER)

    def late_drain() -> None:
        time.sleep(0.3)
        closing_order.append("the drain ended")
        release_owner_drain(OWNER)

    threading.Thread(target=late_drain, daemon=True).start()


@pytest.mark.parametrize("stream", [False, True])
def test_a_slow_drain_never_delays_the_reply(client, chat_db, slow_drain, stream: bool) -> None:
    """The inline drain runs after the reply: the non-stream body and the stream's ``[DONE]`` do not wait for it."""
    began = time.monotonic()
    response = _complete(client, stream=stream)
    elapsed = time.monotonic() - began

    assert response.status_code == 200, response.text
    if stream:
        assert response.text.rstrip().endswith("data: [DONE]")
    else:
        assert response.json()["choices"][0]["message"]["content"] == REPLY
    assert slow_drain.started.wait(10), "the inline drain never started"
    assert not slow_drain.gate.is_set()
    assert elapsed < 8, f"the reply waited {elapsed:.1f}s for its drain"


@pytest.mark.parametrize("stream", [False, True])
def test_the_inline_drain_runs_once_after_the_last_save(
    client, chat_db, sync_profile, inline_drains, stream: bool
) -> None:
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    conversation_id = _conversation_id(response)

    [drain] = inline_drains
    assert (drain["user_id"], drain["sync_service"]) == (OWNER, sync_profile.service)
    # Every row of the turn, the reply included, was saved and enqueued before the drain started.
    assert drain["outbox"] == _outbox(chat_db)
    _assert_every_row_enqueued(chat_db, conversation_id)
    assert any(row["sender"] == "assistant" for row in _rows(chat_db, conversation_id))


@pytest.mark.parametrize("stream", [False, True])
def test_the_inline_drain_still_starts_after_a_row_whose_outbox_write_failed(
    client, chat_db, inline_drains, monkeypatch, stream: bool
) -> None:
    """A refused outbox row fails only its own save (decision 20); the save goes on to its end and its drain."""
    enqueue = chat_db.sync_outbox.enqueue

    def refuse_the_assistants(conn: Any, **kwargs: Any) -> bool:
        if kwargs["domain"] == "chat.message":
            row = conn.execute("SELECT sender FROM messages WHERE id = ?", (kwargs["object_id"],)).fetchone()
            if row["sender"] == "assistant":
                raise CharactersRAGDBError("disk I/O error")
        return enqueue(conn, **kwargs)

    monkeypatch.setattr(chat_db.sync_outbox, "enqueue", refuse_the_assistants)
    response = _complete(client, stream=stream)

    assert response.status_code == 200, response.text
    if stream:
        assert response.text.rstrip().endswith("data: [DONE]")
    wait_for_inline_drain()
    assert len(inline_drains) == 1
    rows = _rows(chat_db, _conversation_id(response))
    assert [row["sender"] for row in rows if row["sender"] == "assistant"] == []
    assert inline_drains[0]["outbox"] == _outbox(chat_db)


@pytest.mark.parametrize("stream", [False, True])
def test_the_inline_drain_follows_the_tool_rows_and_the_tool_loop_reply(
    client, chat_db, provider, inline_drains, monkeypatch, stream: bool
) -> None:
    monkeypatch.setenv("CHAT_AUTO_EXECUTE_TOOLS", "1")
    monkeypatch.setenv("CHAT_TOOL_AUTO_CONTINUE_ONCE", "1")

    async def execute(**_kwargs: Any) -> ToolExecutionBatchResult:
        record = ToolExecutionRecord(tool_call_id="call-1", tool_name="notes.search", ok=True, content='{"ok":true}')
        return ToolExecutionBatchResult(
            requested_calls=1, processed_calls=1, execution_attempts=1, executed_calls=1, truncated=False, results=[record],
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.tool_auto_exec.execute_assistant_tool_calls", execute)
    provider.replies = [_stream_tool_call()] if stream else [_tool_call_reply(), _text_reply(REPLY)]

    response = _complete(client, "find my notes", stream=stream)
    assert response.status_code == 200, response.text
    wait_for_inline_drain()

    [drain] = inline_drains
    assert drain["outbox"] == _outbox(chat_db)
    rows = _assert_every_row_enqueued(chat_db, _conversation_id(response))
    assert [row["sender"] for row in rows].count("tool") == 1


@pytest.mark.parametrize("stream", [False, True])
def test_a_provider_failure_leaves_the_rows_for_a_later_drain(client, chat_db, provider, inline_drains, stream: bool) -> None:
    conversation_id = chat_db.add_conversation({"title": "Failed turn", "client_id": OWNER})
    provider.replies = [HTTPException(502, "Provider failed")]
    response = _complete(client, "still here?", stream=stream, conversation_id=conversation_id)
    assert response.status_code == 502, response.text
    assert inline_drains == []
    _assert_every_row_enqueued(chat_db, conversation_id)


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_profile_lookup_is_not_drained_inline(client, chat_db, sync_profile, inline_drains, stream: bool) -> None:
    """A drain needs the service; with no answer from the lookup, the rows wait for the sweep."""
    sync_profile.error = SyncStoreError("sync store unavailable")
    response = _complete(client, stream=stream)
    assert response.status_code == 200, response.text
    assert inline_drains == []
    _assert_every_row_enqueued(chat_db, _conversation_id(response))
