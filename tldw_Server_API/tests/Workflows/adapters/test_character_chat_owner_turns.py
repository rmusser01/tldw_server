"""Production character workflow actions use the user's chat store and completion gateway."""

import asyncio
import json
import sqlite3
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exceptions import ChatProviderError
from tldw_Server_API.app.core.Workflows.adapters.integration import messaging
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters
from tldw_Server_API.tests.Workflows.test_workflow_expected_user import (
    private_workflow_paths as private_workflow_paths,
)
from tldw_Server_API.tests.Workflows.test_workflow_expected_user import (
    single_user_cookie_client as single_user_cookie_client,
)
from tldw_Server_API.tests.Workflows.test_workflow_expected_user import (
    workflow_accounts as workflow_accounts,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def live_actions(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(messaging, "is_test_mode", lambda: False)
    return messaging.run_character_chat_adapter


async def start_character(run, owner):
    db = await chacha_db_provider.get_chacha_db_for_owner(owner)
    character_id = db.add_character_card(
        {"name": "River", "first_message": "Welcome.", "system_prompt": "You are River."}
    )
    started = await run({"action": "start", "character_id": character_id}, {"user_id": str(owner)})
    return db, started["conversation_id"]


def returning(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_two_workflow_owners_reopen_selected_chats_through_http(workflow_accounts, monkeypatch):
    fixture = workflow_accounts
    monkeypatch.setattr(messaging, "is_test_mode", lambda: False)
    users = [fixture.accounts[key] for key in ("alice", "bob")]
    handles = []
    real_init = CharactersRAGDB.__init__

    def record_handle(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        handles.append(self)

    monkeypatch.setattr(CharactersRAGDB, "__init__", record_handle)
    conversations = []
    for account in users:
        db, conversation_id = fixture.client.portal.call(
            start_character, messaging.run_character_chat_adapter, account["id"]
        )
        conversations.append(conversation_id)
        runtime = {"user_id": str(account["id"])}
        for _ in range(2):
            loaded = fixture.client.portal.call(
                messaging.run_character_chat_adapter, {"action": "load", "conversation_id": conversation_id}, runtime
            )
            assert loaded["history"] == [{"role": "character", "content": "Welcome."}]
            missing = fixture.client.portal.call(
                messaging.run_character_chat_adapter, {"action": "load", "conversation_id": "absent"}, runtime
            )
            assert missing["error"] == "conversation_not_found"
            cancelled = fixture.client.portal.call(
                messaging.run_character_chat_adapter, {"action": "load"}, {**runtime, "is_cancelled": lambda: True}
            )
            assert cancelled == {"__status__": "cancelled"}
        assert db.get_conversation_by_id(conversation_id)["client_id"] == runtime["user_id"]
        # SQLite caches one handle per executor thread. A growing executor is
        # not a leak: check transaction settlement and same-thread reuse.
        from tldw_Server_API.app.core.Character_Chat.modules import character_chat

        load = character_chat.load_owned_global_chat_and_character
        observations = []

        def observe_load(*args, **kwargs):
            result = load(*args, **kwargs)
            connection = db.get_connection()
            assert not connection.in_transaction
            observations.append((threading.get_ident(), connection))
            return result

        pool = db.backend.get_pool()
        initial = pool.get_stats()["active_connections"]
        handles_by_thread = {}
        with monkeypatch.context() as patch:
            patch.setattr(character_chat, "load_owned_global_chat_and_character", observe_load)
            for _ in range(6):
                loaded = fixture.client.portal.call(
                    messaging.run_character_chat_adapter, {"action": "load", "conversation_id": conversation_id}, runtime
                )
                assert loaded["history"] == [{"role": "character", "content": "Welcome."}]
                thread, connection = observations.pop()
                assert handles_by_thread.setdefault(thread, connection) is connection
        assert pool.get_stats()["active_connections"] <= initial + len(handles_by_thread)

    for i, account in enumerate(users):
        own, other = conversations[i], conversations[1 - i]

        def get(path, headers=account["headers"]):
            return fixture.client.get("/api/v1/chats/" + path, headers=headers)

        rows = get("")
        assert rows.status_code == 200, rows.text
        listed = {row["id"] for row in rows.json()["chats"]}
        assert own in listed and other not in listed
        assert get(own).json()["id"] == own
        messages = get(own + "/messages")
        assert messages.status_code == 200, messages.text
        assert [row["content"] for row in messages.json()["messages"]] == ["Welcome."]
        assert get(other + "/messages").status_code == 404
    assert {str(h.client_id) for h in handles} == {str(account["id"]) for account in users}
    assert len(handles) == 2


@pytest.mark.asyncio
async def test_workflow_engine_retries_provider_without_an_extra_turn(live_actions, monkeypatch, tmp_path):
    owner = 731
    db, cid = await start_character(live_actions, owner)
    requests = []

    async def fake_chat(request, **kwargs):
        requests.append(request)
        if len(requests) == 1:
            raise ChatProviderError("private fixture transport details")
        return returning("The river is clear.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=fake_chat))
    config = {
        "action": "message",
        "conversation_id": cid,
        "message": "River update?",
        "provider": "local-llm",
        "model": "fixture-chat",
        "temperature": 0,
    }
    wf = WorkflowsDatabase(str(tmp_path / "workflows.db"))
    try:
        wf.create_run(
            run_id="river-run",
            tenant_id="default",
            user_id=str(owner),
            inputs={},
            workflow_id=None,
            definition_version=1,
            definition_snapshot={
                "name": "Chat",
                "version": 1,
                "steps": [
                    {"id": "chat", "type": "character_chat", "retry": 1, "config": config},
                ],
            },
        )
        await WorkflowEngine(wf).start_run("river-run")
        run = wf.get_run("river-run")
        attempts = wf.list_step_attempts(run_id="river-run", step_id="chat")
        assert run.status == "succeeded", run.error
        assert json.loads(run.outputs_json)["response"] == "The river is clear."
        assert len(attempts) == len(requests) == 2
        assert "private fixture" not in str(attempts)
    finally:
        wf.close()
    assert requests[-1]["temp"] == 0
    assert requests[-1]["model"] == "fixture-chat"
    assert requests[-1]["messages"][-1] == {"role": "user", "content": "River update?"}
    loaded = await live_actions({"action": "load", "conversation_id": cid}, {"user_id": str(owner)})
    assert loaded["history"] == [
        {"role": "character", "content": "Welcome."},
        {"role": "user", "content": "River update?"},
        {"role": "character", "content": "The river is clear."},
    ]
    rows = db.get_messages_for_conversation(cid)
    assert rows[-1]["parent_message_id"] == rows[-2]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_reply", [{"error": {"message": "private fixture"}}, {}, returning("  ")])
async def test_provider_error_or_empty_reply_keeps_history(live_actions, monkeypatch, bad_reply):
    db, cid = await start_character(live_actions, 732)

    async def respond(request, **kwargs):
        return bad_reply

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=respond))
    result = await live_actions(
        {"action": "message", "conversation_id": cid, "message": "River update?"}, {"user_id": "732"}
    )
    assert result.get("error") and "private fixture" not in str(result)
    assert db.count_messages_for_conversation(cid) == 1


@pytest.mark.asyncio
async def test_post_character_turn_accepts_committed_cleanup_failure(live_actions, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat.modules import character_chat
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationCommittedCleanupError

    db, cid = await start_character(live_actions, 747)
    publish = db._keyword_publication

    @contextmanager
    def fail_after_commit():
        with publish() as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("sensitive-cleanup-detail")

    warnings = []
    monkeypatch.setattr(db, "_keyword_publication", fail_after_commit)
    monkeypatch.setattr(character_chat.logger, "warning", warnings.append)
    character_chat.post_character_turn(db, cid, "River", "Question.", "Reply.", lambda: False, "747")

    rows = db.get_messages_for_conversation(cid)
    assert [row["content"] for row in rows] == ["Welcome.", "Question.", "Reply."]
    assert rows[-1]["parent_message_id"] == rows[-2]["id"]
    assert warnings == ["Character turn committed but keyword publication cleanup failed"]


@pytest.mark.asyncio
async def test_assistant_write_failure_rolls_back_user_then_retry_saves_one_turn(live_actions, monkeypatch):
    db, cid = await start_character(live_actions, 733)

    async def respond(request, **kwargs):
        return returning("Reply.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=respond))
    from tldw_Server_API.app.core.Character_Chat.modules import character_chat

    post = character_chat.post_message_to_conversation

    def fail_assistant(**kw):
        if not kw["is_user_message"]:
            raise CharactersRAGDBError("fixture write failed")
        return post(**kw)

    config = {"action": "message", "conversation_id": cid, "message": "Question."}
    with monkeypatch.context() as patch:
        patch.setattr(character_chat, "post_message_to_conversation", fail_assistant)
        result = await live_actions(config, {"user_id": "733"})
    assert result == {"error": "failed_to_post_message", "conversation_id": cid, "message_role": "assistant"}
    assert db.count_messages_for_conversation(cid) == 1
    reply = await live_actions(config, {"user_id": "733"})
    assert (reply["response"], reply["text"], reply["conversation_id"]) == ("Reply.", "Reply.", cid)
    assert db.count_messages_for_conversation(cid) == 3


@pytest.mark.asyncio
async def test_cancellation_while_provider_awaits_writes_neither_message(live_actions, monkeypatch):
    db, cid = await start_character(live_actions, 734)
    entered, release = asyncio.Event(), asyncio.Event()

    async def respond(request, **kwargs):
        entered.set()
        await release.wait()
        return returning("Late reply.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=respond))
    cancelled = False
    task = asyncio.create_task(
        live_actions(
            {"action": "message", "conversation_id": cid, "message": "Pending."},
            {"user_id": "734", "is_cancelled": lambda: cancelled},
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=8)
    cancelled = True
    release.set()
    assert await task == {"__status__": "cancelled"}
    assert db.count_messages_for_conversation(cid) == 1


@pytest.mark.asyncio
async def test_multi_user_character_action_requires_the_engine_owner(live_actions, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()
    assert await live_actions({"action": "load", "conversation_id": "no-owner"}, {"inputs": {"user_id": "732"}}) == {
        "error": "missing_user_id"
    }


@pytest.mark.asyncio
async def test_completed_turn_must_fit_both_rows_before_provider_call(live_actions, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import character_limits

    db, cid = await start_character(live_actions, 735)
    monkeypatch.setenv("MAX_MESSAGES_PER_CHAT", "2")
    monkeypatch.setattr(character_limits, "_limits", None)
    calls = []

    async def respond(request, **kwargs):
        calls.append(request)
        return returning("Reply.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=respond))
    result = await live_actions(
        {"action": "message", "conversation_id": cid, "message": "Question."}, {"user_id": "735"}
    )
    assert result.get("error") == "message_limit_exceeded"
    assert calls == []
    assert db.count_messages_for_conversation(cid) == 1


@pytest.mark.asyncio
async def test_task_cancel_during_write_rolls_back_both_messages(live_actions, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat.modules import character_chat

    db, cid = await start_character(live_actions, 736)

    async def respond(request, **kwargs):
        return returning("Reply.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=respond))
    writing, release, finished = threading.Event(), threading.Event(), threading.Event()
    post_message = character_chat.post_message_to_conversation
    post_turn = character_chat.post_character_turn

    def pause_assistant(**kwargs):
        saved = post_message(**kwargs)
        if not kwargs["is_user_message"]:
            writing.set()
            assert release.wait(10)
        return saved

    def await_transaction_exit(*args):
        try:
            return post_turn(*args)
        finally:
            finished.set()

    monkeypatch.setattr(character_chat, "post_message_to_conversation", pause_assistant)
    monkeypatch.setattr(character_chat, "post_character_turn", await_transaction_exit)
    task = asyncio.create_task(
        live_actions({"action": "message", "conversation_id": cid, "message": "Question."}, {"user_id": "736"})
    )
    try:
        assert await asyncio.to_thread(writing.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 10)
    assert db.count_messages_for_conversation(cid) == 1


@pytest.mark.asyncio
async def test_workflow_source_and_owner_are_recorded_separately(live_actions):
    db, cid = await start_character(live_actions, 737)
    row = db.get_conversation_by_id(cid)
    assert (row["source"], row["client_id"]) == ("workflow", "737")


@pytest.mark.parametrize(
    "response",
    [
        {"content": [{"type": "text", "text": "First."}, {"type": "text", "text": "Second."}]},
        returning([{"type": "text", "text": "First."}, {"type": "text", "text": "Second."}]),
    ],
)
def test_workflow_collects_visible_character_text_blocks(response):
    assert messaging._extract_character_chat_response_text(response) == "First.\nSecond."


@pytest.mark.asyncio
async def test_concurrent_quota_use_during_generation_keeps_existing_writes(live_actions, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import character_limits

    db, cid = await start_character(live_actions, 738)
    monkeypatch.setenv("MAX_MESSAGES_PER_CHAT", "3")
    monkeypatch.setattr(character_limits, "_limits", None)

    async def reply(request, **kwargs):
        db.add_message({"conversation_id": cid, "sender": "User", "content": "An independent post."})
        return returning("Late reply.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=reply))
    result = await live_actions(
        {"action": "message", "conversation_id": cid, "message": "A new question."}, {"user_id": "738"}
    )
    assert result["error"] == "message_limit_exceeded"
    assert [m["content"] for m in db.get_messages_for_conversation(cid)] == ["Welcome.", "An independent post."]


@pytest.mark.asyncio
async def test_detached_read_and_write_operations_release_before_waiting_on_provider(live_actions, monkeypatch):
    from functools import wraps

    from tldw_Server_API.app.core.Character_Chat.modules import character_chat
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, current_connection_state

    db, cid = await start_character(live_actions, 739)
    outstanding = set()
    releases = []
    marker = object()

    def release(connection):
        outstanding.remove(connection)
        releases.append(connection)

    backend = SimpleNamespace(get_pool=lambda: SimpleNamespace(return_connection=release))

    def capture(fn):
        @wraps(fn)
        def observed(*args, **kwargs):
            state = current_connection_state(marker)
            assert state is not None
            if state.conn is None:
                state.conn = object()
                state.backend_ref = backend
                outstanding.add(state.conn)
            return fn(*args, **kwargs)

        return observed

    monkeypatch.setattr(character_chat, "load_chat_and_character", capture(character_chat.load_chat_and_character))
    monkeypatch.setattr(db, "count_messages_for_conversation", capture(db.count_messages_for_conversation))
    monkeypatch.setattr(character_chat, "post_character_turn", capture(character_chat.post_character_turn))

    async def reply(request, **kwargs):
        assert len(releases) == 2
        assert not outstanding
        return returning("Clean water.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=reply))
    gate = asyncio.Event()

    async def detached():
        await gate.wait()
        return await live_actions(
            {"action": "message", "conversation_id": cid, "message": "Any news?"}, {"user_id": "739"}
        )

    with chacha_operation(independent=True):
        pending = asyncio.create_task(detached())
    gate.set()
    assert (await pending)["response"] == "Clean water."
    assert not outstanding
    assert len(releases) == len(set(releases)) == 3


def test_successful_reply_can_have_a_null_error_field():
    response = {"error": None, **returning("The water is clear.")}
    assert messaging._extract_character_chat_response_text(response) == "The water is clear."


@pytest.mark.asyncio
async def test_workflow_reports_safe_provider_http_error(live_actions, monkeypatch):
    from fastapi import HTTPException

    db, cid = await start_character(live_actions, 740)

    async def unavailable(request, **kwargs):
        raise HTTPException(503, "private upstream fixture")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=unavailable))
    result = await live_actions(
        {"action": "message", "conversation_id": cid, "message": "Question."}, {"user_id": "740"}
    )
    assert result == {"error": "character_provider_failed", "conversation_id": cid}
    assert db.count_messages_for_conversation(cid) == 1


@pytest.mark.parametrize(
    ("stored_owner", "scope", "accepted"),
    [
        (" 741 ", None, True),
        ("741", "global", True),
        ("742", "global", False),
        ("workflow_engine", "global", False),
        ("741", "workspace", False),
    ],
)
@pytest.mark.parametrize("postgres", [False, True])
def test_owned_global_conversation_contract(stored_owner, scope, accepted, postgres):
    from unittest.mock import MagicMock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationStore

    ctx = MagicMock(backend_type=BackendType.POSTGRESQL if postgres else BackendType.SQLITE)
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = {"client_id": stored_owner, "scope_type": scope}
    visible = ConversationStore(ctx).lock_owned_global_conversation("record", "741", conn=conn)
    assert visible is accepted
    query, params = conn.execute.call_args.args
    assert params == ("record",)
    assert "deleted" in query and ("FOR UPDATE" in query) == postgres


@pytest.mark.asyncio
async def test_workflow_revalidates_conversation_after_provider_wait(live_actions, monkeypatch):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.Character_Chat.modules import character_chat

    db, cid = await start_character(live_actions, 742)
    db.workspace_store.upsert_workspace("fixture", "Fixture")

    async def moved_while_generating(request, **kwargs):
        with db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET scope_type = 'workspace', workspace_id = 'fixture' WHERE id = ?", (cid,)
            )
        return returning("Scoped reply.")

    route_gateway_adapters(
        monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=moved_while_generating)
    )
    config = {"action": "message", "conversation_id": cid, "message": "Question."}
    owner = {"user_id": "742"}
    result = await live_actions(config, owner)
    assert result == {"error": "conversation_not_found", "conversation_id": cid}
    assert db.count_messages_for_conversation(cid) == 1
    load_character = Mock(spec=character_chat.load_character_and_image)
    monkeypatch.setattr(character_chat, "load_character_and_image", load_character)
    again = await live_actions({"action": "load", "conversation_id": cid}, owner)
    load_character.assert_not_called()
    assert again == result
    assert await live_actions(config, owner) == result
    load_character.assert_not_called()


@pytest.mark.asyncio
async def test_owned_legacy_global_chat_loads_and_publishes(live_actions, monkeypatch):
    db, cid = await start_character(live_actions, 743)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE conversations SET client_id = ?, source = ? WHERE id = ?", (" 743 ", "import", cid)
        )
    owner = {"user_id": "743"}
    loaded = await live_actions({"action": "load", "conversation_id": cid}, owner)
    assert loaded["history"] == [{"role": "character", "content": "Welcome."}]

    async def reply(request, **kwargs):
        return returning("Here.")

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=reply))
    result = await live_actions({"action": "message", "conversation_id": cid, "message": "Where?"}, owner)
    assert result["response"] == "Here."
    assert [m["content"] for m in db.get_messages_for_conversation(cid)] == ["Welcome.", "Where?", "Here."]


@pytest.mark.parametrize(
    "driver_error",
    [
        sqlite3.OperationalError("database is locked: sensitive-query-detail"),
        BackendDatabaseError("pg lock timeout: sensitive-pg-detail"),
    ],
)
def test_lock_owned_global_conversation_wraps_driver_errors(driver_error):
    from unittest.mock import MagicMock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationStore

    ctx = MagicMock(backend_type=BackendType.SQLITE)
    conn = MagicMock()
    conn.execute.side_effect = driver_error
    with pytest.raises(CharactersRAGDBError) as exc_info:
        ConversationStore(ctx).lock_owned_global_conversation("record", "744", conn=conn)
    assert "sensitive" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: sqlite3.OperationalError("database is locked: sensitive-sqlite-detail"),
        lambda: CharactersRAGDBError("raw chacha detail"),
        lambda: BackendDatabaseError("pg lock error: sensitive-pg-detail"),
    ],
)
async def test_character_chat_adapter_bounds_db_errors(live_actions, monkeypatch, error_factory):
    db, cid = await start_character(live_actions, 745)

    def fail_lock(*args, **kwargs):
        raise error_factory()

    monkeypatch.setattr(db.conversation_store, "lock_owned_global_conversation", fail_lock)
    owner = {"user_id": "745"}
    loaded = await live_actions({"action": "load", "conversation_id": cid}, owner)
    assert loaded == {"error": "character_chat_error"}
    messaged = await live_actions({"action": "message", "conversation_id": cid, "message": "Hello."}, owner)
    assert messaged == {"error": "character_chat_error"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: sqlite3.OperationalError("database is locked: sensitive-write-detail"),
        lambda: BackendDatabaseError("pg deadlock: sensitive-write-detail"),
    ],
)
async def test_post_character_turn_wraps_db_driver_errors(live_actions, monkeypatch, error_factory):
    from tldw_Server_API.app.core.Character_Chat.modules.character_chat import (
        CharacterTurnWriteError,
        post_character_turn,
    )

    db, cid = await start_character(live_actions, 746)

    def fail_transaction(*args, **kwargs):
        raise error_factory()

    monkeypatch.setattr(db, "transaction", fail_transaction)
    with pytest.raises(CharacterTurnWriteError) as exc_info:
        post_character_turn(db, cid, "River", "Question.", "Reply.", lambda: False, "746")
    assert exc_info.value.role == "user"
    assert "sensitive" not in str(exc_info.value)
