"""Passive Research Chat tool history across complete message graphs."""

import pytest


def call(key="one"):
    return {
        "id": key,
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'},
    }


def row(mid, sender, tools=None, parent=None, deleted=False):
    message = {"id": mid, "parent_message_id": parent, "sender": sender, "deleted": deleted}
    if tools is not None:
        message["tools"] = tools
    return message


def test_preserves_ordered_completed_calls_and_separate_results():
    from tldw_Server_API.app.core.Sync_Contracts.research_chat_tools import validate_tools

    assistant = row("a", "assistant", {"calls": [call(), call("two")]})
    first = row("r1", "tool", {"tool_call_id": "one", "tool_name": "calculator"}, "a")
    second = row("r2", "tool", {"tool_call_id": "two"}, "r1")
    # Parent/child IDs can sort in either order at the same timestamp.
    validate_tools([first, second, assistant])
    validate_tools([assistant, first, {**second, "parent_message_id": None}])
    validate_tools([row("r", "tool", deleted=True)])
    for wrong in (
        [assistant, first],
        [assistant, first, first, second],
        [assistant, first, {**second, "tools": {"tool_call_id": "wrong"}}],
        [assistant, {**first, "tools": {"tool_call_id": "one", "tool_name": "other"}}, second],
        [assistant, first, {**second, "parent_message_id": "elsewhere"}, row("elsewhere", "user")],
        [assistant, first, {**second, "deleted": True}],
        [assistant, first, {**second, "sender": "user"}],
        [first],
        [row("r", "tool")],
        [row("r", "function")],
    ):
        with pytest.raises(ValueError):
            validate_tools(wrong)


def test_standalone_result_cannot_bind_to_ambiguous_call_id():
    from tldw_Server_API.app.core.Sync_Contracts.research_chat_tools import validate_tools

    inline = row("inline", "assistant", {"calls": [call()], "results": {"one": "4"}})
    separate = row("separate", "assistant", {"calls": [call()]})
    reply = row("reply", "tool", {"tool_call_id": "one"})
    validate_tools([separate, reply])
    for messages in ([inline, separate, reply], [separate, reply, inline]):
        with pytest.raises(ValueError):
            validate_tools(messages)


@pytest.mark.parametrize(
    "patch",
    [
        {"calls": [call(), call()]},
        {"calls": []},
        {"calls": [{**call(), "reasoning_content": "private"}]},
        {"calls": [{**call(), "type": "execution"}]},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": '{"a":1,"a":2}'}}]},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": '{"a":1e400}'}}]},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": "[]"}}]},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": "{"}}]},
        {"calls": [{**call(), "id": ""}]},
        {"failed": ["other"]},
        {"failed": ["one", "one"]},
        {"results": {"other": "4"}},
        {"results": {"one": float("nan")}},
        {"results": {"one": "\x00"}},
        {"results": {"one": "é" * 524289}},
        {"calls": [{**call(), "function": {"name": "calc", "arguments": '{"v":' + "[" * 35 + "]" * 35 + "}"}}]},
        {"active": True},
        {"tool_call_id": "one"},
        {"content_placeholder_reason": "empty_tool_result"},
    ],
)
def test_only_bounded_completed_assistant_records_are_admitted(patch):
    from tldw_Server_API.app.core.Sync_Contracts.research_chat_tools import validate_tools

    settled = {"calls": [call()], "results": {"one": {"answer": 4}}}
    valid = row("a", "assistant", settled)
    validate_tools([valid])
    for invalid in (
        {**valid, "tools": {**settled, **patch}},
        {**valid, "tools": None},
        {**valid, "sender": "user"},
        {**valid, "deleted": True},
    ):
        with pytest.raises(ValueError):
            validate_tools([invalid])


def test_native_metadata_round_trips_inline_results_without_consuming_other_keys():
    from tldw_Server_API.app.core.Sync_Contracts.research_chat_tools import capture_tools, restore_tools, validate_tools

    results = {"one": {"answer": 4}, "two": "unavailable"}
    calls = [call(), call("two")]
    other = {"citations": [{"id": "source"}]}
    extra = {**other, "tool_results": results, "research_failed_tool_ids": ["two"]}
    source = dict(extra)
    tools = capture_tools(calls, extra)
    assert tools == {"calls": calls, "results": results, "failed": ["two"]}
    assert extra == other
    validate_tools([row("a", "assistant", tools)])
    assert restore_tools(tools, extra) == calls
    assert extra == source


def test_native_linked_results_and_placeholders_restore_exactly():
    from tldw_Server_API.app.core.Sync_Contracts.research_chat_tools import capture_tools, restore_tools, validate_tools

    messages = []
    for mid, sender, calls, extra in (
        ("a", "assistant", [call()], {"content_placeholder_reason": "tool_calls"}),
        (
            "r",
            "tool",
            None,
            {"tool_call_id": "one", "tool_name": "calculator", "content_placeholder_reason": "empty_tool_result"},
        ),
    ):
        native = dict(extra)
        tools = capture_tools(calls, extra)
        assert not extra
        messages.append(row(mid, sender, tools))
        assert restore_tools(tools, extra) == calls
        assert extra == native
    validate_tools(messages)
    other = {"content_placeholder_reason": "image_attachment"}
    assert capture_tools(None, other) is None
    assert restore_tools(None, other) is None
    assert other == {"content_placeholder_reason": "image_attachment"}


def test_native_result_edits_and_rejections_keep_the_same_message(tmp_path):
    from uuid import uuid4

    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE, _record, _uid

    db = CharactersRAGDB(tmp_path / "native.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        (parent,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
        chat.selection(db, *DEVICE, enable_epoch=epoch)
        chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
        record = _record(parent["id"])
        record["v"] = 2
        message = record["messages"][1]
        message["tools"] = {"calls": [call()]}
        target = (db, *DEVICE, epoch, _uid(record["id"]))
        with pytest.raises(ValueError):
            chat.put(*target, str(uuid4()), None, record, details=True)
        assert db.get_conversation_by_id(record["id"]) is None
        message["tools"]["results"] = {"one": "4"}
        receipt = chat.put(*target, str(uuid4()), None, record, details=True)
        mid = message["id"]
        saved = db.get_message_metadata(mid)
        assert saved["tool_calls"] == [call()]
        assert saved["extra"]["tool_results"] == {"one": "4"}
        assert db.set_message_metadata_extra(mid, {"tool_results": {"one": {"value": 4}}})
        (item,) = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
        assert item["head"] != receipt["head"]
        second = item["record"]["messages"][1]
        assert second["id"] == mid
        assert second["tools"] == {"calls": [call()], "results": {"one": {"value": 4}}}
        del second["tools"]
        item["record"]["v"] = 1
        chat.put(*target, str(uuid4()), item["head"], item["record"], details=True)
        saved = db.get_message_metadata(mid) or {}
        assert not saved.get("tool_calls")
        assert "tool_results" not in (saved.get("extra") or {})
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_normal_chat_writer_exports_only_after_its_separate_result_is_saved(tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.chat import _save_message_turn_to_db
    from tldw_Server_API.app.core.Chat.persistence_service import build_assistant_message_payload
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE

    db = CharactersRAGDB(tmp_path / "separate.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        parents.scan(db, *DEVICE, epoch, None, 10)
        chat.selection(db, *DEVICE, enable_epoch=epoch)
        chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
        cid = db.add_conversation({"scope_type": "workspace", "workspace_id": "real", "title": "Saved calls"})
        assistant = build_assistant_message_payload(
            character_card_for_context=None,
            assistant_parent_message_id=None,
            content=None,
            tool_calls=[call()],
            function_call=None,
            generation_metadata={"generation_status": "complete"},
        )
        mid = await _save_message_turn_to_db(db, cid, assistant, use_transaction=True)
        assert mid and db.get_message_metadata(mid)["extra"]["sender_name"] == "Assistant"
        assert chat.scan(db, *DEVICE, epoch, None, 10, details=True)["held"] == 1
        reply = {"role": "tool", "tool_call_id": "one", "name": "calculator", "content": "4"}
        rid = await _save_message_turn_to_db(db, cid, reply, use_transaction=True)
        assert rid
        (item,) = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
        messages = {m["id"]: m for m in item["record"]["messages"]}
        assert messages[mid]["tools"] == {"calls": [call()], "content_placeholder_reason": "tool_calls"}
        assert messages[rid]["tools"] == {"tool_call_id": "one", "tool_name": "calculator"}
        assert messages[rid]["content"] == "4"
    finally:
        db.close_all_connections()
