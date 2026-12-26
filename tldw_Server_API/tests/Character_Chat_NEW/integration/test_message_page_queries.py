"""Query budgets and response contracts for owner-authorized message pages."""

from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _collect_pinned_message_ids
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookContent, ChatbookManifest, ChatbookVersion
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService

pytestmark = pytest.mark.integration

TOOLS = [{"id": "lookup", "function": {"name": "search", "arguments": "{}"}, "type": "function"}]
DOCUMENT = {"id": "document", "page_number": 4, "excerpt": "A passage", "score": 0.7}
EXTRA = {
    "pinned": True,
    "tool_results": {"lookup": "found"},
    "rag_context": {
        "retrieved_documents": [DOCUMENT],
        "citations": [{"id": "reference"}],
        "settings_snapshot": {"top_k": 4},
        "search_query": "subject",
        "generated_answer": {"id": "answer"},
    },
}


@pytest.fixture
def page(test_client, character_db, monkeypatch):
    """Trace the database facade across worker threads for a real owned chat."""
    db = character_db
    char = db.add_character_card(
        {
            "name": "Iris",
            "image": b"portrait",
            "description": "Meet {{char}}",
            "system_prompt": "Hello {{user}}",
            "personality": "Kind",
            "scenario": "Garden",
            "extensions": {"tldw": {"prompt_preset": "st_default"}},
            "message_example": "Example from {{char}}",
            "post_history_instructions": "Remember {{user}}",
        }
    )
    cid = db.add_conversation({"title": "Messages", "character_id": char})
    mid = db.add_message({"conversation_id": cid, "sender": "Iris", "content": "{{char}} greets {{user}}"})
    db.add_message_metadata(mid, TOOLS, EXTRA)
    db.add_message({"conversation_id": cid, "sender": "assistant", "content": '[tool_calls]: [{"id":"inline"}]'})
    for idx in range(18):
        db.add_message({"conversation_id": cid, "sender": "user", "content": f"Text {idx}"})

    queries = []
    execute = db.execute_query

    def trace(query, *args, **kwargs):
        queries.append(" ".join(query.lower().split()))
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", trace)
    return cid, mid, queries


def _assert_character_projection(queries, *, context=False):
    cards = [sql for sql in queries if " from character_cards " in sql]
    assert len(cards) == 1
    projection = cards[0].split(" from ")[0]
    assert "image" not in projection and "*" not in projection
    assert ("system_prompt" in projection) == context


@pytest.mark.parametrize("context, completion", [(False, False), (True, False), (False, True), (True, True)])
def test_message_listing_reads_one_metadata_batch(test_client, auth_headers, page, context, completion):
    cid, mid, queries = page
    response = test_client.get(
        f"/api/v1/chats/{cid}/messages",
        headers=auth_headers,
        params={
            "include_character_context": context,
            "format_for_completions": completion,
            "include_tool_calls": True,
            "include_metadata": True,
            "include_message_ids": True,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pagination"]["total"] == 20
    messages = body["messages"]
    if completion:
        if context:
            system = messages.pop(0)
            assert system["role"] == "system"
            assert all(text in system["content"] for text in ("Example from Iris", "Remember User", "Garden"))
        assert messages[0] == {
            "role": "assistant",
            "content": "Iris greets User",
            "message_id": mid,
            "tool_calls": TOOLS,
        }
        assert messages[1] == {"role": "tool", "tool_call_id": "lookup", "name": "search", "content": "found"}
        assert messages[2]["tool_calls"] == [{"id": "inline"}]
        assert messages[3] == {"role": "tool", "tool_call_id": "inline", "content": ""}
        assert body["metadata_extra"] == {mid: EXTRA}
    else:
        if context:
            assert body["character_context"] == {
                "name": "Iris",
                "description": "Meet Iris",
                "personality": "Kind",
                "system_prompt": "Hello User",
            }
        else:
            assert "character_context" not in body
        assert messages[0]["sender"] == "Iris"
        assert messages[0]["content"] == "Iris greets User"
        assert messages[0]["metadata_extra"] == EXTRA
        assert messages[0]["tool_calls"] == TOOLS
        assert messages[1]["metadata_extra"] is None
    assert sum(" from message_metadata " in sql for sql in queries) == 1
    _assert_character_projection(queries, context=context)
    queries.clear()
    plain = test_client.get(f"/api/v1/chats/{cid}/messages", headers=auth_headers, params={"offset": 1, "limit": 1})
    assert plain.status_code == 200
    assert plain.json()["messages"][0]["content"] == '[tool_calls]: [{"id":"inline"}]'
    assert not any(" from message_metadata " in sql for sql in queries)


def test_image_options_and_tools_share_a_page_read(test_client, auth_headers, character_db, page):
    cid, _, queries = page
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    for detail in ("high", "low"):
        mid = character_db.add_message(
            {"conversation_id": cid, "sender": "user", "content": "Picture", "images": [(png, "image/png")]}
        )
        character_db.add_message_metadata(mid, None, {"image_details": [detail]})
    queries.clear()
    response = test_client.get(
        f"/api/v1/chats/{cid}/messages", headers=auth_headers, params={"format_for_completions": True}
    )
    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    assert [m["content"][1]["image_url"]["detail"] for m in messages[-2:]] == ["high", "low"]
    assert messages[0]["tool_calls"] == TOOLS
    assert sum(" from message_metadata " in sql for sql in queries) == 1


def test_text_send_edit_get_and_search(test_client, auth_headers, page):
    cid, mid, queries = page
    url = f"/api/v1/chats/{cid}/messages"
    sent = test_client.post(url, headers=auth_headers, json={"role": "user", "content": "Hello {{char}}"})
    assert sent.status_code == 201, sent.text
    assert sent.json()["content"] == "Hello Iris"
    _assert_character_projection(queries)
    queries.clear()
    message_url = f"/api/v1/messages/{mid}"
    edited = test_client.put(
        message_url,
        headers=auth_headers,
        params={"expected_version": 1},
        json={"content": "Changed by {{char}}", "pinned": False},
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["content"] == "Changed by Iris"
    assert edited.json()["metadata_extra"] == {**EXTRA, "pinned": False}
    _assert_character_projection(queries)
    assert sum(sql.startswith("select * from conversations where id") for sql in queries) == 1
    item = test_client.get(
        message_url, headers=auth_headers, params={"include_tool_calls": True, "include_metadata": True}
    )
    assert item.json()["content"] == "Changed by {{char}}"
    assert item.json()["tool_calls"] == TOOLS
    assert item.json()["metadata_extra"]["pinned"] is False
    queries.clear()
    matches = test_client.get(f"{url}/search", headers=auth_headers, params={"query": "Changed"})
    assert matches.status_code == 200, matches.text
    assert [(m["sender"], m["content"]) for m in matches.json()["messages"]] == [("Iris", "Changed by Iris")]
    _assert_character_projection(queries)


def test_export_and_summary_pin_metadata(test_client, auth_headers, character_db, page):
    cid, mid, queries = page
    response = test_client.get(f"/api/v1/chats/{cid}/export", headers=auth_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["message_metadata_extra"] == {mid: EXTRA}
    assert body["messages"][0]["tool_calls"] == TOOLS
    assert body["messages"][1]["tool_calls"] == [{"id": "inline"}]
    assert sum(" from message_metadata " in sql for sql in queries) == 1
    queries.clear()
    pins = _collect_pinned_message_ids(character_db, {"pinnedMessageIds": [" legacy "]}, body["messages"])
    assert pins == {mid, "legacy"}
    assert sum(" from message_metadata " in sql for sql in queries) == 1


def test_chatbook_batches_metadata_per_export_page(character_db, page, tmp_path, monkeypatch):
    cid, mid, queries = page
    service = ChatbookService(user_id="1", db=character_db)
    monkeypatch.setattr(service, "_get_conversation_export_page_size", lambda: 7)
    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="Paged", description="Citations")
    content = ChatbookContent()
    service._collect_conversations([cid], tmp_path, manifest, content)
    messages = content.conversations[cid]["messages"]
    assert len(messages) == 20
    assert messages[0]["id"] == mid
    assert messages[0]["tool_calls"] == TOOLS
    assert messages[0]["citations"] == [DOCUMENT]
    assert messages[0]["formal_citations"] == [{"id": "reference"}]
    assert messages[0]["rag_settings"] == {"top_k": 4}
    assert messages[0]["rag_generated_answer"] == {"id": "answer"}
    assert messages[0]["rag_search_query"] == "subject"
    assert messages[1]["citations"] == []
    assert sum(" from message_metadata " in sql for sql in queries) <= 3


def test_optional_and_required_metadata_errors(test_client, auth_headers, character_db, page):
    """Bad optional metadata leaves good tools intact, bad image options still fail closed."""
    cid, _, queries = page
    mid = character_db.add_message({"conversation_id": cid, "sender": "user", "content": "Legacy"})
    character_db.add_message_metadata(mid, None, {"old": True})
    with character_db.transaction() as conn:
        conn.execute("UPDATE message_metadata SET extra_json = ? WHERE message_id = ?", ("{invalid", mid))
    url = f"/api/v1/chats/{cid}/messages"
    response = test_client.get(url, headers=auth_headers, params={"format_for_completions": True})
    assert response.status_code == 200, response.text
    assert response.json()["messages"][0]["tool_calls"] == TOOLS
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    character_db.append_message_image(mid, png, "image/png")
    response = test_client.get(url, headers=auth_headers, params={"format_for_completions": True})
    assert response.status_code == 503


@pytest.mark.parametrize("broken", ["tools", "extra"])
def test_optional_metadata_keeps_the_other_column(test_client, auth_headers, character_db, page, broken):
    """A corrupt optional field must not hide independent pins or tool calls."""
    cid, mid, queries = page
    with character_db.transaction() as conn:
        if broken == "tools":
            conn.execute("UPDATE message_metadata SET tool_calls_json = ? WHERE message_id = ?", ("{bad", mid))
        else:
            conn.execute("UPDATE message_metadata SET extra_json = ? WHERE message_id = ?", ("{bad", mid))
    response = test_client.get(
        f"/api/v1/chats/{cid}/messages",
        headers=auth_headers,
        params={"include_tool_calls": True, "include_metadata": True},
    )
    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    assert sum(" from message_metadata " in sql for sql in queries) == 1
    if broken == "tools":
        assert messages[0]["metadata_extra"] == EXTRA
        assert _collect_pinned_message_ids(character_db, {}, messages) == {mid}
    else:
        assert messages[0]["tool_calls"] == TOOLS
