"""Exercise MCP chat search and retrieval through both native ChaCha backends."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.chats_module import ChatsModule

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def chats(request, tmp_path, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "pages.db"), client_id="1", backend=backend)
    # Repeated tool calls borrow this fixture's pool. Each worker returns only its checkout.
    request.addfinalizer(db.close_all_connections)
    monkeypatch.setattr(db, "close_all_connections", db.close_connection)
    module = ChatsModule(ModuleConfig(name="chats"))
    module._open_db = lambda context: db
    characters = [db.add_character_card({"name": name}) for name in ("One", "Two")]
    for cid, character in zip(("a", "b"), characters, strict=True):
        db.add_conversation({"id": cid, "character_id": character, "title": "Lantern"})
    return module, db, characters


def context(**ids):
    return SimpleNamespace(client_id="1", metadata={"persona_scope": {"explicit_ids": ids}})


async def test_filtered_search_pages_beyond_unrelated_prefix(chats):
    module, db, characters = chats
    for index, (conversation, sender) in enumerate([("a", "Author"), ("a", "Author"), ("a", "Other"), ("b", "Author")]):
        db.add_message({"id": f"m{3 - index}", "conversation_id": conversation, "sender": sender, "content": "Lantern"})

    args = {"query": "Lantern", "by": "message", "character_id": characters[0], "limit": 1, "sender": "aUtHoR"}
    first = await module.execute_tool("chats.search", args, context())
    assert [row["id"] for row in first["results"]] == ["m2"]
    assert first["results"][0]["character_id"] == characters[0]
    assert (first["has_more"], first["next_offset"]) == (True, 1)
    second = await module.execute_tool("chats.search", dict(args, offset=1), context())
    assert [row["id"] for row in second["results"]] == ["m3"]
    assert (second["has_more"], second["next_offset"]) == (False, None)

    by_character = await module.execute_tool(
        "chats.search", {"query": "Lantern", "by": "message", "character_id": characters[0]}, context()
    )
    assert [row["conversation_id"] for row in by_character["results"]] == ["a", "a", "a"]
    scoped = context(character_id=list(map(str, characters)), conversation_id=["a"])
    args.pop("character_id")
    result = await module.execute_tool("chats.search", args, scoped)
    assert [row["id"] for row in result["results"]] == ["m2"]
    denied = await module.execute_tool("chats.search", dict(args, conversation_ids_filter=["b"]), scoped)
    assert (denied["results"], denied["has_more"], denied["next_offset"]) == ([], False, None)


async def test_explicit_empty_sender_is_a_filter_before_paging(chats):
    module, db, _ = chats
    for mid, sender in (("anonymous", ""), ("named", "User")):
        db.add_message({"id": mid, "conversation_id": "a", "sender": sender, "content": "Lantern"})

    options = {"query": "Lantern", "by": "message", "limit": 1}
    unfiltered = await module.execute_tool("chats.search", options, context())
    assert unfiltered["has_more"]
    filtered = await module.execute_tool("chats.search", dict(options, sender=""), context())
    assert [row["id"] for row in filtered["results"]] == ["anonymous"]
    assert (filtered["has_more"], filtered["next_offset"]) == (False, None)


async def test_title_and_message_lookahead_and_scope(chats):
    module, db, characters = chats
    for cid in ("a", "b"):
        db.add_message({"id": f"m-{cid}", "conversation_id": cid, "sender": "User", "content": "Lantern"})
    options = {"query": "Lantern", "limit": 1, "conversation_ids_filter": ["a"]}
    for by, expected_id in (("title", "a"), ("message", "m-a")):
        result = await module.execute_tool("chats.search", dict(options, by=by), context())
        assert [row["id"] for row in result["results"]] == [expected_id]
        assert (result["has_more"], result["next_offset"]) == (False, None)

    first = await module.execute_tool("chats.search", options, context())
    second = await module.execute_tool("chats.search", dict(options, offset=1), context())
    assert (first["results"][0]["id"], first["next_offset"]) == ("a", 1)
    assert (second["results"][0]["id"], second["next_offset"]) == ("m-a", None)
    denied = await module.execute_tool("chats.search", options, context(character_id=[str(characters[1])]))
    assert (denied["results"], denied["next_offset"]) == ([], None)


async def test_disjoint_client_and_persona_requests_terminate(chats):
    module, db, _ = chats
    db.add_message({"conversation_id": "a", "sender": "User", "content": "Lantern"})
    other_client = SimpleNamespace(client_id="2", metadata={})
    different_owner = SimpleNamespace(user_id="2", client_id="1", metadata={})
    for ctx in (other_client, different_owner, context(character_id=[]), context(conversation_id=[])):
        result = await module.execute_tool("chats.search", {"query": "Lantern", "limit": 1}, ctx)
        assert (result["results"], result["has_more"], result["next_offset"]) == ([], False, None)
    for ctx in (other_client, different_owner):
        with pytest.raises(ValueError, match="Conversation not found"):
            await module.execute_tool("chats.get", {"conversation_id": "a"}, ctx)
    owner = SimpleNamespace(user_id="1", client_id="desktop", metadata={})
    result = await module.execute_tool("chats.get", {"conversation_id": "a"}, owner)
    assert result["content"] == "Lantern"


async def test_long_window_and_explicit_full_continuation(chats, monkeypatch):
    module, db, _ = chats
    with db.transaction() as conn:
        for index in range(1005):
            db.message_store.add_message(
                {"id": f"m{index:04d}", "conversation_id": "a", "sender": "User", "content": str(index)}, conn=conn
            )
    window = {"mode": "chunk_with_siblings", "loc": {"message_id": "m1003"}}
    result = await module.execute_tool("chats.get", {"conversation_id": "a", "retrieval": window}, context())
    assert result["meta"]["loc"] == {"conversation_id": "a", "message_index": 1003, "message_id": "m1003"}
    assert [row["content"] for row in result["attachments"]] == [str(i) for i in range(998, 1005)]

    limited = dict(window, max_tokens=3, chars_per_token=4)
    result = await module.execute_tool("chats.get", {"conversation_id": "a", "retrieval": limited}, context())
    assert [row["content"] for row in result["attachments"]] == ["1002", "1003", "1004"]

    image_ids: list[str] = []
    load = db.message_store.get_message_images_map

    def record(ids):
        image_ids.extend(ids)
        return load(ids)

    monkeypatch.setattr(db.message_store, "get_message_images_map", record)
    first = await module.execute_tool("chats.get", {"conversation_id": "a", "retrieval": {"mode": "full"}}, context())
    assert (first["has_more"], first["next_offset"]) == (True, 1000)
    assert image_ids == [row["id"] for row in first["attachments"]]
    page = {"mode": "full", "offset": first["next_offset"]}
    last = await module.execute_tool("chats.get", {"conversation_id": "a", "retrieval": page}, context())
    assert (last["has_more"], last["next_offset"]) == (False, None)
    assert [row["content"] for row in first["attachments"] + last["attachments"]] == [str(i) for i in range(1005)]
    exact = await module.execute_tool(
        "chats.get", {"conversation_id": "a", "retrieval": dict(page, offset=5)}, context()
    )
    assert len(exact["attachments"]) == 1000
    assert (exact["has_more"], exact["next_offset"]) == (False, None)


async def test_reject_missing_or_foreign_anchor_and_preserve_scope(chats):
    module, db, _ = chats
    for cid in ("a", "b"):
        db.add_message({"id": f"m-{cid}", "conversation_id": cid, "sender": "User", "content": "Anchor"})
    with pytest.raises(ValueError, match="message_id is required"):
        await module.execute_tool(
            "chats.get", {"conversation_id": "a", "retrieval": {"mode": "chunk_with_siblings"}}, context()
        )
    for anchor in ("missing", "m-b"):
        retrieval = {"mode": "chunk_with_siblings", "loc": {"message_id": anchor}}
        with pytest.raises(ValueError, match="Message not found in conversation"):
            await module.execute_tool("chats.get", {"conversation_id": "a", "retrieval": retrieval}, context())
    with pytest.raises(PermissionError):
        await module.execute_tool("chats.get", {"conversation_id": "b"}, context(conversation_id=["a"]))


async def test_snippet_uses_only_first_text_and_no_images(chats, monkeypatch):
    module, db, _ = chats
    db.add_message({"conversation_id": "a", "sender": "User", "image_data": b"image", "image_mime_type": "image/png"})
    db.add_message({"conversation_id": "a", "sender": "User", "content": "a" * 100})
    db.add_message({"conversation_id": "a", "sender": "User", "content": "later"})
    queries = []
    execute = db.ctx.execute_query

    def record(sql, *args, **kwargs):
        queries.append(" ".join(sql.lower().split()))
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db.ctx, "execute_query", record)
    request = {"conversation_id": "a", "retrieval": {"mode": "snippet", "snippet_length": 50}}
    response = await module.execute_tool("chats.get", request, context())
    assert response["content"] == "a" * 50
    assert response["attachments"] is None
    reads = [q for q in queries if "from messages " in q]
    assert len(reads) == 1 and "limit 1" in reads[0]
    assert not any("image_data" in q or "message_images" in q or "m.*" in q for q in queries)


async def test_snippet_skips_blank_turns_and_leading_whitespace(chats):
    module, db, _ = chats
    db.add_message({"conversation_id": "a", "sender": "User", "content": " \r\n\t\u00a0"})
    args = {"conversation_id": "a", "retrieval": {"mode": "snippet", "snippet_length": 50}}
    fallback = await module.execute_tool("chats.get", args, context())
    assert fallback["content"] == "Lantern"
    db.add_message({"conversation_id": "a", "sender": "User", "content": " " * 60 + "Actual text"})
    result = await module.execute_tool("chats.get", args, context())
    assert result["content"] == "Actual text"
