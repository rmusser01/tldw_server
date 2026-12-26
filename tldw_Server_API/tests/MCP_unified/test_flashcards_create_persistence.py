"""Native MCP flashcard creation and tag reads across independently opened handles."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import flashcards
from tldw_Server_API.app.core.DB_Management.chacha.flashcard_store import FlashcardStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import FlashcardsModule


@pytest.fixture
def tools_and_context(tmp_path):
    module = FlashcardsModule(ModuleConfig(name="flashcards"))
    context = SimpleNamespace(db_paths={"chacha": str(tmp_path / "cards.db")}, metadata={})
    return module, context


async def create(module, context, cards, bulk):
    if bulk:
        result = await module.execute_tool("flashcards.create_bulk", {"cards": cards}, context)
        return result["card_uuids"]
    result = await module.execute_tool("flashcards.create", cards[0], context)
    return [result["card_uuid"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
async def test_unscoped_cards_without_a_deck_are_readable(tools_and_context, bulk):
    module, context = tools_and_context
    cards = [{"front": "Earth", "back": "Planet"}]
    if bulk:
        cards.append({"front": "Sun", "back": "Star"})
    ids = await create(module, context, cards, bulk)
    results = [await module.execute_tool("flashcards.get", {"card_uuid": uid}, context) for uid in ids]
    assert [(r["card"]["front"], r["card"]["deck_id"]) for r in results] == [  # nosec B101
        (card["front"], None) for card in cards
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
async def test_create_tags_agree_across_mcp_rest_and_storage(tools_and_context, bulk):
    module, context = tools_and_context
    deck = await module.execute_tool("flashcards.decks.create", {"name": "Examples"}, context)
    db = CharactersRAGDB(context.db_paths["chacha"], client_id="mcp_flashcards_flashcards")
    try:
        db.add_keyword("Straße")
        card = {"front": "Q", "back": "A", "deck_id": deck["deck_id"], "tags": ["STRASSE", "strasse", "Atoms"]}
        cards = [card, dict(card, front="Q2")] if bulk else [card]
        ids = await create(module, context, cards, bulk)
        api = FastAPI()
        api.include_router(flashcards.router)
        api.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
        with TestClient(api) as client, sqlite3.connect(context.db_paths["chacha"]) as conn:
            for uid in ids:
                response = client.get(f"/flashcards/{uid}/tags")
                assert response.status_code == 200  # nosec B101
                assert [row["keyword"] for row in response.json()["items"]] == ["Atoms", "Straße"]  # nosec B101
                result = await module.execute_tool("flashcards.tags.get", {"card_uuid": uid}, context)
                assert result["tags"] == ["Atoms", "Straße"]  # nosec B101
                mirror, version = conn.execute("SELECT tags_json, version FROM flashcards WHERE uuid = ?", (uid,)).fetchone()
                assert json.loads(mirror) == ["Straße", "Atoms"]  # nosec B101
                assert version == 1  # nosec B101
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("tags", [["z" * 65], ["z"] * 51, ["valid", 1]])
async def test_invalid_create_tags_leave_no_cards(tools_and_context, tags, bulk):
    module, context = tools_and_context
    deck = await module.execute_tool("flashcards.decks.create", {"name": "Examples"}, context)
    card = {"front": "Q", "back": "A", "deck_id": deck["deck_id"]}
    cards = [card, dict(card, tags=tags)] if bulk else [dict(card, tags=tags)]
    with pytest.raises(ValueError, match="tag"):
        await create(module, context, cards, bulk)
    assert (await module.execute_tool("flashcards.list", {}, context))["total"] == 0  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("failure", ["ABORT, 'fixture link failure'", "IGNORE"])
async def test_failed_keyword_link_rolls_back_the_whole_create(tools_and_context, bulk, failure):
    module, context = tools_and_context
    deck = await module.execute_tool("flashcards.decks.create", {"name": "Examples"}, context)
    with sqlite3.connect(context.db_paths["chacha"]) as conn:
        conn.execute(f"""CREATE TRIGGER fail_link BEFORE INSERT ON flashcard_keywords
                        WHEN (SELECT keyword FROM keywords WHERE id = NEW.keyword_id) = 'Broken'
                        BEGIN SELECT RAISE({failure}); END""")  # nosec B608 -- Only the two fixed fixture actions above are interpolated.
    card = {"front": "Q", "back": "A", "deck_id": deck["deck_id"], "tags": ["First"]}
    broken = dict(card, tags=["Broken"])
    with pytest.raises(CharactersRAGDBError, match="fixture link failure|keyword link"):
        await create(module, context, [card, broken] if bulk else [broken], bulk)
    with sqlite3.connect(context.db_paths["chacha"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM flashcards").fetchone()[0] == 0  # nosec B101
        assert conn.execute("SELECT COUNT(*) FROM flashcard_keywords").fetchone()[0] == 0  # nosec B101
        assert conn.execute("SELECT COUNT(*) FROM keywords WHERE keyword IN ('First', 'Broken')").fetchone()[0] == 0  # nosec B101


@pytest.mark.parametrize("bulk", [False, True])
def test_caller_can_handle_failed_tagged_create_without_committing_its_partial_rows(tmp_path, bulk):
    path = tmp_path / "outer.db"
    db = CharactersRAGDB(path, client_id="17")
    try:
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_tag BEFORE INSERT ON flashcard_keywords
                            WHEN (SELECT keyword FROM keywords WHERE id = NEW.keyword_id) = 'Broken'
                            BEGIN SELECT RAISE(ABORT, 'fixture link failure'); END""")
            db.flashcard_store.add_deck("Before")
            bad = {"front": "Broken", "back": "Answer", "tags": ["Broken"]}
            with pytest.raises(CharactersRAGDBError, match="fixture link failure"):
                if bulk:
                    db.flashcard_store.add_flashcards_bulk([dict(bad, tags=["First"]), bad])
                else:
                    db.flashcard_store.add_flashcard(bad)
            db.flashcard_store.add_deck("After")
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM flashcards").fetchone()[0] == 0  # nosec B101
            assert conn.execute("SELECT COUNT(*) FROM keywords").fetchone()[0] == 0  # nosec B101
            assert conn.execute("SELECT name FROM decks ORDER BY id").fetchall() == [("Before",), ("After",)]  # nosec B101
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "deleted", "scoped_without_deck", "foreign"])
async def test_invalid_destination_leaves_a_mixed_batch_empty(tools_and_context, problem):
    module, context = tools_and_context
    context.metadata["workspace_id"] = "local"
    setup = CharactersRAGDB(context.db_paths["chacha"], client_id="mcp_flashcards_flashcards")
    try:
        for name in ("local", "other"):
            setup.workspace_store.upsert_workspace(name, name)
    finally:
        setup.close_all_connections()
    own = await module.execute_tool("flashcards.decks.create", {"name": "Own"}, context)
    other = SimpleNamespace(db_paths=context.db_paths, metadata={"workspace_id": "other"})
    remote = await module.execute_tool("flashcards.decks.create", {"name": "Remote"}, other)
    db = CharactersRAGDB(context.db_paths["chacha"], client_id="mcp_flashcards_flashcards")
    try:
        deleted = db.flashcard_store.add_deck("Deleted", workspace_id="local")
        db.flashcard_store.soft_delete_deck_by_id(deleted)
        card = {"front": "Q", "back": "A", "deck_id": own["deck_id"]}
        invalid = {"missing": 90210, "deleted": deleted, "scoped_without_deck": None, "foreign": remote["deck_id"]}[problem]
        for bulk in (False, True):
            bad = dict(card, deck_id=invalid)
            with pytest.raises((PermissionError, ValueError)):
                await create(module, context, [card, bad] if bulk else [bad], bulk)
            assert db.flashcard_store.count_flashcards(include_workspace_items=True) == 0  # nosec B101
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
async def test_destination_retired_after_preflight_is_rejected(tools_and_context, monkeypatch, bulk):
    module, context = tools_and_context
    deck = await module.execute_tool("flashcards.decks.create", {"name": "Retiring"}, context)
    entry = "add_flashcards_bulk" if bulk else "add_flashcard"
    original = getattr(FlashcardStore, entry)

    def retire_before_insert(store, cards):
        store.soft_delete_deck_by_id(deck["deck_id"])
        return original(store, cards)

    monkeypatch.setattr(FlashcardStore, entry, retire_before_insert)
    card = {"front": "Q", "back": "A", "deck_id": deck["deck_id"]}
    with pytest.raises(ValueError, match="Deck not found"):
        await create(module, context, [card], bulk)
    with sqlite3.connect(context.db_paths["chacha"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM flashcards").fetchone()[0] == 0  # nosec B101


@pytest.mark.asyncio
async def test_archived_workspace_flashcards_remain_readable_until_restored(tools_and_context):
    module, context = tools_and_context
    context.user_id = "17"
    context.metadata["workspace_id"] = "study"
    db = CharactersRAGDB(context.db_paths["chacha"], client_id=context.user_id)
    try:
        db.workspace_store.upsert_workspace("study", "Study")
        deck = await module.execute_tool("flashcards.decks.create", {"name": "Deck"}, context)
        card = {"deck_id": deck["deck_id"], "front": "Q", "back": "A"}
        uid = (await create(module, context, [card], False))[0]
        db.workspace_store.upsert_workspace("study", "Study", archived=True)
        with pytest.raises(PermissionError, match="workspace_archived"):
            await module.execute_tool("flashcards.decks.create", {"name": "New"}, context)
        for metadata in ({"workspace_id": "study"}, {}):
            context.metadata = metadata
            for tool, args in (
                ("create", card),
                ("create_bulk", {"cards": [card, card]}),
                ("update", {"card_uuid": uid, "updates": {"front": "Other"}, "expected_version": 1}),
                ("review", {"card_uuid": uid, "rating": 3}),
                ("tags.set", {"card_uuid": uid, "tags": ["Other"]}),
                ("delete", {"card_uuid": uid, "expected_version": 1}),
            ):
                with pytest.raises(PermissionError, match="workspace_archived"):
                    await module.execute_tool("flashcards." + tool, args, context)
            result = await module.execute_tool("flashcards.get", {"card_uuid": uid}, context)
            assert result["card"]["version"] == 1
        personal = (await create(module, context, [{"front": "Personal", "back": "Answer"}], False))[0]
        move = {"card_uuid": personal, "updates": {"deck_id": deck["deck_id"]}, "expected_version": 1}
        with pytest.raises(PermissionError, match="workspace_archived"):
            await module.execute_tool("flashcards.update", move, context)
        context.metadata = {"workspace_id": "study"}
        assert (await module.execute_tool("flashcards.list", {}, context))["total"] == 1
        db.workspace_store.upsert_workspace("study", "Study", archived=False)
        assert len(await create(module, context, [card], False)) == 1
    finally:
        db.close_all_connections()
