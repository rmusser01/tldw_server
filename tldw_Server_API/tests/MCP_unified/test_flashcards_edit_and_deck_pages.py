"""Exercise MCP flashcard edits and deck pagination against the user's SQLite file."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import FlashcardsModule


@pytest.fixture
def flashcards(tmp_path):
    path = str(tmp_path / "flashcards.db")
    db = CharactersRAGDB(db_path=path, client_id="42")
    ctx = SimpleNamespace(user_id="42", db_paths={"chacha": path}, metadata={"workspace_id": "study"})
    module = FlashcardsModule(ModuleConfig(name="flashcards"))
    db.workspace_store.upsert_workspace("study", "Study")

    async def call(tool, **args):
        return await module.execute_tool("flashcards." + tool, args, context=ctx)

    try:
        yield db, call
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_type", "front", "updates"),
    [
        ("basic", "Question", {"model_type": "cloze"}),
        ("cloze", "{{c1::Answer}}", {"front": "Question"}),
        ("cloze", "{{c1::Answer}}", {"front": ""}),
    ],
)
async def test_invalid_cloze_edit_preserves_card(flashcards, model_type, front, updates):
    db, call = flashcards
    deck = db.flashcard_store.add_deck("Deck", workspace_id="study")
    card = (await call("create", deck_id=deck, model_type=model_type, front=front, back="Answer"))["card"]

    before = (await call("get", card_uuid=card["uuid"]))["card"]
    with pytest.raises(ValueError, match="Cloze"):
        await call("update", card_uuid=card["uuid"], updates=updates, expected_version=card["version"])

    assert (await call("get", card_uuid=card["uuid"]))["card"] == before


@pytest.mark.asyncio
async def test_cloze_conversion_and_subsequent_edits(flashcards):
    db, call = flashcards
    deck = db.flashcard_store.add_deck("Deck", workspace_id="study")
    card = (await call("create", deck_id=deck, front="Question", back="Answer"))["card"]
    key = card["uuid"]
    await call("update", card_uuid=key, updates={"model_type": "cloze", "front": "{{c2::Answer}}"})
    await call("update", card_uuid=key, updates={"back": "New answer"})

    with pytest.raises(ValueError, match="Version mismatch"):
        await call("update", card_uuid=key, updates={"front": "{{c1::Stale}}"}, expected_version=card["version"])

    saved = (await call("get", card_uuid=key))["card"]
    assert (saved["model_type"], saved["front"], saved["back"]) == ("cloze", "{{c2::Answer}}", "New answer")
    assert saved["version"] == card["version"] + 2


@pytest.mark.asyncio
async def test_mcp_unrelated_edit_on_legacy_cloze_preserves_front(flashcards):
    db, call = flashcards
    deck = db.flashcard_store.add_deck("Deck", workspace_id="study")
    key = db.flashcard_store.add_flashcard(
        {"deck_id": deck, "model_type": "cloze", "is_cloze": True, "front": "Legacy front", "back": "Previous"}
    )
    await call("update", card_uuid=key, updates={"back": "Edited"})
    saved = (await call("get", card_uuid=key))["card"]
    assert (saved["front"], saved["back"]) == ("Legacy front", "Edited")


@pytest.mark.asyncio
async def test_full_final_deck_page_has_no_continuation(flashcards):
    db, call = flashcards
    db.flashcard_store.add_deck("Only", workspace_id="study")
    page = await call("decks.list", limit=1)
    assert (page["total"], page["has_more"], page["next_offset"]) == (1, False, None)


@pytest.mark.asyncio
async def test_deck_pages_count_only_matching_decks_even_past_end(flashcards):
    db, call = flashcards
    db.flashcard_store.add_deck("General")
    db.workspace_store.upsert_workspace("other", "Other")
    db.flashcard_store.add_deck("Foreign", workspace_id="other")
    deleted = db.flashcard_store.add_deck("Removed", workspace_id="study")
    db.flashcard_store.soft_delete_deck_by_id(deleted)
    for n in range(12):
        db.flashcard_store.add_deck(f"Deck {n:02d}", workspace_id="study")

    for offset, next_offset, size in [(0, 5, 5), (5, 10, 5), (10, None, 2), (15, None, 0)]:
        page = await call("decks.list", limit=5, offset=offset)
        assert (page["total"], page["has_more"], page["next_offset"]) == (12, next_offset is not None, next_offset)
        assert [deck["name"] for deck in page["decks"]] == [f"Deck {n:02d}" for n in range(offset, offset + size)]

    page = await call("decks.list", limit=1, offset=12, include_deleted=True)
    assert [deck["name"] for deck in page["decks"]] == ["Removed"]
    assert (page["total"], page["has_more"], page["next_offset"]) == (13, False, None)


@pytest.mark.asyncio
async def test_stale_partial_cloze_edit_reports_version_conflict(flashcards):
    db, call = flashcards
    deck = db.flashcard_store.add_deck("Deck", workspace_id="study")
    card = (await call("create", deck_id=deck, front="{{c1::Answer}}", back="Answer"))["card"]
    await call("update", card_uuid=card["uuid"], updates={"front": "Question"})
    with pytest.raises(ValueError, match="Version mismatch"):
        await call("update", card_uuid=card["uuid"], updates={"model_type": "cloze"}, expected_version=card["version"])
