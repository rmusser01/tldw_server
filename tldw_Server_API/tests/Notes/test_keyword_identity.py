"""Case-insensitive ChaCha keyword identity (TASK-13950.5, slice 1).

Keywords are case-insensitive product-wide with display casing preserved: the
first-seen casing is stored and every lookup, dedupe and link goes through
``normalize_keyword_identity`` (NFC plus casefold).

The database alone cannot do that. SQLite ``COLLATE NOCASE`` folds ASCII only
("Éclair" != "éclair") and Postgres ``LOWER()`` does not fold the German sharp s
("straße" != "strasse"), so ``KeywordStore`` falls back to comparing helper
identities in Python. The non-ASCII cases below pin that alignment on both
backends. Known limit: ``rename_keyword``'s duplicate check is SQL-only, so a
rename into a Unicode-only variant of another keyword is not refused.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError

NON_ASCII_VARIANTS = [
    pytest.param("Straße", "STRASSE", id="sharp-s"),
    pytest.param("Éclair", "éclair", id="accented-capital"),
    pytest.param("éclair", "éclair", id="nfc-composition"),
]


@pytest.fixture(
    params=[
        pytest.param("sqlite", marks=pytest.mark.unit),
        pytest.param("postgres", marks=pytest.mark.integration),
    ]
)
def db(request, tmp_path):
    if request.param == "sqlite":
        database = CharactersRAGDB(db_path=str(tmp_path / "keyword_identity.sqlite"), client_id="1")
    else:
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        database = CharactersRAGDB(db_path=":memory:", client_id="913950", backend=backend)
    yield database
    database.close_connection()


def _note_keywords(db: CharactersRAGDB, note_id: str) -> list[str]:
    return [row["keyword"] for row in db.get_keywords_for_note(note_id)]


def _note_with_keyword(db: CharactersRAGDB, keyword: str) -> str:
    note_id = db.add_note(title="Keyword identity", content="Body")
    keyword_id = db.add_keyword(keyword)
    assert note_id is not None and keyword_id is not None
    db.link_note_to_keyword(note_id, keyword_id)
    return note_id


# --- the helper ---------------------------------------------------------------


@pytest.mark.unit
def test_normalize_keyword_identity_is_nfc_plus_casefold() -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
        NotesOrganizationSyncStore,
    )
    from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

    assert normalize_keyword_identity("  Foo ") == normalize_keyword_identity("fOO") == "foo"
    assert normalize_keyword_identity("Straße") == normalize_keyword_identity("STRASSE")
    assert normalize_keyword_identity("Éclair") == normalize_keyword_identity("éclair")
    assert NotesOrganizationSyncStore.normalize_keyword_identity("Straße") == "strasse"


# --- the store ------------------------------------------------------------------


def test_adding_foo_then_foo_keeps_one_keyword_found_in_either_case(db) -> None:
    keyword_id = db.add_keyword("Foo")

    with pytest.raises(ConflictError):
        db.add_keyword("foo")

    assert db.count_keywords() == 1
    for probe in ("Foo", "foo", "FOO"):
        found = db.get_keyword_by_text(probe)
        assert found is not None, probe
        assert (found["id"], found["keyword"]) == (keyword_id, "Foo")


def test_readding_a_soft_deleted_keyword_in_another_case_restores_it(db) -> None:
    keyword_id = db.add_keyword("Foo")
    db.soft_delete_keyword(keyword_id, db.get_keyword_by_id(keyword_id)["version"])

    assert db.add_keyword("foo") == keyword_id
    assert db.count_keywords() == 1


@pytest.mark.parametrize(("stored", "probe"), NON_ASCII_VARIANTS)
def test_non_ascii_case_variants_share_one_keyword(db, stored: str, probe: str) -> None:
    keyword_id = db.add_keyword(stored)

    found = db.get_keyword_by_text(probe)
    assert found is not None
    assert (found["id"], found["keyword"]) == (keyword_id, stored)
    with pytest.raises(ConflictError):
        db.add_keyword(probe)
    assert db.count_keywords() == 1


def test_keyword_collection_names_match_in_either_case(db) -> None:
    collection_id = db.add_keyword_collection("Foo")

    with pytest.raises(ConflictError):
        db.add_keyword_collection("foo")
    found = db.get_keyword_collection_by_name("FOO")
    assert found is not None
    assert (found["id"], found["name"]) == (collection_id, "Foo")

    db.soft_delete_keyword_collection(collection_id, found["version"])
    assert db.add_keyword_collection("foo") == collection_id
    assert db.count_keyword_collections() == 1


def test_flashcard_tag_filters_match_in_either_case(db) -> None:
    card = db.flashcard_store.add_flashcard({"front": "Q", "back": "A"})
    db.flashcard_store.set_flashcard_tags(card, ["Foo"])

    assert [row["uuid"] for row in db.flashcard_store.list_flashcards(tag="foo")] == [card]
    assert db.flashcard_store.count_flashcards(tag="FOO") == 1
    db.flashcard_store.review_flashcard(card, 4, review_mode="due", review_deck_id=None, review_tag_filter="foo")
    assert db.flashcard_store.get_latest_flashcard_review(card) is not None


# --- the call sites ---------------------------------------------------------------


def test_notes_keyword_sync_links_case_variants_once(db) -> None:
    from tldw_Server_API.app.api.v1.endpoints.notes import (
        _get_or_create_keyword_row,
        _sync_note_keywords,
    )

    note_id = _note_with_keyword(db, "foo")
    foo = db.get_keyword_by_text("foo")
    assert foo is not None
    foo_id = foo["id"]

    summary = _sync_note_keywords(db, note_id, ["Foo", "foo"])

    assert summary["failed_count"] == 0
    assert _note_keywords(db, note_id) == ["foo"]
    row = _get_or_create_keyword_row(db, "FOO")
    assert row is not None and row["id"] == foo_id
    assert db.count_keywords() == 1


@pytest.mark.parametrize(("stored", "probe"), NON_ASCII_VARIANTS)
def test_notes_keyword_sync_treats_non_ascii_variants_as_one(db, stored: str, probe: str) -> None:
    from tldw_Server_API.app.api.v1.endpoints.notes import _sync_note_keywords

    note_id = _note_with_keyword(db, stored)

    _sync_note_keywords(db, note_id, [probe])

    assert _note_keywords(db, note_id) == [stored]
    assert db.count_keywords() == 1


def test_web_clipper_keyword_sync_links_case_variants_once(db) -> None:
    from tldw_Server_API.app.core.WebClipper.service import WebClipperService

    note_id = _note_with_keyword(db, "foo")
    warnings: list[str] = []

    WebClipperService(db=db, user_id="1")._sync_keywords(note_id, ["Foo", "foo", "Straße"], warnings)
    WebClipperService(db=db, user_id="1")._sync_keywords(note_id, ["FOO", "STRASSE"], warnings)

    assert warnings == []
    assert sorted(_note_keywords(db, note_id)) == ["Straße", "foo"]
    assert db.count_keywords() == 2


def test_conversation_keyword_replace_links_case_variants_once(db) -> None:
    from tldw_Server_API.app.api.v1.endpoints.chat import _replace_conversation_keywords

    conversation_id = db.add_conversation({"character_id": 1, "title": "Keyword identity"})
    db.link_conversation_to_keyword(conversation_id, db.add_keyword("foo"))
    db.link_conversation_to_keyword(conversation_id, db.add_keyword("Straße"))

    _replace_conversation_keywords(
        db, conversation_id, ["Foo", "foo", "STRASSE"], owner_user_id=db.client_id
    )

    assert sorted(row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)) == [
        "Straße",
        "foo",
    ]
    assert db.count_keywords() == 2


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def local_mcp_notes(tmp_path, request, monkeypatch):
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations import notes_module

    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(str(tmp_path / "mcp.db"), client_id="1", backend=backend)
    request.addfinalizer(database.close_all_connections)
    module = notes_module.NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _: database)
    monkeypatch.setattr(database, "close_all_connections", lambda: None)
    monkeypatch.setattr(notes_module, "active_coordinator", lambda *args, **kwargs: None)
    context = SimpleNamespace(metadata={"roles": []}, user_id="1")
    return database, module, context


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["add", "remove", "set"])
async def test_mcp_tag_edit_is_atomic(local_mcp_notes, monkeypatch, operation):
    database, module, context = local_mcp_notes
    note_id = database.add_note("Original", "Body")
    for tag in ("First", "Second"):
        assert database.link_note_to_keyword(note_id, database.add_keyword(tag))
    initial = {"First", "Second"}
    requested = ["First", "Second"] if operation == "remove" else ["Alpha", "Beta"]
    expected = {"add": initial | {"Alpha", "Beta"}, "remove": set(), "set": {"Alpha", "Beta"}}[operation]

    async def edit(tags):
        return await module.execute_tool(
            f"notes.tags.{operation}", {"note_id": note_id, "tags": tags}, context=context,
        )

    method = "unlink_note_from_keyword" if operation == "remove" else "link_note_to_keyword"
    write = getattr(database, method)
    pending = []

    def interrupt(note_id, keyword_id):
        assert write(note_id, keyword_id)
        pending.append(set(_note_keywords(database, note_id)))
        if len(pending) == 2:
            raise CharactersRAGDBError("Injected after second write")
        return True

    for fault in (interrupt, lambda *args: False):
        with monkeypatch.context() as patch:
            patch.setattr(database, method, fault)
            with pytest.raises(CharactersRAGDBError):
                await edit(requested)
        assert pending[-1] == expected
        with database.transaction():
            assert set(_note_keywords(database, note_id)) == initial
            assert database.count_keywords() == 2

    for _ in range(2):
        result = await edit(requested)
        assert result["success"] and set(result["tags"]) == expected
        with database.transaction():
            assert set(_note_keywords(database, note_id)) == expected

    alias = database.add_keyword("Alias")
    survivor = database.add_keyword("Canonical")
    database.merge_keywords(source_keyword_id=alias, target_keyword_id=survivor, expected_source_version=1)
    if operation == "remove":
        assert database.link_note_to_keyword(note_id, survivor)
        deleted = database.add_keyword("Retired")
        assert database.soft_delete_keyword(deleted, expected_version=1)
        assert (await edit(["Alias", "Unknown", "Retired"]))["tags"] == []
        assert database.get_keyword_by_text("Unknown") is None
        assert database.get_keyword_by_id(deleted) is None
    else:
        result = await edit(["Alias", "Canonical"])
        assert result["tags"].count("Canonical") == 1
        if operation == "set":
            assert (await edit([]))["tags"] == []
    assert database.get_keyword_by_id(alias) is None


@pytest.mark.asyncio
async def test_mcp_create_settles_note_and_tags(local_mcp_notes, monkeypatch):
    database, module, context = local_mcp_notes
    args = {"title": "Research", "content": "Body", "tags": ["Alpha", "Beta"]}
    link = database.link_note_to_keyword
    pending = []

    def interrupt(note_id, keyword_id):
        assert link(note_id, keyword_id)
        if len(_note_keywords(database, note_id)) == 2:
            pending.append(database.get_note_by_id(note_id))
            raise CharactersRAGDBError("Injected after second link")
        return True

    with monkeypatch.context() as patch:
        patch.setattr(database, "link_note_to_keyword", interrupt)
        with pytest.raises(CharactersRAGDBError):
            await module.execute_tool("notes.create", args, context=context)
    assert len(pending) == 1 and pending[0]["content"] == "Body"
    with database.transaction():
        assert database.get_note_by_id(pending[0]["id"]) is None
        assert _note_keywords(database, pending[0]["id"]) == []
        assert database.count_keywords() == 0

    with monkeypatch.context() as patch:
        patch.setattr(database, "link_note_to_keyword", lambda *args: False)
        with pytest.raises(CharactersRAGDBError):
            await module.execute_tool("notes.create", args, context=context)
    with database.transaction():
        assert database.count_notes() == database.count_keywords() == 0

    alias = database.add_keyword("Alpha")
    survivor = database.add_keyword("Canonical")
    database.merge_keywords(source_keyword_id=alias, target_keyword_id=survivor, expected_source_version=1)
    result = await module.execute_tool("notes.create", args, context=context)
    assert result["success"] and result["meta"]["title"] == "Research"
    assert set(result["meta"]["tags"]) == {"Canonical", "Beta"}
    with database.transaction():
        assert database.count_notes() == 1
        assert database.get_note_by_id(result["note_id"])["content"] == "Body"
        assert set(_note_keywords(database, result["note_id"])) == {"Canonical", "Beta"}
        assert database.get_keyword_by_id(alias) is None


@pytest.mark.asyncio
async def test_mcp_note_tags_keep_display_casing(db, monkeypatch) -> None:
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule

    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={"roles": []}, user_id=db.client_id)
    note_id = db.add_note(title="MCP tags", content="Body")

    async def tool(name: str, tags: list[str]) -> list[str]:
        result = await module.execute_tool(name, {"note_id": note_id, "tags": tags}, context=context)
        return list(result["tags"])

    assert await tool("notes.tags.add", ["Foo", "foo"]) == ["Foo"]
    assert await tool("notes.tags.add", ["FOO", "Straße"]) == ["Foo", "Straße"]
    assert await tool("notes.tags.set", ["foo", "STRASSE", "Bar"]) == ["Bar", "Foo", "Straße"]
    assert await tool("notes.tags.remove", ["BAR", "strasse"]) == ["Foo"]
    assert sorted(row["keyword"] for row in db.list_keywords()) == ["Bar", "Foo", "Straße"]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def local_mcp_cards(tmp_path, request, monkeypatch):
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import FlashcardsModule

    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(str(tmp_path / "cards.db"), client_id="1", backend=backend)
    request.addfinalizer(database.close_all_connections)
    module = FlashcardsModule(ModuleConfig(name="flashcards"))
    monkeypatch.setattr(module, "_open_db", lambda _: database)
    monkeypatch.setattr(database, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={}, user_id="1")
    return database, module, context


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True], ids=["single", "bulk"])
async def test_mcp_card_create_settles_with_ack(local_mcp_cards, monkeypatch, bulk):
    database, module, context = local_mcp_cards
    store = database.flashcard_store
    deck = store.add_deck("Research")
    alias = database.add_keyword("Alias")
    survivor = database.add_keyword("Canonical")
    database.merge_keywords(source_keyword_id=alias, target_keyword_id=survivor, expected_source_version=1)
    card = {"front": "Final", "back": "Answer", "deck_id": deck, "tags": ["New", "Alias", "canonical"]}
    cards = [card]
    expected = [("Final", ["New", "Canonical"], {"New", "Canonical"})]
    if bulk:
        cards = [
            {**card, "front": "First", "tags": ["Shared", "New"]},
            {"front": "Plain", "back": "Answer", "deck_id": deck},
            card,
        ]
        expected = [("First", ["Shared", "New"], {"Shared", "New"}), ("Plain", None, set()), *expected]
    tool = "flashcards.create_bulk" if bulk else "flashcards.create"
    args = {"cards": cards} if bulk else card
    method = "add_flashcards_bulk" if bulk else "add_flashcard"
    write = getattr(store, method)
    attempted = []

    def snapshot(uid):
        row = store.get_flashcard(uid)
        tags = json.loads(row["tags_json"]) if row["tags_json"] is not None else None
        return row["front"], tags, {k["keyword"] for k in store.get_keywords_for_flashcard(uid)}

    def interrupt(data):
        result = write(data)
        attempted.extend(result if bulk else [result])
        assert [snapshot(uid) for uid in attempted] == expected
        raise CharactersRAGDBError("Injected after card writes")

    with monkeypatch.context() as patch:
        patch.setattr(store, method, interrupt)
        with pytest.raises(CharactersRAGDBError, match="Injected"):
            await module.execute_tool(tool, args, context=context)
    with database.transaction():
        assert all(store.get_flashcard(uid) is None for uid in attempted)
        assert all(store.get_keywords_for_flashcard(uid) == [] for uid in attempted)
        assert database.get_keyword_by_text("New") is None
        assert database.get_keyword_by_text("Shared") is None
        assert database.get_keyword_by_id(survivor)["keyword"] == "Canonical"

    result = await module.execute_tool(tool, args, context=context)
    ids = result["card_uuids"] if bulk else [result["card_uuid"]]
    assert result["success"] and len(ids) == len(cards)
    if bulk:
        assert result["count"] == len(cards)
    else:
        assert json.loads(result["card"]["tags_json"]) == expected[0][1]
    with database.transaction():
        assert [snapshot(uid) for uid in ids] == expected
        assert database.get_keyword_by_id(alias) is None


@pytest.mark.asyncio
async def test_mcp_flashcard_tag_replacement_settles_with_ack(local_mcp_cards, monkeypatch):
    database, module, context = local_mcp_cards
    store = database.flashcard_store
    card = store.add_flashcard({"front": "Q", "back": "A", "tags_json": '["Original"]'})
    alias = database.add_keyword("Alias")
    survivor = database.add_keyword("Canonical")
    database.merge_keywords(source_keyword_id=alias, target_keyword_id=survivor, expected_source_version=1)

    async def replace(tags):
        return await module.execute_tool("flashcards.tags.set", {"card_uuid": card, "tags": tags}, context=context)

    def snapshot():
        row = store.get_flashcard(card)
        links = {item["keyword"] for item in store.get_keywords_for_flashcard(card)}
        return row["version"], json.loads(row["tags_json"]), links

    with database.transaction():
        original = snapshot()
    requested = ["New", "Alias", "canonical"]
    expected = (original[0] + 1, ["New", "Canonical"], {"New", "Canonical"})
    pending = []
    write = store.set_flashcard_tags

    def interrupt(card_uuid, tags):
        assert write(card_uuid, tags)
        pending.append(snapshot())
        raise CharactersRAGDBError("Injected after tag replacement")

    with monkeypatch.context() as patch:
        patch.setattr(store, "set_flashcard_tags", interrupt)
        with pytest.raises(CharactersRAGDBError, match="Injected"):
            await replace(requested)
    assert pending == [expected]
    with database.transaction():
        assert snapshot() == original
        assert database.get_keyword_by_text("New") is None
    result = await replace(requested)
    assert result["success"] and result["tags"] == expected[1]
    with database.transaction():
        assert snapshot() == expected
        assert database.get_keyword_by_id(alias) is None
    assert (await replace([]))["tags"] == []
    with database.transaction():
        assert snapshot() == (expected[0] + 1, [], set())


@pytest.mark.asyncio
async def test_mcp_flashcard_tags_keep_display_casing(db, monkeypatch) -> None:
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import (
        FlashcardsModule,
    )

    module = FlashcardsModule(ModuleConfig(name="flashcards"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={})
    card = db.flashcard_store.add_flashcard({"front": "Q", "back": "A"})

    result = await module.execute_tool(
        "flashcards.tags.set", {"card_uuid": card, "tags": ["Foo", "foo", "Straße", "STRASSE"]}, context=context
    )
    listed = await module.execute_tool("flashcards.tags.get", {"card_uuid": card}, context=context)

    assert result["tags"] == ["Foo", "Straße"]
    assert sorted(listed["tags"]) == ["Foo", "Straße"]
    assert sorted(row["keyword"] for row in db.list_keywords()) == ["Foo", "Straße"]


# --- request parsing ----------------------------------------------------------------


@pytest.mark.unit
def test_request_keyword_lists_dedupe_by_identity_and_keep_first_casing() -> None:
    from tldw_Server_API.app.api.v1.endpoints.notes import (
        _normalize_import_keywords,
        _normalize_keyword_tokens,
    )
    from tldw_Server_API.app.api.v1.schemas.chat_conversation_schemas import ConversationUpdateRequest
    from tldw_Server_API.app.api.v1.schemas.chat_knowledge_schemas import KnowledgeSaveRequest
    from tldw_Server_API.app.api.v1.schemas.notes_schemas import NoteCreate, NoteUpdate

    raw = ["Foo", "foo", "Straße", "STRASSE", "Éclair", "éclair"]
    expected = ["Foo", "Straße", "Éclair"]

    assert ConversationUpdateRequest.model_validate({"version": 1, "keywords": raw}).keywords == expected
    assert KnowledgeSaveRequest.model_validate({"conversation_id": "c", "snippet": "s", "tags": raw}).tags == expected
    assert NoteCreate.model_validate({"title": "t", "content": "c", "keywords": raw}).normalized_keywords == expected
    assert NoteUpdate.model_validate({"keywords": raw}).normalized_keywords == expected
    assert _normalize_import_keywords(raw) == expected
    assert _normalize_keyword_tokens(raw) == expected
