"""Product-level contracts for keyword publication writers and subject lifecycle."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationBusyError,
    MergedKeywordIdentityConflict,
)
from tldw_Server_API.app.core.Notes.wikilink_rename import WikilinkRewriteTarget, rewrite_title_links
from tldw_Server_API.app.core.Sync_Contracts.notes_organization import organization_link_id
from tldw_Server_API.tests.DB_Management import test_local_keyword_merge_survivor as survivor_tests
from tldw_Server_API.tests.DB_Management.test_local_keyword_merge_survivor import (
    _keyword,
    _merge,
    _row,
)

pytestmark = pytest.mark.integration
keywords = survivor_tests.keywords


def test_chat_history_replacement_publishes_messages_and_metadata_together(keywords, monkeypatch):
    from tldw_Server_API.app.core.Chat.chat_history import save_chat_history_to_db_wrapper

    db = keywords.db
    name = "History character"
    character = db.add_character_card({"name": name})
    conversation = db.add_conversation({"character_id": character, "title": "History"})

    def replace(content):
        return save_chat_history_to_db_wrapper(
            db, [{"role": "user", "content": content}], conversation, None, character_name_for_chat=name
        )

    def observe():
        with chacha_operation(independent=True):
            return (
                db.get_conversation_by_id(conversation)["version"],
                [msg["content"] for msg in db.get_messages_for_conversation(conversation)],
            )

    initial, _ = observe()
    assert replace("saved") == (conversation, "Chat history saved successfully!")
    published = observe()
    assert published == (initial + 1, ["saved"])
    update = db.update_conversation

    def fail_after_write(*args, **kwargs):
        update(*args, **kwargs)
        raise CharactersRAGDBError("forced history rollback")

    monkeypatch.setattr(db, "update_conversation", fail_after_write)
    assert "forced history rollback" in replace("discarded")[1]
    assert observe() == published


@pytest.mark.parametrize("caller", ["note", "clip", "chat"])
def test_local_replacement_retains_merged_survivor(keywords, caller, monkeypatch):
    db = keywords.db
    alias = _keyword(db, "alpha")
    target = _keyword(db, "beta")
    _merge(db, alias, target)
    if caller == "chat":
        from tldw_Server_API.app.core.Chat import conversation_enrichment as enrichment

        character = db.add_character_card({"name": "Global character"})
        cid = db.add_conversation({"character_id": character, "title": "Global"})
        db.link_conversation_to_keyword(cid, target["id"])
        db.add_message({"conversation_id": cid, "sender": "user", "content": "alpha"})
        monkeypatch.setattr(enrichment, "active_coordinator", lambda *_args, **_kwargs: None)
        result = enrichment.auto_tag_conversation(
            db, cid, owner_user_id=db.client_id, force=True, trigger_clustering=False,
        )
        assert result.updated and result.keywords == ["beta"]
        rows = db.get_keywords_for_conversation(cid)
    else:
        note = db.add_note("Saved", "Body")
        db.link_note_to_keyword(note, target["id"])
        if caller == "clip":
            from tldw_Server_API.app.core.WebClipper.service import WebClipperService

            warnings = []
            WebClipperService(db=db, user_id=db.client_id)._sync_keywords(note, ["alpha"], warnings)
            assert not warnings
        else:
            from tldw_Server_API.app.api.v1.endpoints.notes import _sync_note_keywords

            summary = _sync_note_keywords(db, note, ["alpha"])
            assert summary["failed_count"] == 0
        rows = db.get_keywords_for_note(note)
    assert [row["id"] for row in rows] == [target["id"]]


def test_tag_put_rolls_back_if_readback_fails(keywords, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import flashcards

    db = keywords.db
    store = db.flashcard_store
    card = store.add_flashcard({"front": "Prompt", "back": "Answer"})
    original = store.get_flashcard(card)

    def fail_readback(*args, **kwargs):
        raise CharactersRAGDBError("forced readback failure")

    with monkeypatch.context() as patch:
        patch.setattr(store, "get_flashcard", fail_readback)
        with pytest.raises(flashcards.HTTPException) as caught:
            flashcards.set_flashcard_tags(card, flashcards.FlashcardTagsUpdate(tags=["pending"]), db)
        assert caught.value.status_code == 500
    assert store.get_flashcard(card) == original
    assert db.get_keyword_by_text("pending") is None


@pytest.mark.asyncio
async def test_local_relationship_endpoints_resolve_aliases_only_without_sync(keywords, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints import notes

    db = keywords.db
    alias = _keyword(db, "alpha")
    target = _keyword(db, "beta")
    _merge(db, alias, target)
    character = db.add_character_card({"name": "Character"})
    cid = db.add_conversation({"character_id": character, "title": "Chat"})
    note = db.add_note("Title", "Body")
    collection = db.add_keyword_collection("Group")
    limiter = SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {})))
    user = SimpleNamespace(id=1)
    for link, subject, read in (
        (notes.link_collection_to_keyword_endpoint, collection, db.get_keywords_for_collection),
        (notes.link_conversation_to_keyword_endpoint, cid, db.get_keywords_for_conversation),
        (notes.link_note_to_keyword_endpoint, note, db.get_keywords_for_note),
    ):
        monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: object())
        with pytest.raises(notes.HTTPException) as missing:
            await link(subject, alias["id"], None, db, limiter, user)
        assert missing.value.status_code == 404
        monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
        with pytest.raises(notes.HTTPException) as missing:
            await link(subject, 999999, None, db, limiter, user)
        assert missing.value.status_code == 404
        assert (await link(subject, alias["id"], None, db, limiter, user)).success
        assert [row["id"] for row in read(subject)] == [target["id"]]


def test_mcp_tagged_workspace_update_uses_authorized_version(keywords, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.MCP_unified.modules.implementations.flashcards_module import FlashcardsModule

    db = keywords.db
    store = db.flashcard_store
    db.workspace_store.upsert_workspace("A", "Workspace A")
    deck = store.add_deck("Workspace deck", workspace_id="A")
    card = store.add_flashcard({"deck_id": deck, "front": "Original", "back": "Answer"})
    module = object.__new__(FlashcardsModule)
    monkeypatch.setattr(module, "_open_db", lambda _: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)

    def update(workspace_id, front):
        context = SimpleNamespace(metadata={"workspace_id": workspace_id})
        return module._update_card_sync(context, {"card_uuid": card, "updates": {"front": front}, "tags": ["tag"]})

    def observe():
        with chacha_operation(independent=True):
            row = store.get_flashcard(card)
            return row["front"], row["version"], [tag["keyword"] for tag in store.get_keywords_for_flashcard(card)]

    _, version, _ = observe()
    assert update("A", "Question")["success"]
    saved = observe()
    assert saved == ("Question", version + 1, ["tag"])
    with pytest.raises(PermissionError):
        update("B", "Foreign")
    assert observe() == saved
    read = store.get_flashcard
    raced = False

    def edit_after_authorization(card_uuid):
        nonlocal raced
        authorized = read(card_uuid)
        if not raced:
            raced = True
            store.update_flashcard(card_uuid, {"front": "Rival"}, tags=["rival"])
        return authorized

    # The rival edit makes the authorized version stale before the update runs.
    monkeypatch.setattr(store, "get_flashcard", edit_after_authorization)
    with pytest.raises(ValueError, match="[Vv]ersion"):
        update("A", "Stale")
    assert raced
    assert observe() == saved


def _race_writers(fixture, first, contender, commit):
    """Prove a competing writer hits admission, then leave retry to the caller."""
    db = fixture.db

    class Undo(Exception):
        pass

    def blocked():
        with chacha_operation(independent=True):
            conn = db.get_connection()
            if fixture.backend is None:
                conn.execute("PRAGMA busy_timeout = 150")
            else:
                with db.transaction() as setup:
                    setup.execute("SET lock_timeout = '150ms'")
            with pytest.raises(KeywordPublicationBusyError):
                contender()
            assert not conn.in_transaction

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with db._keyword_publication():
                assert first()
                pool.submit(blocked).result(timeout=5)
                if not commit:
                    raise Undo
        except Undo:
            assert not commit


@pytest.mark.parametrize("first", ["projection", "merge"])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_projection_merge_race(keywords, first, commit):
    db = keywords.db
    source = _keyword(db, "Source")
    target = _keyword(db, "Survivor")
    note = db.add_note("Concurrent", "Projection")
    store = NotesOrganizationSyncStore(db)
    callbacks = []

    def project():
        return store.apply_relationship(
            domain="notes.keyword_link",
            object_id=organization_link_id("notes.keyword_link", ["note", note, source["sync_id"]]),
            operation="upsert",
            payload={"subject_type": "note", "subject_id": note, "keyword_sync_id": source["sync_id"]},
            routing_metadata={},
            before=lambda conn: callbacks.append("before"),
            after=lambda conn, object_id: callbacks.append("after"),
        )

    def merge():
        return _merge(db, source, target)

    if first == "projection":
        _race_writers(keywords, project, merge, commit)
        assert merge()["merged_note_links"] == int(commit)
        expected = [target["id"]] if commit else []
    else:
        _race_writers(keywords, merge, project, commit)
        assert not callbacks
        if commit:
            with pytest.raises(MergedKeywordIdentityConflict):
                project()
            assert not callbacks
            expected = []
        else:
            assert project()
            expected = [source["id"]]
    if first == "projection" or not commit:
        assert callbacks == ["before", "after"]
    reopened = keywords.reopen()
    assert [row["id"] for row in reopened.get_keywords_for_note(note)] == expected
    merged = first == "projection" or commit
    assert _row(reopened, source["id"])["merged_into_sync_id"] == (target["sync_id"] if merged else None)


@pytest.mark.parametrize("first", ["card", "rename"])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_flashcard_rename_race(keywords, first, commit):
    db = keywords.db
    source = _keyword(db, "Source")
    card = db.flashcard_store.add_flashcard({"front": "Question", "back": "Answer"})

    def tag():
        return db.flashcard_store.set_flashcard_tags(card, ["Source"])

    def rename():
        return db.keyword_store.rename_keyword(source["id"], "Current", source["version"])

    if first == "card":
        _race_writers(keywords, tag, rename, commit)
        assert rename()
        expected = ["Current"] if commit else []
    else:
        _race_writers(keywords, rename, tag, commit)
        assert tag()
        expected = ["Source"]

    reopened = keywords.reopen()
    store = reopened.flashcard_store
    links = store.get_keywords_for_flashcard(card)
    assert [row["keyword"] for row in links] == expected
    assert json.loads(store.get_flashcard(card)["tags_json"] or "[]") == expected
    if links:
        assert (links[0]["id"] == source["id"]) == (first == "card" or not commit)


def test_desired_keywords_use_verified_survivor_order_and_canonical_identity(keywords):
    db = keywords.db
    a, b, c = (_keyword(db, name) for name in ("Stra\u00dfe", "Survivor", "Caf\u00e9"))
    _merge(db, a, b)
    with db._keyword_publication() as conn:
        assert db.keyword_store.resolve_desired_keywords(conn, []) == []
        desired = db.keyword_store.resolve_desired_keywords(
            conn, [" CAFE\u0301 ", "STRASSE", "survivor", "Stra\u00dfe", "caf\u00e9", "New", "new"],
        )
        assert [(row["id"], row["keyword"]) for row in desired] == [
            (c["id"], c["keyword"]), (b["id"], b["keyword"]), (db.get_keyword_by_text("New")["id"], "New"),
        ]


def _legacy_keyword_ids(db, *spellings):
    table = db._map_table_for_backend("keywords")
    now = db.ctx.utc_now_iso()
    with db.transaction() as conn:
        return [
            conn.execute(
                f"INSERT INTO {table} (sync_id, keyword, created_at, last_modified, client_id) "  # nosec B608
                "VALUES (?, ?, ?, ?, ?) RETURNING id",
                (str(uuid4()), text, now, now, db.client_id),
            ).fetchone()["id"]
            for text in spellings
        ]


def test_distinguishable_legacy_aliases_resolve_independently(keywords):
    db = keywords.db
    spellings = ("Stra\u00dfe", "STRASSE")
    ids = _legacy_keyword_ids(db, *spellings)
    first, second = (_keyword(db, name) for name in ("First survivor", "Second survivor"))
    _merge(db, _row(db, ids[0]), first)
    _merge(db, _row(db, ids[1]), second)

    with db._keyword_publication() as conn:
        desired = db.keyword_store.resolve_desired_keywords(conn, [spellings[1], spellings[0], spellings[1]])
        assert [row["id"] for row in desired] == [second["id"], first["id"]]
    with pytest.raises(ConflictError, match="ambiguous"):
        with db._keyword_publication() as conn:
            db.keyword_store.resolve_desired_keywords(conn, ["\u017ftra\u017f\u017fe"])


def test_desired_keywords_reject_ordinary_tombstone_with_active_canonical_duplicate(keywords):
    db = keywords.db
    active_id, deleted_id = _legacy_keyword_ids(db, "Stra\u00dfe", "STRASSE")
    assert db.soft_delete_keyword(deleted_id, expected_version=1)
    tombstone = _row(db, deleted_id)

    with pytest.raises(ConflictError, match="Keyword identity is ambiguous"):
        with db._keyword_publication() as conn:
            db.keyword_store.resolve_desired_keywords(conn, ["STRASSE"])

    assert _row(db, deleted_id) == tombstone
    assert db.get_keyword_by_text("STRASSE")["id"] == active_id


@pytest.mark.parametrize("bad_target", ["missing", "cycle", "deleted"])
def test_invalid_alias_never_creates_or_restores_keyword(keywords, bad_target):
    db = keywords.db
    a, b = (_keyword(db, name) for name in ("Stale alias", "Stale target"))
    _merge(db, a, b)
    table = db._map_table_for_backend("keywords")
    if bad_target == "deleted":
        db.soft_delete_keyword(b["id"], b["version"])
    elif bad_target == "missing":
        with db.transaction() as conn:
            conn.execute(f"UPDATE {table} SET merged_into_sync_id = ? WHERE id = ?", (str(uuid4()), a["id"]))  # nosec B608
    else:
        db.soft_delete_keyword(b["id"], b["version"])
        with db.transaction() as conn:
            conn.execute(f"UPDATE {table} SET merged_into_sync_id = ? WHERE id = ?", (a["sync_id"], b["id"]))  # nosec B608
    before = _row(db, a["id"])
    card = db.flashcard_store.add_flashcard({"front": "Question", "back": "Answer"})
    with pytest.raises(MergedKeywordIdentityConflict, match="Keyword identity was merged"):
        db.flashcard_store.set_flashcard_tags(card, ["Must roll back", "STALE ALIAS"])
    reopened = keywords.reopen()
    assert _row(reopened, a["id"]) == before
    assert reopened.get_keyword_by_text("Must roll back") is None
    assert reopened.flashcard_store.get_keywords_for_flashcard(card) == []


@pytest.mark.parametrize("kind", ["note", "conversation", "collection"])
def test_explicit_relationship_commands_use_survivor_and_keep_no_op_semantics(keywords, kind):
    db = keywords.db
    a, b = (_keyword(db, name) for name in ("Relationship alias", "Relationship survivor"))
    _merge(db, a, b)
    if kind == "note":
        subject = db.add_note("Relationship note", "Body")
    elif kind == "conversation":
        character = db.add_character_card({"name": "Relationship character"})
        subject = db.add_conversation({"character_id": character, "title": "Relationship conversation"})
    else:
        subject = db.add_keyword_collection("Relationship collection")
    link = getattr(db, f"link_{kind}_to_keyword")
    unlink = getattr(db, f"unlink_{kind}_from_keyword")
    get = getattr(db, f"get_keywords_for_{kind}")
    assert link(subject, a["id"])
    assert [row["id"] for row in get(subject)] == [b["id"]]
    assert not link(subject, a["id"])
    assert unlink(subject, a["id"])
    assert get(subject) == []
    assert not unlink(subject, a["id"])

    changes = db.execute_query(
        "SELECT operation, payload FROM sync_log WHERE entity = ? ORDER BY change_id",
        (f"{kind}_keywords",), read_only=True,
    ).fetchall()
    assert [(row["operation"], json.loads(row["payload"])["keyword_id"]) for row in changes] == [
        ("create", b["id"]), ("delete", b["id"]),
    ]


@pytest.mark.parametrize("keywords", ["sqlite"], indirect=True)
def test_sqlite_unlink_cleans_up_a_retained_link_to_an_ordinary_tombstone(keywords):
    db = keywords.db
    note = db.add_note("Retained link", "Body")
    with db.transaction() as conn:
        keyword_id = conn.execute(
            "INSERT INTO keywords (sync_id, keyword, deleted) VALUES (?, ?, 1) RETURNING id",
            (str(uuid4()), "Deleted keyword"),
        ).fetchone()["id"]
        conn.execute("INSERT INTO note_keywords (note_id, keyword_id) VALUES (?, ?)", (note, keyword_id))

    with pytest.raises(ConflictError, match="not found"):
        db.link_note_to_keyword(note, keyword_id)
    assert db.unlink_note_from_keyword(note, keyword_id)
    assert not db.unlink_note_from_keyword(note, keyword_id)
    assert not db.unlink_note_from_keyword(note, keyword_id + 1)


def test_unadmitted_relationship_rejection_preserves_pending_work(keywords):
    db = keywords.db
    keyword = _keyword(db, "Keyword")
    note = db.add_note("Unchanged", "Body")
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET title = ? WHERE id = ?", ("Pending", note))
        with pytest.raises(InputError, match="fresh"):
            db.link_note_to_keyword(note, keyword["id"])
        assert conn.execute("SELECT title FROM notes WHERE id = ?", (note,)).fetchone()["title"] == "Pending"
    reopened = keywords.reopen()
    assert reopened.get_note_by_id(note)["title"] == "Pending"
    assert reopened.get_keywords_for_note(note) == []


@pytest.mark.parametrize("kind", ["note", "collection"])
@pytest.mark.parametrize("first", ["delete", "link"])
@pytest.mark.parametrize("commit_first", [True, False], ids=["commit", "rollback"])
def test_subject_deletion_serializes_with_keyword_link(keywords, kind, first, commit_first):
    class RollBackFirst(Exception):
        pass

    db = keywords.db
    retained = _keyword(db, "Retained")["id"]
    incoming = _keyword(db, "Incoming")["id"]
    name = "Lifecycle subject"
    if kind == "note":
        subject = db.add_note(name, "Body")
        delete = db.soft_delete_note
        table = "notes"
    else:
        subject = db.add_keyword_collection(name)
        delete = db.soft_delete_keyword_collection
        table = "keyword_collections"
    link = getattr(db, f"link_{kind}_to_keyword")
    assert link(subject, retained)
    holding = threading.Event()
    release = threading.Event()

    def publish(operation):
        if operation == "delete":
            return delete(subject, 1)
        return link(subject, incoming)

    def hold_first():
        with chacha_operation(independent=True):
            try:
                with db._keyword_publication():
                    assert publish(first)
                    holding.set()
                    assert release.wait(10)
                    if not commit_first:
                        raise RollBackFirst
            except RollBackFirst:
                assert not commit_first

    second = "link" if first == "delete" else "delete"
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(hold_first)
        try:
            assert holding.wait(10)
            with chacha_operation(independent=True):
                conn = db.get_connection()
                if keywords.backend is None:
                    conn.execute("PRAGMA busy_timeout = 100")
                else:
                    conn._connection.execute("SET lock_timeout = '100ms'")
                    conn._connection.commit()
                with pytest.raises(KeywordPublicationBusyError):
                    publish(second)
        finally:
            release.set()
        future.result(timeout=10)

    if first == "delete" and commit_first:
        with pytest.raises(ConflictError, match="not found"):
            publish(second)
    else:
        assert publish(second)

    reopened = keywords.reopen()
    record = reopened.execute_query(
        f"SELECT version, deleted FROM {table} WHERE id = ?", (subject,), read_only=True  # nosec B608
    ).fetchone()
    deleted = first == "link" or commit_first
    assert (record["version"], bool(record["deleted"])) == (1 + int(deleted), deleted)
    link_committed = commit_first if first == "link" else not commit_first
    expected_links = {retained, incoming} if link_committed else {retained}

    def persisted_links():
        return {
            row["keyword_id"]
            for row in reopened.execute_query(
                f"SELECT keyword_id FROM {kind}_keywords WHERE {kind}_id = ?",  # nosec B608
                (subject,), read_only=True,
            ).fetchall()
        }

    assert persisted_links() == expected_links
    if deleted:
        if kind == "note":
            assert reopened.restore_note(subject, 2)
            restored = reopened.get_note_by_id(subject)
        else:
            assert reopened.add_keyword_collection(name) == subject
            restored = reopened.get_keyword_collection_by_id(subject)
        assert restored["version"] == 3
        assert persisted_links() == expected_links


@pytest.mark.parametrize("action", [
    "update-note", "bump-note-version", "soft-delete-note", "delete-note", "hard-delete-note", "restore-note",
    "restore-collection", "move-collection", "delete-collection",
])
def test_unadmitted_lifecycle_refusal_does_not_settle_borrowed_work(keywords, action):
    db = keywords.db
    note = db.add_note("Note", "Original text")
    separate = db.add_note("Other note", "Separate work")
    collection = db.add_keyword_collection("Collection")
    if action == "restore-note":
        assert db.soft_delete_note(note, 1)
    elif action == "restore-collection":
        assert db.soft_delete_keyword_collection(collection, 1)
    before_note = db.get_note_by_id(note, include_deleted=True)
    collection_query = "SELECT version, deleted, parent_id FROM keyword_collections WHERE id = ?"
    before_collection = db.execute_query(collection_query, (collection,), read_only=True).fetchone()
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET title = ? WHERE id = ?", ("Pending", separate))
        commands = {
            "update-note": lambda: db.update_note(note, {"content": "New text"}, 1, conn=conn),
            "bump-note-version": lambda: db.note_store.bump_note_version(note, 1, conn=conn),
            "soft-delete-note": lambda: db.soft_delete_note(note, 1),
            "delete-note": lambda: db.delete_note(note, 1),
            "hard-delete-note": lambda: db.delete_note(note, hard_delete=True),
            "restore-note": lambda: db.restore_note(note, 2),
            "restore-collection": lambda: db.add_keyword_collection("Collection"),
            "move-collection": lambda: db.update_keyword_collection(collection, {"parent_id": None}, 1),
            "delete-collection": lambda: db.soft_delete_keyword_collection(collection, 1),
        }
        with pytest.raises(InputError, match="Keyword publication requires"):
            commands[action]()
        assert conn.execute("SELECT title FROM notes WHERE id = ?", (separate,)).fetchone()["title"] == "Pending"
    reopened = keywords.reopen()
    assert reopened.get_note_by_id(separate)["title"] == "Pending"
    assert reopened.get_note_by_id(note, include_deleted=True) == before_note
    assert reopened.execute_query(collection_query, (collection,), read_only=True).fetchone() == before_collection


def test_caught_admitted_note_failure_does_not_commit_note_or_pending_work(keywords, monkeypatch):
    db = keywords.db
    note = db.add_note("Change and roll back", "Original text")
    separate = db.add_note("Other", "Separate work")

    original_invalidate = db.note_graph_suggestion_store.invalidate_for_note_change

    def fail_after_note_write(**kwargs):
        original_invalidate(**kwargs)
        if kwargs["note_id"] == note:
            raise CharactersRAGDBError("injected invalidation failure")

    monkeypatch.setattr(db.note_graph_suggestion_store, "invalidate_for_note_change", fail_after_note_write)
    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication() as conn:
            assert db.update_note(separate, {"title": "Not committed"}, 1, conn=conn) is True
            with pytest.raises(CharactersRAGDBError, match="injected invalidation failure"):
                db.update_note(note, {"content": "Not committed"}, 1, conn=conn)
    reopened = keywords.reopen()
    assert reopened.get_note_by_id(note)["content"] == "Original text"
    assert reopened.get_note_by_id(note)["version"] == 1
    assert reopened.get_note_by_id(separate)["title"] == "Other"


def test_standalone_wikilink_rewrite_owns_its_title_lookup(keywords):
    db = keywords.db
    with chacha_operation(independent=True):
        target = db.add_note("Old title", "Reference destination")
        source = db.add_note("Linker", "See [[Old title]].")
        assert db.update_note(target, {"title": "New title"}, 1)
        store = db.note_graph_projection_store
        assert store.resolve_wikilink_titles(["New title"])["New title"].note_id == target
        assert store.list_title_referrers("Old title", unresolved_only=True).total == 1
        [result] = rewrite_title_links(
            db, old_title="Old title", replacement="[[New title]]",
            targets=[WikilinkRewriteTarget(note_id=source, expected_version=1)],
        )
        assert (result.status, result.version) == ("updated", 2)
    assert keywords.reopen().get_note_by_id(source)["content"] == "See [[New title]]."


@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_hard_note_delete_settles_with_keyword_fk_cascade(keywords, commit):
    db = keywords.db
    keyword = _keyword(db, "Linked to deleted note")["id"]
    subject = db.add_note("Note", "Body")
    assert db.link_note_to_keyword(subject, keyword)

    outcome = nullcontext() if commit else pytest.raises(RuntimeError, match="caller abort")
    with outcome, db._keyword_publication():
        assert db.delete_note(subject, hard_delete=True)
        if not commit:
            raise RuntimeError("caller abort")

    reopened = keywords.reopen()
    assert (reopened.get_note_by_id(subject, include_deleted=True) is None) is commit
    assert reopened.get_keyword_by_id(keyword) is not None
    links = reopened.execute_query(
        "SELECT keyword_id FROM note_keywords WHERE note_id = ?", (subject,), read_only=True
    ).fetchall()
    assert [row["keyword_id"] for row in links] == ([] if commit else [keyword])


@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_admitted_collection_move_preserves_keyword_links_and_identity(keywords, commit):
    db = keywords.db
    parent = db.add_keyword_collection("Parent")
    new_parent = db.add_keyword_collection("New parent")
    collection = db.add_keyword_collection("Child", parent_id=parent)
    original = db.get_keyword_collection_by_id(collection)
    keyword = _keyword(db, "Membership remains after move")["id"]
    assert db.link_collection_to_keyword(collection, keyword)

    outcome = nullcontext() if commit else pytest.raises(RuntimeError, match="caller abort")
    with outcome, db._keyword_publication():
        assert db.update_keyword_collection(collection, {"parent_id": new_parent}, 1)
        if not commit:
            raise RuntimeError("caller abort")

    reopened = keywords.reopen()
    stored = reopened.get_keyword_collection_by_id(collection)
    assert stored["sync_id"] == original["sync_id"]
    assert (stored["parent_id"], stored["version"]) == ((new_parent, 2) if commit else (parent, 1))
    assert [row["id"] for row in reopened.get_keywords_for_collection(collection)] == [keyword]


def test_collection_cannot_attach_to_trashed_parent_but_existing_child_is_retained(keywords):
    db = keywords.db
    parent = db.add_keyword_collection("Parent")
    retained = db.add_keyword_collection("Existing child", parent_id=parent)
    moved = db.add_keyword_collection("Potential child")
    restored = db.add_keyword_collection("Trashed child")
    assert db.soft_delete_keyword_collection(restored, 1)
    assert db.soft_delete_keyword_collection(parent, 1)

    with pytest.raises(ConflictError, match="not found"):
        db.add_keyword_collection("New child", parent_id=parent)
    with pytest.raises(ConflictError, match="not found"):
        db.update_keyword_collection(moved, {"parent_id": parent}, 1)
    with pytest.raises(ConflictError, match="not found"):
        db.add_keyword_collection("Trashed child", parent_id=parent)

    reopened = keywords.reopen()
    assert reopened.get_keyword_collection_by_id(moved)["parent_id"] is None
    assert reopened.get_keyword_collection_by_id(restored) is None
    assert reopened.get_keyword_collection_by_id(retained)["parent_id"] == parent
    assert reopened.add_keyword_collection("Parent") == parent
    assert reopened.get_keyword_collection_by_id(retained)["parent_id"] == parent


def test_rename_cannot_collide_with_canonical_identity(keywords):
    db = keywords.db
    a = _keyword(db, "Other")
    _keyword(db, "Stra\u00dfe")
    with pytest.raises(ConflictError):
        db.rename_keyword(a["id"], "STRASSE", a["version"])
    assert _row(keywords.reopen(), a["id"]) == a


@pytest.mark.parametrize("keywords", ["sqlite"], indirect=True)
def test_false_changelog_write_is_strict_even_when_caller_catches_it(keywords):
    db = keywords.db
    keyword = _keyword(db, "Keyword")
    note = db.add_note("Strict relationship", "Body")
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER ignore_test_changelog BEFORE INSERT ON sync_log "
            "WHEN NEW.entity = 'note_keywords' BEGIN SELECT RAISE(IGNORE); END"
        )

    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            with pytest.raises(CharactersRAGDBError, match="change log"):
                db.link_note_to_keyword(note, keyword["id"])

    assert keywords.reopen().get_keywords_for_note(note) == []


@pytest.mark.parametrize("write", ["insert", "delete"])
def test_merge_rejects_silent_short_bulk_write(keywords, write):
    db = keywords.db
    source, target = (_keyword(db, name) for name in ("Bulk source", "Bulk target"))
    source_only = db.add_note("Source only", "Body")
    duplicate = db.add_note("Already linked to both", "Body")
    assert db.link_note_to_keyword(source_only, source["id"])
    assert db.link_note_to_keyword(duplicate, source["id"])
    assert db.link_note_to_keyword(duplicate, target["id"])
    event = "INSERT" if write == "insert" else "DELETE"
    with db.transaction() as conn:
        if keywords.backend is None:
            conn.execute(
                f"CREATE TRIGGER ignore_merge_link BEFORE {event} ON note_keywords BEGIN SELECT RAISE(IGNORE); END"  # nosec B608
            )
        else:
            conn.execute(
                "CREATE FUNCTION ignore_merge_link() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END; $$"
            )
            conn.execute(
                f"CREATE TRIGGER ignore_merge_link BEFORE {event} ON note_keywords "  # nosec B608
                "FOR EACH ROW EXECUTE FUNCTION ignore_merge_link()"
            )

    with pytest.raises(CharactersRAGDBError, match="Keyword merge relationship"):
        _merge(db, source, target)

    reopened = keywords.reopen()
    assert _row(reopened, source["id"]) == source
    assert [row["id"] for row in reopened.get_keywords_for_note(source_only)] == [source["id"]]
    assert {row["id"] for row in reopened.get_keywords_for_note(duplicate)} == {source["id"], target["id"]}
    with reopened.transaction() as conn:
        conn.execute("DROP TRIGGER ignore_merge_link" if keywords.backend is None else "DROP TRIGGER ignore_merge_link ON note_keywords")
    assert _merge(reopened, source, target)["merged_note_links"] == 1
