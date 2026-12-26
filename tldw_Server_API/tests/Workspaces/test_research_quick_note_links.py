"""Typed Workspace relations resolve the canonical Note without retaining a second body."""

import json
import subprocess
import sys
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError


@pytest.fixture
def db(tmp_path):
    database = CharactersRAGDB(tmp_path / "quick.db", "101")
    database.workspace_store.upsert_workspace("research", "Original name")
    try:
        yield database
    finally:
        database.close_all_connections()


def test_native_projection_fences_edits_and_unlink_preserves_canonical_note(db):
    store = db.workspace_store
    note_id = str(uuid4())
    db.add_note("Original", "First body", note_id=note_id)
    linked = store.link_canonical_quick_note("research", note_id, owner_id="101")
    assert linked["canonical_note_id"] == note_id
    assert store.link_canonical_quick_note("research", note_id, owner_id="101")["id"] == linked["id"]
    db.update_note(note_id, {"content": "Library edit"}, 1)
    current = store.get_workspace_note("research", linked["id"])
    assert current["content"] == "Library edit"
    with pytest.raises(ConflictError):
        store.update_workspace_note("research", linked["id"], {"title": "Stale"}, expected_version=linked["version"])
    saved = store.update_workspace_note(
        "research",
        linked["id"],
        {"title": "Revised", "keywords_json": '["scope"]'},
        expected_version=current["version"],
    )
    assert json.loads(saved["keywords_json"]) == ["scope"]
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_attachment

    # A detail refresh can fetch a newer body while the browser still holds old tags.
    assert saved["canonical_version"] == 3
    with pytest.raises(ConflictError):
        browser_attachment(store, "research", note_id, "stale-tags-fresh-body", [], 1)
    assert store.search_research_quick_notes("research", "", "", 1)[0]["workspace_link_version"] == 2
    assert db.get_note_by_id(note_id)["title"] == "Revised"
    assert not db.execute_query("SELECT content FROM workspace_notes WHERE id=?", (linked["id"],)).fetchone()["content"]
    assert store.search_research_quick_notes("research", "workspace:renamed", "Library", 8)[0]["id"] == note_id
    store.delete_workspace_note("research", linked["id"])
    assert db.get_note_by_id(note_id)["content"] == "Library edit"
    assert not store.search_research_quick_notes("research", "workspace:renamed", "", 8)
    assert store.link_canonical_quick_note("research", note_id, owner_id="101") is None
    assert not store.get_workspace_note("research", linked["id"])


def test_direct_database_process_resolves_notes_admission_before_the_version_check(tmp_path):
    """A caller without the HTTP app must never treat an absent enrolled home as local-only."""
    script = """
import json
import os
import sys
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable
from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import update

root = Path(sys.argv[1])
os.environ.pop("SYNC_V2_DATABASE_URL", None)
os.environ.pop("SYNC_V2_NOTES_DELETION_BINDINGS", None)
os.environ.pop("SYNC_V2_SQLITE_PATH", None)
os.environ["USER_DB_BASE_DIR"] = str(root)
db = CharactersRAGDB(root / "product.db", "101")
try:
    store = db.workspace_store
    store.upsert_workspace("desk", "Workspace")
    note = db.add_note("Initial", "One")
    row = store.link_canonical_quick_note("desk", note, owner_id="101")
    saved = store.update_workspace_note("desk", row["id"], {"content": "Two"}, expected_version=row["version"])
    assert saved["content"] == "Two"
    os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"] = json.dumps({"101": {"home": {"default_personal": True}}})
    for version in (row["version"], saved["version"]):
        try:
            update(store, "desk", saved, {"content": "Blocked"}, version)
        except LedgerUnavailable:
            continue
        raise AssertionError("A missing enrolled home must deny the edit before checking versions")
    del os.environ["SYNC_V2_NOTES_DELETION_BINDINGS"]
    assert db.get_note_by_id(note)["content"] == "Two"
    assert not list(root.rglob("Sync_v2.db"))
finally:
    db.close_all_connections()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr


def test_purged_target_never_falls_back_to_old_projected_content(db):
    store = db.workspace_store
    note_id = db.add_note("Private heading", "Erased")
    linked = store.link_canonical_quick_note("research", note_id, owner_id="101")
    db.soft_delete_note(note_id, 1)
    assert not store.get_workspace_note("research", linked["id"])
    assert not store.list_workspace_notes("research")


def test_browser_save_receipt_preserves_newer_shared_tags_and_unlink(db):
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_attachment

    store = db.workspace_store
    note_id = db.add_note("One library note", "Body")
    browser_attachment(store, "research", note_id, "first", ["one"], None)
    store.upsert_workspace("other", "Other")
    sibling = store.link_canonical_quick_note("other", note_id, owner_id="101")
    browser_attachment(store, "research", note_id, "change", ["two"], 1)
    assert json.loads(store.get_workspace_note("other", sibling["id"])["keywords_json"]) == ["two"]
    browser_attachment(store, "research", note_id, "first", ["one"], None)
    assert json.loads(store.get_workspace_note("other", sibling["id"])["keywords_json"]) == ["two"]
    with pytest.raises(ConflictError):
        browser_attachment(store, "research", note_id, "new-stale-operation", ["stale"], 1)
    native = store.list_workspace_notes("research")[0]
    with pytest.raises(ConflictError):
        store.delete_workspace_note("research", native["id"], expected_version=native["version"] - 1)
    store.delete_workspace_note("research", native["id"], expected_version=native["version"])
    assert browser_attachment(store, "research", note_id, "first", ["one"], None) is None
    assert not store.list_workspace_notes("research")
    assert store.get_workspace_note("other", sibling["id"])["content"] == "Body"


def test_legacy_workspace_keyword_stays_discoverable_without_claiming_membership(db):
    store = db.workspace_store
    legacy_id = db.add_note("Older tagged note", "Search history")
    keyword_id = db.add_keyword("workspace:research")
    db.link_note_to_keyword(legacy_id, keyword_id)
    (found,) = store.search_research_quick_notes("research", "workspace:renamed", "history", 8)
    assert found["id"] == legacy_id and found["workspace_note_id"] is None
    assert not store.list_workspace_notes("research")
    linked = store.link_canonical_quick_note("research", legacy_id, owner_id="101")
    store.delete_workspace_note("research", linked["id"], expected_version=linked["version"])
    assert not store.search_research_quick_notes("research", "workspace:renamed", "", 8)
    assert db.get_note_by_id(legacy_id)["title"] == "Older tagged note"
    assert db.get_keywords_for_note(legacy_id)[0]["keyword"] == "workspace:research"


def test_native_message_references_do_not_follow_shared_tags_or_browser_edits(db):
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_attachment

    store = db.workspace_store
    note_id = db.add_note("One library note", "Body")
    native = store.link_canonical_quick_note("research", note_id, owner_id="101")
    store.upsert_workspace("other", "Other")
    sibling = store.link_canonical_quick_note("other", note_id, owner_id="101")
    reference = "research-message-id:bS0x"  # m-1
    saved = store.update_workspace_note(
        "research",
        native["id"],
        {"keywords_json": json.dumps(["shared", reference])},
        expected_version=native["version"],
    )
    (linked,) = store.search_research_quick_notes("research", "", "", 8)
    assert linked["workspace_tags"] == ["shared"]
    assert json.loads(saved["keywords_json"]) == ["shared", reference]
    stored = db.execute_query(
        "SELECT messages_json FROM research_quick_note_links WHERE workspace_id=? AND note_id=?", ("research", note_id)
    ).fetchone()
    assert json.loads(stored["messages_json"]) == ["m-1"]
    browser_attachment(store, "research", note_id, "browser", ["edited"], linked["workspace_link_version"])
    db.update_note(note_id, {"content": "Body only"}, 1)
    (current,) = store.list_workspace_notes("research")
    assert json.loads(current["keywords_json"]) == ["edited", reference]
    assert json.loads(store.get_workspace_note("other", sibling["id"])["keywords_json"]) == ["edited"]
    cleared = store.update_workspace_note(
        "research", native["id"], {"keywords_json": '["edited"]'}, expected_version=current["version"]
    )
    assert json.loads(cleared["keywords_json"]) == ["edited"]


@pytest.mark.parametrize("value", ["", "bS0x!", "bS0x=", "IA", "_w"])
def test_malformed_message_reference_cannot_land_as_a_shared_tag(db, value):
    store = db.workspace_store
    note_id = db.add_note("Unchanged", "Body")
    native = store.link_canonical_quick_note("research", note_id, owner_id="101")
    with pytest.raises(ConflictError):
        store.update_workspace_note(
            "research",
            native["id"],
            {"keywords_json": json.dumps(["research-message-id:" + value]), "title": "Invalid"},
            expected_version=native["version"],
        )
    assert store.get_workspace_note("research", native["id"]) == native


def test_browser_message_reference_input_requires_distinct_bounded_workspace_ids():
    from pydantic import ValidationError

    from tldw_Server_API.app.api.v1.schemas.notes_schemas import NoteCreate, NoteUpdate

    fields = {"title": "Log", "content": "Evidence"}
    for schema in (NoteCreate, NoteUpdate):
        with pytest.raises(ValidationError):
            schema(**fields, research_workspace_message_ids=["orphan"])
        for invalid in ([""], ["trailing "], ["bad\0id"], ["id", "id"], ["x" * 1025], [str(n) for n in range(21)]):
            with pytest.raises(ValidationError):
                schema(**fields, research_workspace_id="research", research_workspace_message_ids=invalid)


def test_append_limits_apply_to_the_complete_workspace_link(db):
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_attachment

    store = db.workspace_store
    note_id = db.add_note("One library note", "Body")
    thread = db.add_conversation({"scope_type": "workspace", "workspace_id": "research", "title": "Thread"})
    messages = [
        db.add_message({"conversation_id": thread, "sender": "user", "content": str(index)}) for index in range(21)
    ]
    saved = browser_attachment(store, "research", note_id, "first", ["one"], None, message_ids=messages[:20])
    assert saved["message_ids"] == sorted(messages[:20])
    with pytest.raises(ConflictError):
        browser_attachment(store, "research", note_id, "second", ["two"], 1, message_ids=messages[20:])
    assert browser_attachment(store, "research", note_id, "third", ["one"], 1, message_ids=[messages[0]]) == saved


def test_archived_project_blocks_quick_note_links_and_edits(db):
    store = db.workspace_store
    note_id = str(uuid4())
    db.add_note("Original", "First body", note_id=note_id)
    linked = store.link_canonical_quick_note("research", note_id, owner_id="101")
    store.upsert_workspace("research", "Original name", archived=True)
    with pytest.raises(ConflictError, match="archived"):
        store.link_canonical_quick_note("research", str(uuid4()), owner_id="101")
    with pytest.raises(ConflictError, match="archived"):
        store.update_workspace_note("research", linked["id"], {"title": "Other"}, expected_version=linked["version"])
    assert store.get_workspace_note("research", linked["id"])["title"] == "Original"
