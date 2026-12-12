"""A native Trash storage label must never become a different prompt's identity."""

from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management import prompt_artifact_exchange as exchange
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.exceptions import PromptsConflictError


@pytest.fixture
def library(tmp_path):
    db = PromptsDatabase(tmp_path / "library.db", "native")
    db.user_id = "user"
    binding = ("home", "laptop")
    epoch = exchange.selection(db, *binding)["owner_epoch"]
    exchange.selection(db, *binding, enable_epoch=epoch)
    try:
        yield db, (*binding, epoch)
    finally:
        db.close()


def _items(db, scope):
    return {item["id"]: item for item in exchange.scan(db, *scope, None, 20)["items"]}


@pytest.mark.parametrize("overwrite", [False, True])
def test_creating_a_literal_trash_label_keeps_the_archived_prompt(library, overwrite):
    db, scope = library
    archived_id, archived, _ = db.add_prompt("Travel", None, "Original", keywords=["Map"])
    assert db.soft_delete_prompt(archived_id)
    before = _items(db, scope)[archived]
    history = db.get_prompt_versions(archived_id)
    assert db.fetch_prompt_details("Deleted-Travel", include_deleted=True) is None
    assert db.get_prompt_by_name("Travel", include_deleted=True)["name"] == "Travel"

    active_id, active, _ = db.add_prompt("Deleted-Travel", None, "New", overwrite=overwrite)
    assert active_id != archived_id and active != archived
    assert db.get_prompt_by_name("Deleted-Travel", include_deleted=True)["uuid"] == active
    archived_row = db.fetch_prompt_details("Travel", include_deleted=True)
    assert (archived_row["uuid"], archived_row["keywords"], bool(archived_row["deleted"])) == (archived, ["Map"], True)
    assert db.get_prompt_versions(archived_id) == history
    assert _items(db, scope)[archived] == before


def test_overwrite_finds_the_unique_original_even_if_another_trash_row_occupies_that_name(library):
    db, scope = library
    literal_id, literal, _ = db.add_prompt("Deleted-Travel", None, "Literal", keywords=["Route"])
    assert db.soft_delete_prompt(literal_id)
    original_id, original, _ = db.add_prompt("Travel", None, "Original", keywords=["Map"])
    assert db.soft_delete_prompt(original_id)
    before = _items(db, scope)[original]
    assert db.fetch_prompt_details("Deleted-Travel", include_deleted=True)["uuid"] == literal
    restored_id, restored, _ = db.add_prompt("Deleted-Travel", None, "Restored", overwrite=True)
    assert (restored_id, restored) == (literal_id, literal)
    assert db.fetch_prompt_details(literal)["keywords"] == ["Route"]
    assert _items(db, scope)[original] == before


def test_native_rename_can_take_a_trash_label_and_active_names_still_conflict(library):
    db, scope = library
    archived_id, archived, _ = db.add_prompt("Travel", None, "Original")
    db.soft_delete_prompt(archived_id)
    before = _items(db, scope)[archived]
    active_id, active, _ = db.add_prompt("Trip", None, "Active")
    db.update_prompt_by_id(active_id, {"name": "Deleted-Travel"})
    assert db.get_prompt_by_name("Deleted-Travel")["uuid"] == active
    with pytest.raises(PromptsConflictError):
        db.update_prompt_by_id(archived_id, {"name": "Deleted-Travel"})
    assert _items(db, scope)[archived] == before


def test_incoming_alias_claim_rolls_back_on_keyword_conflict_and_keeps_the_trash_head(library):
    db, scope = library
    archived_id, archived, _ = db.add_prompt("Travel", None, "Original", keywords=["Map"])
    db.soft_delete_prompt(archived_id)
    before = _items(db, scope)[archived]
    incoming = dict(before["record"], name="Deleted-Travel", deleted=False)
    active = str(uuid4())
    with pytest.raises(PromptsConflictError):
        exchange.put(db, *scope, active, str(uuid4()), None, dict(incoming, keywords=["map"]))
    physical = db.get_connection().execute("SELECT name FROM Prompts WHERE uuid=?", (archived,)).fetchone()[0]
    assert physical == "Deleted-Travel"
    receipt = exchange.put(db, *scope, active, str(uuid4()), None, incoming)
    assert receipt["id"] == active and db.get_prompt_by_name("Deleted-Travel")["uuid"] == active
    assert _items(db, scope)[archived] == before


def test_ambiguous_authored_tombstones_require_id_and_unwitnessed_aliases_are_held(library):
    db, _ = library
    first, _, _ = db.add_prompt("Travel", None, "First")
    db.soft_delete_prompt(first)
    second, _, _ = db.add_prompt("Travel", None, "Second")
    db.soft_delete_prompt(second)
    assert db.get_prompt_by_name("Travel", include_deleted=True) is None
    with pytest.raises(PromptsConflictError):
        db.add_prompt("Travel", None, None, overwrite=True)
    # A migrated tombstone without a proven authored name has no safe target for a by-name write.
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM prompt_artifact_trash WHERE prompt_uuid=(SELECT uuid FROM Prompts WHERE id=?)", (first,)
        )
    with pytest.raises(PromptsConflictError):
        db.add_prompt("Deleted-Travel", None, None, overwrite=True)
    assert db.get_prompt_by_name("Deleted-Travel", include_deleted=True) is None
    assert db.get_prompt_by_id(first, include_deleted=True)["deleted"]
