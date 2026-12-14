"""A tags-only relink advances the note version, on SQLite and PostgreSQL (#3157).

PATCH checks expected-version before it relinks, so the rollback below covers the
race that check cannot: another write lands between the check and the relink.
These tests drive the relink through ``_sync_note_organization``, the helper the
PATCH endpoint uses, with a version that has gone stale.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "notes.db", client_id="930010", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


def _tag(db: CharactersRAGDB, note_id: str, keyword: str) -> None:
    existing = db.get_keyword_by_text(keyword)
    keyword_id = existing["id"] if existing else db.add_keyword(keyword)
    db.link_note_to_keyword(note_id, keyword_id)


def _tags(db: CharactersRAGDB, note_id: str) -> list[str]:
    return sorted(row["keyword"] for row in db.get_keywords_for_note(note_id))


def _version(db: CharactersRAGDB, note_id: str) -> int:
    note = db.get_note_by_id(note_id)
    assert note is not None
    return int(note["version"])


def test_stale_bump_note_version_raises_and_keeps_the_version(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")

    assert db.note_store.bump_note_version(note_id, 1) == 2
    with pytest.raises(ConflictError):
        db.note_store.bump_note_version(note_id, 1)

    assert _version(db, note_id) == 2


def test_stale_tags_only_relink_rolls_back_its_keyword_links(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    _tag(db, note_id, "Alpha")

    first = notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Beta"], folder_paths=None, bump_from_version=1
    )
    assert first is not None and first["failed_count"] == 0
    assert (_tags(db, note_id), _version(db, note_id)) == (["Beta"], 2)

    # A second client that also read version 1 relinks after the first one won.
    with pytest.raises(ConflictError):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=["Gamma"], folder_paths=None, bump_from_version=1
        )

    assert (_tags(db, note_id), _version(db, note_id)) == (["Beta"], 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["note", "collection"])
async def test_tag_created_concurrently_before_the_relink_still_links(
    db: CharactersRAGDB, monkeypatch, collection_patch, target: str
) -> None:
    """Another request creates the tag between our lookup and our insert.

    On PostgreSQL the losing insert raises a unique violation, which aborts the
    transaction it runs in. Notes resolve rows before the relink transaction and
    collection replacements isolate the insert with a savepoint.
    """
    db.add_keyword("Gamma")  # the other request's row
    lookup = db.keyword_store.get_keyword_by_text
    misses = {"left": 2}

    def stale_lookup(keyword_text: str):
        # Our existence check and add_keyword's own check both ran before the other insert.
        if keyword_text.strip().lower() == "gamma" and misses["left"] > 0:
            misses["left"] -= 1
            return None
        return lookup(keyword_text)

    monkeypatch.setattr(db.keyword_store, "get_keyword_by_text", stale_lookup)

    if target == "collection":
        collection = db.add_keyword_collection("Research")
        updated = await collection_patch(collection, 1, keywords=["Gamma"])
        assert misses["left"] == 0
        assert updated["version"] == 2
        assert [row["keyword"] for row in updated["keywords"]] == ["Gamma"]
        return

    note_id = db.add_note(title="Tagged", content="Body")
    summary = notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Gamma"], folder_paths=None, bump_from_version=1
    )

    assert misses["left"] == 0
    assert summary is not None and summary["failed_count"] == 0
    assert (_tags(db, note_id), _version(db, note_id)) == (["Gamma"], 2)


def test_relink_creates_new_tags_before_its_transaction_opens(tmp_path, monkeypatch) -> None:
    """Creation is idempotent by identity, so it needs no lock; only link, unlink and bump do."""
    database = CharactersRAGDB(tmp_path / "notes.db", client_id="930011")
    try:
        note_id = database.add_note(title="Tagged", content="Body")
        add_keyword = database.add_keyword
        in_transaction: list[bool] = []

        def spy_add_keyword(keyword_text: str):
            in_transaction.append(database.get_connection().in_transaction)
            return add_keyword(keyword_text)

        monkeypatch.setattr(database, "add_keyword", spy_add_keyword)

        notes_endpoint._sync_note_organization(
            database, note_id=note_id, keywords=["Delta"], folder_paths=None, bump_from_version=1
        )

        assert in_transaction == [False]
        assert _tags(database, note_id) == ["Delta"]
    finally:
        database.close_all_connections()


def test_linking_or_unlinking_one_keyword_advances_the_version_when_the_links_change(
    db: CharactersRAGDB,
) -> None:
    """The single-tag routes are edits too (W5-6), and a no-op leaves the version alone."""
    note_id = db.add_note(title="Tagged", content="Body")
    keyword_id = db.add_keyword("Alpha")

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)
    assert (_tags(db, note_id), _version(db, note_id)) == (["Alpha"], 2)
    assert not notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)
    assert _version(db, note_id) == 2

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=False)
    assert (_tags(db, note_id), _version(db, note_id)) == ([], 3)
    assert not notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=False)
    assert _version(db, note_id) == 3


def test_a_single_tag_relink_racing_an_edit_still_links_and_advances(db: CharactersRAGDB, monkeypatch) -> None:
    """The single-tag routes take no expected-version, so an edit that commits just
    before their version write must not fail them: the version moves on from there."""
    note_id = db.add_note(title="Tagged", content="Body")
    keyword_id = db.add_keyword("Alpha")
    edited = False

    def edit_first(write):
        def wrapper(*args, **kwargs):
            nonlocal edited
            if not edited:
                edited = True
                db.update_note(note_id, {"content": "Edited elsewhere"}, expected_version=1)
            return write(*args, **kwargs)

        return wrapper

    # Whichever write the route uses to move the version, another edit lands just before it.
    for name in ("bump_note_version", "advance_note_version"):
        if hasattr(db.note_store, name):
            monkeypatch.setattr(db.note_store, name, edit_first(getattr(db.note_store, name)))

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)

    assert edited
    assert (_tags(db, note_id), _version(db, note_id)) == (["Alpha"], 3)
    assert db.get_note_by_id(note_id)["content"] == "Edited elsewhere"


@pytest.fixture
def collection_patch(db: CharactersRAGDB, monkeypatch):
    """Exercise the non-Sync endpoint against the real store on each backend."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.schemas.notes_schemas import KeywordCollectionUpdate
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    monkeypatch.setattr(notes_endpoint, "_active_notes_sync_service", lambda user: None)
    limiter = AsyncMock()
    limiter.check_user_rate_limit.return_value = (True, {})

    async def patch(collection_id: int, version: int | None, **fields):
        return await notes_endpoint.update_keyword_collection_endpoint(
            collection_id=collection_id,
            collection_in=KeywordCollectionUpdate.model_validate(fields),
            expected_version=version,
            db=db,
            current_user=User(id=db.client_id, username="editor"),
            rate_limiter=limiter,
        )

    return patch


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_read", [False, True], ids=["stale-header", "racing-write"])
async def test_collection_patch_conflicts_without_changing_winning_links(
    db, collection_patch, monkeypatch, stale_read: bool
) -> None:
    collection = db.add_keyword_collection("Research")
    db.link_collection_to_keyword(collection, db.add_keyword("Old"))
    lookup = db.get_keyword_collection_by_id
    original = lookup(collection)

    winner = await collection_patch(collection, 1, keywords="Beta, beta")
    if stale_read:
        # Both requests read version 1 before the winner committed. Only the DB check can detect this.
        monkeypatch.setattr(db, "get_keyword_collection_by_id", lambda collection_id: original)
    with pytest.raises(HTTPException) as stale:
        await collection_patch(collection, 1, keywords=["Gamma"])

    assert stale.value.status_code == 409
    assert winner["version"] == lookup(collection)["version"] == 2
    assert [row["keyword"] for row in db.get_keywords_for_collection(collection)] == ["Beta"]
    assert db.get_keyword_by_text("Gamma") is None


@pytest.mark.asyncio
async def test_collection_patch_checks_metadata_and_empty_replacements(db, collection_patch) -> None:
    collection = db.add_keyword_collection("Research")
    mixed = await collection_patch(collection, 1, name="Mixed", keywords=["Beta"])
    assert (mixed["name"], mixed["version"]) == ("Mixed", 2)

    renamed = await collection_patch(collection, 2, name="Renamed")
    assert (renamed["name"], renamed["version"]) == ("Renamed", 3)
    assert [row["keyword"] for row in renamed["keywords"]] == ["Beta"]

    cleared = await collection_patch(collection, None, keywords=[])
    assert (cleared["name"], cleared["version"], cleared["keywords"]) == ("Renamed", 4, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["link", "reload"])
async def test_collection_patch_rolls_back_metadata_and_membership_on_failure(
    db, collection_patch, monkeypatch, failure: str
) -> None:
    from unittest.mock import Mock

    collection = db.add_keyword_collection("Original")
    db.link_collection_to_keyword(collection, db.add_keyword("Old"))

    lookup = db.get_keywords_for_collection
    error = ConflictError("Keyword changed", entity="keyword_collections", entity_id=collection)
    if failure == "link":
        monkeypatch.setattr(db, "link_collection_to_keyword", Mock(side_effect=error))
    else:
        # A failed PostgreSQL read aborts the transaction, even while building the response.
        monkeypatch.setattr(db, "get_keywords_for_collection", Mock(side_effect=[lookup(collection), error]))
    with pytest.raises(HTTPException) as conflict:
        await collection_patch(collection, 1, name="Changed", keywords=["New"])

    assert conflict.value.status_code == 409
    current = db.get_keyword_collection_by_id(collection)
    assert (current["name"], current["version"]) == ("Original", 1)
    assert [row["keyword"] for row in lookup(collection)] == ["Old"]
    assert db.get_keyword_by_text("New") is None
