"""Server-side note pins in the store (NL-10, decision 29).

A pin is ``notes.pinned_at``. Pinning and unpinning are idempotent and change
neither the note's ``version`` (its Sync object revision) nor
``last_modified``, and they write nothing to ``sync_log``. A missing, trashed
or another owner's note is "not found". The import of a device's local pins
keeps their order and never unpins.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def db_factory(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[..., CharactersRAGDB]]:
    """Open isolated databases (one per owner on a shared PostgreSQL) and close every handle."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    opened: list[CharactersRAGDB] = []

    def create(client_id: str = "940101") -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        path = tmp_path / ("pins.db" if config else f"pins-{client_id}.db")
        database = CharactersRAGDB(path, client_id=client_id, backend=backend)
        opened.append(database)
        return database

    try:
        yield create
    finally:
        for database in opened:
            database.close_all_connections()


def _sync_log_count(db: CharactersRAGDB, note_id: str) -> int:
    if not db.backend.table_exists("sync_log"):
        return 0
    row = db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log WHERE entity = ? AND entity_id = ?", ("notes", note_id)
    ).fetchone()
    return int(row["n"])


def _snapshot(db: CharactersRAGDB, note_id: str) -> tuple:
    note = db.get_note_by_id(note_id, include_deleted=True)
    return note["version"], note["last_modified"], note["title"], note["content"]


def test_pin_and_unpin_are_idempotent_and_leave_the_sync_object_alone(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    db = db_factory()
    store = db.note_store
    note_id = db.add_note(title="Plan", content="Body")
    before = _snapshot(db, note_id)
    logged = _sync_log_count(db, note_id)

    pinned = store.set_note_pinned(note_id, True)
    assert pinned["id"] == note_id
    assert pinned["pinned_at"] is not None
    assert pinned["version"] == before[0]
    assert db.get_note_by_id(note_id)["pinned_at"] == pinned["pinned_at"]

    again = store.set_note_pinned(note_id, True)
    assert again == pinned  # pinning again keeps the first pinned_at

    unpinned = store.set_note_pinned(note_id, False)
    assert unpinned == {"id": note_id, "pinned_at": None, "version": before[0]}
    assert store.set_note_pinned(note_id, False) == unpinned
    assert db.get_note_by_id(note_id)["pinned_at"] is None

    assert _snapshot(db, note_id) == before
    assert _sync_log_count(db, note_id) == logged


def test_pin_refuses_missing_and_trashed_notes(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    store = db.note_store
    trashed = db.add_note(title="Old", content="")
    db.soft_delete_note(trashed, expected_version=1)

    for note_id in ("no-such-note", trashed):
        for pinned in (True, False):
            with pytest.raises(ConflictError, match="not found"):
                store.set_note_pinned(note_id, pinned)
    assert db.get_note_by_id(trashed, include_deleted=True)["pinned_at"] is None


def test_pin_refuses_another_owners_note(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory("940101")
    other = db_factory("940102")
    foreign = other.add_note(title="Theirs", content="")
    with pytest.raises(ConflictError, match="not found"):
        db.note_store.set_note_pinned(foreign, True)
    assert other.get_note_by_id(foreign)["pinned_at"] is None
    assert db.note_store.import_note_pins([foreign]) == {"pinned": [], "already_pinned": [], "skipped": [foreign]}


def test_import_keeps_the_given_order_skips_and_never_unpins(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    store = db.note_store
    first, second, third, kept = (db.add_note(title=f"N{i}", content="") for i in range(4))
    trashed = db.add_note(title="Trashed", content="")
    db.soft_delete_note(trashed, expected_version=1)
    kept_pin = store.set_note_pinned(kept, True)["pinned_at"]
    versions = {note_id: _snapshot(db, note_id) for note_id in (first, second, third, kept)}

    result = store.import_note_pins([first, "missing", second, kept, trashed, third, first])

    assert result == {
        "pinned": [first, second, third],
        "already_pinned": [kept],
        "skipped": ["missing", trashed],
    }
    stamps = {note_id: db.get_note_by_id(note_id)["pinned_at"] for note_id in (first, second, third, kept)}
    assert stamps[kept] == kept_pin
    # Newest first: each later id is pinned strictly earlier, so pinned-first lists keep the order.
    assert stamps[first] > stamps[second] > stamps[third]
    assert db.get_note_by_id(trashed, include_deleted=True)["pinned_at"] is None
    for note_id, snapshot in versions.items():
        assert _snapshot(db, note_id) == snapshot
    assert store.import_note_pins([]) == {"pinned": [], "already_pinned": [], "skipped": []}
