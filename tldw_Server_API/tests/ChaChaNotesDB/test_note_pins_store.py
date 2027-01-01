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

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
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


def _row_update_marker(db: CharactersRAGDB) -> Callable[[str], object]:
    """Return a reader whose value changes whenever an UPDATE touches the note's row.

    PostgreSQL writes a new row version, with a new ``xmin``, for every matched
    UPDATE, even one that changes no value. On SQLite a test trigger counts them.
    """
    if db.backend_type == BackendType.POSTGRESQL:
        return lambda note_id: db.execute_query(
            "SELECT xmin::text AS marker FROM notes WHERE id = ?", (note_id,)
        ).fetchone()["marker"]
    db.execute_query("CREATE TABLE test_note_updates (note_id TEXT PRIMARY KEY, n INTEGER NOT NULL)", commit=True)
    db.execute_query(
        "CREATE TRIGGER test_note_updates_count AFTER UPDATE ON notes BEGIN "
        "INSERT INTO test_note_updates (note_id, n) VALUES (OLD.id, 1) "
        "ON CONFLICT(note_id) DO UPDATE SET n = n + 1; END",
        commit=True,
    )

    def updates(note_id: str) -> int:
        row = db.execute_query("SELECT n FROM test_note_updates WHERE note_id = ?", (note_id,)).fetchone()
        return int(row["n"]) if row else 0

    return updates


def test_a_no_op_pin_or_unpin_writes_nothing(db_factory: Callable[..., CharactersRAGDB]) -> None:
    """An idempotent pin or unpin must not UPDATE the row.

    A matched UPDATE fires SQLite's ``notes_au`` FTS trigger and PostgreSQL's
    BEFORE UPDATE tsvector trigger, reindexing the note for nothing.
    """
    db = db_factory()
    store = db.note_store
    note_id = db.add_note(title="Plan", content="Body")
    marker = _row_update_marker(db)

    unwritten = marker(note_id)
    store.set_note_pinned(note_id, False)
    assert marker(note_id) == unwritten

    store.set_note_pinned(note_id, True)
    pinned = marker(note_id)
    assert pinned != unwritten  # the marker sees real writes
    store.set_note_pinned(note_id, True)
    assert marker(note_id) == pinned

    store.set_note_pinned(note_id, False)
    unpinned = marker(note_id)
    assert unpinned != pinned
    assert store.set_note_pinned(note_id, False)["pinned_at"] is None
    assert marker(note_id) == unpinned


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
    # Newest first: each later id is pinned strictly earlier, so pinned_at keeps the device's order.
    assert stamps[first] > stamps[second] > stamps[third]
    assert db.get_note_by_id(trashed, include_deleted=True)["pinned_at"] is None
    for note_id, snapshot in versions.items():
        assert _snapshot(db, note_id) == snapshot
    assert store.import_note_pins([]) == {"pinned": [], "already_pinned": [], "skipped": []}


# --- pinned-first order -------------------------------------------------------------------------------------------

# Title and created_at/last_modified of each note. Mixed case checks that title sorts ignore case.
_SORT_NOTES = {
    "alpha": "2026-01-03T00:00:00.000Z",
    "Bravo": "2026-01-05T00:00:00.000Z",
    "charlie": "2026-01-01T00:00:00.000Z",
    "Delta": "2026-01-06T00:00:00.000Z",
    "echo": "2026-01-02T00:00:00.000Z",
    "Foxtrot": "2026-01-04T00:00:00.000Z",
}
# Pinned most recently first. This order is neither ascending nor descending by title or by date,
# so a list that orders the pinned group by pin recency fails every case below.
_PINNED_NEWEST_FIRST = ["Bravo", "echo", "Delta"]
_PINNED_FIRST_ORDERS = {
    ("title", "asc"): ["Bravo", "Delta", "echo", "alpha", "charlie", "Foxtrot"],
    ("title", "desc"): ["echo", "Delta", "Bravo", "Foxtrot", "charlie", "alpha"],
    ("created_at", "asc"): ["echo", "Bravo", "Delta", "charlie", "alpha", "Foxtrot"],
    ("created_at", "desc"): ["Delta", "Bravo", "echo", "Foxtrot", "alpha", "charlie"],
    ("last_modified", "desc"): ["Delta", "Bravo", "echo", "Foxtrot", "alpha", "charlie"],
}


@pytest.mark.parametrize(("sort_by", "sort_order"), list(_PINNED_FIRST_ORDERS))
def test_pinned_first_keeps_the_requested_order_inside_both_groups(
    db_factory: Callable[..., CharactersRAGDB], sort_by: str, sort_order: str
) -> None:
    """Pinned notes come first, then the rest, each group in the requested order, across pages.

    This is the order the WebUI's local pins gave (a stable partition of the sorted list). Every
    query shape is checked: the plain list, a text search, and tag searches with and without text,
    which are ``SELECT DISTINCT`` on PostgreSQL (where every ORDER BY expression must be selected).
    """
    db = db_factory()
    keyword_id = db.add_keyword("baking")
    ids: dict[str, str] = {}
    for title, moment in _SORT_NOTES.items():
        note_id = db.add_note(title=title, content="sourdough levain")
        db.execute_query(
            "UPDATE notes SET created_at = ?, last_modified = ? WHERE id = ?", (moment, moment, note_id), commit=True
        )
        db.link_note_to_keyword(note_id, keyword_id)
        ids[title] = note_id
    store = db.note_store
    store.import_note_pins([ids[title] for title in _PINNED_NEWEST_FIRST])
    titles = {note_id: title for title, note_id in ids.items()}
    sort = {"sort_by": sort_by, "sort_order": sort_order, "pinned_first": True}
    shapes: dict[str, Callable[[int], list[dict]]] = {
        "list": lambda offset: store.list_notes(limit=4, offset=offset, **sort),
        "text search": lambda offset: store.search_notes("sourdough", limit=4, offset=offset, **sort),
        "tag search": lambda offset: store.search_notes_with_keywords(
            None, ["baking"], limit=4, offset=offset, **sort
        ),
        "tag and text search": lambda offset: store.search_notes_with_keywords(
            "sourdough", ["baking"], limit=4, offset=offset, **sort
        ),
    }

    for shape, fetch in shapes.items():
        pages = [fetch(0), fetch(4)]
        assert [len(page) for page in pages] == [4, 2], shape
        assert [titles[row["id"]] for page in pages for row in page] == _PINNED_FIRST_ORDERS[sort_by, sort_order], shape
