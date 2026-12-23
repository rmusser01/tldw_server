"""The window seed query behind the Notes graph recency filter (#3558, #3101).

``list_live_note_ids_in_window`` selects the owner's live notes whose
timestamp falls in a window, newest first, so a library over the All-notes
cap can still be graphed by time. Notes keep timestamps in more than one
text form on SQLite, so the window compares instants, not strings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit

UTC = timezone.utc


@pytest.fixture()
def graph_db(tmp_path: Path) -> CharactersRAGDB:
    db = CharactersRAGDB(str(tmp_path / "graph-time-window.db"), client_id="owner-1")
    try:
        yield db
    finally:
        db.close_connection()


def _add(db: CharactersRAGDB, title: str, *, modified: str, created: str = "2020-01-01 00:00:00") -> str:
    note_id = db.add_note(title=title, content="body")
    db.execute_query(
        "UPDATE notes SET last_modified = ?, created_at = ? WHERE id = ?",
        (modified, created, note_id),
        commit=True,
    )
    return note_id


def _window(db: CharactersRAGDB, **kwargs) -> tuple[str, ...]:
    return db.note_graph_projection_store.list_live_note_ids_in_window(**kwargs)


def test_lists_live_notes_in_the_window_newest_first(graph_db: CharactersRAGDB) -> None:
    older = _add(graph_db, "Older", modified="2026-03-01T08:00:00.000Z")
    # The column default's form: no "T", no offset, read as UTC.
    newer = _add(graph_db, "Newer", modified="2026-03-02 08:00:00")
    _add(graph_db, "Before", modified="2025-12-31T23:59:59.999Z")
    trashed = _add(graph_db, "Trashed", modified="2026-03-03T08:00:00.000Z")
    graph_db.soft_delete_note(trashed, expected_version=1)

    ids = _window(
        graph_db,
        time_field="updated_at",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=None,
        limit=10,
    )

    assert ids == (newer, older)


def test_bounds_are_inclusive_instants(graph_db: CharactersRAGDB) -> None:
    at_start = _add(graph_db, "At start", modified="2026-01-01T00:00:00.000Z")
    # 09:00 at +09:00 is midnight UTC: the same instant as the end bound.
    at_end = _add(graph_db, "At end", modified="2026-02-01T09:00:00+09:00")
    _add(graph_db, "After end", modified="2026-02-01T00:00:00.001Z")

    ids = _window(
        graph_db,
        time_field="updated_at",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 2, 1, tzinfo=UTC),
        limit=10,
    )

    assert set(ids) == {at_start, at_end}


def test_created_at_window_reads_created_at(graph_db: CharactersRAGDB) -> None:
    created_recently = _add(graph_db, "New", modified="2020-01-01 00:00:00", created="2026-03-01 00:00:00")
    _add(graph_db, "Edited recently", modified="2026-03-01 00:00:00", created="2020-01-01 00:00:00")

    ids = _window(
        graph_db,
        time_field="created_at",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=None,
        limit=10,
    )

    assert ids == (created_recently,)


def test_limit_keeps_the_most_recent(graph_db: CharactersRAGDB) -> None:
    ids_by_day = {day: _add(graph_db, f"Day {day}", modified=f"2026-03-{day:02d} 00:00:00") for day in range(1, 6)}

    ids = _window(graph_db, time_field="updated_at", start=None, end=None, limit=2)

    assert ids == (ids_by_day[5], ids_by_day[4])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_field": "deleted_at", "start": None, "end": None, "limit": 1},
        {"time_field": "updated_at", "start": None, "end": None, "limit": 0},
        {"time_field": "updated_at", "start": None, "end": None, "limit": 1_002},
    ],
)
def test_rejects_unknown_fields_and_unbounded_limits(graph_db: CharactersRAGDB, kwargs) -> None:
    with pytest.raises(ValueError):
        _window(graph_db, **kwargs)
