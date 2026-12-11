"""Trash purge on PostgreSQL, where one database holds every owner's notes (NL-06, #3101).

Empty Trash and the retention job's candidate query must stay inside the owner's
rows, and the age cutoff compares ``last_modified`` as ``timestamptz``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes.trash_purge import empty_trash, purge_trashed_notes

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

OWNER = "930001"
OTHER = "930002"


@pytest.fixture()
def owner_dbs(pg_database_config: DatabaseConfig) -> Iterator[tuple[CharactersRAGDB, CharactersRAGDB]]:
    backends = [DatabaseBackendFactory.create_backend(pg_database_config) for _ in range(2)]
    mine = CharactersRAGDB(db_path=":memory:", client_id=OWNER, backend=backends[0])
    theirs = CharactersRAGDB(db_path=":memory:", client_id=OTHER, backend=backends[1])
    try:
        yield mine, theirs
    finally:
        for database in (mine, theirs):
            database.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def _trashed(db: CharactersRAGDB, title: str, trashed_at: str | None = None) -> str:
    note_id = db.add_note(title=title, content=f"{title} body")
    assert db.soft_delete_note(note_id=note_id, expected_version=1) is True
    if trashed_at is not None:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE notes SET last_modified = CAST(? AS TIMESTAMPTZ) WHERE id = ? AND client_id = ?",
                (trashed_at, note_id, db.client_id),
            )
    return note_id


def test_postgres_empty_trash_purges_only_the_owners_notes(
    owner_dbs: tuple[CharactersRAGDB, CharactersRAGDB],
) -> None:
    mine, theirs = owner_dbs
    my_trashed = _trashed(mine, "Mine in Trash")
    my_live = mine.add_note(title="Mine live", content="keep")
    their_trashed = _trashed(theirs, "Theirs in Trash")

    result = empty_trash(mine, user_id=OWNER, sync_service=None)

    assert result.purged_ids == [my_trashed]
    assert mine.get_note_by_id(my_trashed, include_deleted=True) is None
    assert mine.get_note_by_id(my_live) is not None
    assert theirs.get_note_by_id(their_trashed, include_deleted=True) is not None


def test_postgres_trash_purge_candidates_respect_owner_and_age_cutoff(
    owner_dbs: tuple[CharactersRAGDB, CharactersRAGDB],
) -> None:
    mine, theirs = owner_dbs
    oldest = _trashed(mine, "Oldest", "2026-01-01T08:00:00+00:00")
    old = _trashed(mine, "Old", "2026-01-01T09:00:00.000Z")
    recent = _trashed(mine, "Recent", "2026-01-01T12:00:00Z")
    _trashed(theirs, "Theirs, old", "2025-06-01T00:00:00Z")
    live = mine.add_note(title="Live", content="never a candidate")
    with mine.transaction() as conn:
        conn.execute(
            "UPDATE notes SET last_modified = CAST(? AS TIMESTAMPTZ) WHERE id = ? AND client_id = ?",
            ("2025-01-01T00:00:00Z", live, OWNER),
        )

    candidates = mine.note_store.list_trash_purge_candidates(older_than="2026-01-01T10:30:00.000Z")

    assert [item["id"] for item in candidates] == [oldest, old]
    assert [item["id"] for item in mine.note_store.list_trash_purge_candidates(limit=1)] == [oldest]
    assert {item["id"] for item in mine.note_store.list_trash_purge_candidates()} == {oldest, old, recent}

    result = purge_trashed_notes(
        mine, user_id=OWNER, candidates=candidates, reason="retention_purged", sync_service=None
    )

    assert result.purged_ids == [oldest, old]
    assert mine.get_note_by_id(recent, include_deleted=True) is not None
    assert mine.get_note_by_id(live) is not None
    assert len(theirs.note_store.list_trash_purge_candidates()) == 1


def test_postgres_trash_purge_candidates_page_past_notes_left_in_trash(
    owner_dbs: tuple[CharactersRAGDB, CharactersRAGDB],
) -> None:
    mine, theirs = owner_dbs
    same_instant = sorted(_trashed(mine, f"Same {index}", "2026-01-01T08:00:00Z") for index in range(2))
    later = _trashed(mine, "Later", "2026-01-01T09:00:00Z")
    _trashed(theirs, "Theirs", "2026-01-01T08:30:00Z")

    pages: list[str] = []
    after = None
    while True:
        page = mine.note_store.list_trash_purge_candidates(older_than="2026-06-01T00:00:00Z", limit=1, after=after)
        if not page:
            break
        pages.extend(item["id"] for item in page)
        after = (page[-1]["last_modified"], page[-1]["id"])

    assert pages == [*same_instant, later]
