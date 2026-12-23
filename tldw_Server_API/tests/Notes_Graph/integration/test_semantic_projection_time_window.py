"""The semantic projection's time window compares instants (#3558 review, #3101).

``filter_projection_note_ids`` keeps semantic neighbours inside the graph's
time window. It compared the timestamp column with a raw ``datetime``: on
SQLite that is a text comparison, and the app's ``2026-03-01T12:00:00.000Z``
sorts after the adapted ``2026-03-01 23:59:59+00:00``, so a note from the end
day was dropped and one from earlier on the start day was kept. On PostgreSQL
a bound without an offset was read in the session time zone, while the graph
API defines it as UTC.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

from .test_semantic_publication import (
    DATASET_ID,
    NOTE_ID,
    NOW,
    OWNER_ID,
    _prepare_ready_generation,
)

pytestmark = pytest.mark.integration

UTC = timezone.utc


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def semantic_db(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    path = ":memory:" if backend is not None else str(tmp_path / "semantic-window.sqlite")
    db = CharactersRAGDB(path, client_id=OWNER_ID, backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _indexed_note_modified_at(db: CharactersRAGDB, modified: str) -> str:
    resolved, pending, _integrity = _prepare_ready_generation(db)
    assert (
        db.note_semantic_store.activate_generation(
            dataset_id=DATASET_ID,
            generation_id=pending.id,
            expected_configuration_revision=resolved.configuration_revision,
            publication_receipt="projection-window-v1",
            now=NOW,
        )
        is not None
    )
    db.execute_query("UPDATE notes SET last_modified = ? WHERE id = ?", (modified, NOTE_ID), commit=True)
    return pending.id


def _admitted(db: CharactersRAGDB, generation_id: str, **window) -> bool:
    return NOTE_ID in db.note_semantic_store.filter_projection_note_ids(
        dataset_id=DATASET_ID,
        generation_id=generation_id,
        note_ids=(NOTE_ID,),
        **window,
    )


def test_the_end_bound_keeps_a_note_from_earlier_that_day(semantic_db: CharactersRAGDB) -> None:
    generation_id = _indexed_note_modified_at(semantic_db, "2026-03-01T12:00:00.000Z")

    assert _admitted(semantic_db, generation_id, time_range_end=datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC))
    assert not _admitted(semantic_db, generation_id, time_range_end=datetime(2026, 3, 1, 11, 59, 59, tzinfo=UTC))


def test_the_start_bound_drops_a_note_from_earlier_that_day(semantic_db: CharactersRAGDB) -> None:
    generation_id = _indexed_note_modified_at(semantic_db, "2026-03-01T08:00:00.000Z")

    assert not _admitted(semantic_db, generation_id, time_range_start=datetime(2026, 3, 1, 12, tzinfo=UTC))
    assert _admitted(semantic_db, generation_id, time_range_start=datetime(2026, 3, 1, 8, tzinfo=UTC))


def test_a_bound_without_an_offset_is_utc(semantic_db: CharactersRAGDB) -> None:
    generation_id = _indexed_note_modified_at(semantic_db, "2026-03-01T12:00:00.000Z")
    if semantic_db.backend_type == BackendType.POSTGRESQL:
        # A session zone ahead of UTC would read 12:00 as 23:00 UTC the day before.
        semantic_db.execute_query("SET TIME ZONE 'Pacific/Auckland'", commit=True)

    assert _admitted(semantic_db, generation_id, time_range_end=datetime(2026, 3, 1, 12, 0))
    assert _admitted(semantic_db, generation_id, time_range_start="2026-03-01T12:00:00")
