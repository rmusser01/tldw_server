"""``list_live_note_ids_in_window`` on PostgreSQL (#3558, #3101).

The Postgres branch compares TIMESTAMPTZ columns and adds an owner clause,
so it gets its own run: the window is inclusive, newest first, live notes
only, and another owner's notes never answer for this owner.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

UTC = timezone.utc


def _add(db: CharactersRAGDB, title: str, *, modified: str, created: str) -> str:
    note_id = db.add_note(title=title, content="body")
    db.execute_query(
        "UPDATE notes SET last_modified = ?, created_at = ? WHERE id = ?",
        (modified, created, note_id),
        commit=True,
    )
    return note_id


def test_postgres_time_window_seed(pg_database_config: DatabaseConfig) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="935801", backend=backend)
    other = CharactersRAGDB(db_path=":memory:", client_id="935802", backend=backend)
    try:
        at_start = _add(db, "At start", modified="2026-01-01T00:00:00Z", created="2020-01-01T00:00:00Z")
        newest = _add(db, "Newest", modified="2026-02-01T09:00:00+09:00", created="2026-01-15T00:00:00Z")
        created_last = _add(db, "Before", modified="2025-12-31T23:59:59Z", created="2026-01-20T00:00:00Z")
        _add(db, "After", modified="2026-02-01T00:00:01Z", created="2020-01-01T00:00:00Z")
        trashed = _add(db, "Trashed", modified="2026-01-10T00:00:00Z", created="2020-01-01T00:00:00Z")
        db.soft_delete_note(trashed, expected_version=1)
        db.execute_query(
            "UPDATE notes SET last_modified = ? WHERE id = ?",
            ("2026-01-10T00:00:00Z", trashed),
            commit=True,
        )
        _add(other, "Foreign", modified="2026-01-05T00:00:00Z", created="2026-01-05T00:00:00Z")
        store = db.note_graph_projection_store

        updated = store.list_live_note_ids_in_window(
            time_field="updated_at",
            start=datetime(2026, 1, 1, tzinfo=UTC),
            end=datetime(2026, 2, 1, tzinfo=UTC),
            limit=10,
        )
        created = store.list_live_note_ids_in_window(
            time_field="created_at",
            start=datetime(2026, 1, 1, tzinfo=UTC),
            end=None,
            limit=1,
        )

        assert updated == (newest, at_start)
        # Newest first by the window's own field.
        assert created == (created_last,)
    finally:
        db.close_all_connections()
        other.close_all_connections()
