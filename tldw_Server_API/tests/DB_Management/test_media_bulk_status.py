"""Exercise bounded Workspace readiness reads against both supported Media backends."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.mark.integration
@pytest.mark.parametrize("backend_name", ["sqlite", "postgresql"])
def test_bulk_status_reads_only_active_media_in_bounded_batches(request, monkeypatch, backend_name):
    backend = None
    if backend_name == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(":memory:", client_id="1", backend=backend)
    try:
        ids = []
        for label in ("visible", "deleted", "trash", "other"):
            media_id, _, _ = db.add_media_with_keywords(
                title=label,
                content=f"Text for {label}",
                media_type="document",
                url=f"file:///{label}.txt",
                keywords=[],
            )
            ids.append(media_id)
        visible, deleted, trash, other = ids
        db.execute_query("UPDATE Media SET version = version + 1, deleted = 1 WHERE id = ?", (deleted,))
        db.execute_query("UPDATE Media SET version = version + 1, is_trash = 1 WHERE id = ?", (trash,))
        if backend:
            db.execute_query("UPDATE Media SET version = version + 1, owner_user_id = 2 WHERE id = ?", (other,))
        expected = {visible: db.get_media_status_by_id(visible)}
        if not backend:
            expected[other] = db.get_media_status_by_id(other)
        calls = []
        execute = db.execute_query

        def record(query, params):
            calls.append(params)
            return execute(query, params)

        monkeypatch.setattr(db, "execute_query", record)
        assert api.get_media_status_by_ids(db, []) == {}
        assert not calls
        requested = [*ids, visible, *range(10000, 10996)]
        assert api.get_media_status_by_ids(db, requested) == expected
        assert len(calls) == 2
        assert max(map(len, calls)) <= 999
        assert sum(map(len, calls)) == 1000 + (2 if backend else 0)
    finally:
        db.close_connection()
        if backend:
            backend.get_pool().close_all()


@pytest.mark.unit
def test_readiness_preserves_successful_batches_after_an_unavailable_page(monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    db = MediaDatabase(":memory:", client_id="1")
    try:
        visible, _, _ = db.add_media_with_keywords(
            title="visible", content="Available", media_type="document", url="file:///visible.txt", keywords=[]
        )
        expected = db.get_media_status_by_id(visible)
        execute = db.execute_query

        def unavailable_first_page(query, params):
            if visible not in params:
                raise DatabaseError("Temporary read failure")
            return execute(query, params)

        monkeypatch.setattr(db, "execute_query", unavailable_first_page)
        assert api.get_media_status_by_ids(db, [*range(1000, 1500), visible]) == {visible: expected}
    finally:
        db.close_connection()


@pytest.mark.integration
@pytest.mark.parametrize("backend_name", ["sqlite", "postgresql"])
def test_out_of_range_ids_do_not_discard_valid_readiness(request, backend_name):
    backend = None
    if backend_name == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(":memory:", client_id="1", backend=backend)
    try:
        visible, _, _ = db.add_media_with_keywords(
            title="visible", content="Available", media_type="document", url="file:///active.txt", keywords=[]
        )
        expected = {visible: db.get_media_status_by_id(visible)}
        assert api.get_media_status_by_ids(db, [2**63, visible, -(2**63) - 1]) == expected
        assert api.get_media_status_by_ids(db, [True, False]) == {}
    finally:
        db.close_connection()
        if backend:
            backend.get_pool().close_all()
