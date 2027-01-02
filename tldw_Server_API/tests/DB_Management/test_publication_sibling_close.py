"""Real shared-backend sibling close preflight and inactive parity."""

import sqlite3

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory, is_factory_managed_backend
from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory
from tldw_Server_API.tests.DB_Management import test_publication_connection_controls as controls


@pytest.fixture(params=["media", "collections"])
def sibling_owner(request, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = DatabasePaths.get_media_db_path(772)
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
    )
    db = CharactersRAGDB(path, client_id="sibling-owner", backend=backend)
    db.workspace_store.upsert_workspace("existing", "Existing")
    if request.param == "media":
        sibling = MediaDbFactory(str(path), "sibling-owner", backend=db.backend)
    else:
        sibling = CollectionsDatabase.for_user(772)
        assert sibling._owns_backend
    try:
        yield db, sibling
    finally:
        sibling.close()
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_sibling_refusal_preserves_fields_and_fresh_reuse(sibling_owner):
    db, sibling = sibling_owner
    backend = db.backend
    raw = db.get_connection()
    pool = backend.get_pool()
    before = controls._workspace_snapshot(db)
    assert is_factory_managed_backend(backend)
    assert sibling.backend is backend
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            admission = raw._publication_control
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                sibling.close()
            assert sibling.backend is backend
            if isinstance(sibling, CollectionsDatabase):
                assert sibling._owns_backend
            assert raw._publication_control is admission
            assert db._connection_state().publication_admission is admission
            assert not pool._closed and not backend._retired
            assert db.get_connection() is raw
    controls._assert_native_rollback_released_writer(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    sibling.close()
    sibling.close()
    if isinstance(sibling, MediaDbFactory):
        assert sibling.backend is None
    else:
        assert not sibling._owns_backend
        assert sibling.backend is backend
    assert db.get_connection() is raw
    assert not pool._closed
    assert controls._sqlite_observer_ids(db) == ["existing", "fresh"]


def test_sqlite_sibling_inactive_close_keeps_managed_pool(sibling_owner):
    db, sibling = sibling_owner
    backend = db.backend
    raw = db.get_connection()
    sibling.close()
    sibling.close()
    assert db.get_connection() is raw
    assert not backend.get_pool()._closed
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert controls._sqlite_observer_ids(db) == ["existing", "fresh"]


def test_sqlite_media_inactive_unmanaged_close_closes_native_pool(tmp_path):
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "unmanaged.db")))
    pool = backend.get_pool()
    raw = pool.get_connection()
    sibling = MediaDbFactory(str(tmp_path / "unmanaged.db"), "unmanaged", backend=backend)
    assert not is_factory_managed_backend(backend)
    sibling.close()
    sibling.close()
    assert sibling.backend is None
    assert pool._closed
    with pytest.raises(sqlite3.ProgrammingError):
        raw.execute("SELECT 1")


def test_sqlite_media_unmanaged_refusal_preserves_fields_until_inactive_close(tmp_path):
    path = tmp_path / "unmanaged-owner.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    db = CharactersRAGDB(path, client_id="unmanaged-owner", backend=backend)
    sibling = MediaDbFactory(str(path), "unmanaged-owner", backend=backend)
    raw = db.get_connection()
    pool = backend.get_pool()
    db.workspace_store.upsert_workspace("existing", "Existing")
    before = controls._workspace_snapshot(db)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                with pytest.raises(PublicationControlError):
                    sibling.close()
                assert sibling.backend is backend
                assert not pool._closed
                assert db.get_connection() is raw
        controls._assert_native_rollback_released_writer(db, before)
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("fresh", "Fresh")
        assert controls._sqlite_observer_ids(db) == ["existing", "fresh"]
        db.close_connection()
        sibling.close()
        assert sibling.backend is None
        assert pool._closed
    finally:
        db.close_all_connections()
        sibling.close()


def test_sqlite_collections_supplied_unmanaged_nonowner_close_is_noop(tmp_path):
    path = tmp_path / "unmanaged-collections.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    db = CharactersRAGDB(path, client_id="unmanaged-owner", backend=backend)
    supplied = CollectionsDatabase.from_backend(772, backend)
    raw = db.get_connection()
    db.workspace_store.upsert_workspace("existing", "Existing")
    try:
        with db._keyword_publication():
            supplied.close()
            assert supplied.backend is backend
            assert not supplied._owns_backend
            assert db.get_connection() is raw
            db.workspace_store.upsert_workspace("published", "Published")
        assert controls._sqlite_observer_ids(db) == ["existing", "published"]
        supplied.close()
        assert not backend.get_pool()._closed
    finally:
        db.close_all_connections()


def test_sqlite_collections_supplied_nonowner_close_is_noop(sibling_owner):
    db, sibling = sibling_owner
    supplied = CollectionsDatabase.from_backend(772, db.backend)
    raw = db.get_connection()
    with db._keyword_publication():
        supplied.close()
        assert supplied.backend is db.backend
        assert not supplied._owns_backend
        assert db.get_connection() is raw
        db.workspace_store.upsert_workspace("published", "Published")
    assert controls._sqlite_observer_ids(db) == ["existing", "published"]
