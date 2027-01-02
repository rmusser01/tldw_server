"""Concurrent variants of the conference collection ordinal and duplicate contract."""

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture
def isolated_single_user_env(tmp_path):
    """Isolate AuthNZ/user DB env vars and reset settings without inflating test mock density."""
    overrides = {
        "TEST_MODE": "true",
        "AUTH_MODE": "single_user",
        "SINGLE_USER_API_KEY": "test-api-key-12345",
        "DATABASE_URL": f"sqlite:///{tmp_path / 'authnz_ordinals.db'}",
        "USER_DB_BASE_DIR": str(tmp_path / "user_dbs"),
    }
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    reset_settings()
    try:
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        reset_settings()


@contextlib.contextmanager
def _synchronized_competing_writers(left, right, paused, resume, competing):
    """Synchronize two backend writers cleanly without monkeypatch calls in the test body."""
    orig_left_execute = left.backend.execute
    orig_right_execute = right.backend.execute
    orig_right_transaction = right.backend.transaction

    def hold_insert(query, *args, **kwargs):
        if "INSERT INTO media_collection_items" in query:
            paused.set()
            if not resume.wait(10):
                raise TimeoutError("first append was not released")
        return orig_left_execute(query, *args, **kwargs)

    def observe_write(query, *args, **kwargs):
        if "FOR UPDATE" in query or query.lstrip().startswith(
            ("INSERT INTO media_collection_items", "UPDATE media_collection_items")
        ):
            competing.set()
        return orig_right_execute(query, *args, **kwargs)

    left.backend.execute = hold_insert
    right.backend.execute = observe_write
    patched_transaction = right.backend.backend_type == BackendType.SQLITE
    if patched_transaction:
        # BEGIN IMMEDIATE can block before any statement inside the transaction.
        def observe_transaction(*args, **kwargs):
            competing.set()
            return orig_right_transaction(*args, **kwargs)

        right.backend.transaction = observe_transaction
    try:
        yield
    finally:
        patched = [
            (left.backend, "execute", orig_left_execute),
            (right.backend, "execute", orig_right_execute),
        ]
        if patched_transaction:
            patched.append((right.backend, "transaction", orig_right_transaction))
        for obj, attr, orig in patched:
            if attr in obj.__dict__:
                delattr(obj, attr)
            else:
                setattr(obj, attr, orig)


@pytest.fixture(params=["sqlite", "postgres"])
def writers(request, tmp_path):
    """Use distinct pools against one file or the fixture's restricted PostgreSQL database."""
    if request.param == "postgres":
        first = request.getfixturevalue("pg_restricted_backend")
        second = DatabaseBackendFactory.create_backend(first.config)
    else:
        # The factory deliberately shares SQLite backends for the same path.
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "ordinals.db"))
        first, second = SQLiteBackend(config), SQLiteBackend(config)
    try:
        yield CollectionsDatabase.from_backend("41", first), CollectionsDatabase.from_backend("41", second)
    finally:
        second.get_pool().close_all()
        if request.param == "sqlite":
            first.get_pool().close_all()


def client_for(db):
    from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.media.collections import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/media")
    app.dependency_overrides[get_collections_db_for_user] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("mode", ["automatic", "explicit", "reorder", "different_parents"])
def test_competing_appends(writers, mode, isolated_single_user_env):
    """Pause the first insert after allocation so a stale competing allocation cannot hide."""
    left, right = writers
    parent = left.create_media_collection(name="Conference", kind="conference").id
    other = left.create_media_collection(name="Other", kind="conference").id if mode == "different_parents" else parent
    seed = left.add_media_collection_item(collection_id=parent, source_url="https://example.org/seed", ordinal=7)
    paused, resume, competing = Event(), Event(), Event()

    def append(client, collection, name):
        url = f"/api/v1/media/collections/{collection}/items"
        headers = {"X-API-KEY": "test-api-key-12345"}
        if mode == "reorder" and name == "second":
            return client.patch(f"{url}/{seed.id}", json={"ordinal": 8}, headers=headers)
        body: dict[str, str | int] = {"source_url": f"https://example.org/{name}"}
        if mode == "explicit":
            body["ordinal"] = 8
        return client.post(url, json=body, headers=headers)

    with (
        _synchronized_competing_writers(left, right, paused, resume, competing),
        client_for(left) as one,
        client_for(right) as two,
        ThreadPoolExecutor(max_workers=2) as workers,
    ):
        first = workers.submit(append, one, parent, "first")
        try:
            assert paused.wait(6)
            second = workers.submit(append, two, other, "second")
            assert competing.wait(6)
            if other != parent and right.backend.backend_type == BackendType.POSTGRESQL:
                assert second.result(timeout=4).status_code == 201
        finally:
            resume.set()
        responses = first.result(), second.result()
    codes = sorted(response.status_code for response in responses)
    if mode in ("explicit", "reorder"):
        assert codes == [201, 422]
        rejected = next(response for response in responses if response.status_code == 422)
        assert rejected.json()["detail"] == "media_collection_item_ordinal_duplicate"
    else:
        assert codes == [201, 201]
    expected = [7, 8, 9] if mode == "automatic" else [7, 8]
    assert [item.ordinal for item in left.get_media_collection(parent).items] == expected
    if other != parent:
        assert [item.ordinal for item in right.get_media_collection(other).items] == [1]


def test_append_respects_owner_caller_rollback_and_other_constraints(writers):
    db, _ = writers
    parent = db.create_media_collection(name="Playlist", kind="conference").id
    other = CollectionsDatabase.from_backend("42", db.backend)
    fields = {"collection_id": parent, "source_url": "https://example.org/one"}
    with pytest.raises(KeyError, match="media_collection_not_found"):
        other.add_media_collection_item(**fields)
    with pytest.raises(RuntimeError, match="rollback"):
        with db.transaction() as conn:
            db.add_media_collection_item(**fields, connection=conn)
            with pytest.raises(ValueError, match="media_collection_item_ordinal_duplicate"):
                db.add_media_collection_item(**fields, connection=conn, ordinal=1)
            assert db.add_media_collection_item(**fields, connection=conn).ordinal == 2
            raise RuntimeError("rollback")
    assert db.get_media_collection(parent).items == []
    db.backend.execute("CREATE UNIQUE INDEX unique_test_source ON media_collection_items(source_url)")
    db.add_media_collection_item(**fields, ordinal=2)
    with pytest.raises(UniqueConstraintError):
        db.add_media_collection_item(**fields, ordinal=3)
    assert [item.ordinal for item in db.get_media_collection(parent).items] == [2]
