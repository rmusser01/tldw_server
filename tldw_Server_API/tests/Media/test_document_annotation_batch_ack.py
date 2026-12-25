"""Mounted offline sync uses a bounded, atomic acknowledgement on each content backend."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Barrier, Lock

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media.document_annotations import router
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_workspace_repository import (
    DocumentWorkspaceRepository,
)

pytestmark = pytest.mark.integration


@dataclass
class Store:
    db: MediaDatabase
    path: str
    media_id: int
    other_media_id: int

    def url(self, other=False):
        return f"/api/v1/media/{self.other_media_id if other else self.media_id}/annotations"


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    path = str(tmp_path / "media.db")
    config = (
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path)
        if request.param == "sqlite"
        else request.getfixturevalue("pg_database_config")
    )
    backend = DatabaseBackendFactory.create_backend(config)
    db = MediaDatabase(db_path=path, client_id="41", backend=backend)
    ids = []
    for title in ("One", "Two"):
        media_id, _, _ = db.add_media_with_keywords(title=title, media_type="document", content=title, owner_user_id=41)
        ids.append(media_id)
    try:
        yield Store(db, path, *ids)
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def http_client(db, *, raise_server_exceptions=True):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/media")

    def user(x_test_user: int = Header(41)):
        return User(id=x_test_user, username=f"reader-{x_test_user}", is_active=True)

    app.dependency_overrides[get_request_user] = user
    app.dependency_overrides[get_media_db_for_user] = lambda: db
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def batch(keys, *, identified):
    rows = [{"text": f"Text {key}", "location": f"page-{key}", "note": f"Note {key}"} for key in keys]
    return {"annotations": rows, **({"client_ids": [f"offline-{key}" for key in keys]} if identified else {})}


@pytest.mark.parametrize("identified", [True, False])
def test_large_http_batch_binds_and_returns_all_rows_in_request_order(store, monkeypatch, identified):
    sqlite = store.db.backend_type == BackendType.SQLITE
    count = 35 if sqlite else 1003
    limit = 13 if sqlite else 999
    transaction = store.db.transaction
    execute = store.db._execute_with_connection
    reads = []

    @contextmanager
    def limited_transaction():
        with transaction() as conn:
            if sqlite:
                previous = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)
            try:
                yield conn
            finally:
                if sqlite:
                    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous)

    def track(conn, sql, params=None):
        if "from document_annotations" in " ".join(sql.lower().split()):
            reads.append(len(params or ()))
        return execute(conn, sql, params)

    monkeypatch.setattr(store.db, "transaction", limited_transaction)
    monkeypatch.setattr(store.db, "_execute_with_connection", track)
    keys = list(reversed(range(count)))
    first = batch(keys, identified=identified)
    reversed_batch = batch(list(reversed(keys)), identified=identified)
    with http_client(store.db) as client:
        reply = client.post(store.url() + "/sync", json=first)
        assert reply.status_code == 200, reply.text  # nosec B101
        result = reply.json()
        assert [r["text"] for r in result["annotations"]] == [r["text"] for r in first["annotations"]]  # nosec B101
        reply = client.post(store.url() + "/sync", json=reversed_batch)
        assert reply.status_code == 200, reply.text  # nosec B101
        again = reply.json()
        assert [r["text"] for r in again["annotations"]] == [r["text"] for r in reversed_batch["annotations"]]  # nosec B101
        ids = [r["id"] for r in result["annotations"]]
        replay_ids = [r["id"] for r in again["annotations"]]
        if identified:
            assert result["id_mapping"] == again["id_mapping"] == dict(zip(first["client_ids"], ids, strict=True))  # nosec B101
            assert replay_ids == list(reversed(ids))  # nosec B101
        else:
            assert result["id_mapping"] is None and again["id_mapping"] is None  # nosec B101
            assert set(ids).isdisjoint(replay_ids)  # nosec B101
        assert result["synced_count"] == again["synced_count"] == count  # nosec B101
        assert max(reads, default=0) <= limit  # nosec B101
        assert client.get(store.url()).json()["total_count"] == (count if identified else count * 2)  # nosec B101


@pytest.mark.parametrize("identified", [False, True])
def test_http_acknowledgement_storage_error_rolls_back_then_retry_succeeds(store, monkeypatch, identified):
    original = store.db._execute_with_connection
    errors = []

    def fail_ack(conn, sql, params=None):
        if "from document_annotations" in " ".join(sql.lower().split()):
            errors.append(True)
            raise RuntimeError("injected annotation readback failure")
        return original(conn, sql, params)

    data = batch([2, 1], identified=identified)
    with http_client(store.db) as client:
        with monkeypatch.context() as patch:
            patch.setattr(store.db, "_execute_with_connection", fail_ack)
            failure = client.post(store.url() + "/sync", json=data)
        assert errors and failure.status_code == 500  # nosec B101
        assert failure.json() == {"detail": "Failed to sync annotations"}  # nosec B101
        assert client.get(store.url()).json()["annotations"] == []  # nosec B101
        success = client.post(store.url() + "/sync", json=data)
        assert success.status_code == 200 and success.json()["synced_count"] == 2  # nosec B101
        assert client.get(store.url()).json()["total_count"] == 2  # nosec B101


def test_overlapping_workers_agree_on_ids_when_request_orders_differ(store):
    # On PostgreSQL, wait until both distinct first inserts hold their unique keys.
    # Requests that start with the same key naturally serialize on that insert.
    arriving, inserted = Barrier(2), Barrier(2)
    first_keys = []
    lock = Lock()

    def synchronize(keys):
        db = MediaDatabase(db_path=store.path, client_id="41", backend=store.db.backend, existing_only=True)
        execute = db._execute_with_connection
        first = True

        def coordinated(conn, sql, params=None):
            nonlocal first
            if not first or "insert into document_annotations" not in " ".join(sql.lower().split()):
                return execute(conn, sql, params)
            first = False
            if db.backend_type == BackendType.SQLITE:
                return execute(conn, sql, params)
            with lock:
                first_keys.append(params[-1])
            arriving.wait(timeout=8)
            result = execute(conn, sql, params)
            if first_keys[0] != first_keys[1]:
                inserted.wait(timeout=8)
            return result

        db._execute_with_connection = coordinated
        try:
            with http_client(db) as client:
                return client.post(store.url() + "/sync", json=batch(keys, identified=True))
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as executor:
        replies = list(executor.map(synchronize, ([1, 2], [2, 1])))
    assert [r.status_code for r in replies] == [200, 200]  # nosec B101
    a, b = [r.json() for r in replies]
    assert a["id_mapping"] == b["id_mapping"] and a["annotations"] == list(reversed(b["annotations"]))  # nosec B101
    with http_client(store.db) as client:
        assert client.get(store.url()).json()["total_count"] == 2  # nosec B101
        for other, headers in ((False, {"x-test-user": "52"}), (True, {})):
            scoped = client.post(store.url(other) + "/sync", json=batch([1, 2], identified=True), headers=headers)
            assert scoped.status_code == 200 and set(scoped.json()["id_mapping"].values()).isdisjoint(
                a["id_mapping"].values()
            )  # nosec B101


def test_default_repository_mode_keeps_mixed_client_and_server_id_results(store):
    repo = DocumentWorkspaceRepository(store.db)
    now = "2026-11-01T10:00:00+00:00"

    def row(key, client_id=None):
        return {
            "id": key,
            "client_id": client_id,
            "location": "1",
            "text": key,
            "color": "yellow",
            "annotation_type": "highlight",
            "created_at": now,
            "updated_at": now,
        }

    args = {"media_id": store.media_id, "user_id": "41"}
    saved = repo.sync_annotations(**args, annotation_rows=[row("old", "stable"), row("removed", "gone")])
    assert repo.soft_delete_annotation(**args, annotation_id="removed", updated_at=now)  # nosec B101
    result = repo.sync_annotations(
        **args,
        annotation_rows=[row("fresh"), row("different", "stable"), row("second", "stable"), row("hidden", "gone")],
    )
    assert [r["id"] for r in result] == ["fresh", "old"] and result[1] == saved[0]  # nosec B101
    assert set(result[0]) == {
        "id",
        "client_id",
        "location",
        "text",
        "color",
        "note",
        "annotation_type",
        "chapter_title",
        "percentage",
        "created_at",
        "updated_at",
    }  # nosec B101


@pytest.mark.parametrize("identified", [False, True])
def test_invalid_acknowledgement_rolls_back_before_http_error(store, monkeypatch, identified):
    fetch = store.db._fetchall_with_connection
    fetch_one = store.db._fetchone_with_connection

    def corrupt(conn, sql, params=None):
        row = fetch_one(conn, sql, params)
        if row and "from document_annotations" in " ".join(sql.lower().split()):
            row["updated_at"] = "unreadable stored timestamp"
        return row

    def corrupt_last_timestamp(conn, sql, params=None):
        rows = fetch(conn, sql, params)
        if "from document_annotations" in " ".join(sql.lower().split()) and rows:
            rows[-1]["updated_at"] = "unreadable stored timestamp"
        return rows

    data = batch([1, 2], identified=identified)
    with http_client(store.db, raise_server_exceptions=False) as client:
        with monkeypatch.context() as patch:
            patch.setattr(store.db, "_fetchall_with_connection", corrupt_last_timestamp)
            patch.setattr(store.db, "_fetchone_with_connection", corrupt)
            failure = client.post(store.url() + "/sync", json=data)
        assert failure.status_code == 500  # nosec B101
        assert client.get(store.url()).json()["total_count"] == 0  # nosec B101
        assert failure.json() == {"detail": "Failed to sync annotations"}  # nosec B101
        assert client.post(store.url() + "/sync", json=data).json()["synced_count"] == 2  # nosec B101


def test_changed_or_deleted_creation_intent_rolls_back_new_members_of_the_batch(store):
    initial = batch([2], identified=True)
    new_and_old = batch([1, 2], identified=True)
    with http_client(store.db) as client:
        saved = client.post(store.url() + "/sync", json=initial).json()["annotations"][0]
        new_and_old["annotations"][1]["note"] = "Changed creation"
        assert client.post(store.url() + "/sync", json=new_and_old).status_code == 409  # nosec B101
        assert client.get(store.url()).json()["annotations"] == [saved]  # nosec B101
        assert client.delete(f"{store.url()}/{saved['id']}").status_code == 204  # nosec B101
        assert client.post(store.url() + "/sync", json=batch([1, 2], identified=True)).status_code == 409  # nosec B101
        assert client.get(store.url()).json()["annotations"] == []  # nosec B101
