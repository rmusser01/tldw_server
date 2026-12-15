"""ChaCha initializes manual manuscript snapshots before the first API request."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import writing_manuscripts
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, InputError
from tldw_Server_API.app.core.DB_Management.ManuscriptDB import ManuscriptDBHelper

pytestmark = pytest.mark.integration
PREFIX = "/api/v1/writing/manuscripts"
SCHEMA = "manuscript_versions"


@contextmanager
def _database(path: Path, backend: DatabaseBackend | None) -> Iterator[CharactersRAGDB]:
    db = CharactersRAGDB(path, client_id="21", backend=backend)
    try:
        yield db
    finally:
        if backend is None:
            db.close_all_connections()
        else:
            db.close_connection()


def _seed_legacy_store(db: CharactersRAGDB) -> tuple[str, str]:
    """Reconstruct the historical runtime table, including its pre-migration timestamp type."""
    # The predecessor helper created this table during construction. Seed the historical
    # schema independently of the new installer, so its DDL cannot hide migration bugs.
    with db.transaction() as conn:
        conn.execute("DELETE FROM db_schema_version WHERE schema_name = ?", (SCHEMA,))
        conn.execute("DROP TABLE IF EXISTS manuscript_versions")
        timestamp = "TIMESTAMP" if db.backend_type == BackendType.POSTGRESQL else "DATETIME"
        conn.execute(f"""CREATE TABLE manuscript_versions (
            id TEXT PRIMARY KEY, entity_type TEXT NOT NULL CHECK(entity_type IN ('manuscript','chapter','scene')),
            entity_id TEXT NOT NULL, project_id TEXT NOT NULL REFERENCES manuscript_projects(id) ON DELETE CASCADE,
            version_number INTEGER NOT NULL, label TEXT, payload_json TEXT NOT NULL,
            created_at {timestamp} NOT NULL, client_id TEXT NOT NULL DEFAULT 'unknown',
            UNIQUE(entity_type, entity_id, version_number))""")
    store = ManuscriptDBHelper(db)
    project = store.create_project("Original novel")
    chapter = store.create_chapter(project, "First chapter")
    with db.transaction() as conn:
        conn.execute(
            """INSERT INTO manuscript_versions
            (id, entity_type, entity_id, project_id, version_number, label, payload_json, created_at, client_id)
            VALUES ('old-snapshot','chapter',?,?,4,'Earlier draft','{"title":"Lost chapter"}',
                    '2020-02-03 04:05:06','21')""",
            (chapter, project),
        )
    return project, chapter


def _app(db: CharactersRAGDB) -> FastAPI:
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(writing_manuscripts.router, prefix=PREFIX)
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(id=21, username="author", is_active=True)
    return app


@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "legacy"])
def test_api_after_schema_initialization(
    tmp_path: Path, request: pytest.FixtureRequest, backend_name: str, upgrade: bool
) -> None:
    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    path = tmp_path / "novel.sqlite"
    if upgrade:
        with _database(path, backend) as old:
            project, chapter = _seed_legacy_store(old)

    with _database(path, backend) as db:
        # Check readiness before construction of *any* request helper on the reopened store.
        marker = db.execute_query(
            "SELECT version FROM db_schema_version WHERE schema_name = ?", (SCHEMA,), read_only=True
        ).fetchone()
        assert marker is not None and marker["version"] == 1  # nosec B101
        if backend is not None:
            column = db.execute_query(
                """SELECT data_type FROM information_schema.columns WHERE table_schema = current_schema()
                   AND table_name = 'manuscript_versions' AND column_name = 'created_at'""",
                read_only=True,
            ).fetchone()
            assert column["data_type"] == "timestamp with time zone"  # nosec B101
        indexes_query = (
            "SELECT indexname AS name FROM pg_indexes "
            "WHERE schemaname = current_schema() AND tablename = 'manuscript_versions'"
            if backend is not None
            else "SELECT name FROM pragma_index_list('manuscript_versions')"
        )
        indexes = db.execute_query(indexes_query, read_only=True).fetchall()
        assert {"idx_manuscript_versions_entity", "idx_manuscript_versions_project"} <= {row["name"] for row in indexes}  # nosec B101
        with TestClient(_app(db)) as client:
            for _ in range(2):
                listed = client.get(f"{PREFIX}/projects")
                assert listed.status_code == 200, listed.text  # nosec B101
                assert listed.json()["total"] == int(upgrade)  # nosec B101

            if not upgrade:
                new = client.post(f"{PREFIX}/projects", json={"title": "First novel"})
                assert new.status_code == 201, new.text  # nosec B101
                project = new.json()["id"]
                new = client.post(f"{PREFIX}/projects/{project}/chapters", json={"title": "First chapter"})
                assert new.status_code == 201, new.text  # nosec B101
                chapter = new.json()["id"]

            versions = f"{PREFIX}/chapter/{chapter}/versions"
            historical = client.get(versions)
            assert historical.status_code == 200, historical.text  # nosec B101
            assert historical.json()["total"] == int(upgrade)  # nosec B101
            if upgrade:
                previous = historical.json()["versions"][0]
                assert previous["id"] == "old-snapshot"  # nosec B101
                assert previous["payload"] == {"title": "Lost chapter"}  # nosec B101
                when = datetime.fromisoformat(previous["created_at"])
                expected = datetime(2020, 2, 3, 4, 5, 6)
                if backend is not None:
                    assert when == expected.replace(tzinfo=UTC)  # nosec B101
                else:
                    assert when == expected  # nosec B101

            first = 5 if upgrade else 1
            for number in range(first, first + 2):
                created = client.post(versions, json={"label": f"Revision {number}"})
                assert created.status_code == 201, created.text  # nosec B101
                assert created.json()["version_number"] == number  # nosec B101
                item = client.get(f"{versions}/{number}")
                assert item.status_code == 200, item.text  # nosec B101
                assert item.json() == created.json()  # nosec B101
            latest = client.get(versions)
            assert latest.status_code == 200, latest.text  # nosec B101
            assert [v["version_number"] for v in latest.json()["versions"]] == (  # nosec B101
                [6, 5, 4] if upgrade else [2, 1]
            )

        if backend is not None:
            with db.transaction() as conn:
                conn.execute("SET TRANSACTION READ ONLY")
                store = ManuscriptDBHelper(db)
                assert store.list_projects(offset=1) == ([], 1)  # nosec B101
                assert store.list_versions("chapter", chapter)[0] == store.get_version("chapter", chapter, first + 1)  # nosec B101

        # A distinct snapshot ID must still conflict on (type, entity, number).
        with pytest.raises((sqlite3.IntegrityError, UniqueConstraintError)) as duplicate:
            with db.transaction() as conn:
                conn.execute(
                    """INSERT INTO manuscript_versions
                       SELECT 'duplicate', entity_type, entity_id, project_id, version_number,
                              label, payload_json, created_at, client_id
                         FROM manuscript_versions WHERE entity_id = ? AND version_number = ?""",
                    (chapter, first),
                )
        if isinstance(duplicate.value, sqlite3.IntegrityError):
            assert duplicate.value.sqlite_errorname == "SQLITE_CONSTRAINT_UNIQUE"  # nosec B101


def test_warm_helper_and_snapshot_reads_do_not_acquire_sqlite_writer(tmp_path: Path) -> None:
    with _database(tmp_path / "warm.sqlite", None) as db:
        store = ManuscriptDBHelper(db)
        project = store.create_project("Novel")
        chapter = store.create_chapter(project, "Chapter")
        store.create_version("chapter", chapter)
        statements: list[str] = []
        conn = db.get_connection()
        conn.set_trace_callback(statements.append)
        try:
            for _ in range(2):
                store = ManuscriptDBHelper(db)
                assert store.list_projects(status_filter="draft", offset=1) == ([], 1)  # nosec B101
                assert len(store.list_versions("chapter", chapter)) == 1  # nosec B101
                assert store.get_version("chapter", chapter, 1)["payload"]["title"] == "Chapter"  # nosec B101
        finally:
            conn.set_trace_callback(None)
        assert (
            not [  # nosec B101
                sql
                for sql in statements
                if sql.strip().upper().startswith(("BEGIN IMMEDIATE", "BEGIN EXCLUSIVE", "CREATE", "ALTER", "DROP"))
            ]
        )


def test_newer_snapshot_schema_is_left_untouched(tmp_path: Path) -> None:
    path = tmp_path / "future.sqlite"
    with _database(path, None) as db, db.transaction() as conn:
        conn.execute("UPDATE db_schema_version SET version = 2 WHERE schema_name = ?", (SCHEMA,))
    with pytest.raises(CharactersRAGDBError, match="Unsupported manuscript_versions storage version 2"):
        with _database(path, None):
            pytest.fail("Opening a future snapshot schema must fail")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name = ?", (SCHEMA,)).fetchone() == (2,)  # nosec B101


def test_large_version_page_does_not_read_snapshot_bodies(tmp_path: Path) -> None:
    """Deny reads of the payload column even when the database has many snapshots."""
    with _database(tmp_path / "large.sqlite", None) as db:
        store = ManuscriptDBHelper(db)
        chapter = store.create_chapter(store.create_project("Novel"), "Opening")
        with db.transaction():
            for _ in range(1000):
                store.create_version("chapter", chapter)

        def deny_payload(action, table, column, database, source):
            if action == sqlite3.SQLITE_READ and table == SCHEMA and column == "payload_json":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn = db.get_connection()
        conn.set_authorizer(deny_payload)
        try:
            page, total = store.list_version_metadata("chapter", chapter, limit=20, offset=20)
        finally:
            conn.set_authorizer(None)
        assert total == 1000
        assert [v["version_number"] for v in page] == list(range(980, 960, -1))
        assert all("payload" not in v and "payload_json" not in v for v in page)


@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
def test_version_metadata_http_contract(tmp_path: Path, request: pytest.FixtureRequest, backend_name: str) -> None:
    """Paginate newest first and preserve legacy lists and individual bodies."""
    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    with _database(tmp_path / "history.sqlite", backend) as db, TestClient(_app(db)) as client:
        store = ManuscriptDBHelper(db)
        project = store.create_project("Novel")
        chapter = store.create_chapter(project, "Opening")
        other = store.create_chapter(project, "Ending")
        store.create_version("chapter", other)
        path = f"{PREFIX}/chapter/{chapter}/versions"
        metadata = path + "/metadata"
        assert client.get(metadata).json()["total"] == 0
        for label in ("Draft", None, "Edited"):
            store.create_version("chapter", chapter, label=label)
        full = client.get(path).json()["versions"]
        assert full[0]["payload"] == client.get(path + "/3").json()["payload"]
        first = client.get(metadata, params={"limit": 2}).json()
        assert first["versions"] == [{k: v for k, v in row.items() if k != "payload"} for row in full[:2]]
        assert first["pagination"] == {
            "mode": "offset",
            "limit": 2,
            "offset": 0,
            "total": 3,
            "has_more": True,
            "next_offset": 2,
        }
        for offset, numbers in [(2, [1]), (3, []), (4, []), (2**63 - 1, [])]:
            page = client.get(metadata, params={"limit": 2, "offset": offset}).json()
            assert [item["version_number"] for item in page["versions"]] == numbers
            assert (page["limit"], page["offset"], page["total"]) == (2, offset, 3)
            assert page["pagination"]["has_more"] is False
            assert page["pagination"]["next_offset"] is None
        for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"offset": 2**63}):
            assert client.get(metadata, params=params).status_code == 422
        with pytest.raises(InputError, match="Invalid version history page"):
            store.list_version_metadata("chapter", chapter, limit=1, offset=2**63)
