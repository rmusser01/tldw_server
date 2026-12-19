"""Each authenticated owner has an independent pipeline preset namespace."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_rag_pipeline as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

pytestmark = pytest.mark.integration
PRESETS = "/api/v1/evaluations/rag/pipeline/presets"
FIRST = {"X-Owner": "17"}
SECOND = {"X-Owner": "23"}


@pytest.fixture(params=["sqlite", "postgres"])
def db(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EvaluationsDatabase:
    """Use one real store for both owners, with no PostgreSQL superuser privileges."""
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "off")
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    return EvaluationsDatabase(str(tmp_path / "evaluations.db"), backend=backend)


@pytest.fixture
def client(db: EvaluationsDatabase, auth_headers: dict, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(routes.pipeline_router, prefix="/api/v1/evaluations")

    def user(x_owner: str = Header()) -> User:
        return User(id=x_owner, username=x_owner, is_active=True)

    app.dependency_overrides[routes.get_eval_request_user] = user
    service = SimpleNamespace(db=db)
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _: service)
    with TestClient(app, headers=auth_headers) as api:
        yield api


def _save(client: TestClient, owner: dict, k: int) -> dict:
    preset = {"name": "Default", "config": {"retriever": {"k": k}}}
    response = client.post(PRESETS, headers=owner, json=preset)
    assert response.status_code == 200
    assert response.json()["config"] == preset["config"]
    return response.json()


def _assert_owned(client: TestClient, owner: dict, expected: dict) -> None:
    assert client.get(PRESETS + "/Default", headers=owner).json() == expected
    page = client.get(PRESETS, headers=owner).json()
    assert page["items"] == [expected]
    assert page["total"] == page["pagination"]["total"] == 1


def test_same_name_is_independent_for_every_preset_operation(client: TestClient) -> None:
    first = _save(client, FIRST, 1)
    assert client.delete(PRESETS + "/Default", headers=SECOND).status_code == 404
    second = _save(client, SECOND, 2)
    _assert_owned(client, FIRST, first)
    _assert_owned(client, SECOND, second)
    changed = _save(client, FIRST, 3)
    assert changed["created_at"] == first["created_at"]
    _assert_owned(client, FIRST, changed)
    _assert_owned(client, SECOND, second)
    assert client.delete(PRESETS + "/Default", headers=FIRST).status_code == 204
    assert client.get(PRESETS + "/Default", headers=FIRST).status_code == 404
    assert client.get(PRESETS, headers=FIRST).json()["total"] == 0
    _assert_owned(client, SECOND, second)


def _upgrade(db: EvaluationsDatabase) -> None:
    if db.backend_type == BackendType.SQLITE:
        db.initialize_sqlite_schema(db.db_path)
    else:
        with db.backend.transaction() as connection:
            db.create_postgres_schema(db.backend, connection)


def test_upgrade_preserves_existing_owned_and_unowned_rows_on_retry(
    db: EvaluationsDatabase, client: TestClient
) -> None:
    with db.get_connection() as conn:
        conn.execute("DROP TABLE pipeline_presets")
        if db.backend_type == BackendType.SQLITE:
            conn.execute(
                """CREATE TABLE pipeline_presets (
                       name TEXT PRIMARY KEY, config TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                       updated_at TEXT DEFAULT CURRENT_TIMESTAMP, user_id TEXT)"""
            )
        else:
            conn.execute(
                """CREATE TABLE pipeline_presets (
                       name TEXT PRIMARY KEY, config JSONB NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW(),
                       updated_at TIMESTAMPTZ DEFAULT NOW(), user_id TEXT)"""
            )
        conn.executemany(
            """INSERT INTO pipeline_presets (name, config, created_at, updated_at, user_id)
               VALUES (?, ?, '2026-01-01 00:00:00+00:00', NULL, ?)""",
            [("Default", '{"original":true}', "user_17"), ("Global", '{"legacy":true}', None)],
        )
        conn.commit()

    _upgrade(db)
    first = {"name": "Default", "config": {"original": True}, "created_at": 1767225600, "updated_at": None}
    _assert_owned(client, FIRST, first)
    assert client.get(PRESETS + "/Global", headers=FIRST).status_code == 404
    assert client.delete(PRESETS + "/Global", headers=SECOND).status_code == 404
    second = _save(client, SECOND, 4)
    db.upsert_pipeline_preset("Global", {"private": True}, user_id="23")
    _upgrade(db)
    _assert_owned(client, FIRST, first)
    assert client.get(PRESETS + "/Default", headers=SECOND).json() == second
    _save(client, FIRST, 7)
    assert db.list_pipeline_presets(user_id="user_17")[1] == 1
    assert db.get_pipeline_preset("Default", user_id="user_17")["config"] == {"retriever": {"k": 7}}
    assert db.get_pipeline_preset("Global")["config"] == {"legacy": True}
    assert db.get_pipeline_preset("Global", user_id="23")["config"] == {"private": True}


def test_ownerless_operations_are_limited_to_the_legacy_namespace(db: EvaluationsDatabase) -> None:
    db.upsert_pipeline_preset("Default", {"tenant": True}, user_id="tenant")
    db.upsert_pipeline_preset("Default", {"other": True}, user_id="user_tenant")
    assert db.get_pipeline_preset("Default") is None
    assert not db.delete_pipeline_preset("Default")
    db.upsert_pipeline_preset("Default", {"global": 1})
    db.upsert_pipeline_preset("Default", {"global": 2})
    rows, total = db.list_pipeline_presets()
    assert total == 1
    assert rows[0]["config"] == {"global": 2}
    assert rows[0]["user_id"] is None
    assert db.delete_pipeline_preset("Default")
    assert db.get_pipeline_preset("Default", user_id=" tenant ")["config"] == {"tenant": True}
    assert db.get_pipeline_preset("Default", user_id="user_tenant")["config"] == {"other": True}


def test_blank_owner_never_enters_the_unowned_namespace(db: EvaluationsDatabase) -> None:
    with pytest.raises(ValueError):
        db.upsert_pipeline_preset("Default", {}, user_id="  ")
    with pytest.raises(ValueError):
        db.get_pipeline_preset("Default", user_id="")
    with pytest.raises(ValueError):
        db.list_pipeline_presets(user_id=" ")
    with pytest.raises(ValueError):
        db.delete_pipeline_preset("Default", user_id=" ")


def test_numeric_aliases_are_one_owner_but_arbitrary_strings_are_distinct(db: EvaluationsDatabase) -> None:
    db.upsert_pipeline_preset("Same", {"k": 1}, user_id="user_1")
    db.upsert_pipeline_preset("Same", {"k": 2}, user_id=" 1 ")
    assert db.get_pipeline_preset("Same", user_id="user_1")["config"] == {"k": 2}
    assert db.list_pipeline_presets(user_id="1")[1] == 1
    assert db.delete_pipeline_preset("Same", user_id="user_1")
    assert db.get_pipeline_preset("Same", user_id="1") is None

    db.upsert_pipeline_preset("Same", {}, user_id="tenant")
    assert db.get_pipeline_preset("Same", user_id="user_tenant") is None
    assert not db.delete_pipeline_preset("Same", user_id="user_tenant")


def test_ambiguous_import_fails_upgrade_without_discarding_either_row(db: EvaluationsDatabase) -> None:
    # The old name-only PK ruled this out, but a manually combined store can contain both aliases.
    with db.get_connection() as conn:
        conn.execute("DROP INDEX idx_pipeline_presets_owner_name")
        conn.executemany(
            "INSERT INTO pipeline_presets(name, config, user_id) VALUES ('Duplicate', ?, ?)",
            [('{"k": 1}', "17"), ('{"k": 2}', "user_17")],
        )
        conn.commit()
    with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
        _upgrade(db)
    with db.get_connection() as conn:
        rows = conn.execute("SELECT user_id FROM pipeline_presets WHERE name = 'Duplicate'").fetchall()
        assert {row["user_id"] for row in rows} == {"17", "user_17"}


def test_postgres_schema_retry_does_not_exclusively_lock_presets(pg_restricted_backend) -> None:
    backend = pg_restricted_backend
    with backend.transaction() as conn:
        EvaluationsDatabase.create_postgres_schema(backend, conn)
    with backend.transaction() as conn:
        EvaluationsDatabase.create_postgres_schema(backend, conn)
        locks = conn.execute(
            """SELECT mode FROM pg_locks WHERE relation = 'pipeline_presets'::regclass
               AND pid = pg_backend_pid() AND granted"""
        ).fetchall()
        assert "AccessExclusiveLock" not in {row["mode"] for row in locks}


def test_postgres_upgrade_keeps_constraint_and_index_changes_in_the_callers_transaction(pg_restricted_backend) -> None:
    backend = pg_restricted_backend
    with backend.transaction() as conn:
        conn.execute(
            """CREATE TABLE pipeline_presets (
                   name TEXT CONSTRAINT legacy_preset_key PRIMARY KEY, config JSONB NOT NULL,
                   created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW(), user_id TEXT)"""
        )
    with pytest.raises(RuntimeError, match="abort bootstrap"):
        with backend.transaction() as conn:
            EvaluationsDatabase.create_postgres_schema(backend, conn)
            assert conn.execute("SELECT to_regclass('legacy_preset_key') AS pk").fetchone()["pk"] is None
            assert conn.execute("SELECT to_regclass('idx_pipeline_presets_owner_name') AS idx").fetchone()["idx"]
            raise RuntimeError("abort bootstrap")
    with backend.transaction() as conn:
        assert conn.execute("SELECT to_regclass('legacy_preset_key') AS pk").fetchone()["pk"]
        assert conn.execute("SELECT to_regclass('idx_pipeline_presets_owner_name') AS idx").fetchone()["idx"] is None


def test_sqlite_preset_upgrade_participates_in_an_existing_write(tmp_path: Path) -> None:
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import _ensure_sqlite_pipeline_presets

    with closing(sqlite3.connect(tmp_path / "older.db")) as conn:
        conn.execute(
            """CREATE TABLE pipeline_presets (
                   name TEXT PRIMARY KEY, config TEXT NOT NULL, created_at TEXT, updated_at TEXT, user_id TEXT)"""
        )
        conn.execute("INSERT INTO pipeline_presets(name, config, user_id) VALUES ('Default', '{}', '17')")
        assert conn.in_transaction
        _ensure_sqlite_pipeline_presets(conn.cursor())
        assert (
            conn.execute("SELECT pk FROM pragma_table_info('pipeline_presets') WHERE name = 'name'").fetchone()[0] == 0
        )
        conn.rollback()
        assert (
            conn.execute("SELECT pk FROM pragma_table_info('pipeline_presets') WHERE name = 'name'").fetchone()[0] == 1
        )
