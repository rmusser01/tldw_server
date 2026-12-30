"""Owner-specific names across the mounted native and process-local template catalogs."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chunking_templates as routes
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

pytestmark = pytest.mark.integration
PATH = "/chunking/templates"
CONFIG = {
    "chunking": {"method": "words", "config": {"max_size": 2, "overlap": 0}},
    "classifier": {"media_types": ["article"]},
}
CUSTOM = {"name": "letters", "template": CONFIG}
PUBLIC = "shared-catalog"


@pytest.fixture(autouse=True)
def _clear_fallback_templates():
    saved = dict(routes._FALLBACK_TEMPLATES)
    routes._FALLBACK_TEMPLATES.clear()
    try:
        yield
    finally:
        routes._FALLBACK_TEMPLATES.clear()
        routes._FALLBACK_TEMPLATES.update(saved)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres), "fallback"])
def catalog(request, tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    if request.param == "fallback":
        routes._FALLBACK_TEMPLATES["catalog"] = {
            PUBLIC: {
                "id": 1,
                "uuid": str(uuid4()),
                "name": PUBLIC,
                "template_json": json.dumps(CONFIG),
                "tags": [],
                "user_id": None,
                "is_builtin": True,
                "version": 1,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        }
        yield object()
        return
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = MediaDatabase(tmp_path / "shared.db", client_id="writer", backend=backend)
    try:
        db.create_chunking_template(name=PUBLIC, template_json=json.dumps(CONFIG), is_builtin=True)
        yield db
    finally:
        db.release_context_connection()
        db.close_connection()


def client(db, owner):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_request_user] = lambda: SimpleNamespace(id=owner)
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: db
    return TestClient(app)


def test_same_name_is_private_and_builtins_stay_reserved(catalog):
    with client(catalog, 11) as alice, client(catalog, 22) as bob:
        for api, owner, other in ((alice, "11", "22"), (bob, "22", "11")):
            assert api.get(PATH, params={"user_id": other}).status_code == 403
            assert api.post(PATH, json={**CUSTOM, "user_id": other}).status_code == 403
            assert api.get(f"{PATH}/letters").status_code == 404
            assert api.post(PATH, json={**CUSTOM, "name": PUBLIC}).status_code == 409
            assert api.post(PATH, json={**CUSTOM, "description": owner}).status_code == 201
            assert api.post(PATH, json=CUSTOM).status_code == 409
            assert api.get(f"{PATH}/letters").json()["user_id"] == owner
            assert {(t["name"], t["user_id"]) for t in api.get(PATH).json()["templates"]} == {
                (PUBLIC, None),
                ("letters", owner),
            }
            matches = api.post(f"{PATH}/match", params={"media_type": "article"}).json()["matches"]
            assert sorted(row["name"] for row in matches) == ["letters", PUBLIC]
            assert (
                api.post(f"{PATH}/apply", json={"template_name": "letters", "text": "One two three."}).status_code
                == 200
            )
        edit = alice.put(f"{PATH}/letters", json={"description": "new", "name": "rename", "user_id": "22"})
        assert edit.status_code == 200
        assert (edit.json()["name"], edit.json()["user_id"]) == ("letters", "11")
        assert bob.get(f"{PATH}/letters").json()["description"] == "22"
        assert bob.delete(f"{PATH}/letters").status_code == 204
        assert alice.get(f"{PATH}/letters").json()["description"] == "new"
        assert bob.get(f"{PATH}/letters").status_code == 404
        assert bob.post(PATH, json=CUSTOM).status_code == 201
        assert alice.delete(f"{PATH}/letters", params={"hard_delete": True}).status_code == 204
        assert bob.get(f"{PATH}/letters").status_code == 200


def test_native_miss_cannot_use_stale_fallback_and_disabled_mode_refuses_missing_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "1")
    with client(object(), 11) as limited:
        assert limited.post(PATH, json=CUSTOM).status_code == 201
        db = MediaDatabase(tmp_path / "native.db", client_id="11")
        try:
            with client(db, 11) as native:
                assert native.get(f"{PATH}/letters").status_code == 404
        finally:
            db.close_connection()
        monkeypatch.setenv("CHUNKING_TEMPLATES_FALLBACK_ENABLED", "0")
        disabled = limited.get(f"{PATH}/letters")
        assert disabled.status_code == 500
        assert disabled.json()["detail"]["error_code"] == "FALLBACK_DISABLED"


@pytest.mark.parametrize("backend_name", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_reopen_migrates_old_name_index_without_claiming_unverified_records(backend_name, tmp_path, request):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import TemplateNameConflict

    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    path = tmp_path / "legacy.db"
    db = MediaDatabase(path, client_id="11", backend=backend)
    try:
        db.create_chunking_template(name="legacy", template_json="{}")
        db.create_chunking_template(name="mine", template_json="{}", user_id="11")
        with db.transaction() as conn:
            for statement in (
                "DROP INDEX IF EXISTS idx_template_private_live",
                "DROP INDEX IF EXISTS idx_template_catalog_live",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_template_name_not_deleted ON ChunkingTemplates(name) WHERE deleted = FALSE",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_template_name ON ChunkingTemplates(name) WHERE deleted = FALSE",
            ):
                db._execute_with_connection(conn, statement)
            if backend_name == "postgres":
                from tldw_Server_API.app.core.DB_Management.media_db.errors import SchemaError
                from tldw_Server_API.app.core.DB_Management.media_db.schema.template_names import (
                    ensure_postgres_template_names,
                )

                with pytest.raises(SchemaError, match="schema-owner migration"):
                    ensure_postgres_template_names(db, conn, validate_only=True)
    finally:
        db.release_context_connection()
        db.close_connection()

    reopened = MediaDatabase(path, client_id="11", backend=backend)
    try:
        assert reopened.get_chunking_template(name="legacy", owner_user_id="11") is None
        assert reopened.get_chunking_template(name="legacy")["user_id"] is None
        assert reopened.get_chunking_template(name="mine", owner_user_id="11")["version"] == 1
        reopened.create_chunking_template(name="mine", template_json="{}", user_id="22")
        with pytest.raises(TemplateNameConflict):
            reopened.create_chunking_template(name="mine", template_json="{}", user_id="11")
        assert reopened.get_chunking_template(name="mine", owner_user_id="22")["user_id"] == "22"
        if backend_name == "postgres":
            with reopened.transaction() as conn:
                ensure_postgres_template_names(reopened, conn, validate_only=True)
        else:
            from tldw_Server_API.app.core.DB_Management.media_db.schema.template_names import (
                ensure_sqlite_template_names,
            )

            with reopened.transaction() as conn:
                before = conn.execute("PRAGMA schema_version").fetchone()[0], conn.total_changes
                ensure_sqlite_template_names(reopened, conn)
                assert (conn.execute("PRAGMA schema_version").fetchone()[0], conn.total_changes) == before
    finally:
        reopened.release_context_connection()
        reopened.close_connection()


def test_per_user_sqlite_recovers_only_corroborated_legacy_owners(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda **kw: tmp_path)
    path = tmp_path / "11" / DatabasePaths.MEDIA_DB_NAME
    path.parent.mkdir()
    db = MediaDatabase(path, client_id="11")
    try:
        db.create_chunking_template(name="owned", template_json="{}")
        db.create_chunking_template(name="unverified", template_json="{}")
        with db.transaction() as conn:
            db._execute_with_connection(
                conn, "UPDATE ChunkingTemplates SET client_id = 'sync-worker' WHERE name = 'unverified'"
            )
            db._execute_with_connection(
                conn,
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_template_name ON ChunkingTemplates(name) WHERE deleted = FALSE",
            )
    finally:
        db.close_connection()
    reopened = MediaDatabase(path, client_id="11")
    try:
        assert reopened.get_chunking_template(name="owned", owner_user_id="11")["user_id"] == "11"
        assert reopened.get_chunking_template(name="owned", owner_user_id="22") is None
        assert reopened.get_chunking_template(name="unverified", owner_user_id="11") is None
    finally:
        reopened.close_connection()


@pytest.mark.parametrize("backend_name", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_builtin_seeding_never_restores_a_private_tombstone(backend_name, tmp_path, request):
    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    db = MediaDatabase(tmp_path / "seed.db", client_id="system", backend=backend)
    try:
        private = db.create_chunking_template(name="sample", template_json="{}", user_id="11")
        assert db.delete_chunking_template(name="sample", owner_user_id="11")
        assert db.seed_builtin_templates([{"name": "sample", "template": CONFIG}]) == 1
        assert db.get_chunking_template(name="sample", owner_user_id="22")["is_builtin"]
        assert db.get_chunking_template(uuid=private["uuid"], include_deleted=True)["deleted"]
        with db.transaction() as conn:
            db._execute_with_connection(
                conn, "UPDATE ChunkingTemplates SET deleted = ? WHERE is_builtin = ?", (True, True)
            )
        assert db.seed_builtin_templates([{"name": "sample", "template": CONFIG}]) == 1
        assert db.get_chunking_template(name="sample", owner_user_id="11")["is_builtin"]
    finally:
        db.release_context_connection()
        db.close_connection()
