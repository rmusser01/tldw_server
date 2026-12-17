"""Native chat settings transactions and steady-state auxiliary storage operations."""

from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as chats
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha_module
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(tmp_path / "settings.db", client_id="2", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()


def _conversation(db):
    return db.add_conversation({"title": "Settings", "assistant_kind": "persona", "assistant_id": "fixture-persona"})


def test_version_failure_rolls_back_settings_inside_a_caller_transaction(db):
    cid = _conversation(db)
    assert db.upsert_conversation_settings(cid, {"theme": "initial"})
    initial = db.get_conversation_settings(cid)
    initial_version = db.get_conversation_by_id(cid)["version"]
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET title = 'Outer change' WHERE id = ?", (cid,))

        class FailingVersionWrite:
            def execute(self, sql, *args):
                if sql.strip().startswith("UPDATE conversations"):
                    return conn.execute("SELECT * FROM missing_settings_version_write_target")
                return conn.execute(sql, *args)

        assert db.upsert_conversation_settings(cid, {"theme": "pending"}, conn=FailingVersionWrite()) is False

    assert db.get_conversation_settings(cid) == initial
    parent = db.get_conversation_by_id(cid)
    assert (parent["version"], parent["title"]) == (initial_version, "Outer change")


def test_missing_and_deleted_parents_never_gain_settings(db):
    cid = _conversation(db)
    assert db.upsert_conversation_settings(cid, {"theme": "retained"})
    initial = db.get_conversation_settings(cid)
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET deleted = TRUE WHERE id = ?", (cid,))
        assert db.upsert_conversation_settings(cid, {"theme": "invalid"}, conn=conn) is False
    assert db.get_conversation_settings(cid) == initial
    assert db.upsert_conversation_settings("missing-conversation", {"theme": "invalid"}) is False
    assert db.get_conversation_settings("missing-conversation") is None


def test_concurrent_http_patches_keep_both_documents_and_advance_both_versions(db):
    cid = _conversation(db)
    assert db.upsert_conversation_settings(cid, {"temperature": 0.7})
    initial_version = db.get_conversation_by_id(cid)["version"]
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chats.router, prefix="/api/v1/chats")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[chats.get_request_user] = lambda: SimpleNamespace(id=2)
    app.dependency_overrides[chats.require_expected_user] = lambda: None
    ready = Barrier(2)
    with TestClient(app) as client:

        def patch(settings):
            ready.wait(timeout=10)
            response = client.put(f"/api/v1/chats/{cid}/settings", json={"settings": settings})
            assert response.status_code == 200, response.text

        with ThreadPoolExecutor(max_workers=2) as workers:
            list(
                workers.map(
                    patch,
                    [
                        {"temperature": 0.4, "characterMemoryById": {"1": {"note": "first"}}},
                        {"greetingScope": "chat", "characterMemoryById": {"2": {"note": "second"}}},
                    ],
                )
            )
    row = db.get_conversation_settings(cid)
    assert row["settings"]["temperature"] == 0.4
    assert row["settings"]["greetingScope"] == "chat"
    assert {key: value["note"] for key, value in row["settings"]["characterMemoryById"].items()} == {
        "1": "first",
        "2": "second",
    }
    assert row["settings_version"] == 3
    assert db.get_conversation_by_id(cid)["version"] == initial_version + 2


def test_warm_settings_metadata_persona_and_skills_do_no_ddl(db, monkeypatch):
    cid = _conversation(db)
    mids = [db.add_message({"conversation_id": cid, "sender": "assistant", "content": str(i)}) for i in range(3)]
    statements = []
    if db.backend_type == BackendType.SQLITE:
        db.get_connection().set_trace_callback(statements.append)
    else:
        execute = db.backend.execute

        def trace(statement, *args, **kwargs):
            statements.append(statement)
            return execute(statement, *args, **kwargs)

        monkeypatch.setattr(db.backend, "execute", trace)
    try:
        for turn in range(2):
            assert db.upsert_conversation_settings(cid, {"turn": turn})
            assert db.conversation_store.get_conversation_settings_for_ids([cid])[cid] == db.get_conversation_settings(cid)
            for mid in mids:
                assert db.add_message_metadata(mid, extra={"turn": turn})
            assert len(db.get_message_metadata_map(mids)) == len(mids)
            assert db.get_message_metadata(mids[0])["extra"] == {"turn": turn}
            assert db.upsert_persona_live_voice_session_summary(
                user_id=2, persona_id="p", session_id="s", started_at="2026-01-01"
            )
            assert db.record_persona_setup_event(
                user_id=2, persona_id="p", event_id=f"e-{turn}", run_id="r", event_type="started"
            )
            assert db.get_persona_live_voice_session_summary(user_id=2, persona_id="p", session_id="s")
            db.list_persona_setup_events(user_id=2, persona_id="p")
            assert db.list_skill_registry() == []
            assert db.count_skill_registry() == 0
    finally:
        if db.backend_type == BackendType.SQLITE:
            db.get_connection().set_trace_callback(None)
    ddl = [sql for sql in statements if sql.lstrip().upper().startswith(("CREATE ", "ALTER ", "DROP "))]
    assert ddl == []


@pytest.mark.parametrize("kind", ["sqlite", "postgres"])
def test_old_target_without_auxiliary_relations_bootstraps_before_first_access(kind, request, tmp_path, monkeypatch):
    class Legacy(CharactersRAGDB):
        _CURRENT_SCHEMA_VERSION = 91
        _POSTGRES_SCHEMA_VERSION = 97

    backend = request.getfixturevalue("pg_restricted_backend") if kind == "postgres" else None
    target = tmp_path / "restored.db"
    legacy = Legacy(target, client_id="2", backend=backend)
    try:
        cid = _conversation(legacy)
        with legacy.transaction() as conn:
            conn.execute("DROP TABLE conversation_settings")
            conn.execute("DROP TABLE message_metadata")
            conn.execute("DROP TABLE persona_live_voice_session_summaries")
            conn.execute("DROP TABLE IF EXISTS persona_setup_events")
            if kind == "sqlite":
                conn.execute("DROP TABLE skill_registry")
    finally:
        legacy.close_connection()
    first_backend = None
    if kind == "postgres":
        # Switch an already-warm shared facade to the restored target using the normal backend resolver.
        first_backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config_session"))
        selected = first_backend
        monkeypatch.setattr(chacha_module, "get_content_backend", lambda config: selected)
        current = CharactersRAGDB(tmp_path / "shared.db", client_id="2", config=ConfigParser())
        assert current.get_message_metadata("missing-on-first-target") is None
        current.close_connection()
        selected = backend
    else:
        current = CharactersRAGDB(target, client_id="2")
    try:
        with current.transaction() as conn:
            for name in (
                "conversation_settings",
                "message_metadata",
                "persona_live_voice_session_summaries",
                "persona_setup_events",
                "skill_registry",
            ):
                assert current.backend.table_exists(name, connection=getattr(conn, "_connection", conn)), name
        assert current.upsert_conversation_settings(cid, {"restored": True})
        assert current.get_conversation_settings(cid)["settings"] == {"restored": True}
    finally:
        current.close_connection()
        if first_backend is not None:
            first_backend.get_pool().close_all()
