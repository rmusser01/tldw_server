"""Exercise transcript import transactions through the mounted Persona API."""

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona
from tldw_Server_API.app.core import feature_flags
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware, chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, InputError
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError

pytestmark = pytest.mark.integration
PROFILES = "/api/v1/persona/profiles"
LINES = [f"Thank you for sharing field observation number {n}." for n in range(1, 11)]


@pytest.fixture(params=["sqlite", "postgres"])
def api(request, tmp_path, monkeypatch):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    path = tmp_path / "persona.db"
    db = CharactersRAGDB(path, client_id="21", backend=backend)
    reader = CharactersRAGDB(path, client_id="21", backend=backend)
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(persona.router, prefix="/api/v1/persona")

    async def current_user(request: Request):
        owner = int(request.headers.get("X-Test-Owner", "21"))
        return User(id=owner, username=f"fixture-{owner}", is_active=True)

    app.dependency_overrides[get_request_user] = current_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            profile = client.post(PROFILES, json={"name": "Primary", "mode": "session_scoped"})
            assert profile.status_code == 201, profile.text
            pid = profile.json()["id"]
            yield SimpleNamespace(
                db=db, reader=reader, pg=backend is not None, client=client, pid=pid, url=f"{PROFILES}/{pid}/exemplars"
            )
    finally:
        reader.close_all_connections()
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _import(api, size=3, *, headers=None):
    return api.client.post(
        api.url + "/import",
        headers=headers,
        json={
            "transcript": "\n".join(LINES[:size]),
            "max_candidates": size,
            "notes": "Field log",
            "source_ref": "local://field-log",
        },
    )


def _stored(api):
    with chacha_operation():
        return [
            row["content"]
            for row in api.reader.execute_query(
                "SELECT content FROM persona_exemplars WHERE persona_id=? AND user_id=? ORDER BY priority DESC",
                (api.pid, "21"),
            ).fetchall()
        ]


@contextmanager
def _on_second_candidate(api, monkeypatch, stage):
    if stage == "response":
        import_batch = api.db.persona_state_store.import_persona_exemplars

        def refuse_response(*args, project=None, **kwargs):
            def wrapped_project(row):
                if row["content"] == LINES[1]:
                    raise ValueError("Controlled response projection failure")
                return project(row) if project is not None else row

            return import_batch(*args, project=wrapped_project, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(api.db.persona_state_store, "import_persona_exemplars", refuse_response)
            yield
        return
    if stage == "decode":
        decode = PersonaStateStore._persona_exemplar_row_to_dict

        def refuse_second(store, row):
            if row["content"] == LINES[1]:
                raise CharactersRAGDBError("Controlled readback failure")
            return decode(store, row)

        with monkeypatch.context() as patch:
            patch.setattr(PersonaStateStore, "_persona_exemplar_row_to_dict", refuse_second)
            yield
        return
    action = {
        "insert": (
            "RAISE EXCEPTION 'Controlled second insert failure';"
            if api.pg
            else "SELECT RAISE(ABORT, 'Controlled second insert failure');"
        ),
        "missing": "UPDATE persona_exemplars SET deleted=TRUE WHERE id=NEW.id;",
        "amend": "UPDATE persona_exemplars SET notes='Reviewed in storage' WHERE id=NEW.id;",
        "bad-version": "UPDATE persona_exemplars SET version='broken' WHERE id=NEW.id;",
    }[stage]
    with api.db.transaction() as conn:
        if api.pg:
            conn.execute(
                "CREATE FUNCTION exemplar_import_fault() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN IF NEW.content = 'Thank you for sharing field observation number 2.' THEN "
                + action
                + " END IF; RETURN NEW; END $$"
            )
            conn.execute(
                "CREATE TRIGGER exemplar_fault AFTER INSERT ON persona_exemplars "
                "FOR EACH ROW EXECUTE FUNCTION exemplar_import_fault()"
            )
        else:
            conn.execute(
                "CREATE TRIGGER exemplar_fault AFTER INSERT ON persona_exemplars "
                "WHEN NEW.content = 'Thank you for sharing field observation number 2.' BEGIN " + action + " END"
            )
    try:
        yield
    finally:
        with api.db.transaction() as conn:
            conn.execute(
                "DROP TRIGGER exemplar_fault ON persona_exemplars" if api.pg else "DROP TRIGGER exemplar_fault"
            )


@pytest.mark.parametrize("stage", ["insert", "missing", "decode", "response"])
def test_failure_rolls_back_all_rows_and_retry_creates_the_batch_once(api, monkeypatch, stage):
    with _on_second_candidate(api, monkeypatch, stage):
        failed = _import(api)
    assert failed.status_code == 500
    if stage == "missing":
        assert failed.json()["detail"] == "Failed to load imported persona exemplar"
    assert _stored(api) == []
    retried = _import(api)
    assert retried.status_code == 201, retried.text
    assert [item["content"] for item in retried.json()] == _stored(api) == LINES[:3]


@pytest.mark.parametrize("size", [1, 10])
def test_import_uses_one_offloaded_transaction_and_returns_ordered_drafts(api, monkeypatch, size):
    loop_threads, write_threads, projection_threads, readbacks = [], [], [], []
    offload = asyncio.to_thread
    transaction = api.db.transaction
    import_batch = api.db.persona_state_store.import_persona_exemplars

    async def trace_offload(operation, *args, **kwargs):
        loop_threads.append(threading.get_ident())
        return await offload(operation, *args, **kwargs)

    def trace_import(*args, project=None, **kwargs):
        assert project is not None

        def trace_projection(row):
            projection_threads.append(threading.get_ident())
            return project(row)

        return import_batch(*args, project=trace_projection, **kwargs)

    @contextmanager
    def trace_transaction(*args, **kwargs):
        write_threads.append(threading.get_ident())
        with transaction(*args, **kwargs) as conn:

            def trace_execute(query, *params):
                if "FROM PERSONA_EXEMPLARS" in query.upper():
                    readbacks.append(query)
                return conn.execute(query, *params)

            yield SimpleNamespace(execute=trace_execute, executemany=conn.executemany)

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "to_thread", trace_offload)
        patch.setattr(api.db.persona_state_store, "import_persona_exemplars", trace_import)
        patch.setattr(api.db, "transaction", trace_transaction)
        response = _import(api, size)
    assert response.status_code == 201, response.text
    rows = response.json()
    assert [item["content"] for item in rows] == _stored(api) == LINES[:size]
    assert len(loop_threads) == len(write_threads) == 1 and loop_threads != write_threads
    assert projection_threads == write_threads * size
    assert len(readbacks) == 1
    assert len({item["id"] for item in rows}) == size
    assert [item["priority"] for item in rows] == list(range(size, 0, -1))
    assert all(item["source_type"] == "generated_candidate" and item["enabled"] is False for item in rows)
    assert all(item["user_id"] == "21" and item["persona_id"] == api.pid and item["version"] == 1 for item in rows)
    assert all(item["tone"] == "warm" and item["scenario_tags"] == ["small_talk"] for item in rows)
    assert all(
        item["notes"].endswith("Source notes: Field log") and item["source_ref"] == "local://field-log" for item in rows
    )
    assert api.client.get(api.url).json() == []
    visible = api.client.get(api.url, params={"include_disabled": True})
    assert visible.status_code == 200, visible.text
    assert [item["id"] for item in visible.json()] == [item["id"] for item in rows]


def test_empty_import_and_foreign_or_deleted_profile_preserve_access_contract(api):
    empty = {"transcript": "short"}
    assert api.client.post(api.url + "/import", json=empty).json() == []
    foreign = {"X-Test-Owner": "22"}
    assert _import(api, headers=foreign).status_code == 404
    missing = api.client.post(api.url + "/import", headers=foreign, json=empty)
    assert missing.status_code == 404 and missing.json()["detail"] == "Persona profile not found"
    assert api.client.delete(f"{PROFILES}/{api.pid}").status_code == 200
    assert _import(api).status_code == 404
    assert _stored(api) == []


def test_native_list_filters_active_owned_drafts(api):
    created = _import(api)
    assert created.status_code == 201, created.text
    active = api.client.get(api.url)
    assert active.status_code == 200 and active.json() == []
    drafts = api.client.get(api.url, params={"include_disabled": True})
    assert drafts.status_code == 200, drafts.text
    assert drafts.json() == created.json()
    all_personas = api.reader.list_persona_exemplars(user_id="21", include_disabled=True)
    assert [item["id"] for item in all_personas] == [item["id"] for item in drafts.json()]


@pytest.mark.parametrize("stage", ["insert", "missing", "decode"])
def test_failed_batch_preserves_work_before_and_after_in_callers_transaction(api, monkeypatch, stage):
    def single(content):
        return api.db.create_persona_exemplar({"user_id": "21", "persona_id": api.pid, "content": content})

    with _on_second_candidate(api, monkeypatch, stage), api.db.transaction():
        single("Before the failed batch")
        with pytest.raises((CharactersRAGDBError, NotFoundError)):
            api.db.persona_state_store.import_persona_exemplars(
                persona_id=api.pid,
                user_id="21",
                candidates=[{"content": content, "enabled": False} for content in LINES[:3]],
            )
        single("After the failed batch")
        assert _stored(api) == []
    assert set(_stored(api)) == {"Before the failed batch", "After the failed batch"}


def test_store_checks_later_candidates_and_applies_authoritative_scope(api):
    candidates = [
        {"id": key, "content": content, "user_id": "wrong", "persona_id": "wrong"}
        for key, content in zip(("z-last", "a-first", "m-middle"), LINES[:3], strict=True)
    ]
    with pytest.raises(InputError):
        api.db.persona_state_store.import_persona_exemplars(persona_id=api.pid, user_id="21", candidates=[*candidates, {"content": " "}])
    with pytest.raises(InputError):
        api.db.persona_state_store.import_persona_exemplars(persona_id=api.pid, user_id="21", candidates=candidates * 4)
    assert _stored(api) == []
    rows = api.db.persona_state_store.import_persona_exemplars(persona_id=api.pid, user_id="21", candidates=candidates)
    assert [(row["id"], row["user_id"], row["persona_id"]) for row in rows] == [
        (candidate["id"], "21", api.pid) for candidate in candidates
    ]


def test_receipt_contains_values_written_by_storage(api, monkeypatch):
    with _on_second_candidate(api, monkeypatch, "amend"):
        response = _import(api)
    assert response.status_code == 201, response.text
    second = response.json()[1]
    assert second["content"] == LINES[1] and second["notes"] == "Reviewed in storage"
    readback = api.client.get(f"{api.url}/{second['id']}", params={"include_disabled": True})
    assert readback.json() == second


def test_successful_batch_respects_caller_rollback(api):
    with pytest.raises(RuntimeError, match="Discard outer work"), api.db.transaction():
        rows = api.db.persona_state_store.import_persona_exemplars(
            persona_id=api.pid, user_id="21", candidates=[{"content": line} for line in LINES[:3]]
        )
        assert [row["content"] for row in rows] == LINES[:3]
        assert _stored(api) == []
        raise RuntimeError("Discard outer work")
    assert _stored(api) == []


@pytest.mark.parametrize("api", ["sqlite"], indirect=True)
def test_malformed_stored_version_rolls_back_before_the_http_error(api, monkeypatch):
    with _on_second_candidate(api, monkeypatch, "bad-version"):
        response = _import(api)
    assert response.status_code == 500 and response.json()["detail"] == "Failed to import persona exemplars"
    assert _stored(api) == []
    assert _import(api).status_code == 201
    assert _stored(api) == LINES[:3]


def test_driver_opened_transaction_can_roll_back_successful_import(api):
    conn = api.db.get_connection()
    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE persona_profiles SET name = 'Before import' WHERE id = ?", (api.pid,))
        rows = api.db.persona_state_store.import_persona_exemplars(
            persona_id=api.pid, user_id="21", candidates=[{"content": line} for line in LINES[:3]]
        )
        assert [row["content"] for row in rows] == LINES[:3]
    finally:
        conn.rollback()
    assert _stored(api) == []
    assert api.client.get(f"{PROFILES}/{api.pid}").json()["name"] == "Primary"


def test_driver_opened_transaction_can_commit_unrelated_work_after_rejected_import(api, monkeypatch):
    with _on_second_candidate(api, monkeypatch, "insert"):
        conn = api.db.get_connection()
        conn.execute("BEGIN")
        try:
            conn.execute("UPDATE persona_profiles SET name = 'Before import' WHERE id = ?", (api.pid,))
            with pytest.raises(CharactersRAGDBError):
                api.db.persona_state_store.import_persona_exemplars(
                    persona_id=api.pid, user_id="21", candidates=[{"content": line} for line in LINES[:3]]
                )
            conn.execute("UPDATE persona_profiles SET system_prompt = 'After import' WHERE id = ?", (api.pid,))
            conn.commit()
        finally:
            conn.rollback()
    profile = api.client.get(f"{PROFILES}/{api.pid}").json()
    assert (profile["name"], profile["system_prompt"]) == ("Before import", "After import")
    assert _stored(api) == []
