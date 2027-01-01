"""Native state revision, history and persistent-chat contracts."""

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import character_memory, persona
from tldw_Server_API.app.core import feature_flags
from tldw_Server_API.app.core.AuthNZ import websocket_principal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware, chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona import session_manager
from tldw_Server_API.tests.Characters.test_character_functionality_db import sample_card_data
from tldw_Server_API.tests.Persona.test_persona_ws import _recv_until, _stub_persona_conversation

pytestmark = pytest.mark.integration
PROFILES = "/api/v1/persona/profiles"
DOCS = {
    "soul_md": "Remember our shared purpose",
    "identity_md": "Act as a field biographer",
    "heartbeat_md": "Check the index",
}


@pytest.fixture(params=["sqlite", "postgres"])
def api(request, tmp_path, monkeypatch):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "per-user"))
    path = DatabasePaths.get_chacha_db_path(21)
    db = CharactersRAGDB(path, client_id="21", backend=backend)
    observer = CharactersRAGDB(path, client_id="21", backend=backend)
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(persona.router, prefix="/api/v1/persona")
    app.include_router(character_memory.router, prefix="/api/v1/characters")

    async def current_user(request: Request):
        user_id = int(request.headers.get("X-Test-Owner", "21"))
        return User(id=user_id, username=f"state-owner-{user_id}", is_active=True)

    app.dependency_overrides[get_request_user] = current_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            profile = client.post(PROFILES, json={"name": "State revisions", "mode": "persistent_scoped"})
            assert profile.status_code == 201, profile.text
            pid = profile.json()["id"]
            yield SimpleNamespace(
                db=db,
                reader=observer,
                pg=backend is not None,
                pid=pid,
                app=app,
                client=client,
                url=f"{PROFILES}/{pid}/state",
            )
    finally:
        observer.close_all_connections()
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _seed(api, entries, *, persona_id=None, user_id="21", when="2090-01-01T00:00:00+00:00"):
    with api.db.transaction() as conn:
        conn.executemany(
            "INSERT INTO persona_memory_entries"
            "(id, persona_id, user_id, memory_type, content, archived, deleted, created_at, last_modified) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (key, persona_id or api.pid, user_id, kind, key, archived, deleted, when, when)
                for key, kind, archived, deleted in entries
            ],
        )


def _rows(api, kind="persona_state_soul"):
    with chacha_operation(independent=True):
        cursor = api.reader.execute_query(
            "SELECT id, content, archived, deleted, version, created_at, last_modified FROM persona_memory_entries "
            "WHERE persona_id = ? AND user_id = ? AND memory_type = ? ORDER BY id",
            (api.pid, "21", kind),
            read_only=True,
        )
        return [dict(row) for row in cursor.fetchall()]


def _put(api, body):
    response = api.client.put(api.url, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _recent_unrelated(api):
    _seed(api, [(f"field-note-{i:03}", "fact", False, False) for i in range(501)])


def test_current_and_history_filter_state_before_their_limits(api):
    _put(api, DOCS)
    _recent_unrelated(api)
    state = api.client.get(api.url)
    assert state.status_code == 200 and {k: state.json()[k] for k in DOCS} == DOCS
    history = api.client.get(api.url + "/history", params={"limit": 3})
    assert history.status_code == 200, history.text
    assert {row["field"]: row["content"] for row in history.json()["entries"]} == DOCS


def test_current_and_history_keep_the_published_instant(api, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import context, persona_state_store

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 5, 13, 24, 47, 123456, tzinfo=timezone.utc).astimezone(tz)

    for module in (persona, context, persona_state_store):
        monkeypatch.setattr(module, "datetime", FixedClock)
    state = _put(api, {"soul_md": "A timed revision"})
    (entry,) = api.client.get(api.url + "/history").json()["entries"]
    for timestamp in (state["last_modified"], entry["created_at"], entry["last_modified"]):
        observed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        assert observed == FixedClock.now(timezone.utc)
    changed = api.client.post(api.url + "/archive", json={"entry_id": entry["entry_id"]})
    assert changed.status_code == 200, changed.text
    (archived,) = api.client.get(api.url + "/history").json()["entries"]
    assert datetime.fromisoformat(archived["last_modified"].replace("Z", "+00:00")) == FixedClock.now(timezone.utc)


def test_legacy_duplicate_state_rows_cannot_hide_a_different_current_field(api):
    _put(api, DOCS)
    _seed(api, [(f"duplicate-{i:03}", "persona_state_soul", False, False) for i in range(501)])
    state = api.client.get(api.url)
    assert state.status_code == 200, state.text
    assert {k: state.json()[k] for k in DOCS} == {**DOCS, "soul_md": "duplicate-000"}
    history = api.client.get(api.url + "/history", params={"limit": 2}).json()["entries"]
    assert [row["entry_id"] for row in history] == ["duplicate-000", "duplicate-001"]


def test_persistent_websocket_chat_receives_all_state_documents_after_unrelated_memories(api, monkeypatch):
    _put(api, DOCS)
    _recent_unrelated(api)
    sid = api.db.create_persona_session(
        {
            "id": "state-chat",
            "persona_id": api.pid,
            "user_id": "21",
            "mode": "persistent_scoped",
            "status": "active",
            "reuse_allowed": True,
        }
    )
    manager = session_manager.SessionManager()
    monkeypatch.setattr(session_manager, "get_session_manager", lambda: manager)
    if api.pg:
        monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", lambda parser=None: api.db.backend)

    async def authenticated(*args, **kwargs):
        return SimpleNamespace(user_id=21, active_org_id=None, active_team_id=None, token_type="api_key")

    monkeypatch.setattr(websocket_principal, "resolve_ws_principal_or_deprecated_query", authenticated)
    calls = _stub_persona_conversation(monkeypatch)
    with api.client.websocket_connect("/api/v1/persona/stream") as ws:
        ws.receive_json()
        ws.send_json({"type": "user_message", "session_id": sid, "text": "who are you?"})
        _recv_until(ws, lambda message: message.get("event") == "assistant_delta")
    assert all(content in calls[0]["system_prompt"] for content in DOCS.values())


@pytest.mark.parametrize("action", ["restore", "archive"])
def test_target_by_id_beyond_history_limit_preserves_lifecycle_and_scope(api, action):
    _seed(
        api,
        [
            ("old-revision", "persona_state_identity", action == "restore", False),
            ("discarded", "persona_state_identity", False, True),
            ("not-state", "fact", False, False),
        ],
        when="2001-01-01T00:00:00+00:00",
    )
    _seed(api, [(f"other-revision-{i:03}", "persona_state_soul", True, False) for i in range(210)])
    another = api.client.post(PROFILES, json={"name": "Another persona", "mode": "persistent_scoped"}).json()["id"]
    _seed(api, [("other-persona", "persona_state_identity", False, False)], persona_id=another)
    _seed(api, [("mismatched-owner", "persona_state_identity", False, False)], user_id="23")
    url = f"{api.url}/{action}"
    for entry_id in ("missing", "discarded", "not-state", "other-persona", "mismatched-owner"):
        result = api.client.post(url, json={"entry_id": entry_id})
        assert result.status_code == 404 and result.json()["detail"] == "State history entry not found"
    foreign = api.client.post(url, json={"entry_id": "old-revision"}, headers={"X-Test-Owner": "22"})
    assert foreign.status_code == 404 and foreign.json()["detail"] == "Persona profile not found"
    changed = api.client.post(url, json={"entry_id": "old-revision"})
    assert changed.status_code == 200, changed.text
    assert changed.json()["identity_md"] == ("old-revision" if action == "restore" else None)
    again = api.client.post(url, json={"entry_id": "old-revision"})
    assert again.json() == changed.json()
    row = next(row for row in _rows(api, "persona_state_identity") if row["id"] == "old-revision")
    assert row["version"] == 2
    assert api.client.delete(f"{PROFILES}/{api.pid}").status_code == 200
    assert api.client.post(url, json={"entry_id": "old-revision"}).status_code == 404


@pytest.mark.parametrize("operation", ["replace", "clear", "restore"])
def test_all_active_legacy_siblings_are_retired_and_history_is_retained(api, operation):
    _seed(
        api,
        [("grandparent", "persona_state_soul", True, False), ("deleted", "persona_state_soul", False, True)],
        when="2001-01-01T00:00:00+00:00",
    )
    _seed(api, [(f"legacy-{i:03}", "persona_state_soul", False, False) for i in range(211)])
    if operation == "restore":
        response = api.client.post(api.url + "/restore", json={"entry_id": "grandparent"})
        assert response.status_code == 200, response.text
        expected = ["grandparent"]
    else:
        value = "replacement" if operation == "replace" else None
        assert _put(api, {"soul_md": value})["soul_md"] == value
        expected = [value] if value else []
    rows = _rows(api)
    assert [r["content"] for r in rows if not r["archived"] and not r["deleted"]] == expected
    assert len([r for r in rows if r["id"].startswith("legacy-") and r["archived"] and r["version"] == 2]) == 211
    assert next(r for r in rows if r["id"] == "deleted")["version"] == 1


@contextmanager
def _reject(api, event, predicate):
    # The event and predicates below are fixed test literals.
    with api.db.transaction() as conn:
        if api.pg:
            conn.execute(
                "CREATE FUNCTION reject_revision() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION 'controlled state refusal'; END $$"
            )
            conn.execute(
                f"CREATE TRIGGER reject_revision BEFORE {event} ON persona_memory_entries "
                f"FOR EACH ROW WHEN ({predicate}) EXECUTE FUNCTION reject_revision()"
            )
        else:
            conn.execute(
                f"CREATE TRIGGER reject_revision BEFORE {event} ON persona_memory_entries "
                f"WHEN {predicate} BEGIN SELECT RAISE(ABORT, 'controlled state refusal'); END"
            )
    try:
        yield
    finally:
        with api.db.transaction() as conn:
            conn.execute(
                "DROP TRIGGER reject_revision ON persona_memory_entries" if api.pg else "DROP TRIGGER reject_revision"
            )


@pytest.mark.parametrize("failure", ["second-insert", "archive-sibling", "restore-target"])
def test_rejected_transition_rolls_back_all_row_versions_and_retries(api, failure):
    _put(api, DOCS)
    _seed(api, [("restore-me", "persona_state_soul", True, False)])
    old = {k: _rows(api, k) for k in ("persona_state_soul", "persona_state_identity", "persona_state_heartbeat")}
    if failure == "restore-target":
        event, check = "UPDATE", "OLD.id = 'restore-me' AND NEW.archived = FALSE"
        url, params, method = api.url + "/restore", {"entry_id": "restore-me"}, "POST"
    else:
        event, check = (
            ("INSERT", "NEW.content = 'new identity'")
            if failure == "second-insert"
            else ("UPDATE", "OLD.memory_type = 'persona_state_soul' AND NEW.archived = TRUE")
        )
        url, params, method = api.url, {"soul_md": "new soul", "identity_md": "new identity"}, "PUT"
    with _reject(api, event, check):
        rejected = api.client.request(method, url, json=params)
    assert rejected.status_code == 500
    assert {k: _rows(api, k) for k in old} == old
    result = api.client.request(method, url, json=params)
    assert result.status_code == 200, result.text
    assert result.json()["soul_md"] == ("restore-me" if failure == "restore-target" else "new soul")


def _trace_sqlite_writer_begin(monkeypatch):
    """Signal when the next writer's native connection executes BEGIN IMMEDIATE."""
    attempting = threading.Event()
    begin = ChaChaNotes_DB.begin_immediate_if_needed

    def trace(sql):
        if sql.strip().upper() == "BEGIN IMMEDIATE":
            attempting.set()

    def observed_begin(conn):
        conn.set_trace_callback(trace)
        try:
            return begin(conn)
        finally:
            conn.set_trace_callback(None)

    monkeypatch.setattr(ChaChaNotes_DB, "begin_immediate_if_needed", observed_begin)
    return attempting


def _wait_for_profile_lock(reader, winner_pid, contender):
    """Observe a separate PostgreSQL session blocked by the winning state writer."""
    deadline = time.monotonic() + 8
    while not contender.done() and time.monotonic() < deadline:
        waiting = reader.execute_query(
            "SELECT query FROM pg_stat_activity WHERE datname = current_database() AND ? = ANY(pg_blocking_pids(pid))",
            (winner_pid,),
            read_only=True,
        ).fetchone()
        if waiting:
            assert "FROM persona_profiles" in waiting["query"] and "FOR UPDATE" in waiting["query"]
            return
        time.sleep(0.01)
    pytest.fail("The competing state request never blocked on the winning profile transaction")


@pytest.mark.parametrize("competitor", ["replace", "restore"])
def test_overlapping_state_writes_return_their_own_committed_revisions(api, monkeypatch, competitor):
    _put(api, DOCS)
    _seed(api, [("restorable", "persona_state_soul", True, False)])
    entered, release = threading.Event(), threading.Event()
    insert = PersonaStateStore.add_persona_memory_entry
    winner_pid = None

    def pause_first(store, payload):
        nonlocal winner_pid
        if payload.get("content") == "first writer":
            if api.pg:
                winner_pid = store.get_connection().info.backend_pid
            entered.set()
            if not release.wait(12):
                raise RuntimeError("First writer was not released")
        return insert(store, payload)

    monkeypatch.setattr(PersonaStateStore, "add_persona_memory_entry", pause_first)
    with TestClient(api.app, raise_server_exceptions=False) as other, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(api.client.put, api.url, json={"soul_md": "first writer", "identity_md": "new identity"})
        try:
            assert entered.wait(8)
            observed = other.get(api.url)
            if not api.pg:
                attempting = _trace_sqlite_writer_begin(monkeypatch)
            second = pool.submit(
                other.request,
                "PUT" if competitor == "replace" else "POST",
                api.url if competitor == "replace" else api.url + "/restore",
                json={"soul_md": "second writer"} if competitor == "replace" else {"entry_id": "restorable"},
            )
            if api.pg:
                _wait_for_profile_lock(api.reader, winner_pid, second)
            else:
                assert attempting.wait(8), "The competing request never attempted its write transaction"
                with closing(sqlite3.connect(api.db.db_path_str, timeout=0)) as probe:
                    with pytest.raises(sqlite3.OperationalError) as blocked:
                        probe.execute("BEGIN IMMEDIATE")
                    assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert not second.done(), "The competing request returned while the first writer held the lock"
        finally:
            release.set()
        first_response, second_response = first.result(timeout=15), second.result(timeout=15)
    assert observed.status_code == 200 and {k: observed.json()[k] for k in DOCS} == DOCS
    assert first_response.status_code == second_response.status_code == 200
    assert first_response.json()["soul_md"] == "first writer"
    final = "second writer" if competitor == "replace" else "restorable"
    assert second_response.json()["soul_md"] == final and second_response.json()["identity_md"] == "new identity"
    assert [r["content"] for r in _rows(api) if not r["archived"]] == [final]


@pytest.mark.parametrize("action", ["replace", "restore"])
def test_driver_open_transaction_can_roll_back_a_successful_revision(api, action):
    _put(api, DOCS)
    _seed(api, [("older", "persona_state_soul", True, False)])
    before = _rows(api)
    conn = api.db.get_connection()
    conn.execute("BEGIN")
    try:
        conn.execute("UPDATE persona_profiles SET name = 'Before state' WHERE id = ?", (api.pid,))
        if action == "restore":
            result = api.db.persona_state_store.set_persona_state_revision_archived(
                persona_id=api.pid, user_id="21", entry_id="older", archived=False
            )
        else:
            result = api.db.persona_state_store.replace_persona_state_documents(
                persona_id=api.pid, user_id="21", updates={"soul_md": "new"}
            )
        assert result
        assert _rows(api) == before
    finally:
        conn.rollback()
    assert _rows(api) == before
    assert api.client.get(f"{PROFILES}/{api.pid}").json()["name"] == "State revisions"


def test_caller_can_commit_surrounding_work_after_late_revision_failure(api):
    _put(api, DOCS)
    before = _rows(api)
    with _reject(api, "INSERT", "NEW.content = 'refused'"):
        conn = api.db.get_connection()
        conn.execute("BEGIN")
        try:
            conn.execute("UPDATE persona_profiles SET name = 'Before state' WHERE id = ?", (api.pid,))
            with pytest.raises(CharactersRAGDBError):
                api.db.persona_state_store.replace_persona_state_documents(
                    persona_id=api.pid, user_id="21", updates={"soul_md": "first", "identity_md": "refused"}
                )
            conn.execute("UPDATE persona_profiles SET system_prompt = 'After state' WHERE id = ?", (api.pid,))
            conn.commit()
        finally:
            conn.rollback()
    assert _rows(api) == before
    profile = api.client.get(f"{PROFILES}/{api.pid}").json()
    assert (profile["name"], profile["system_prompt"]) == ("Before state", "After state")


@pytest.mark.parametrize("stage", ["archive", "insert", "restore"])
def test_silently_rejected_native_write_cannot_report_a_successful_revision(api, stage):
    _put(api, DOCS)
    _seed(api, [("old-target", "persona_state_soul", True, False)])
    before = _rows(api)
    if stage == "insert":
        event, condition = "INSERT", "NEW.content = 'replace-me'"
    else:
        event = "UPDATE"
        condition = (
            "NEW.archived = TRUE AND OLD.memory_type = 'persona_state_soul'"
            if stage == "archive"
            else "NEW.archived = FALSE AND OLD.id = 'old-target'"
        )
    with api.db.transaction() as conn:
        if api.pg:
            conn.execute(
                "CREATE FUNCTION skip_state_write() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$"
            )
            conn.execute(
                f"CREATE TRIGGER skip_state_write BEFORE {event} ON persona_memory_entries "
                f"FOR EACH ROW WHEN ({condition}) EXECUTE FUNCTION skip_state_write()"
            )
        else:
            conn.execute(
                f"CREATE TRIGGER skip_state_write BEFORE {event} ON persona_memory_entries "
                f"WHEN {condition} BEGIN SELECT RAISE(IGNORE); END"
            )
    result = (
        api.client.post(api.url + "/restore", json={"entry_id": "old-target"})
        if stage == "restore"
        else api.client.put(api.url, json={"soul_md": "replace-me"})
    )
    assert result.status_code == 500
    assert _rows(api) == before


def test_character_memory_unarchive_restores_exactly_one_persona_state_revision(api):
    cid = api.db.add_character_card(sample_card_data(name="Joint character state"))
    pid = character_memory.get_or_create_character_persona_profile(api.db, str(cid), "Joint character state", "21")
    url = f"{PROFILES}/{pid}/state"
    for content in ("older", "current"):
        assert api.client.put(url, json={"soul_md": content}).status_code == 200
    entries = api.client.get(url + "/history").json()["entries"]
    target = next(entry["entry_id"] for entry in entries if entry["content"] == "older")
    path = f"/api/v1/characters/{cid}/memories/{target}/archive"
    denied = api.client.post(path, json={"archived": False}, headers={"X-Test-Owner": "22"})
    assert denied.status_code == 404
    restored = api.client.post(path, json={"archived": False})
    active = api.client.get(url + "/history", params={"include_archived": False}).json()["entries"]
    assert (restored.status_code, [e["entry_id"] for e in active]) == (200, [target])
    assert restored.json()["content"] == "older" and restored.json()["archived"] is False
    assert datetime.fromisoformat(restored.json()["last_modified"].replace("Z", "+00:00")).tzinfo is not None
    archived = api.client.post(path, json={"archived": True})
    assert archived.status_code == 200 and archived.json()["archived"] is True
    assert api.client.get(url).json()["soul_md"] is None


def test_ordinary_character_memories_keep_independent_archive_states(api):
    cid = api.db.add_character_card(sample_card_data(name="Independent character memories"))
    path = f"/api/v1/characters/{cid}/memories"
    ids = []
    for content in ("one fact", "another fact"):
        added = api.client.post(path, json={"memory_type": "fact", "content": content})
        assert added.status_code == 201, added.text
        ids.append(added.json()["id"])
    for archived in (True, False):
        changed = api.client.post(f"{path}/{ids[0]}/archive", json={"archived": archived})
        assert changed.status_code == 200 and changed.json()["archived"] is archived
        rows = api.client.get(path).json()["memories"]
        assert {row["id"] for row in rows} == ({ids[1]} if archived else set(ids))
