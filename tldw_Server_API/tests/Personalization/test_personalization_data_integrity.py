from __future__ import annotations

import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, get_ident

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import personalization
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management import db_path_utils
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB, UsageEvent

pytestmark = pytest.mark.integration
API = "/api/v1/personalization"


@pytest.fixture
def personal_api(tmp_path, monkeypatch):
    path = tmp_path / "Personalization.db"
    app = FastAPI()
    app.include_router(personalization.router, prefix=API)
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="owner", is_active=True)
    monkeypatch.setattr(db_path_utils.DatabasePaths, "get_personalization_db_path", lambda user_id: path)
    monkeypatch.setattr("tldw_Server_API.app.core.feature_flags.is_personalization_enabled", lambda: True)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, path


def _observe_connections(monkeypatch, configure):
    connect = PersonalizationDB._connect

    def observed(db):
        conn = connect(db)
        configure(conn)
        return conn

    monkeypatch.setattr(PersonalizationDB, "_connect", observed)


def test_episodic_create_rejected_before_writes(personal_api):
    client, path = personal_api
    db = PersonalizationDB.for_path(path)
    response = client.post(f"{API}/memories", json={"content": "unsupported", "type": "episodic"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "type"]
    assert db.list_profile_user_ids() == []
    assert db.export_all_memories("1") == []


@pytest.mark.parametrize("fields", [{}, {"type": "semantic"}])
def test_semantic_create_round_trips_through_filtered_list(personal_api, fields):
    client, _ = personal_api
    payload = {"content": "A detail", "tags": ["test"], "pinned": True}
    response = client.post(f"{API}/memories", json={**payload, **fields})
    assert response.status_code == 201
    memory = response.json()
    assert memory["id"]
    assert memory == {**payload, "id": memory["id"], "type": "semantic", "hidden": False, "timestamp": None}
    listed = client.get(f"{API}/memories", params={"type": "semantic"}).json()["items"]
    assert len(listed) == 1
    assert listed[0]["timestamp"]
    assert listed[0] == {**memory, "timestamp": listed[0]["timestamp"]}


def test_profile_round_trips_partial_quiet_hours_and_proactive_types(personal_api):
    client, _ = personal_api
    # The real dependency opens the same file again for each request.
    profile = client.get(f"{API}/profile").json()
    assert profile["proactive_types"] is None and profile["quiet_hours"] is None
    prefs = {"proactive_types": ["goal", "reminder"], "quiet_hours": {"start": "22:30"}}
    saved = client.post(f"{API}/preferences", json=prefs).json()
    assert saved["proactive_types"] == prefs["proactive_types"]
    assert saved["quiet_hours"] == {"start": "22:30"}

    updated = client.post(f"{API}/preferences", json={"quiet_hours": {"end": "07:15"}})
    for response in (updated, client.get(f"{API}/profile"), client.post(f"{API}/opt-in", json={"enabled": True})):
        assert response.status_code == 200
        assert response.json()["proactive_types"] == ["goal", "reminder"]
        assert response.json()["quiet_hours"] == {"start": "22:30", "end": "07:15"}

    cleared = client.post(f"{API}/preferences", json={"proactive_types": []})
    assert cleared.json()["proactive_types"] == []
    assert client.get(f"{API}/profile").json()["proactive_types"] == []


@pytest.mark.parametrize("legacy", ["invalid", '{"goal": true}', '["goal", 3]'])
def test_invalid_legacy_types_do_not_break_profile(personal_api, legacy):
    client, path = personal_api
    PersonalizationDB.for_path(path).update_profile("1", proactive_types=legacy, quiet_hours_end="07:00")
    response = client.get(f"{API}/profile")
    assert response.status_code == 200
    assert response.json()["proactive_types"] is None
    assert response.json()["quiet_hours"] == {"end": "07:00"}


@pytest.mark.parametrize(
    ("method", "route", "payload"),
    [
        ("GET", "profile", None),
        ("POST", "preferences", {"response_style": "short"}),
        ("POST", "opt-in", {"enabled": True}),
    ],
)
def test_profile_counters_share_one_worker_query(personal_api, monkeypatch, method, route, payload):
    client, path = personal_api
    db = PersonalizationDB.for_path(path)
    db.bulk_add_memories("2", [{"content": "other"}])
    db.upsert_topic("2", "other", 1.0)
    db.insert_usage_event(UsageEvent("2", "read", "other"))
    counters = ("topic_count", "memory_count", "session_count")
    empty = client.get(f"{API}/profile").json()
    assert tuple(empty[key] for key in counters) == (0, 0, 0)

    db.bulk_add_memories("1", [{"content": "visible"}, {"content": "hidden", "hidden": True}])
    db.upsert_topic("1", "only", 1.0)
    for resource_id in ("a", "a", "b", "c", None):
        db.insert_usage_event(UsageEvent("1", "read", resource_id))

    queries = []

    def observe(conn):
        def trace(sql):
            if "COUNT(" in sql.upper():
                queries.append(get_ident())

        conn.set_trace_callback(trace)

    _observe_connections(monkeypatch, observe)
    event_loop_thread = client.portal.call(get_ident)
    response = client.request(method, f"{API}/{route}", json=payload)
    assert response.status_code == 200
    assert tuple(response.json()[key] for key in counters) == (1, 2, 3)
    assert len(queries) == 1
    assert queries[0] != event_loop_thread


def test_export_all_memories_in_one_owner_snapshot(personal_api, monkeypatch):
    client, path = personal_api
    assert client.get(f"{API}/memories/export").json() == {"memories": [], "total": 0}
    db = PersonalizationDB.for_path(path)
    db.get_or_create_profile("2")
    timestamp = "2026-01-01T01:00:00+00:00"
    insert = "INSERT INTO semantic_memories(id,user_id,content,tags,pinned,hidden,created_at) VALUES(?,?,?,?,?,?,?)"
    ids = [f"m{i:05}" for i in range(10_001)]
    with db.transaction(immediate=True) as conn:
        conn.executemany(
            insert, ((mid, "1", mid, '["tag"]', 1, i % 2, timestamp) for i, mid in enumerate(reversed(ids)))
        )
        conn.execute(insert, ("other", "2", "private", None, 0, 0, timestamp))

    # Commit a concurrent edit after SQLite has begun scanning the original rows.
    writes = []

    def observe(conn):
        def trace(sql):
            active = "FROM SEMANTIC_MEMORIES" in sql.upper() and "ORDER BY" in sql.upper()
            conn.set_progress_handler(during_scan if active else None, 500)

        def during_scan():
            if not writes:
                with closing(sqlite3.connect(path)) as writer, writer:
                    writer.execute("DELETE FROM semantic_memories WHERE id = ?", (ids[-1],))
                    writer.execute(insert, ("later", "1", "later", None, 0, 0, timestamp))
                writes.append(True)
            return 0

        conn.set_trace_callback(trace)

    _observe_connections(monkeypatch, observe)
    response = client.get(f"{API}/memories/export")
    assert response.status_code == 200
    body = response.json()
    assert writes and set(body) == {"memories", "total"}
    assert body["total"] == len(ids)
    assert [row["id"] for row in body["memories"]] == ids
    assert body["memories"][1] == {
        "id": ids[1],
        "content": ids[1],
        "type": "semantic",
        "tags": ["tag"],
        "pinned": True,
        "hidden": True,
        "timestamp": "2026-01-01T01:00:00Z",
    }


def test_failed_import_rolls_back_profile_and_retries_once(personal_api):
    client, path = personal_api
    db = PersonalizationDB.for_path(path)
    db.bulk_add_memories("2", [{"content": "other"}])
    with db.transaction(immediate=True) as conn:
        conn.execute("""
            CREATE TRIGGER abort_import BEFORE INSERT ON semantic_memories WHEN NEW.content='second'
            BEGIN SELECT RAISE(ABORT, 'rejected input'); END
        """)
    payload = {"memories": [{"content": "first", "user_id": "2"}, {"content": "second", "hidden": True}]}
    assert client.post(f"{API}/memories/import", json=payload).status_code == 500
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM semantic_memories WHERE user_id='1'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM profiles WHERE user_id='1'").fetchone()[0] == 0
    with db.transaction(immediate=True) as conn:
        conn.execute("DROP TRIGGER abort_import")
    response = client.post(f"{API}/memories/import", json=payload)
    assert response.status_code == 201 and response.json() == {"detail": "ok: imported 2 memories"}
    assert sorted((m["content"], m["hidden"]) for m in db.export_all_memories("1")) == [
        ("first", False),
        ("second", True),
    ]
    assert [m["content"] for m in db.export_all_memories("2")] == ["other"]
    assert db.get_or_create_profile("1")["enabled"] == 0


@pytest.mark.parametrize("failed_operation", ["DELETE ON semantic_memories", "UPDATE OF enabled ON profiles"])
def test_purge_rollback_and_retry_preserves_scope_and_profile(personal_api, failed_operation):
    client, path = personal_api
    db = PersonalizationDB.for_path(path)
    for owner in ("1", "2"):
        db.update_profile(owner, enabled=True, response_style="detailed")
        db.insert_usage_event(UsageEvent(owner, "test"))
        db.bulk_add_memories(owner, [{"content": "keep until purge"}])
    with db.transaction(immediate=True) as conn:
        conn.execute("INSERT INTO personal_context_object_heads VALUES ('canonical','record','r','v1')")
        conn.execute(f"""
            CREATE TRIGGER abort_purge BEFORE {failed_operation} WHEN OLD.user_id='1'
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END
        """)
    before = db.get_or_create_profile("1")
    assert client.post(f"{API}/purge").status_code == 500
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_events WHERE user_id='1'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM semantic_memories WHERE user_id='1'").fetchone()[0] == 1
    assert db.get_or_create_profile("1") == before
    with db.transaction(immediate=True) as conn:
        conn.execute("DROP TRIGGER abort_purge")
    response = client.post(f"{API}/purge")
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok" and result["enabled"] is False and result["purged_at"]
    assert result["deleted_counts"] == {
        "usage_events": 1,
        "semantic_memories": 1,
        "episodic_memories": 0,
        "topic_profiles": 0,
        "companion_activity_events": 0,
        "companion_knowledge_cards": 0,
        "companion_goals": 0,
    }
    after = db.get_or_create_profile("1")
    assert after["enabled"] == 0 and after["updated_at"] == after["purged_at"]
    assert after["response_style"] == before["response_style"]
    assert db.get_or_create_profile("2")["enabled"] == 1 and db.memory_counts("2") == 1
    with db.transaction() as conn:
        assert conn.execute("SELECT current_version_id FROM personal_context_object_heads").fetchone()[0] == "v1"
    assert client.post(f"{API}/opt-in", json={"enabled": True}).status_code == 200
    assert db.get_or_create_profile("1")["purged_at"] is None


def _event(key):
    return {"event_type": "read", "source_type": "article", "source_id": key, "surface": "reader", "dedupe_key": key}


def test_companion_batch_deduplicates_and_hides_partial_writes(tmp_path, monkeypatch):
    path = tmp_path / "Personalization.db"
    db = PersonalizationDB.for_path(path)
    db.insert_companion_activity_events_bulk(user_id="1", events=[_event("old")])
    db.insert_companion_activity_events_bulk(user_id="2", events=[_event("new")])
    at_second, release = Event(), Event()

    def pause():
        at_second.set()
        return release.wait(timeout=5)

    _observe_connections(monkeypatch, lambda conn: conn.create_function("pause_batch", 0, pause))
    with db.transaction(immediate=True) as conn:
        conn.execute("""
            CREATE TRIGGER abort_batch BEFORE INSERT ON companion_activity_events WHEN NEW.dedupe_key='last'
            BEGIN SELECT pause_batch(); SELECT RAISE(ABORT, 'abort second write'); END
        """)

    def keys():
        with closing(sqlite3.connect(path)) as conn:
            return list(
                conn.execute("SELECT user_id,dedupe_key FROM companion_activity_events ORDER BY user_id,dedupe_key")
            )

    batch = [_event(key) for key in ("old", "new", "new", "last")]
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(db.insert_companion_activity_events_bulk, user_id="1", events=batch)
        try:
            assert at_second.wait(timeout=5)
            during = keys()
        finally:
            release.set()
        with pytest.raises(sqlite3.IntegrityError):
            result.result(timeout=5)
    assert during == keys() == [("1", "old"), ("2", "new")]
    with db.transaction(immediate=True) as conn:
        conn.execute("DROP TRIGGER abort_batch")
    inserted = db.insert_companion_activity_events_bulk(user_id="1", events=batch)
    assert len(set(inserted)) == 2
    assert db.insert_companion_activity_events_bulk(user_id="1", events=batch) == []
    assert keys() == [("1", "last"), ("1", "new"), ("1", "old"), ("2", "new")]


def test_request_scoped_opens_skip_migrations_and_revalidate_path(personal_api, monkeypatch, tmp_path):
    client, path = personal_api
    PersonalizationDB.for_path(path).get_or_create_profile("1")
    statements = []
    _observe_connections(monkeypatch, lambda conn: conn.set_trace_callback(statements.append))
    for route in ("profile", "memories"):
        assert client.get(f"{API}/{route}").status_code == 200
    replay = [sql for sql in statements if sql.strip().upper().startswith(("CREATE ", "ALTER ", "PRAGMA TABLE_INFO"))]
    assert not replay

    sandbox = tmp_path / "different-trusted-root"
    sandbox.mkdir()
    monkeypatch.setattr(db_path_utils, "_iter_trusted_database_roots", lambda **kwargs: [sandbox])
    with pytest.raises(ValueError, match="trusted"):
        PersonalizationDB.for_path(path)


def test_replaced_legacy_store_migrates_once_with_simultaneous_openers(tmp_path, monkeypatch):
    path = tmp_path / "Personalization.db"
    PersonalizationDB.for_path(path).get_or_create_profile("old-file")
    replacement = tmp_path / "legacy.db"
    with closing(sqlite3.connect(replacement)) as legacy:
        legacy.executescript("""
            PRAGMA user_version=17;
            CREATE TABLE profiles (user_id TEXT PRIMARY KEY, enabled INTEGER NOT NULL DEFAULT 0,
                alpha REAL DEFAULT 0.2, beta REAL DEFAULT 0.6, gamma REAL DEFAULT 0.2,
                recency_half_life_days INTEGER DEFAULT 14, updated_at TEXT NOT NULL);
            INSERT INTO profiles(user_id,enabled,updated_at) VALUES ('legacy',1,'2026-01-01');
        """)
    replacement.replace(path)
    start = Barrier(4)
    statements = []
    _observe_connections(monkeypatch, lambda conn: conn.set_trace_callback(statements.append))

    def reopen():
        start.wait(timeout=10)
        return PersonalizationDB.for_path(path).get_or_create_profile("legacy")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(reopen) for _ in range(4)]
        for result in results:
            profile = result.result(timeout=15)
            assert profile["enabled"] == 1 and profile["preferred_format"] == "auto" and profile["purged_at"] is None
    scans = Counter(sql.strip().lower() for sql in statements if sql.strip().lower().startswith("pragma table_info"))
    assert scans and set(scans.values()) == {1}
    adds = [sql.strip().lower() for sql in statements if sql.strip().lower().startswith("alter table")]
    assert len(adds) == len(set(adds)) and len(adds) >= 2
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 17
        assert conn.execute("SELECT user_id FROM profiles").fetchall() == [("legacy",)]


def test_failed_schema_upgrade_leaves_legacy_database_retryable(tmp_path, monkeypatch):
    path = tmp_path / "Personalization.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE profiles(user_id TEXT PRIMARY KEY, enabled INTEGER, updated_at TEXT)")
        original = conn.execute("SELECT name,sql FROM sqlite_master ORDER BY name").fetchall()

    def deny_migration(action, *args):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ALTER_TABLE else sqlite3.SQLITE_OK

    with monkeypatch.context() as patch:
        _observe_connections(patch, lambda conn: conn.set_authorizer(deny_migration))
        with pytest.raises(sqlite3.DatabaseError):
            PersonalizationDB.for_path(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name,sql FROM sqlite_master ORDER BY name").fetchall() == original
    PersonalizationDB.for_path(path)
    with closing(sqlite3.connect(path)) as conn:
        assert "purged_at" in {row[1] for row in conn.execute("PRAGMA table_info(profiles)")}
