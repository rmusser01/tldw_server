"""Mounted feedback requests retain the committed row, dedupe state, and public record contract."""

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import feedback as endpoint
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.RAG.rag_service import analytics_system as analytics

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def workspace(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = CharactersRAGDB(db_path=":memory:", client_id="1", backend=backend)
    else:
        db = CharactersRAGDB(db_path=str(tmp_path / "feedback.db"), client_id="1")
    character = db.add_character_card({"name": "Storage tests", "description": "Fixture"})
    conversation = db.add_conversation({"character_id": character, "title": "Feedback"})
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(endpoint.router, prefix="/api/v1/feedback")
    app.dependency_overrides[endpoint.get_request_user] = lambda: SimpleNamespace(id=1, username="user")
    app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[endpoint.check_rate_limit] = lambda: None
    # Keep optional server analytics out of the per-user storage test.
    monkeypatch.setattr(analytics, "AnalyticsStore", lambda *a, **k: None)
    try:
        yield TestClient(app, raise_server_exceptions=False), db, conversation
    finally:
        db.close_all_connections()


def post(client, conversation, issues, notes=None):
    return client.post(
        "/api/v1/feedback/explicit",
        json={
            "conversation_id": conversation,
            "query": "q",
            "idempotency_key": "stable",
            "helpful": True,
            "feedback_type": "helpful",
            "issues": issues,
            "user_notes": notes,
        },
    )


def states(db):
    with db.transaction() as conn:
        claims = conn.execute("SELECT issues, user_notes FROM feedback_idempotency").fetchall()
        rows = conn.execute("SELECT issues, user_notes FROM conversation_feedback").fetchall()
    for row in [*claims, *rows]:
        issues = json.loads(row["issues"])
        assert len(issues) == len(set(issues))
    return [(set(json.loads(row["issues"])), row["user_notes"]) for row in [*claims, *rows]]


def test_simultaneous_pending_finalized_retries_and_patch(workspace, monkeypatch):
    client, db, conversation = workspace
    first_reserved, allow_first = threading.Event(), threading.Event()
    duplicate_wave = threading.Barrier(2)
    claim = analytics.UserFeedbackStore.claim_idempotency

    async def synchronize(self, *args, **kwargs):
        reserved, record = await claim(self, *args, **kwargs)
        if reserved:
            first_reserved.set()
            assert allow_first.wait(15)
        else:
            duplicate_wave.wait(15)
        return reserved, record

    monkeypatch.setattr(analytics.UserFeedbackStore, "claim_idempotency", synchronize)
    with ThreadPoolExecutor(max_workers=3) as executor:
        first = executor.submit(post, client, conversation, ["other"], "initial")
        try:
            assert first_reserved.wait(15)
            for wave in (1, 2):
                issues = [f"wave{wave}a", f"wave{wave}b"]
                requests = [
                    executor.submit(post, client, conversation, [issue], "new note" if i == 0 else None)
                    for i, issue in enumerate(issues)
                ]
                assert [future.result(20).status_code for future in requests] == [200, 200]
                if wave == 1:
                    assert states(db) == [({"other", *issues}, "new note")]
                    allow_first.set()
                    response = first.result(20)
                    assert response.status_code == 200, response.text
                    feedback_id = response.json()["feedback_id"]
        finally:
            allow_first.set()
    url = f"/api/v1/feedback/{feedback_id}"
    assert client.patch(url, json={"issues": ["patch"], "user_notes": "latest"}).status_code == 200
    monkeypatch.setattr(analytics.UserFeedbackStore, "claim_idempotency", claim)
    assert post(client, conversation, ["retry"]).status_code == 200
    expected = ({"other", "wave1a", "wave1b", "wave2a", "wave2b", "patch", "retry"}, "latest")
    assert states(db) == [expected, expected]
    assert client.get(url).json()["user_notes"] == "latest"


@pytest.mark.parametrize("method", ["get", "patch", "delete"])
@pytest.mark.parametrize("case", ["missing", "deleted", "foreign"])
def test_parent_visibility_agrees_for_all_item_methods(workspace, monkeypatch, method, case):
    client, db, conversation = workspace
    created = post(client, conversation, ["other"])
    fid = created.json()["feedback_id"]
    before = states(db)
    if case == "deleted":
        db.soft_delete_conversation(conversation, expected_version=1)
    elif case == "foreign":
        with db.transaction() as conn:
            conn.execute("UPDATE conversations SET client_id = ? WHERE id = ?", ("7", conversation))
    else:
        monkeypatch.setattr(db, "get_conversation_by_id", lambda *a, **k: None)
    response = client.request(
        method, f"/api/v1/feedback/{fid}", **({"json": {"issues": ["bad"]}} if method == "patch" else {})
    )
    assert response.status_code == (403 if case == "foreign" else 404), response.text
    assert states(db) == before


@pytest.mark.parametrize("method", ["list", "get", "patch", "delete"])
def test_concrete_failure_is_a_sanitized_server_error(workspace, monkeypatch, method):
    client, db, conversation = workspace
    fid = post(client, conversation, ["other"]).json()["feedback_id"]
    before = states(db)
    if method == "patch":
        with db.transaction() as conn:
            if db.backend_type.value == "sqlite":
                conn.execute(
                    "CREATE TRIGGER fail_feedback BEFORE UPDATE ON conversation_feedback "
                    "BEGIN SELECT RAISE(ABORT, 'private-path'); END"
                )
            else:
                conn.execute(
                    "ALTER TABLE conversation_feedback ADD CONSTRAINT reject_note "
                    "CHECK (user_notes IS DISTINCT FROM 'private-path')"
                )
        response = client.patch(f"/api/v1/feedback/{fid}", json={"issues": ["mutation"], "user_notes": "private-path"})
    elif method == "delete":
        with db.transaction() as conn:
            if db.backend_type.value == "sqlite":
                conn.execute(
                    "CREATE TRIGGER fail_feedback_delete BEFORE DELETE ON conversation_feedback "
                    "BEGIN SELECT RAISE(ABORT, 'private-path'); END"
                )
            else:
                conn.execute(
                    "CREATE OR REPLACE FUNCTION reject_feedback_delete() RETURNS trigger AS $$ "
                    "BEGIN RAISE EXCEPTION 'private-path'; END; $$ LANGUAGE plpgsql"
                )
                conn.execute(
                    "CREATE TRIGGER fail_feedback_delete BEFORE DELETE ON conversation_feedback "
                    "FOR EACH ROW EXECUTE FUNCTION reject_feedback_delete()"
                )
        response = client.delete(f"/api/v1/feedback/{fid}")
    else:
        original = db.execute_query

        def fail(sql, *args, **kwargs):
            if "FROM conversation_feedback" in sql:
                raise CharactersRAGDBError("private-path")
            return original(sql, *args, **kwargs)

        monkeypatch.setattr(db, "execute_query", fail)
        response = (
            client.get("/api/v1/feedback", params={"conversation_id": conversation})
            if method == "list"
            else client.get(f"/api/v1/feedback/{fid}")
        )
        monkeypatch.setattr(db, "execute_query", original)
    assert response.status_code == 500 and "private-path" not in response.text
    assert response.json()["detail"].startswith("Failed to ")
    if method == "delete":
        assert response.json()["detail"] == "Failed to delete feedback"
    assert states(db) == before


@pytest.mark.parametrize(
    "timestamp", [datetime(2024, 10, 1, 2, 3, tzinfo=timezone(timedelta(hours=-4))), "2024-10-01 02:03:00", None]
)
def test_wire_timestamps_in_detail_and_list(workspace, monkeypatch, timestamp):
    client, db, conversation = workspace
    fid = post(client, conversation, ["other"]).json()["feedback_id"]
    original = db.execute_query

    def with_timestamp(sql, *args, **kwargs):
        cursor = original(sql, *args, **kwargs)
        if "FROM conversation_feedback" not in sql:
            return cursor
        rows = [dict(row, created_at=timestamp) for row in cursor.fetchall()]
        return SimpleNamespace(fetchone=lambda: rows[0], fetchall=lambda: rows)

    monkeypatch.setattr(db, "execute_query", with_timestamp)
    expected = timestamp.isoformat() if isinstance(timestamp, datetime) else timestamp
    assert client.get(f"/api/v1/feedback/{fid}").json()["created_at"] == expected
    assert (
        client.get("/api/v1/feedback", params={"conversation_id": conversation}).json()["feedback"][0]["created_at"]
        == expected
    )


def test_patch_after_retry_while_initial_request_finishes(workspace, monkeypatch):
    client, db, conversation = workspace
    inserted, finish = threading.Event(), threading.Event()
    submit = analytics.UnifiedFeedbackSystem.submit_feedback

    async def hold_first_response(self, **kwargs):
        result = await submit(self, **kwargs)
        inserted.set()
        assert finish.wait(15)
        return result

    monkeypatch.setattr(analytics.UnifiedFeedbackSystem, "submit_feedback", hold_first_response)
    with ThreadPoolExecutor(2) as executor:
        first = executor.submit(post, client, conversation, ["original"], "initial")
        try:
            assert inserted.wait(15)
            with db.transaction() as conn:
                fid = conn.execute("SELECT id FROM conversation_feedback").fetchone()["id"]
            assert post(client, conversation, ["retry"], "prior").status_code == 200
            assert (
                client.patch(f"/api/v1/feedback/{fid}", json={"issues": ["patch"], "user_notes": "last"}).status_code
                == 200
            )
        finally:
            finish.set()
        assert first.result(20).status_code == 200
    assert states(db) == [({"original", "retry", "patch"}, "last")] * 2
    barrier = threading.Barrier(2)

    def simultaneous(patch):
        barrier.wait(10)
        if patch:
            return client.patch(f"/api/v1/feedback/{fid}", json={"issues": ["later-patch"], "user_notes": "explicit"})
        return post(client, conversation, ["later-retry"])

    with ThreadPoolExecutor(2) as executor:
        assert [resp.status_code for resp in executor.map(simultaneous, [True, False])] == [200, 200]
    assert states(db) == [({"original", "retry", "patch", "later-patch", "later-retry"}, "explicit")] * 2


@pytest.mark.parametrize("method", ["patch", "delete"])
def test_parent_deleted_during_mutation_precheck(workspace, monkeypatch, method):
    client, db, conversation = workspace
    fid = post(client, conversation, ["original"]).json()["feedback_id"]
    original = db.get_conversation_by_id

    def delete_after_read(key):
        result = original(key)
        db.soft_delete_conversation(key, expected_version=result["version"])
        return result

    monkeypatch.setattr(db, "get_conversation_by_id", delete_after_read)
    response = client.request(
        method, f"/api/v1/feedback/{fid}", **({"json": {"issues": ["changed"]}} if method == "patch" else {})
    )
    assert response.status_code == 404
    assert states(db) == [({"original"}, None)] * 2


def test_actual_driver_timestamp_and_empty_missing_noop_contract(workspace):
    client, db, conversation = workspace
    assert client.get("/api/v1/feedback", params={"conversation_id": conversation}).json() == {
        "ok": True,
        "feedback": [],
    }
    assert client.get("/api/v1/feedback/absent").status_code == 404
    fid = post(client, conversation, ["original"]).json()["feedback_id"]
    url = f"/api/v1/feedback/{fid}"
    assert client.patch(url, json={}).status_code == 200
    with db.transaction() as conn:
        stamp = conn.execute("SELECT created_at FROM conversation_feedback WHERE id = ?", (fid,)).fetchone()[
            "created_at"
        ]
    if db.backend_type.value == "postgresql":
        assert isinstance(stamp, datetime) and stamp.tzinfo
    expected = stamp.isoformat() if isinstance(stamp, datetime) else stamp
    assert client.get(url).json()["created_at"] == expected
    assert (
        client.get("/api/v1/feedback", params={"conversation_id": conversation}).json()["feedback"][0]["created_at"]
        == expected
    )


def test_duplicate_cannot_modify_a_hidden_stored_parent_using_another_live_conversation(workspace):
    client, db, conversation = workspace
    assert post(client, conversation, ["original"]).status_code == 200
    with db.transaction() as conn:
        parent = conn.execute(
            "SELECT character_id, version FROM conversations WHERE id = ?", (conversation,)
        ).fetchone()
    other = db.add_conversation({"character_id": parent["character_id"], "title": "Other"})
    db.soft_delete_conversation(conversation, expected_version=parent["version"])
    assert post(client, other, ["uncommitted"]).status_code == 404
    assert states(db) == [({"original"}, None)] * 2


def test_failed_insert_rolls_back_finalization_and_allows_real_retry(workspace):
    client, db, conversation = workspace
    analytics.UserFeedbackStore(db)
    with db.transaction() as conn:
        if db.backend_type.value == "sqlite":
            conn.execute(
                "CREATE TRIGGER reject_first BEFORE INSERT ON conversation_feedback "
                "BEGIN SELECT RAISE(ABORT, 'private-path'); END"
            )
        else:
            conn.execute(
                "ALTER TABLE conversation_feedback ADD CONSTRAINT reject_note "
                "CHECK (user_notes IS DISTINCT FROM 'private-path')"
            )
    response = post(client, conversation, ["original"], "private-path")
    assert response.status_code == 500 and "private-path" not in response.text
    assert response.json()["detail"] == "Failed to record feedback"
    assert states(db) == []
    with db.transaction() as conn:
        if db.backend_type.value == "sqlite":
            conn.execute("DROP TRIGGER reject_first")
        else:
            conn.execute("ALTER TABLE conversation_feedback DROP CONSTRAINT reject_note")
    assert post(client, conversation, ["retried"]).status_code == 200
    assert states(db) == [({"retried"}, None)] * 2


def test_new_feedback_parent_disappears_after_reservation(workspace, monkeypatch):
    client, db, conversation = workspace
    claim = analytics.UserFeedbackStore.claim_idempotency

    async def trash_after_reserve(self, *args, **kwargs):
        result = await claim(self, *args, **kwargs)
        db.soft_delete_conversation(conversation, expected_version=1)
        return result

    monkeypatch.setattr(analytics.UserFeedbackStore, "claim_idempotency", trash_after_reserve)
    assert post(client, conversation, ["original"]).status_code == 404
    assert states(db) == []


def test_failed_collector_setup_releases_reserved_request(workspace, monkeypatch):
    client, db, conversation = workspace

    def unavailable(*args, **kwargs):
        raise CharactersRAGDBError("private-path")

    with monkeypatch.context() as patch:
        patch.setattr(analytics.UnifiedFeedbackSystem, "__init__", unavailable)
        response = post(client, conversation, ["original"])
    assert response.status_code == 500 and "private-path" not in response.text
    assert states(db) == []
    assert post(client, conversation, ["retry"]).json()["feedback_id"]


def test_expired_submit_cannot_clear_newer_finalized_reservation(workspace, monkeypatch):
    client, db, conversation = workspace
    claim = analytics.UserFeedbackStore.claim_idempotency
    started, release = threading.Event(), threading.Event()

    async def expire_initial(self, *args, **kwargs):
        reserved, record = await claim(self, *args, **kwargs)
        if reserved and not started.is_set():
            with db.transaction() as conn:
                conn.execute("UPDATE feedback_idempotency SET created_at = ?", ("2000-01-01 00:00:00+00:00",))
                record["created_at"] = conn.execute("SELECT created_at FROM feedback_idempotency").fetchone()[
                    "created_at"
                ]
            started.set()
            assert release.wait(15)
        return reserved, record

    monkeypatch.setattr(analytics.UserFeedbackStore, "claim_idempotency", expire_initial)
    with ThreadPoolExecutor(1) as pool:
        original = pool.submit(post, client, conversation, ["expired"])
        try:
            assert started.wait(15)
            assert post(client, conversation, ["replacement"]).status_code == 200
        finally:
            release.set()
        assert original.result(20).status_code == 500
    assert states(db) == [({"replacement"}, None)] * 2


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_detail"),
    [
        (NotFoundError("Conversation not found"), 404, "Conversation not found"),
        (analytics.FeedbackOwnershipError(), 403, "Forbidden for this conversation"),
        (sqlite3.OperationalError("private-path db locked"), 500, "Failed to record feedback"),
    ],
)
def test_clear_idempotency_failure_preserves_original_http_error(
    workspace, monkeypatch, failure, expected_status, expected_detail
):
    client, _db, conversation = workspace

    async def fail_add(*_args, **_kwargs):
        raise failure

    async def fail_clear(*_args, **_kwargs):
        raise sqlite3.OperationalError("private-path clear failed")

    monkeypatch.setattr(analytics.UserFeedbackStore, "add_feedback", fail_add)
    monkeypatch.setattr(analytics.UserFeedbackStore, "clear_idempotency", fail_clear)

    warnings: list[str] = []
    sink_id = endpoint.logger.add(
        lambda message: warnings.append(str(message.record.get("message") or "")),
        level="WARNING",
    )
    try:
        response = post(client, conversation, ["original"])
    finally:
        endpoint.logger.remove(sink_id)

    assert response.status_code == expected_status, response.text
    assert response.json()["detail"] == expected_detail
    assert "private-path" not in response.text
    assert "Failed to clear feedback idempotency reservation" in warnings
    assert all("private-path" not in message for message in warnings)
