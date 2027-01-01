"""Persisted outcomes of retries and storage failures at the meeting commit boundary."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.api.v1.endpoints.meetings import finalize_session, transition_session_status
from tldw_Server_API.app.api.v1.schemas.meetings_schemas import MeetingFinalizeRequest, MeetingSessionStatusUpdate
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase


@pytest.fixture
def store(tmp_path):
    db = MeetingsDatabase(tmp_path / "meetings.db", "test", 1)
    try:
        yield db, db.create_session(title="Review", meeting_type="standup")
    finally:
        db.close_connection()


def commit(db, session_id, text="TODO: send notes.", include=None):
    return finalize_session(session_id, MeetingFinalizeRequest(transcript_text=text, include=include), db)


@pytest.mark.parametrize("target", ["artifact", "status_event", "ready_event"])
def test_failed_commit_preserves_existing_artifacts_and_retry_publishes_once(store, target):
    db, sid = store
    old = db.create_artifact(session_id=sid, kind="summary", format="json", payload_json={"old": True})
    triggers = {
        "artifact": ("meeting_artifacts", "NEW.kind = 'decisions'"),
        "status_event": ("meeting_event_log", "NEW.event_type = 'session.status'"),
        "ready_event": ("meeting_event_log", "NEW.event_type = 'artifact.ready'"),
    }
    table, condition = triggers[target]
    conn = db.get_connection()
    conn.execute(f"CREATE TEMP TRIGGER fail_commit BEFORE INSERT ON {table} WHEN {condition} "
                 "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        commit(db, sid)
    assert db.get_session(sid)["status"] == "scheduled"
    assert [row["id"] for row in db.list_artifacts(session_id=sid)] == [old]
    assert db.list_events(session_id=sid) == []
    conn.execute("DROP TRIGGER fail_commit")
    first = commit(db, sid)
    assert commit(db, sid) == first
    assert len(db.list_events(session_id=sid)) == 5


def test_two_connections_replay_one_commit_after_reopening(store):
    db, sid = store
    start = Barrier(2)

    def finalize():
        other = MeetingsDatabase(db.db_path, "other", 1)
        try:
            start.wait(timeout=10)
            return commit(other, sid, include=["decisions", "summary"])
        finally:
            other.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: finalize(), range(2)))
    assert results[0] == results[1]
    db.close_connection()
    assert commit(db, sid, include=["decisions", "summary"]) == results[0]
    assert [a.kind for a in results[0].artifacts] == ["decisions", "summary"]
    assert [e["event_type"] for e in db.list_events(session_id=sid)] == [
        "session.status", "artifact.ready", "artifact.ready"
    ]


def test_different_transcripts_with_same_generated_summary_are_distinct(store):
    db, sid = store
    prefix = "abc " * 70
    first = commit(db, sid, prefix + "one", ["summary"])
    second = commit(db, sid, prefix + "two", ["summary"])
    assert first.artifacts[0].payload_json == second.artifacts[0].payload_json
    assert first.artifacts[0].id != second.artifacts[0].id
    assert commit(db, sid, prefix + "two", ["summary"]) == second
    assert commit(db, sid, prefix + "two", []).artifacts == []
    events = db.list_events(session_id=sid)
    assert commit(db, sid, prefix + "two", []).artifacts == []
    assert db.list_events(session_id=sid) == events


def test_status_event_failure_rolls_back_state_and_replay_does_not_log_again(store, monkeypatch):
    db, sid = store
    payload = MeetingSessionStatusUpdate(status="live")
    with monkeypatch.context() as patch:
        def unavailable(**kwargs):
            raise RuntimeError("event write failed")
        patch.setattr(db, "append_event", unavailable)
        with pytest.raises(RuntimeError, match="event write failed"):
            transition_session_status(sid, payload, db)
    assert db.get_session(sid)["status"] == "scheduled"
    assert transition_session_status(sid, payload, db) == transition_session_status(sid, payload, db)
    assert [e["payload_json"]["status"] for e in db.list_events(session_id=sid)] == ["live"]


def test_first_commit_upgrades_existing_store_and_preserves_other_users(store, monkeypatch):
    from fastapi import HTTPException

    db, sid = store
    db.update_session_status(session_id=sid, status="completed")
    prior = db.create_artifact(session_id=sid, kind="summary", format="json", payload_json={"text": "old"})
    db.get_connection().execute("DROP TABLE meeting_finalizations")
    db.close_connection()
    monkeypatch.setattr(MeetingsDatabase, "_schema_init_paths", set())
    owner = MeetingsDatabase(db.db_path, "upgraded", 1)
    other = MeetingsDatabase(db.db_path, "other-user", 2)
    try:
        published = commit(owner, sid)
        assert prior not in [artifact.id for artifact in published.artifacts]
        with pytest.raises(HTTPException) as rejected:
            commit(other, sid)
        assert rejected.value.status_code == 404
        assert commit(owner, sid) == published
    finally:
        owner.close_connection()
        other.close_connection()
