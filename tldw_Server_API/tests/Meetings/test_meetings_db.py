from __future__ import annotations

import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from multiprocessing import get_context
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def meetings_db(tmp_path):
    db_path = tmp_path / "Media_DB_v2.db"
    db = MeetingsDatabase(db_path=db_path, client_id="tester", user_id="1")
    try:
        yield db
    finally:
        db.close_connection()


def test_create_and_get_session(meetings_db):
    session_id = meetings_db.create_session(title="Standup", meeting_type="standup")
    row = meetings_db.get_session(session_id=session_id)
    assert row is not None
    assert row["title"] == "Standup"
    assert row["status"] == "scheduled"


def test_update_session_status(meetings_db):
    session_id = meetings_db.create_session(title="Weekly Sync", meeting_type="sync")
    updated = meetings_db.update_session_status(session_id=session_id, status="live")
    assert updated is True
    row = meetings_db.get_session(session_id=session_id)
    assert row is not None
    assert row["status"] == "live"


def test_sessions_are_scoped_per_user(tmp_path):
    shared_db_path = tmp_path / "shared_media.db"
    db_user_1 = MeetingsDatabase(db_path=shared_db_path, client_id="u1", user_id="1")
    db_user_2 = MeetingsDatabase(db_path=shared_db_path, client_id="u2", user_id="2")
    try:
        session_u1 = db_user_1.create_session(title="U1 Session", meeting_type="standup")
        session_u2 = db_user_2.create_session(title="U2 Session", meeting_type="retro")

        rows_u1 = db_user_1.list_sessions()
        rows_u2 = db_user_2.list_sessions()

        assert [row["id"] for row in rows_u1] == [session_u1]
        assert [row["id"] for row in rows_u2] == [session_u2]
        assert db_user_2.get_session(session_id=session_u1) is None
    finally:
        db_user_1.close_connection()
        db_user_2.close_connection()


def test_session_delete_cascades_dispatch_and_event_rows(meetings_db):
    session_id = meetings_db.create_session(title="Cascade Session", meeting_type="sync")
    meetings_db.append_event(
        session_id=session_id,
        event_type="session.created",
        payload_json={"status": "scheduled"},
    )
    meetings_db.record_integration_dispatch(
        session_id=session_id,
        integration_type="webhook",
        status="queued",
        payload_json={"destination": {"url": "https://hooks.example.test/path"}, "request_body": {}},
    )

    conn = meetings_db.get_connection()
    conn.execute("DELETE FROM meeting_sessions WHERE id = ? AND user_id = ?", (session_id, meetings_db.user_id))
    conn.commit()

    event_rows = conn.execute(
        "SELECT COUNT(1) AS count FROM meeting_event_log WHERE session_id = ? AND user_id = ?",
        (session_id, meetings_db.user_id),
    ).fetchone()
    dispatch_rows = conn.execute(
        "SELECT COUNT(1) AS count FROM meeting_integration_dispatch WHERE session_id = ? AND user_id = ?",
        (session_id, meetings_db.user_id),
    ).fetchone()
    assert int(event_rows["count"]) == 0
    assert int(dispatch_rows["count"]) == 0


@pytest.mark.parametrize("kind", ["event", "dispatch"])
def test_session_children_require_same_user(tmp_path, kind):
    """A shared file must not allow attaching rows to another user's session."""
    path = tmp_path / "shared.db"
    owner = MeetingsDatabase(db_path=path, client_id="owner", user_id="1")
    other = MeetingsDatabase(db_path=path, client_id="other", user_id="2")
    try:
        session_id = owner.create_session(title="Private", meeting_type="sync")
        with pytest.raises(KeyError, match="meeting session not found"):
            if kind == "event":
                other.append_event(session_id=session_id, event_type="session.created")
            else:
                other.record_integration_dispatch(
                    session_id=session_id, integration_type="webhook", status="queued"
                )
        assert other.list_events(session_id=session_id) == []
    finally:
        owner.close_connection()
        other.close_connection()


def _check_migrated_dispatch_on_reopen(path):
    """Open the migrated file in a fresh Python process with an empty schema cache."""
    db = MeetingsDatabase(path, client_id="reopen", user_id=1)
    try:
        conn = db.get_connection()
        assert [row["name"] for row in conn.execute("PRAGMA index_info(idx_meeting_dispatch_due)")] == [
            "user_id",
            "status",
            "next_attempt_at",
            "updated_at",
        ]
        assert [row["id"] for row in db.claim_due_integration_dispatches()] == [14]
        with db.transaction():
            conn.execute("DELETE FROM meeting_sessions WHERE id = 'old-session'")
        assert db.get_integration_dispatch(dispatch_id=14) is None
    finally:
        db.close_connection()


def test_legacy_dispatch_upgrade_is_concurrent_and_repeatable(tmp_path):
    """The earliest dispatch schema lacks both the due column and session FK."""
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE meeting_sessions (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT, meeting_type TEXT, status TEXT,
                source_type TEXT, language TEXT, template_id TEXT, metadata_json TEXT, created_at TEXT, updated_at TEXT
            );
            CREATE TABLE meeting_integration_dispatch (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
                integration_type TEXT NOT NULL, status TEXT NOT NULL, payload_json TEXT, response_json TEXT,
                attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            INSERT INTO meeting_sessions(id,user_id) VALUES ('old-session','1');
            INSERT INTO meeting_integration_dispatch VALUES
                (14,'1','old-session','webhook','queued','{"original":true}',NULL,0,NULL,'2024-01-01','2024-01-02');
        """)
    start = Barrier(2)

    def first_open():
        start.wait(timeout=5)
        db = MeetingsDatabase(path, client_id="upgrade", user_id=1)
        try:
            row = db.get_integration_dispatch(dispatch_id=14)
            assert (row["payload_json"], row["next_attempt_at"], row["attempts"]) == ({"original": True}, None, 0)
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as pool:
        opens = [pool.submit(first_open) for _ in range(2)]
        for opened in opens:
            opened.result()

    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        pool.submit(_check_migrated_dispatch_on_reopen, path).result(timeout=20)


def test_upgrade_repairs_existing_due_index_when_cascade_is_already_present(tmp_path, monkeypatch):
    path = tmp_path / "legacy-index.db"
    db = MeetingsDatabase(path, client_id="seed", user_id=1)
    session = db.create_session(title="Preserve the queue", meeting_type="sync")
    queued = db.record_integration_dispatch(session_id=session, integration_type="webhook", status="queued")
    with db.transaction() as conn:
        conn.execute("DROP INDEX idx_meeting_dispatch_due")
        conn.execute("ALTER TABLE meeting_integration_dispatch DROP COLUMN next_attempt_at")
        conn.execute(
            "CREATE INDEX idx_meeting_dispatch_due ON meeting_integration_dispatch(user_id, status, updated_at)"
        )
    db.close_connection()
    monkeypatch.setattr(MeetingsDatabase, "_schema_init_paths", set())
    upgraded = MeetingsDatabase(path, client_id="upgrade", user_id=1)
    try:
        conn = upgraded.get_connection()
        assert tuple(row["name"] for row in conn.execute("PRAGMA index_info(idx_meeting_dispatch_due)")) == (
            "user_id",
            "status",
            "next_attempt_at",
            "updated_at",
        )
        assert upgraded.get_integration_dispatch(dispatch_id=queued)["next_attempt_at"] is None
        assert [row["id"] for row in upgraded.claim_due_integration_dispatches()] == [queued]
        schema_version = conn.execute("PRAGMA schema_version").fetchone()[0]
    finally:
        upgraded.close_connection()
    monkeypatch.setattr(MeetingsDatabase, "_schema_init_paths", set())
    reopened = MeetingsDatabase(path, client_id="reopen", user_id=1)
    try:
        assert reopened.get_connection().execute("PRAGMA schema_version").fetchone()[0] == schema_version
    finally:
        reopened.close_connection()


@pytest.mark.parametrize("exhaust", [False, True], ids=["acknowledge", "exhaust"])
def test_expired_attempt_is_fenced_and_has_a_finite_budget(tmp_path, monkeypatch, exhaust):
    path = tmp_path / "dispatch.db"
    primary = MeetingsDatabase(path, client_id="one", user_id="1")
    secondary = MeetingsDatabase(path, client_id="two", user_id="1")
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(MeetingsDatabase, "_utcnow_iso", staticmethod(lambda: now.isoformat()))
    try:
        session = primary.create_session(title="Recovery", meeting_type="sync")
        dispatch_id = primary.record_integration_dispatch(
            session_id=session, integration_type="webhook", status="queued"
        )
        (first,) = primary.claim_due_integration_dispatches(limit=1, max_attempts=2, lease_seconds=10)
        assert first["attempts"] == 1
        assert secondary.claim_due_integration_dispatches(max_attempts=2) == []
        now += timedelta(seconds=10)
        assert secondary.claim_due_integration_dispatches(user_id="2", max_attempts=2) == []
        (second,) = secondary.claim_due_integration_dispatches(limit=1, max_attempts=2, lease_seconds=10)
        assert (second["id"], second["attempts"]) == (dispatch_id, 2)
        assert not primary.update_integration_dispatch(dispatch_id=dispatch_id, status="delivered", attempts=1)
        if exhaust:
            now += timedelta(seconds=10)
            assert not secondary.update_integration_dispatch(dispatch_id=dispatch_id, status="delivered", attempts=2)
            assert primary.claim_due_integration_dispatches(max_attempts=2) == []
            assert secondary.claim_due_integration_dispatches(max_attempts=2) == []
            final = primary.get_integration_dispatch(dispatch_id=dispatch_id)
            assert (final["status"], final["attempts"], final["next_attempt_at"]) == ("failed", 2, None)
            assert [event["event_type"] for event in primary.list_events(session_id=session)] == ["integration.failed"]
        else:
            assert secondary.update_integration_dispatch(dispatch_id=dispatch_id, status="delivered", attempts=2)
            assert not primary.update_integration_dispatch(dispatch_id=dispatch_id, status="retrying", attempts=1)
            assert primary.claim_due_integration_dispatches(max_attempts=2) == []
            assert primary.get_integration_dispatch(dispatch_id=dispatch_id)["status"] == "delivered"
    finally:
        primary.close_connection()
        secondary.close_connection()


@pytest.mark.parametrize("previous_due", [None, "2025-12-31T00:00:00+00:00"])
def test_previous_worker_processing_rows_become_claimable(meetings_db, monkeypatch, previous_due):
    monkeypatch.setattr(MeetingsDatabase, "_utcnow_iso", staticmethod(lambda: "2026-01-01T00:00:00+00:00"))
    session = meetings_db.create_session(title="Legacy claims", meeting_type="sync")
    dispatch_id = meetings_db.record_integration_dispatch(
        session_id=session, integration_type="webhook", status="processing", attempts=1, next_attempt_at=previous_due
    )
    (recovered,) = meetings_db.claim_due_integration_dispatches(max_attempts=2)
    assert (recovered["id"], recovered["attempts"]) == (dispatch_id, 2)
    assert meetings_db.claim_due_integration_dispatches(max_attempts=2) == []


def test_fail_unfinished_dispatches_beats_a_late_settle(tmp_path):
    """An account take-back fails the user's leased attempt too; the worker's later result changes nothing."""
    path = tmp_path / "shared_media.db"
    mine = MeetingsDatabase(path, client_id="mine", user_id="1")
    theirs = MeetingsDatabase(path, client_id="theirs", user_id="2")
    try:
        session = mine.create_session(title="Taken back", meeting_type="sync")
        leased_id, queued_id = (
            mine.record_integration_dispatch(session_id=session, integration_type="webhook", status="queued")
            for _ in range(2)
        )
        other_session = theirs.create_session(title="Untouched", meeting_type="sync")
        other_id = theirs.record_integration_dispatch(
            session_id=other_session, integration_type="webhook", status="queued"
        )
        (leased,) = mine.claim_due_integration_dispatches(limit=1)
        assert leased["id"] == leased_id

        assert mine.fail_unfinished_integration_dispatches(last_error="account_taken_back") == 2
        assert not mine.update_integration_dispatch(
            dispatch_id=leased_id,
            status="retrying",
            attempts=leased["attempts"],
            next_attempt_at="2999-01-01T00:00:00+00:00",
            last_error="timeout",
        )
        rows = [mine.get_integration_dispatch(dispatch_id=d) for d in (leased_id, queued_id)]
        assert [(r["status"], r["next_attempt_at"], r["last_error"]) for r in rows] == [
            ("failed", None, "account_taken_back")
        ] * 2
        assert mine.claim_due_integration_dispatches() == []
        assert theirs.get_integration_dispatch(dispatch_id=other_id)["status"] == "queued"
    finally:
        mine.close_connection()
        theirs.close_connection()
