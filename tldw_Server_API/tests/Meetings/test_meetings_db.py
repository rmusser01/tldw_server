from __future__ import annotations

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
