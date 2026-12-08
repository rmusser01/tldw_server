"""Selection ordering, ownership, and query count at both meeting share endpoints."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.meetings import share_session_to_slack, share_session_to_webhook
from tldw_Server_API.app.api.v1.schemas.meetings_schemas import MeetingShareRequest
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase
from tldw_Server_API.app.core.Meetings import integration_service

pytestmark = pytest.mark.unit


@pytest.fixture
def selection_store(tmp_path, monkeypatch):
    db = MeetingsDatabase(tmp_path / "meetings.db", "share-test", 1)
    sid = db.create_session(title="Selected artifacts", meeting_type="standup")
    monkeypatch.setattr(integration_service, "evaluate_url_policy", lambda url: SimpleNamespace(allowed=True))
    try:
        yield db, sid
    finally:
        db.close_connection()


def share(endpoint, db, sid, ids):
    return endpoint(sid, MeetingShareRequest(webhook_url="https://sample.invalid/meetings", artifact_ids=ids), db)


def saved_payload(db, dispatch):
    row = db.get_connection().execute(
        "SELECT payload_json FROM meeting_integration_dispatch WHERE id=?", (dispatch.dispatch_id,)
    ).fetchone()
    return json.loads(row[0])


@pytest.mark.parametrize("endpoint", [share_session_to_slack, share_session_to_webhook])
def test_shuffled_hundred_artifacts_use_one_owner_scoped_read(selection_store, endpoint):
    db, sid = selection_store
    with db.transaction():
        ids = [db.create_artifact(session_id=sid, kind="summary", format="json", payload_json={"n": i}) for i in range(100)]
    ids = ids[1::2] + ids[::2]
    statements = []
    conn = db.get_connection()
    conn.set_trace_callback(statements.append)
    try:
        response = share(endpoint, db, sid, ids)
    finally:
        conn.set_trace_callback(None)
    payload = saved_payload(db, response)
    assert payload["metadata"]["artifact_ids"] == ids
    if endpoint is share_session_to_webhook:
        assert [row["id"] for row in payload["request_body"]["artifacts"]] == ids
    reads = [q for q in statements if "FROM meeting_artifacts" in q]
    assert len(reads) == 1


@pytest.mark.parametrize("endpoint", [share_session_to_slack, share_session_to_webhook])
def test_missing_foreign_and_other_session_report_first_error_without_queueing(selection_store, endpoint):
    db, sid = selection_store
    same_owner = db.create_session(title="Other session", meeting_type="standup")
    other_session_artifact = db.create_artifact(session_id=same_owner, kind="summary", format="json", payload_json={})
    other_db = MeetingsDatabase(db.db_path, "another owner", 2)
    try:
        other_session = other_db.create_session(title="Private", meeting_type="standup")
        foreign = other_db.create_artifact(session_id=other_session, kind="summary", format="json", payload_json={})
    finally:
        other_db.close_connection()
    for selection, expected in (
        ([other_session_artifact, "absent"], f"meeting artifact does not belong to session: {other_session_artifact}"),
        (["absent", other_session_artifact], "meeting artifact not found: absent"),
        ([foreign], f"meeting artifact not found: {foreign}"),
    ):
        with pytest.raises(HTTPException) as exc:
            share(endpoint, db, sid, selection)
        assert (exc.value.status_code, exc.value.detail) == (400, expected)
    assert db.get_connection().execute("SELECT COUNT(*) FROM meeting_integration_dispatch").fetchone()[0] == 0
    assert db.list_events(session_id=sid) == []


def test_blank_duplicate_and_absent_selection_keep_existing_meanings(selection_store):
    db, sid = selection_store
    a, b = [db.create_artifact(session_id=sid, kind="summary", format="json", payload_json={"n": n}) for n in (1, 2)]
    for selection, expected in ((["   ", b, " " + b, a], [b, a]), ([" "], [])):
        payload = saved_payload(db, share(share_session_to_webhook, db, sid, selection))
        assert payload["metadata"]["artifact_ids"] == expected
    listed = db.list_artifacts(session_id=sid)
    assert saved_payload(db, share(share_session_to_webhook, db, sid, []))["metadata"]["artifact_ids"] == [
        row["id"] for row in listed
    ]
