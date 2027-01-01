from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase
from tldw_Server_API.app.core.Meetings.artifact_service import MeetingArtifactService

pytestmark = pytest.mark.unit


@pytest.fixture()
def artifact_context(tmp_path):
    db = MeetingsDatabase(db_path=tmp_path / "Media_DB_v2.db", client_id="tester", user_id="1")
    session_id = db.create_session(title="Artifact Session", meeting_type="standup")
    service = MeetingArtifactService(db=db)
    try:
        yield service, session_id
    finally:
        db.close_connection()


def test_create_and_list_artifacts(artifact_context):
    service, session_id = artifact_context
    created = service.create_artifact(
        session_id=session_id,
        kind="summary",
        format="json",
        payload_json={"summary": "All blockers resolved."},
    )
    assert created["session_id"] == session_id
    assert created["kind"] == "summary"

    rows = service.list_artifacts(session_id=session_id)
    assert [row["id"] for row in rows] == [created["id"]]


def test_create_artifact_requires_existing_session(artifact_context):
    service, _session_id = artifact_context
    with pytest.raises(KeyError):
        service.create_artifact(
            session_id="sess_missing",
            kind="summary",
            format="json",
            payload_json={"summary": "none"},
        )


def test_extract_action_items_without_markers_returns_empty_list():
    items = MeetingArtifactService._extract_action_items(
        "Team reviewed architecture and aligned on timeline."
    )
    assert items == []


def test_summary_only_skips_all_other_extractors(artifact_context, monkeypatch):
    service, sid = artifact_context

    def unexpected(text):
        pytest.fail("Only the selected payload should be computed")

    for method in ("_extract_action_items", "_extract_decisions", "_speaker_stats"):
        monkeypatch.setattr(MeetingArtifactService, method, staticmethod(unexpected), raising=False)
    transcript = "  討論  here\u2028 \n\t" + "ü" * 230 + "\r\n  conclusion" * 10000
    artifacts = service.generate_final_artifacts(session_id=sid, transcript_text=transcript, include=["summary"])
    normalized = " ".join(line.strip() for line in transcript.splitlines() if line.strip())
    assert artifacts[0]["payload_json"] == {"text": normalized[:237].rstrip() + "..."}


@pytest.mark.parametrize("length", [0, 228, 235, 237, 240, 241, 300])
def test_summary_preserves_unicode_line_boundaries_and_interior_spaces(length):
    for separator in (" ", "   ", "\t", "\n", "\r\n", "\v", "\f", "\x1c", "\x1f", "\x85", "\u2028", "\u2029"):
        text = "  " + "é" * length + separator + "  ö\t Œ  "
        collapsed = " ".join(line.strip() for line in text.splitlines() if line.strip())
        expected = collapsed if len(collapsed) <= 240 else collapsed[:237].rstrip() + "..."
        assert MeetingArtifactService._build_summary(text) == expected


@pytest.mark.parametrize("kinds", [None, ["summary"], ["action_items"], ["decisions"], ["speaker_stats"]])
def test_selected_payloads_match_default_results_for_unicode_transcript(artifact_context, kinds):
    service, sid = artifact_context
    text = " \n Élise: 日程\u2028\t\nTODO: uno. ACTION- dos.\n DECISION: réviser. DECIDED- はい. "
    expected = {
        "summary": {"text": "Élise: 日程 TODO: uno. ACTION- dos. DECISION: réviser. DECIDED- はい."},
        "action_items": {"items": ["uno", "dos"]},
        "decisions": {"items": ["réviser", "はい"]},
        "speaker_stats": {"word_count": 10, "line_count": 3},
    }
    rows = service.generate_final_artifacts(session_id=sid, transcript_text=text, include=kinds)
    assert [(row["kind"], row["payload_json"]) for row in rows] == [
        (kind, expected[kind]) for kind in (kinds or expected)
    ]
