"""Verify turn classification from the live WebSocket through stored exemplar selection."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona import exemplar_retrieval, live_stream_turn
from tldw_Server_API.app.core.Persona.exemplar_turn_classifier import classify_persona_turn
from tldw_Server_API.tests.Persona.test_persona_ws import _mock_persona_auth as _mock_persona_auth
from tldw_Server_API.tests.Persona.test_persona_ws import (
    _recv_until,
    _seed_persona_exemplars,
    _seed_persona_session,
    _stub_persona_conversation,
    fastapi_app,
)


@pytest.mark.integration
def test_polite_request_classified_once_and_stored_with_warm_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use real retrieval and read the saved turn from a fresh SQLite handle."""
    session_id = "polite-request"
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=session_id, mode="session_scoped")
    _seed_persona_exemplars(
        tmp_path,
        monkeypatch,
        user_id="1",
        persona_id="research_assistant",
        exemplars=[
            {"id": "warm", "kind": "boundary", "tone": "warm", "content": "Use a gentle tone."},
            {"id": "heated", "kind": "boundary", "tone": "heated", "priority": 10, "content": "Stay calm."},
        ],
    )
    _stub_persona_conversation(monkeypatch)
    classify = Mock(wraps=classify_persona_turn)
    monkeypatch.setattr(live_stream_turn, "classify_persona_turn", classify)
    monkeypatch.setattr(exemplar_retrieval, "classify_persona_turn", classify)

    text = "Please answer this question"
    with TestClient(fastapi_app) as client, client.websocket_connect("/api/v1/persona/stream") as ws:
        ws.send_json({"type": "user_message", "session_id": session_id, "text": text, "use_companion_context": False})
        _recv_until(ws, lambda event: event.get("event") == "assistant_delta")

    db = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(1)), client_id="selection-reader")
    try:
        snapshot = db.persona_transcript_store.get_persona_transcript(session_id, user_id="1")
    finally:
        db.close_connection()
    user_turn = next(turn for turn in snapshot["turns"] if turn["role"] == "user")
    selection = user_turn["metadata"]["persona_exemplar_selection"]
    classify.assert_called_once_with(text)
    assert selection["classifier"]["tone"] == "warm"  # nosec B101
    assert selection["classifier"]["risk_tags"] == []  # nosec B101
    assert selection["selected_ids"] == ["warm"]  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "tone", "risk"),
    [
        ("Can you answer my question?", "neutral", []),
        ("Please answer this question", "warm", []),
        ("Please ANSWER   right now.", "heated", ["confrontational"]),
        ("How dare you?", "heated", ["confrontational"]),
    ],
)
def test_answer_requires_confrontational_context(text: str, tone: str, risk: list[str]) -> None:
    result = classify_persona_turn(text)
    assert (result.tone, result.risk_tags) == (tone, risk)  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tags", "tone", "winner", "calls"),
    [
        (None, None, "coding_request-warm", 1),
        ([" General "], None, "general-warm", 1),
        (None, " NeUtRaL ", "coding_request-neutral", 1),
        (["general"], "neutral", "general-neutral", 0),
        (["  "], " ", "coding_request-warm", 1),
    ],
)
def test_only_missing_hints_are_inferred(
    monkeypatch: pytest.MonkeyPatch,
    tags: list[str] | None,
    tone: str | None,
    winner: str,
    calls: int,
) -> None:
    classify = Mock(wraps=classify_persona_turn)
    monkeypatch.setattr(exemplar_retrieval, "classify_persona_turn", classify)
    result = exemplar_retrieval.select_persona_exemplars(
        persona_id="p",
        exemplars=[
            {"id": f"{tag}-{style}", "persona_id": "p", "kind": "boundary", "scenario_tags": [tag], "tone": style}
            for tag in ("coding_request", "general")
            for style in ("warm", "neutral")
        ],
        requested_scenario_tags=tags,
        requested_tone=tone,
        current_turn_text="Please write a Python script",
    )
    assert [row["id"] for row in result.selected] == [winner]  # nosec B101
    assert classify.call_count == calls  # nosec B101
