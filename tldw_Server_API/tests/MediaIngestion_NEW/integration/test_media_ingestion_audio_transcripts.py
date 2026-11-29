"""
Integration and contract tests for audio media ingestion and normalized STT artifacts.

These tests exercise the /media/add endpoint for audio inputs, then verify that:
  - Transcripts rows are created in Media DB v2 with the normalized artifact shape.
  - Media.transcription_model, Transcripts.transcription, and chunks all line up with
    the ingestion result's normalized STT artifact.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import status


@pytest.fixture
def whisper_transcript(monkeypatch):
    """Supply model output while running real transcription and persistence code."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib

    text = "The audio contract keeps the transcript and the chunks together."

    class WhisperModel:
        def transcribe(self, _audio, **_kwargs):
            segments = [SimpleNamespace(start=0.0, end=1.5, text=text)]
            return segments, SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setattr(Audio_Transcription_Lib, "get_whisper_model", lambda *_args, **_kwargs: WhisperModel())
    return text


@pytest.mark.integration
def test_audio_ingestion_persists_normalized_transcript_and_chunks(
    test_client,
    auth_headers,
    media_database,
    test_audio_file,
    whisper_transcript,
):
    """
    Ingest a small audio file via /media/add and verify:
      - A Transcripts row exists for the new media_id.
      - The stored transcription is a normalized STT artifact dict with expected keys.
      - Media.transcription_model is populated and matches the artifact metadata.
    """
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user

    app.dependency_overrides[get_media_db_for_user] = lambda: media_database

    try:
        with open(test_audio_file, "rb") as f:
            files = [("files", ("test_audio.wav", f, "audio/wav"))]
            form = {
                "media_type": "audio",
                "title": "Audio STT Contract Test",
                "chunk_method": "sentences",
                "chunk_size": "200",
                "chunk_overlap": "50",
                "transcription_language": "en",
                "transcription_model": "whisper-tiny",
            }
            response = test_client.post(
                "/api/v1/media/add",
                data=form,
                files=files,
                headers=auth_headers,
            )

        assert response.status_code in (status.HTTP_200_OK, status.HTTP_207_MULTI_STATUS), response.text
        body = response.json()
        results = body.get("results") or []
        assert results, body

        entry = next((r for r in results if r.get("db_id")), None)
        assert entry is not None, body
        media_id = int(entry["db_id"])

        # Verify Media row
        media_row = media_database.get_media_by_id(media_id)
        assert media_row is not None
        assert media_row["transcription_model"] == "whisper-tiny"

        # Transcripts: expect at most one primary transcript per media/model
        rows = list(
            media_database.execute_query(
                """
                SELECT media_id, whisper_model, transcription, transcription_run_id, idempotency_key
                FROM Transcripts
                WHERE media_id = ?
                ORDER BY transcription_run_id DESC, created_at DESC, id DESC
                """,
                (media_id,),
            ) or []
        )
        assert rows, "Expected at least one transcript row for ingested audio"

        t_row = rows[0]
        assert t_row["transcription_run_id"] is not None
        assert t_row["idempotency_key"] is None
        stored = t_row["transcription"]

        # Transcription is stored as JSON string; parse and inspect shape.
        try:
            artifact = json.loads(stored) if isinstance(stored, str) else stored
        except Exception as exc:  # pragma: no cover - defensive
            pytest.fail(f"Transcripts.transcription is not valid JSON: {exc}")

        assert isinstance(artifact, dict)
        # Core normalized STT keys
        for key in ("text", "segments", "language", "diarization", "usage", "metadata"):
            assert key in artifact

        assert artifact["text"].endswith(whisper_transcript)
        assert artifact["segments"][0]["Text"].endswith(whisper_transcript)
        assert artifact["metadata"]["model"] == t_row["whisper_model"] == "tiny"

        latest_run_row = media_database.execute_query(
            "SELECT latest_transcription_run_id FROM Media WHERE id = ?",
            (media_id,),
        ).fetchone()
        assert latest_run_row is not None
        assert latest_run_row["latest_transcription_run_id"] == t_row["transcription_run_id"]

        # Ingestion stores plaintext chunks before any embedding job processes them.
        assert any(whisper_transcript in chunk["text"] for chunk in entry["chunks"])
        chunk_count = media_database.get_unvectorized_chunk_count(media_id)
        assert chunk_count
        chunks = media_database.get_unvectorized_chunks_in_range(media_id, 0, chunk_count - 1)
        assert any(whisper_transcript in chunk["chunk_text"] for chunk in chunks)

    finally:
        app.dependency_overrides.clear()


@pytest.mark.integration
def test_transcript_round_trip_matches_normalized_artifact_structure(
    test_client,
    auth_headers,
    media_database,
    test_audio_file,
    whisper_transcript,
):
    """
    Round-trip contract test:
      - Ingest audio.
      - Load the persisted normalized artifact.
      - Verify that the returned transcript and segments match the stored artifact.
    """
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user

    app.dependency_overrides[get_media_db_for_user] = lambda: media_database

    try:
        with open(test_audio_file, "rb") as f:
            files = [("files", ("rt_audio.wav", f, "audio/wav"))]
            form = {
                "media_type": "audio",
                "title": "Audio STT RoundTrip",
                "chunk_method": "sentences",
                "chunk_size": "200",
                "chunk_overlap": "50",
                "transcription_language": "en",
                "transcription_model": "whisper-tiny",
            }
            response = test_client.post(
                "/api/v1/media/add",
                data=form,
                files=files,
                headers=auth_headers,
            )

        assert response.status_code in (status.HTTP_200_OK, status.HTTP_207_MULTI_STATUS), response.text
        body = response.json()
        results = body.get("results") or []
        entry = next((r for r in results if r.get("db_id")), None)
        assert entry is not None, body
        media_id = int(entry["db_id"])

        # Load the persisted transcript artifact
        row = media_database.execute_query(
            "SELECT transcription FROM Transcripts WHERE media_id = ? LIMIT 1",
            (media_id,),
        ).fetchone()
        assert row is not None
        stored = row["transcription"]
        db_artifact = json.loads(stored) if isinstance(stored, str) else stored
        assert isinstance(db_artifact, dict)
        assert db_artifact["text"].endswith(whisper_transcript)
        assert entry["content"] == db_artifact["text"]
        assert entry["segments"] == db_artifact["segments"]

    finally:
        app.dependency_overrides.clear()
