"""Owner and public reuse boundaries for TASK-15721.2733."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("owner,registry_owner,row_owner", [(None, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, None)])
async def test_file_hash_never_selects_another_database_or_shared_table_owner(
    monkeypatch, owner, registry_owner, row_owner
):
    hit = {
        "source_user_id": registry_owner,
        "source_media_id": 7,
        "key_type": "source_hash",
        "source_hash": "same",
        "source_db_path": "foreign.db",
    }
    repo = SimpleNamespace(lookup_source=AsyncMock(return_value=hit))
    monkeypatch.setattr(persistence, "_get_media_ingest_dedupe_repo", AsyncMock(return_value=repo))
    db = MagicMock(backend_type=persistence.BackendType.POSTGRESQL)
    db.get_media_by_id.return_value = {"owner_user_id": row_owner, "source_hash": "same", "content": "edited"}
    factory = MagicMock(return_value=db)
    monkeypatch.setattr(persistence, "create_media_database", factory)
    result = await persistence._maybe_build_reused_transcript_process_result(
        user_id=owner,
        client_id="2",
        db_path="caller.db",
        media_type="video",
        original_input_ref="file.mp4",
        source_path_or_url="file.mp4",
        source_hash="same",
        form_data=SimpleNamespace(),
        chunk_options=None,
        loop=asyncio.get_running_loop(),
    )
    assert result is None
    if owner != registry_owner:
        factory.assert_not_called()
    else:
        factory.assert_called_once_with(client_id="2", db_path="caller.db")
        db.close_connection.assert_called_once()


@pytest.fixture
def process(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import public_transcripts

    monkeypatch.setattr(public_transcripts, "_segments", public_transcripts.TTLCache(maxsize=1, ttl=900))
    monkeypatch.setattr(audio, "PERSIST_TRANSCRIPTS_DEFAULT", True)
    monkeypatch.setattr(video, "warn_if_yt_dlp_is_stale", lambda: None)
    policy = SimpleNamespace(allowed=True, reason="blocked")
    monkeypatch.setattr(video, "evaluate_url_policy", lambda url: policy)
    monkeypatch.setattr(video, "_validate_downloaded_url_video_file", lambda path, **kw: path)
    quota = MagicMock()
    monkeypatch.setattr(video, "_enforce_download_quota", quota)
    transcribe = MagicMock(side_effect=lambda **kw: (None, [{"Text": "machine", "Time_Start": 0, "Time_End": 1}]))
    monkeypatch.setattr(video, "perform_transcription", transcribe)
    ydl = MagicMock()
    monkeypatch.setattr(video.yt_dlp, "YoutubeDL", ydl)

    def run(user_id=1, availability="public", data=b"synthetic", extractor="Youtube", stale=False, **kwargs):
        work = tmp_path / str(len(list(tmp_path.iterdir())))
        work.mkdir()
        path = work / "public.m4a"
        if stale:
            path.write_bytes(b"existing")

        def extract_info(url, download):
            if not download:
                return {"title": f"fresh title {user_id}"}
            path.write_bytes(data)
            return {
                "id": "abcdef12345",
                "extractor_key": extractor,
                "availability": availability,
                "filepath": str(path),
            }

        ydl.return_value.__enter__.return_value.extract_info.side_effect = extract_info
        options = {
            "video_input": "https://www.youtube.com/watch?v=abcdef12345",
            "start_seconds": 0,
            "end_seconds": None,
            "diarize": False,
            "vad_use": False,
            "transcription_model": "small",
            "transcription_language": "en",
            "perform_analysis": False,
            "custom_prompt": None,
            "system_prompt": None,
            "perform_chunking": False,
            "chunk_method": None,
            "max_chunk_size": 1000,
            "chunk_overlap": 0,
            "use_adaptive_chunking": False,
            "use_multi_level_chunking": False,
            "chunk_language": None,
            "summarize_recursively": False,
            "api_name": None,
            "use_cookies": False,
            "cookies": None,
            "timestamp_option": False,
            "temp_dir": str(work),
            "user_id": user_id,
        }
        return video.process_single_video(**(options | kwargs))

    return run, transcribe, policy, quota


def test_public_download_reuses_only_immutable_machine_segments(process):
    run, transcribe, policy, quota = process
    first = run()
    assert first["status"] == "Success", first["error"]
    first["segments"][0]["Text"] = "edited"
    second = run(2)
    assert second["content"].strip() == "machine"
    assert second["metadata"]["title"] == "fresh title 2"
    assert quota.call_count == 2
    transcribe.assert_called_once()
    policy.allowed = False
    assert run(3)["status"] == "Error"
    assert quota.call_count == 2


@pytest.mark.parametrize(
    "changed",
    [
        {"availability": "private"},
        {"stale": True},
        {"video_input": "https://www.youtube.com/watch?v=abcdef12346"},
        {"transcription_model": "external:custom"},
        {"availability": None},
        {"extractor": "Generic"},
        {"use_cookies": True, "cookies": "{}"},
        {"hotwords": ["private"]},
        {"video_input": "https://www.youtube.com/watch?v=abcdef12345&other=1"},
        {"transcription_language": "fr"},
        {"transcription_model": "base"},
        {"start_seconds": 5},
        {"end_seconds": 8},
        {"diarize": True},
        {"vad_use": True},
        {"data": b"different"},
    ],
)
def test_public_reuse_requires_fresh_provenance_and_matching_settings(process, changed):
    run, transcribe, _, _ = process
    assert run()["status"] == "Success"
    assert run(2, **changed)["status"] == "Success"
    assert transcribe.call_count == 2


def test_evicted_and_disabled_public_transcripts_are_recomputed(process, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio

    run, transcribe, _, _ = process
    assert run()["status"] == "Success"
    assert run(2, data=b"different")["status"] == "Success"
    assert run(3)["status"] == "Success"
    monkeypatch.setattr(audio, "PERSIST_TRANSCRIPTS_DEFAULT", False)
    assert run(4)["status"] == "Success"
    assert transcribe.call_count == 4


def test_public_cache_rejects_unknown_fields_and_oversize_entries(process):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import public_transcripts

    for row in ({"Text": "x", "title": "private"}, {"Text": "x" * 140000}):
        public_transcripts.store(b"key", [row])
        assert public_transcripts.read(b"key") is None


def test_custom_vocabulary_prevents_reading_and_publishing_shared_segments(process, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Custom_Vocabulary as vocabulary

    run, transcribe, _, _ = process
    assert run()["status"] == "Success"
    monkeypatch.setattr(vocabulary, "initial_prompt_if_enabled", lambda: "private terms")
    assert run(2)["status"] == "Success"
    assert run(3)["status"] == "Success"
    assert transcribe.call_count == 3
