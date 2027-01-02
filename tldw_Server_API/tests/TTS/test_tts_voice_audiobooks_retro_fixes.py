"""Regression tests for TTS, Voice Manager, Audiobooks, and Collections DB retro Important findings (TASK-17905)."""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.audio import audiobooks as audiobooks_ep
from tldw_Server_API.app.api.v1.endpoints.audio.audiobooks import SubtitleExportRequest
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    _MAX_INDEXED_AUDIOBOOK_PROJECT_ID_BYTES,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.TTS import tts_jobs_worker
from tldw_Server_API.app.core.TTS import voice_manager as vm_mod
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError, TTSTextTooLongError
from tldw_Server_API.app.core.TTS.tts_job_output import AudioSpool, SpeechOutput
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2
from tldw_Server_API.app.core.TTS.tts_validation import TTSInputValidator
from tldw_Server_API.app.core.TTS.voice_manager import (
    VoiceInfo,
    VoiceManager,
    VoiceProcessingError,
    VoiceUploadRequest,
)
from tldw_Server_API.app.services import tts_history_cleanup_service as cleanup_svc

pytestmark = pytest.mark.unit


# --- #4983: Audiobook subtitle cross-destination fallback & concurrent purge resilience ---


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "escape", "conflict", "non_utf8"])
async def test_export_subtitles_fallback_does_not_delete_or_error_on_corrupt_other_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db = CollectionsDatabase(7)
    try:
        user = cast(Any, SimpleNamespace(id=7))
        alignment = {
            "engine": "kokoro",
            "sample_rate": 24000,
            "words": [{"word": "Hi.", "start_ms": 0, "end_ms": 300}],
        }
        req_other = SubtitleExportRequest(
            alignment=alignment,
            format="srt",
            mode="sentence",
            variant="wide",
            persist=True,
            project_id="proj-other",
        )
        first = await audiobooks_ep.export_subtitles(req_other, _current_user=user, collections_db=db)
        assert first.status_code == 200
        other_id = int(first.headers["X-Subtitle-Output-Id"])
        other_row = db.get_output_artifact(other_id)
        outputs_dir = audiobooks_ep.DatabasePaths.get_user_outputs_dir(7)
        other_file = outputs_dir / other_row.storage_path

        if case == "escape":
            db.backend.execute(
                "UPDATE outputs SET storage_path = ? WHERE id = ?",
                ("../escape.srt", other_id),
            )
        elif case == "conflict":
            meta = json.loads(other_row.metadata_json or "{}")
            meta["cache_key"] = "wrong-key"
            db.backend.execute(
                "UPDATE outputs SET metadata_json = ? WHERE id = ?",
                (json.dumps(meta), other_id),
            )
        elif case == "non_utf8":
            other_file.write_bytes(b"\xff\xfe\x00\x01")
        else:
            other_file.unlink()

        req_b = SubtitleExportRequest(
            alignment=alignment,
            format="srt",
            mode="sentence",
            variant="wide",
            persist=True,
            project_id="proj-b",
        )
        resp = await audiobooks_ep.export_subtitles(req_b, _current_user=user, collections_db=db)
        assert resp.status_code == 200
        new_id = int(resp.headers["X-Subtitle-Output-Id"])
        assert new_id != other_id
        # Corrupt row belonging to proj-other must NOT be deleted when proj-b falls back.
        assert db.get_output_artifact(other_id).id == other_id
    finally:
        db.close()


@pytest.mark.asyncio
async def test_export_subtitles_handles_concurrent_keyerror_and_database_error_on_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db = CollectionsDatabase(7)
    try:
        user = cast(Any, SimpleNamespace(id=7))
        req = SubtitleExportRequest(
            alignment={
                "engine": "kokoro",
                "sample_rate": 24000,
                "words": [{"word": "Cached.", "start_ms": 0, "end_ms": 300}],
            },
            format="srt",
            mode="sentence",
            variant="wide",
            persist=True,
            project_id="proj-a",
        )
        first = await audiobooks_ep.export_subtitles(req, _current_user=user, collections_db=db)
        assert first.status_code == 200
        first_id = int(first.headers["X-Subtitle-Output-Id"])
        orig_refresh = db.refresh_subtitle_export

        refresh_calls = 0

        def _raise_keyerror(*_a: Any, **_kw: Any) -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            db.delete_output_artifact(first_id, hard=True)
            raise KeyError("purged concurrently")

        orig_delete = db.delete_output_artifact

        def _raise_prune_keyerror(output_id: int, **_kw: Any) -> None:
            orig_delete(output_id, hard=True)
            raise KeyError("already pruned")

        monkeypatch.setattr(db, "refresh_subtitle_export", _raise_keyerror)
        resp = await audiobooks_ep.export_subtitles(req, _current_user=user, collections_db=db)
        assert resp.status_code == 200
        assert refresh_calls == 1
        republished_id = int(resp.headers["X-Subtitle-Output-Id"])
        assert db.get_output_artifact(republished_id).id == republished_id

        def _raise_db_error(*_a: Any, **_kw: Any) -> None:
            raise audiobooks_ep.DatabaseError("db locked")

        monkeypatch.setattr(db, "refresh_subtitle_export", _raise_db_error)
        with pytest.raises(HTTPException) as exc_info:
            await audiobooks_ep.export_subtitles(req, _current_user=user, collections_db=db)
        assert exc_info.value.status_code == 500
        assert exc_info.value.detail == "subtitle_publication_failed"

        # exact_match=True with missing cached file on disk tolerates concurrent KeyError on prune.
        monkeypatch.setattr(db, "refresh_subtitle_export", orig_refresh)
        outputs_dir = audiobooks_ep.DatabasePaths.get_user_outputs_dir(7)
        second_id = int(resp.headers["X-Subtitle-Output-Id"])
        second_row = db.get_output_artifact(second_id)
        (outputs_dir / second_row.storage_path).unlink(missing_ok=True)
        monkeypatch.setattr(db, "delete_output_artifact", _raise_prune_keyerror)
        recreated = await audiobooks_ep.export_subtitles(req, _current_user=user, collections_db=db)
        assert recreated.status_code == 200
        recreated_row = db.get_output_artifact(int(recreated.headers["X-Subtitle-Output-Id"]))
        assert (outputs_dir / recreated_row.storage_path).is_file()
    finally:
        db.close()


# --- #4982: CollectionsDatabase audiobook project_id backfill bounds & resilient alias indexing ---


def test_backfill_audiobook_project_ids_skips_oversized_project_id_and_marks_checked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CollectionsDatabase(101)
    try:
        oversized = "p" * (_MAX_INDEXED_AUDIOBOOK_PROJECT_ID_BYTES + 200)
        settings_json = json.dumps({"project_id": oversized})
        db.backend.execute(
            "INSERT INTO audiobook_projects (user_id, project_id, project_id_checked_at, settings_project_key, "
            "title, source_ref, status, settings_json, created_at, updated_at) "
            "VALUES (?, NULL, NULL, NULL, 't', 's', 'draft', ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (db.user_id, settings_json),
        )

        updated = db._backfill_audiobook_project_ids()
        assert updated == 0

        row = db.backend.execute(
            "SELECT project_id, project_id_checked_at, settings_project_key FROM audiobook_projects WHERE user_id = ?",
            (db.user_id,),
        ).rows[0]
        assert row["project_id"] is None
        assert row["project_id_checked_at"] == "2026-01-01T00:00:00Z"
        assert row["settings_project_key"]
    finally:
        db.close()


def test_index_audiobook_settings_handles_noncritical_db_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CollectionsDatabase(102)
    try:
        monkeypatch.setattr(
            db.backend,
            "execute",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("transient index error")),
        )
        # Must not propagate non-critical errors out of __init__/reconciliation path.
        db._index_audiobook_settings()
    finally:
        db.close()


# --- #4980: TTSInputValidator structural text bound & data-URI prefix validation ---


def test_tts_validator_bounds_validate_structure_and_data_uri_prefix() -> None:
    validator = TTSInputValidator()

    huge_text = "a" * (max(validator.MAX_TEXT_LENGTHS.values()) + 1)
    with pytest.raises(TTSTextTooLongError):
        validator.validate_structure(TTSRequest(text=huge_text, voice="alloy", format=AudioFormat.MP3))

    # Configured per-provider max_text_length raises the structural ceiling accordingly.
    custom_limit = max(validator.MAX_TEXT_LENGTHS.values()) + 5000
    custom_validator = TTSInputValidator({"providers": {"custom": {"max_text_length": custom_limit}}})
    custom_validator.validate_structure(TTSRequest(text=huge_text, voice="alloy", format=AudioFormat.MP3))
    with pytest.raises(TTSTextTooLongError):
        custom_validator.validate_structure(
            TTSRequest(text="a" * (custom_limit + 1), voice="alloy", format=AudioFormat.MP3)
        )

    # Valid data URI (including RFC 2397 empty mediatype and case-insensitive prefix) within limit succeeds.
    raw = b"hello-prompt"
    encoded = base64.b64encode(raw).decode("ascii")
    valid_uri = f"data:application/octet-stream;base64,{encoded}"
    assert validator._decode_base64_payload(valid_uri, maximum=64, label="voice_clone_prompt", allow_data_uri=True) == raw
    assert validator._decode_base64_payload(f"data:;base64,{encoded}", maximum=64, label="voice_clone_prompt", allow_data_uri=True) == raw
    assert validator._decode_base64_payload(f"DATA:audio/wav;BASE64,{encoded}", maximum=64, label="voice_clone_prompt", allow_data_uri=True) == raw

    # Embedded comma in a non-data-URI payload is rejected instead of silently slicing off the prefix.
    with pytest.raises(TTSInvalidInputError):
        validator._decode_base64_payload(f"prefix,{encoded}", maximum=64, label="voice_clone_prompt", allow_data_uri=True)

    # Over-long data-URI prefix even when total payload <= max_b64_len is rejected.
    long_prefix = f"data:{'a' * 300};base64,{encoded}"
    with pytest.raises(TTSInvalidInputError):
        validator._decode_base64_payload(long_prefix, maximum=1024, label="voice_clone_prompt", allow_data_uri=True)

    # Missing ;base64 or invalid scheme is rejected.
    with pytest.raises(TTSInvalidInputError):
        validator._decode_base64_payload(f"data:text/plain,{encoded}", maximum=64, label="voice_clone_prompt", allow_data_uri=True)

    bad_scheme = "notdata:text/plain;base64," + encoded
    with pytest.raises(TTSInvalidInputError):
        validator._decode_base64_payload(bad_scheme, maximum=64, label="voice_clone_prompt", allow_data_uri=True)


# --- #4954: tts_history_cleanup_service uses existing_only=True and skips missing SQLite DBs ---


def test_tts_history_cleanup_uses_existing_only_and_does_not_create_empty_db(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "55"
    user_dir.mkdir()
    missing_db = user_dir / "Media_DB_v2.db"
    default_db = tmp_path / "1" / "Media_DB_v2.db"

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("CONTENT_DB_MODE", "")
    monkeypatch.setattr(cleanup_svc.DatabasePaths, "get_user_db_base_dir", lambda: tmp_path)
    monkeypatch.setattr(cleanup_svc.DatabasePaths, "get_single_user_id", lambda: 1)
    monkeypatch.setattr(
        cleanup_svc.DatabasePaths,
        "get_media_db_path",
        lambda uid: default_db if str(uid) == "1" else missing_db,
    )

    failures: list[str] = []
    monkeypatch.setattr(cleanup_svc, "_record_failure", failures.append)

    removed = cleanup_svc._sweep_history(30, 100, threading.Event())
    assert removed == 0
    assert not default_db.exists()
    assert not missing_db.exists()
    assert failures == []


# --- #4926: AudioSpool short writes, SpeechOutput transient os.link preservation, lease-lost history ---


def test_audio_spool_append_handles_short_unbuffered_writes(tmp_path: Path) -> None:
    spool = AudioSpool(tmp_path)
    chunks_written: list[bytes] = []

    class _ShortWriter:
        def write(self, data: memoryview) -> int:
            piece = bytes(data[:3])
            chunks_written.append(piece)
            return len(piece)

        def close(self) -> None:
            return None

    spool.stream = cast(Any, _ShortWriter())
    spool.append(b"abcdefghij")
    assert b"".join(chunks_written) == b"abcdefghij"
    assert spool.size == 10


def test_speech_output_register_preserves_ready_stage_on_transient_os_link_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ready = tmp_path / ".tts-tok.ready"
    ready.mkdir()
    audio = ready / "audio"
    audio.write_bytes(b"RIFF1234")
    (ready / "metadata.json").write_text(json.dumps({"bytes": 8}), encoding="utf-8")

    out = SpeechOutput({"id": 7, "uuid": "u-7", "lease_id": "lease-1"}, owner="1", fmt="wav")
    fake_db = SimpleNamespace(resolve_output_storage_path=lambda name: Path(name))

    monkeypatch.setattr("tldw_Server_API.app.core.TTS.tts_job_output.os.link", lambda *_a: (_ for _ in ()).throw(OSError("EXDEV transient")))

    with pytest.raises(OSError, match="EXDEV transient"):
        out._register(cast(Any, fake_db), ready, {"bytes": 8})

    # Sealed .ready directory and audio file must remain intact for retry recovery.
    assert ready.is_dir()
    assert audio.is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_code", "expect_failed_history"),
    [
        ("tts_dispatch_lease_lost", False),
        ("tts_output_persistence_failed", True),
    ],
)
async def test_tts_jobs_worker_handle_tts_job_history_on_publish_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_code: str,
    expect_failed_history: bool,
) -> None:
    recorded: list[tuple[str, str | None]] = []

    def _record_history(status: str, *, error_message: str | None = None, **_kw: Any) -> None:
        recorded.append((status, error_message))

    async def _gen_speech(*_a: Any, **_kw: Any) -> Any:
        yield b"RIFF1234"

    async def _fail_publish(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise tts_jobs_worker.TTSJobError(
            "publish failed",
            retryable=False,
            failure_code=failure_code,
        )

    fake_jm = SimpleNamespace(update_job_progress=lambda *_a, **_kw: None)
    monkeypatch.setattr(tts_jobs_worker, "JobManager", lambda: fake_jm)
    monkeypatch.setattr(tts_jobs_worker, "_already_dispatched", AsyncMock(return_value=False))
    monkeypatch.setattr(tts_jobs_worker, "_ensure_tts_job_owner_active", AsyncMock(return_value=None))
    monkeypatch.setattr(tts_jobs_worker, "_persist_tts_dispatch_marker", lambda *_a, **_kw: True)
    monkeypatch.setattr(tts_jobs_worker, "_history_recorder", lambda *_a, **_kw: (True, None, _record_history))
    monkeypatch.setattr(tts_jobs_worker, "emit_job_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        tts_jobs_worker,
        "get_tts_service_v2",
        AsyncMock(return_value=SimpleNamespace(generate_speech=_gen_speech)),
    )
    monkeypatch.setattr(tts_jobs_worker, "_publish_speech", _fail_publish)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_job_output.DatabasePaths.get_user_outputs_dir",
        lambda _uid: tmp_path,
    )

    job = {
        "id": 9,
        "uuid": "u-9",
        "owner_user_id": "1",
        "lease_id": "lease-x",
        "request_id": "req-9",
        "payload": {
            "speech_request": {
                "model": "kokoro",
                "backend": "kokoro",
                "input": "hello world",
                "voice": "af_heart",
                "response_format": "wav",
            }
        },
    }
    with pytest.raises(tts_jobs_worker.TTSJobError) as exc_info:
        await tts_jobs_worker._handle_tts_job(job)
    assert exc_info.value.failure_code == failure_code
    if expect_failed_history:
        assert recorded == [("failed", "write_failed")]
    else:
        assert recorded == []


# --- #4925: VoiceManager pcm_s16le wav check & upload rollback on post-registration cancellation ---


@pytest.mark.parametrize(("codec_name", "expected"), [("pcm_f32le", False), ("pcm_s16le", True)])
def test_matches_voice_target_rejects_non_pcm_s16le_wav(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    codec_name: str,
    expected: bool,
) -> None:
    wav_path = tmp_path / f"{codec_name}.wav"
    wav_path.write_bytes(b"RIFF....WAVE")

    class _FakeContainer:
        format = SimpleNamespace(name="wav")
        streams = SimpleNamespace(
            audio=[SimpleNamespace(rate=22050, channels=1, codec_context=SimpleNamespace(name=codec_name))]
        )

        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def decode(self, _stream: Any) -> list[Any]:
            return [SimpleNamespace(sample_rate=22050, layout=SimpleNamespace(channels=[0]), is_corrupt=False, samples=100)]

    fake_av = SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer(), error=SimpleNamespace(FFmpegError=RuntimeError))
    monkeypatch.setitem(sys.modules, "av", fake_av)

    assert vm_mod._matches_voice_target(wav_path, "wav", 22050) is expected


@pytest.mark.asyncio
async def test_upload_voice_rolls_back_storage_metadata_registry_on_post_registration_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = VoiceManager()
    monkeypatch.setattr(manager, "get_user_voices_path", lambda _uid: tmp_path)
    monkeypatch.setattr(manager, "check_rate_limits", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(manager, "_get_audio_duration", AsyncMock(return_value=5.0))

    async def _fake_process(_src: Path, dst: Path, _provider: str) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF1234")
        return dst

    monkeypatch.setattr(manager, "_process_for_provider", _fake_process)

    unregistered: list[str] = []
    deleted_persisted: list[str] = []
    deleted_meta: list[Path] = []

    fake_storage = SimpleNamespace(register_generated_file=AsyncMock(return_value=None))
    monkeypatch.setattr(vm_mod, "get_storage_service", AsyncMock(return_value=fake_storage))
    monkeypatch.setattr(
        manager,
        "_unregister_voice_clone_generated_files",
        AsyncMock(side_effect=lambda *, user_id, storage_path: unregistered.append(storage_path)),
    )
    monkeypatch.setattr(manager, "_upsert_persisted_voice", AsyncMock(return_value=None))
    monkeypatch.setattr(
        manager,
        "_delete_persisted_voice",
        AsyncMock(side_effect=lambda _uid, vid: deleted_persisted.append(vid)),
    )
    monkeypatch.setattr(
        vm_mod,
        "delete_metadata",
        lambda path: deleted_meta.append(path),
    )
    monkeypatch.setattr(manager, "save_reference_metadata", AsyncMock(return_value=None))
    monkeypatch.setattr(
        manager,
        "encode_voice_reference",
        AsyncMock(side_effect=asyncio.CancelledError()),
    )

    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    req = VoiceUploadRequest(name="MyVoice", provider="neutts", reference_text="Hello world")
    with pytest.raises(asyncio.CancelledError):
        await manager.upload_voice(7, b"RIFF0000WAVE" * 4, "sample.wav", req)

    assert len(unregistered) == 1
    assert len(deleted_persisted) == 1
    assert len(deleted_meta) == 1
    assert list((tmp_path / "uploads").iterdir()) == []
    assert list((tmp_path / "processed").iterdir()) == []
    assert await manager.registry.list_voices(7) == []


# --- #4924: TTSServiceV2 VoiceProcessingError handling & VoiceManager._reconcile_recording resilience ---


@pytest.mark.asyncio
async def test_tts_service_v2_catches_voice_processing_error_on_metadata_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TTSServiceV2.__new__(TTSServiceV2)
    monkeypatch.setattr(service, "_get_tts_request_observability", lambda _req: ("req-1", None))

    bad_voice = VoiceInfo(
        voice_id="v1",
        name="Voice 1",
        file_path="processed/v1.wav",
        format="wav",
        duration=3.0,
        size_bytes=100,
        provider="fish_s2",
        created_at=datetime.now(timezone.utc),
        file_hash="abc123",
    )

    fake_vm = SimpleNamespace(
        load_reference_metadata=AsyncMock(side_effect=VoiceProcessingError("corrupt metadata")),
        save_reference_metadata=AsyncMock(side_effect=VoiceProcessingError("write failed")),
        list_user_voices=AsyncMock(return_value=[bad_voice]),
    )
    monkeypatch.setattr(vm_mod, "get_voice_manager", lambda: fake_vm)

    req_qwen = TTSRequest(
        text="hello",
        voice="custom:v1",
        format=AudioFormat.WAV,
        extra_params={"voice_clone_prompt": {"format": "qwen3_tts_prompt_v1", "data_b64": "AAAA"}},
    )
    await service._maybe_store_qwen3_voice_prompt(req_qwen, user_id=7, provider_key="qwen3_tts")

    # Also exercise save_reference_metadata raising VoiceProcessingError when load succeeds.
    fake_vm.load_reference_metadata = AsyncMock(return_value=None)
    await service._maybe_store_qwen3_voice_prompt(req_qwen, user_id=7, provider_key="qwen3_tts")
    fake_vm.save_reference_metadata.assert_awaited_once()

    fake_vm.load_reference_metadata = AsyncMock(side_effect=VoiceProcessingError("corrupt metadata"))
    req_fish = TTSRequest(text="hello", voice="custom:v1", format=AudioFormat.WAV, extra_params={})
    await service._apply_fish_s2_reference_context(req_fish, user_id=7, provider_hint="fish_s2")

    refs = await service.list_fish_s2_references(user_id=7)
    assert refs == []


@pytest.mark.asyncio
async def test_reconcile_recording_falls_back_on_store_persistence_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = VoiceManager()
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    audio_file = processed_dir / "v1.wav"
    audio_file.write_bytes(b"RIFF1234")

    monkeypatch.setattr(manager, "_get_audio_duration", AsyncMock(return_value=2.5))
    failing_store = SimpleNamespace(
        reconcile_voice=lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked"))
    )
    monkeypatch.setattr(manager, "_get_registry_store_safe", lambda _uid: failing_store)

    # 1. Cold cache with non-None persisted `previous` instance must NOT disappear.
    persisted_prev = VoiceInfo(
        voice_id="v1",
        name="Persisted Name",
        file_path="processed/v1.wav",
        format="wav",
        duration=1.0,
        size_bytes=4,
        provider="vibevoice",
        created_at=datetime.now(timezone.utc),
        file_hash="oldhash",
    )
    cold_result = await manager._reconcile_recording(7, "v1", audio_file, previous=persisted_prev)
    assert cold_result is not None
    assert cold_result.name == "Persisted Name"
    assert cold_result.duration == 2.5
    assert (await manager.registry.get_voice(7, "v1")) is cold_result

    # 2. Warm cache with distinct `previous` instance updates registry cleanly on store failure.
    monkeypatch.setattr(manager, "_get_audio_duration", AsyncMock(return_value=4.0))
    audio_file.write_bytes(b"RIFF12345678")
    warm_result = await manager._reconcile_recording(7, "v1", audio_file, previous=persisted_prev)
    assert warm_result is not None
    assert warm_result.duration == 4.0
    assert (await manager.registry.get_voice(7, "v1")) is warm_result
