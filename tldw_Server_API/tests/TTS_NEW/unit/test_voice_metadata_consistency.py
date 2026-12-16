"""Custom voice reads, reference resolution and durable metadata boundaries."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.audio import audio_voices
from tldw_Server_API.app.core.DB_Management.Voice_Registry_DB import VoiceRegistryDB
from tldw_Server_API.app.core.TTS import voice_manager as voices
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2
from tldw_Server_API.app.core.TTS.voice_manager import VoiceManager, VoiceProcessingError

pytestmark = pytest.mark.asyncio


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Use real owner files and SQLite with a deterministic media probe."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("TTS_VOICE_REGISTRY_ENABLED", "1")
    monkeypatch.setattr(voices, "DEFAULT_NEUTTS_VOICE_PATH", tmp_path / "missing" / "default.wav")
    probes = []

    async def duration(self, path):
        probes.append(path.name)
        return float(path.read_bytes()[0])

    monkeypatch.setattr(VoiceManager, "_get_audio_duration", duration)
    manager = VoiceManager()
    processed = manager.get_user_voices_path(7) / "processed"
    processed.mkdir(exist_ok=True, parents=True)
    (processed / "voice.wav").write_bytes(b"A")
    return manager, processed, probes


@pytest.mark.parametrize("persistent", [False, True])
async def test_refresh_only_probes_changes_and_unchanged_reads_do_not_write(library, monkeypatch, persistent):
    manager, folder, probes = library
    monkeypatch.setenv("TTS_VOICE_REGISTRY_ENABLED", str(int(persistent)))
    for i in range(49):
        (folder / f"voice-{i}.wav").write_bytes(b"B")
    assert len(await manager.list_user_voices(7, refresh=True)) == len(probes) == 50
    if persistent:
        manager = VoiceManager()
    connect = VoiceRegistryDB._connect
    queries = []

    def trace(self):
        conn = connect(self)
        conn.set_trace_callback(queries.append)
        return conn

    monkeypatch.setattr(VoiceRegistryDB, "_connect", trace)
    probes.clear()
    monkeypatch.setattr(voices, "get_voice_manager", lambda: manager)
    owner = SimpleNamespace(id=7)
    request = SimpleNamespace(headers={}, state=SimpleNamespace())

    async def generate_speech(payload, *, user_id, **kwargs):
        yield await manager.load_voice_reference_audio(user_id, payload.voice.removeprefix("custom:"))

    assert (await audio_voices.list_voices(request, owner))["count"] == 50
    assert (await audio_voices.get_voice_details(request, "voice", owner))["duration"] == 65
    preview = await audio_voices.preview_voice(
        request, "voice", "hello", owner, SimpleNamespace(generate_speech=generate_speech)
    )
    assert [chunk async for chunk in preview.body_iterator] == [b"A"]
    assert probes == []
    assert not any(sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "BEGIN")) for sql in queries)
    original = folder / "voice.wav"
    stamp = original.stat().st_mtime_ns
    replacement = folder / "replacement.tmp"
    replacement.write_bytes(b"C")
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(original)
    assert (await manager.get_voice(7, "voice")).duration == 67
    assert probes == ["voice.wav"]
    (folder / "neutts__added.wav").write_bytes(b"D")
    original.unlink()
    rows = {v.voice_id: v for v in await manager.list_user_voices(7, refresh=True)}
    assert "voice" not in rows and rows["added"].provider == "neutts"
    assert probes == ["voice.wav", "neutts__added.wav"]
    assert await manager.get_voice(7, "voice") is None
    assert await manager._get_persisted_voice(7, "voice") is None


async def test_known_detail_never_hydrates_other_voices(library):
    manager, folder, probes = library
    await manager.list_user_voices(7)
    (folder / "unrelated.wav").write_bytes(b"X")
    probes.clear()
    other = VoiceManager()
    assert (await other.get_voice(7, "voice", refresh=True)).name == "voice"
    assert await other.registry.get_voice(7, "unrelated") is None
    assert probes == []


async def test_late_scan_cannot_erase_new_upload_or_revive_deleted_voice(library, monkeypatch):
    scanner, folder, _ = library
    writer = VoiceManager()
    await writer.list_user_voices(7)
    (folder / "voice.wav").write_bytes(b"changed")
    started, resume = asyncio.Event(), asyncio.Event()

    async def suspended_probe(path):
        started.set()
        await resume.wait()
        return 3.5

    monkeypatch.setattr(scanner, "_get_audio_duration", suspended_probe)
    scan = asyncio.create_task(scanner.list_user_voices(7, refresh=True))
    await asyncio.wait_for(started.wait(), 3)
    try:
        (folder / "neutts__added.wav").write_bytes(b"B")
        await writer.get_voice(7, "added", refresh=True)
        (folder / "voice.wav").unlink()
        await writer._delete_persisted_voice(7, "voice")
    finally:
        resume.set()
    await scan
    assert (await writer._get_persisted_voice(7, "added")).provider == "neutts"
    assert await writer._get_persisted_voice(7, "voice") is None


@pytest.fixture
def encoder(library, monkeypatch):
    manager, _, _ = library
    calls = []

    async def encode(path):
        codes = list(path.read_bytes())
        calls.append(codes)
        return codes

    monkeypatch.setattr(manager, "_encode_neutts_reference", encode)
    monkeypatch.setattr(voices, "get_voice_manager", lambda: manager)
    return calls


async def encode_via_route(provider, text):
    payload = audio_voices.VoiceEncodeRequest(voice_id="voice", provider=provider, reference_text=text)
    return await audio_voices.encode_voice_reference(payload, current_user=SimpleNamespace(id=7))


async def test_transcript_edit_reuses_codes_and_reaches_synthesis(library, encoder):
    manager, folder, _ = library
    await encode_via_route("neutts", "Before")
    result = await encode_via_route("neutts", "After")
    assert result.reference_text == "After" and result.cached and encoder == [[65]]
    request = SimpleNamespace(voice="custom:voice", extra_params={}, voice_reference=None)
    service = TTSServiceV2.__new__(TTSServiceV2)
    await service._apply_custom_voice_reference(request, 7, "neutts")
    assert request.extra_params["reference_text"] == "After"
    assert request.extra_params["ref_codes"] == [65]
    (folder / "voice.wav").write_bytes(b"B")
    replaced = await manager.encode_voice_reference(7, "voice", "neutts", "New recording")
    assert not replaced.cached and encoder == [[65], [66]]


async def test_interleaved_provider_updates_survive_restart(library, monkeypatch):
    manager, _, _ = library
    started, resume = asyncio.Event(), asyncio.Event()

    async def delayed(path):
        started.set()
        await resume.wait()
        return [1, 2]

    monkeypatch.setattr(manager, "_encode_neutts_reference", delayed)
    encoding = asyncio.create_task(manager.encode_voice_reference(7, "voice", "neutts", "Hello"))
    await asyncio.wait_for(started.wait(), timeout=3)
    try:
        await VoiceManager().encode_voice_reference(7, "voice", "omnivoice", "Hello")
    finally:
        resume.set()
    await encoding
    metadata = await VoiceManager().load_reference_metadata(7, "voice")
    assert metadata.provider_artifacts["omnivoice"]["reference_text"] == "Hello"
    assert metadata.provider_artifacts["neutts"]["ref_codes"] == [1, 2]


async def test_replace_failure_keeps_previous_document_and_fails_route(library, encoder, monkeypatch):
    manager, _, _ = library
    await encode_via_route("neutts", "Existing")
    path = manager.get_user_voice_metadata_path(7, "voice")
    before = path.read_bytes()
    files = set(path.parent.iterdir())
    replace = os.replace

    def fail(src, dst, **kwargs):
        if Path(dst) == path:
            raise OSError("simulated private detail")
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(HTTPException) as exc:
        await encode_via_route("omnivoice", "Updated")
    assert "private detail" not in str(exc.value.detail)
    assert path.read_bytes() == before and set(path.parent.iterdir()) == files


async def test_replacing_audio_during_encoding_does_not_publish_stale_codes(library, monkeypatch):
    manager, folder, _ = library

    async def race(path):
        (folder / "voice.wav").write_bytes(b"other")
        return [65]

    monkeypatch.setattr(manager, "_encode_neutts_reference", race)
    with pytest.raises(VoiceProcessingError):
        await manager.encode_voice_reference(7, "voice", "neutts", "Old")
    assert await manager.load_reference_metadata(7, "voice") is None


@pytest.mark.parametrize("persistent", [False, True])
async def test_probe_cannot_overwrite_newer_metadata_for_same_recording(library, monkeypatch, persistent):
    monkeypatch.setenv("TTS_VOICE_REGISTRY_ENABLED", str(int(persistent)))
    scanner, _, _ = library
    writer = VoiceManager()
    if not persistent:
        writer.registry = scanner.registry

    async def probe(path):
        row = await writer.get_voice(7, "voice")
        row.name = "Uploaded name"
        await writer._upsert_persisted_voice(7, row)
        return 123.0

    monkeypatch.setattr(scanner, "_get_audio_duration", probe)
    assert (await scanner.get_voice(7, "voice")).name == "Uploaded name"
    reader = VoiceManager() if persistent else scanner
    assert (await reader.get_voice(7, "voice")).duration == 65


@pytest.mark.parametrize(
    "legacy_created_at",
    ["2004-02-03 04:05:06", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00.000000", ""],
)
async def test_legacy_created_at_formats_reconcile_without_cas_failure(
    library, monkeypatch, legacy_created_at
):
    """Legacy non-canonical or empty created_at values must still reconcile cleanly."""
    monkeypatch.setenv("TTS_VOICE_REGISTRY_ENABLED", "1")
    manager, folder, _ = library
    store = manager._get_registry_store_safe(7)
    assert store is not None
    with store._connect() as conn:
        conn.execute(
            "UPDATE voice_registry SET created_at = ?, file_identity = NULL WHERE user_id = ? AND voice_id = ?",
            (legacy_created_at, 7, "voice"),
        )
        conn.commit()

    # 1. One-time refresh backfills file_identity on legacy rows.
    refreshed = await VoiceManager().get_voice(7, "voice")
    assert refreshed is not None
    stored_after_refresh = store.get_voice(7, "voice")
    assert stored_after_refresh is not None
    assert stored_after_refresh.get("file_identity")

    # 2. Replacing the file reconciles the updated metadata.
    (folder / "voice.wav").write_bytes(b"replaced-audio-bytes")
    updated = await VoiceManager().get_voice(7, "voice")
    assert updated is not None
    assert updated.size_bytes == len(b"replaced-audio-bytes")

    # 3. External deletion reconciles removal from the registry.
    (folder / "voice.wav").unlink()
    assert await VoiceManager().get_voice(7, "voice") is None
    assert store.get_voice(7, "voice") is None


async def test_malformed_metadata_is_never_treated_as_an_empty_document(library, encoder):
    manager, _, _ = library
    path = manager.get_user_voice_metadata_path(7, "voice")
    path.write_text("{", encoding="utf-8")
    with pytest.raises(HTTPException):
        await encode_via_route("neutts", "Hello")
    assert path.read_text(encoding="utf-8") == "{" and not encoder


async def test_unrelated_prompt_save_preserves_newer_transcript_and_codes(library, encoder):
    manager, _, _ = library
    await encode_via_route("neutts", "Original")
    stale = await manager.load_reference_metadata(7, "voice")
    await encode_via_route("neutts", "Corrected")
    stale.voice_clone_prompt_b64 = "YWJj"
    await manager.save_reference_metadata(7, stale)
    metadata = await VoiceManager().load_reference_metadata(7, "voice")
    assert metadata.voice_clone_prompt_b64 == "YWJj"
    assert metadata.reference_text == metadata.provider_artifacts["neutts"]["reference_text"] == "Corrected"
    assert encoder == [[65]]


async def test_failed_upload_registration_does_not_leave_reference_text(library, monkeypatch):
    manager, folder, _ = library

    async def convert(src, dst, provider):
        dst.write_bytes(src.read_bytes())
        return dst

    async def reject(**kwargs):
        raise voices.QuotaExceededError(20.0, 10)

    async def storage():
        return SimpleNamespace(register_generated_file=reject)

    monkeypatch.setattr(manager, "_process_for_provider", convert)
    monkeypatch.setattr(voices, "get_storage_service", storage)
    request = voices.VoiceUploadRequest(name="Example", reference_text="Example transcript")
    with pytest.raises(voices.VoiceQuotaExceededError):
        await manager.upload_voice(7, b"RIFFsample", "example.wav", request)
    assert not list((folder.parent / "metadata").glob("*.json"))


async def test_ensure_default_voice_survives_reference_metadata_save_failure(
    library, tmp_path, monkeypatch
):
    manager, _, _ = library
    default_wav = tmp_path / "bundled_default.wav"
    default_txt = tmp_path / "bundled_default.txt"
    default_wav.write_bytes(b"RIFFdefault-audio")
    default_txt.write_text("Bundled default reference text", encoding="utf-8")

    async def convert(src, dst, provider):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        return dst

    async def fail_save_metadata(user_id, metadata):
        raise voices.VoiceProcessingError("corrupt default sidecar")

    async def noop_encode(**kwargs):
        return None

    monkeypatch.setattr(voices, "DEFAULT_NEUTTS_VOICE_PATH", default_wav)
    monkeypatch.setattr(voices, "DEFAULT_NEUTTS_VOICE_TEXT_PATH", default_txt)
    monkeypatch.setattr(manager, "_process_for_provider", convert)
    monkeypatch.setattr(manager, "save_reference_metadata", fail_save_metadata)
    monkeypatch.setattr(manager, "encode_voice_reference", noop_encode)

    voice = await manager.ensure_default_voice(7)
    assert voice is not None
    assert voice.voice_id == voices.DEFAULT_NEUTTS_VOICE_ID
