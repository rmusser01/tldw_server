"""Audio prompt contracts through real multipart, storage, batch and analysis code."""

import threading
import wave
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.media_processing_deps import get_process_audios_form
from tldw_Server_API.app.api.v1.endpoints.media import process_audios as endpoint
from tldw_Server_API.app.api.v1.schemas.media_request_models import ProcessAudiosForm
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Context_Integrity import prompt_loader
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase, ServicePromptOverrideRow
from tldw_Server_API.app.core.exceptions import ServicePromptCorruptOverride
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Files as audio
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary
from tldw_Server_API.app.core.Prompt_Management.service_prompts import resolve_service_prompt

pytestmark = pytest.mark.integration
PROMPT_ID = "media.audio.analysis"


@pytest.mark.parametrize("value", [None, "", "Literal {instructions}"])
def test_audio_form_preserves_each_prompt_presence(value: str | None) -> None:
    """Missing and explicitly empty multipart parts must not collapse together."""
    app = FastAPI()

    @app.post("/parse")
    async def parse(form: ProcessAudiosForm = Depends(get_process_audios_form)) -> dict[str, str | None]:
        """Expose the validated multipart prompt values without endpoint repair."""
        return {"system": form.system_prompt, "user": form.custom_prompt}

    fields = {"api_name": (None, "openai")}
    if value is not None:
        fields.update(system_prompt=(None, value), custom_prompt=(None, value))
    with TestClient(app) as client:
        response = client.post("/parse", files=fields)
    assert response.status_code == 200
    assert response.json() == {"system": value, "user": value}


@pytest.fixture
def context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client_with_single_user: tuple[TestClient, object],
) -> Iterator[SimpleNamespace]:
    """Retain real prompt storage, audio processing and analyzer assembly."""
    client, _ = client_with_single_user
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 800)
    state = SimpleNamespace(
        client=client,
        owner=1,
        calls=[],
        reads=[],
        transcriptions=[],
        transcript="Send the report on Friday.",
        wav=buffer.getvalue(),
        databases={owner: PromptsDatabase(tmp_path / f"{owner}.sqlite", "audio-prompt-test") for owner in (1, 2)},
    )

    async def current_user() -> User:
        """Select the authenticated owner for each test request."""
        return User(id=state.owner, username=f"owner-{state.owner}")

    async def get_db(request: Request, user: User) -> PromptsDatabase:
        """Record owner lookups while returning real prompt databases."""
        state.reads.append(user.id)
        return state.databases[user.id]

    def transcribe(**kwargs: Any) -> list[dict[str, Any]]:
        """Replace external speech recognition with a deterministic transcript."""
        state.transcriptions.append(kwargs)
        return [{"start_seconds": 0, "end_seconds": 1, "Text": state.transcript}]

    def adapter(**kwargs: Any) -> str:
        """Capture the real analyzer's model request without network access."""
        state.calls.append(kwargs)
        return "Report due Friday."

    monkeypatch.setitem(client.app.dependency_overrides, get_request_user, current_user)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps.get_prompts_db_for_user", get_db, raising=False)
    monkeypatch.setattr(audio, "speech_to_text", transcribe)
    monkeypatch.setattr(audio, "check_transcription_model_status", lambda _: {"available": True, "usable": True})
    monkeypatch.setattr(summary, "_summarize_via_adapter", adapter)
    yield state
    for database in state.databases.values():
        database.close_connection()


def save(
    context: SimpleNamespace,
    system: str = "Saved system {literal}",
    user: str = "Saved user {literal}",
    *,
    owner: int = 1,
) -> ServicePromptOverrideRow:
    """Store a full pair without bypassing real database serialization."""
    return context.databases[owner].save_service_prompt_override(PROMPT_ID, {"system": system, "user": user}, None)


def process(context: SimpleNamespace, *, count: int = 1, **options: str) -> dict[str, Any]:
    """Submit real WAV uploads through the authenticated route."""
    response = context.client.post(
        "/api/v1/media/process-audios",
        files=[("files", (f"source-{index}.wav", context.wav, "audio/wav")) for index in range(count)],
        data={"perform_analysis": "true", "perform_chunking": "false", "api_name": "openai", **options},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert not body["errors"], body
    return body


def test_audio_pair_is_owner_scoped(context: SimpleNamespace) -> None:
    """Neither another owner's pair nor email guidance may reach the audio model."""
    save(context)
    save(context, "Owner two system", "Owner two user", owner=2)
    context.databases[1].save_service_prompt_override("media.email.summarization", {"system": "Not audio"}, None)
    result = process(context)
    context.owner = 2
    process(context)
    assert result["results"][0]["analysis"] == "Report due Friday."
    assert [(c["system_message"], c["custom_prompt_arg"]) for c in context.calls] == [
        ("Saved system {literal}", "Saved user {literal}"),
        ("Owner two system", "Owner two user"),
    ]


@pytest.mark.parametrize("field,other", [("system_prompt", "custom_prompt_arg"), ("custom_prompt", "system_message")])
@pytest.mark.parametrize("value", ["Explicit {literal}", ""])
def test_explicit_part_wins_independently(context: SimpleNamespace, field: str, other: str, value: str) -> None:
    """A request can replace one part without discarding the saved companion part."""
    save(context)
    process(context, **{field: value})
    key = "system_message" if field == "system_prompt" else "custom_prompt_arg"
    assert context.calls[0][key] == value
    assert context.calls[0][other] == ("Saved user {literal}" if field == "system_prompt" else "Saved system {literal}")


@pytest.mark.parametrize("value", ["Explicit", ""])
def test_both_explicit_parts_bypass_owner_storage(context: SimpleNamespace, value: str) -> None:
    """Even a corrupt stored pair must not interfere with a fully explicit request."""
    context.databases[1].save_service_prompt_override(PROMPT_ID, {"wrong": "corrupt"}, None)
    process(context, system_prompt=value, custom_prompt=value)
    assert [(c["system_message"], c["custom_prompt_arg"]) for c in context.calls] == [(value, value)]
    assert context.reads == []


@pytest.mark.parametrize("options", [{"perform_analysis": "false"}, {"api_name": ""}, {"api_name": "none"}])
def test_inactive_analysis_does_not_read_prompts(context: SimpleNamespace, options: dict[str, str]) -> None:
    """Transcription-only requests cannot fail on irrelevant corrupt overrides."""
    context.databases[1].save_service_prompt_override(PROMPT_ID, {"wrong": "corrupt"}, None)
    process(context, **options)
    assert context.calls == []
    assert context.reads == []
    assert len(context.transcriptions) == 1


@pytest.mark.parametrize("legacy", ["", "anthropic"])
def test_canonical_audio_provider_takes_precedence(context: SimpleNamespace, legacy: str) -> None:
    """Canonical provider selection wins over an absent or conflicting legacy alias."""
    save(context)
    process(context, api_provider="openai", api_name=legacy)
    assert context.calls[0]["api_name"] == "openai"
    assert context.calls[0]["system_message"] == "Saved system {literal}"


def test_pair_is_frozen_across_files_and_recursive_passes(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing both saved parts mid-request must affect only the next request."""
    context.transcript = "The report describes astronomy and biology in detail. " * 400
    row = save(context)
    original = summary._summarize_via_adapter

    def edit_during_analysis(**kwargs: Any) -> str:
        """Change future settings and owner scope during the first model call."""
        if not context.calls:
            database = context.databases[1]
            try:
                database.save_service_prompt_override(
                    PROMPT_ID, {"system": "Future system", "user": "Future user"}, row.revision
                )
            finally:
                database.close_connection()
            context.owner = 2
        return original(**kwargs)

    monkeypatch.setattr(summary, "_summarize_via_adapter", edit_during_analysis)
    process(context, count=2, summarize_recursively="true")
    assert len(context.calls) > 2
    assert {(c["system_message"], c["custom_prompt_arg"]) for c in context.calls} == {
        ("Saved system {literal}", "Saved user {literal}")
    }
    assert context.reads == [1]
    context.owner = 1
    process(context)
    assert (context.calls[-1]["system_message"], context.calls[-1]["custom_prompt_arg"]) == (
        "Future system",
        "Future user",
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_lookup_closes_its_worker_connection_before_processing(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, corrupt: bool
) -> None:
    """Successful and corrupt lookups both close their actual worker connection."""
    database = context.databases[1]
    database.save_service_prompt_override(
        PROMPT_ID, {"wrong": "corrupt"} if corrupt else {"system": "S", "user": "U"}, None
    )
    reads, closes = [], []
    original_read, original_close = database.get_service_prompt_override, database.close_connection

    def read(definition_id: str) -> ServicePromptOverrideRow | None:
        """Observe the worker that opens the real lookup connection."""
        reads.append(threading.get_ident())
        return original_read(definition_id)

    def close() -> None:
        """Release the real connection and record its cleanup worker."""
        original_close()
        closes.append(threading.get_ident())

    monkeypatch.setattr(database, "get_service_prompt_override", read)
    monkeypatch.setattr(database, "close_connection", close)
    if corrupt:
        with pytest.raises(ServicePromptCorruptOverride):
            process(context)
        assert context.transcriptions == []
    else:
        process(context)
    assert len(reads) == 1
    assert closes == reads
    assert reads[0] != threading.get_ident()


def test_deployment_pair_is_shown_and_used_after_reset(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resolve actual deployment files for both Settings and runtime, not registry constants."""
    path = tmp_path / "audio.prompts.yaml"
    path.write_text("system_prompt: Deployment system\ntranscription_analysis_summary: Deployment user\n")
    monkeypatch.setattr(prompt_loader, "_prompts_dir", lambda: str(tmp_path))
    # This fixture file has no deployment approval ledger; exercise file parsing,
    # not the separate Context Integrity approval workflow.
    monkeypatch.setattr(prompt_loader, "get_global_context_integrity_resolver", lambda: None)
    row = save(context)
    context.databases[1].reset_service_prompt_override(PROMPT_ID, row.revision)
    assert dict(resolve_service_prompt(context.databases[1], PROMPT_ID).parts) == {
        "system": "Deployment system",
        "user": "Deployment user",
    }
    process(context, count=2)
    assert [(c["system_message"], c["custom_prompt_arg"]) for c in context.calls] == [
        ("Deployment system", "Deployment user")
    ] * 2


def test_missing_audio_files_keep_legacy_analyzer_fallback(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Absent audio assets must not create a new default user instruction."""
    monkeypatch.setattr(prompt_loader, "_prompts_dir", lambda: str(tmp_path))
    monkeypatch.setattr(summary, "_resolve_default_system_prompt", lambda: "Shared analyzer fallback")
    process(context)
    assert (context.calls[0]["system_message"], context.calls[0]["custom_prompt_arg"]) == (
        "Shared analyzer fallback",
        "",
    )


def test_direct_core_call_retains_legacy_empty_prompt_defaults(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The opt-in resolved marker must not change existing direct/background callers."""
    (tmp_path / "audio.prompts.yaml").write_text(
        "system_prompt: Legacy system\ntranscription_analysis_summary: Legacy user\n"
    )
    monkeypatch.setattr(prompt_loader, "_prompts_dir", lambda: str(tmp_path))
    monkeypatch.setattr(prompt_loader, "get_global_context_integrity_resolver", lambda: None)
    wav_path = tmp_path / "direct.wav"
    wav_path.write_bytes(context.wav)
    result = audio.process_audio_files(
        inputs=[str(wav_path)],
        transcription_model="base",
        perform_chunking=False,
        api_name="openai",
        custom_prompt_input="",
        system_prompt_input="",
    )
    assert result["results"][0]["analysis"] == "Report due Friday."
    assert (context.calls[0]["system_message"], context.calls[0]["custom_prompt_arg"]) == (
        "Legacy system",
        "Legacy user",
    )
    assert context.reads == []


def test_model_download_message_keeps_resolved_pair(context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing model-status analysis path must not bypass owner instructions."""
    save(context)
    monkeypatch.setattr(
        audio, "speech_to_text", lambda **_: [{"status": "model_downloading", "message": "Model is downloading."}]
    )
    process(context)
    assert context.calls
    assert {(c["system_message"], c["custom_prompt_arg"]) for c in context.calls} == {
        ("Saved system {literal}", "Saved user {literal}")
    }


def test_remote_audio_requires_numeric_owner_before_download(context, monkeypatch):
    """A non-numeric owner cannot be treated as an anonymous download."""
    from unittest.mock import Mock

    context.owner = "tenant-name"
    download = Mock(return_value=None)
    monkeypatch.setattr(audio, "download_audio_file", download)
    response = context.client.post(
        "/api/v1/media/process-audios",
        data={"urls": "https://example.org/remote.wav", "perform_analysis": "false", "perform_chunking": "false"},
    )
    download.assert_not_called()
    # The media database dependency rejects this identity before the route runs.
    assert response.status_code == 500
    assert "User identification failed" in response.text


@pytest.mark.parametrize("owner", [2, "2"])
@pytest.mark.parametrize("allowed", [False, True])
def test_remote_audio_checks_owner_quota_before_transcription(context, monkeypatch, allowed, owner):
    """Check staged payload size once and keep the existing per-input response."""
    from tldw_Server_API.app.services import storage_quota_service

    context.owner = owner
    checks = []
    conversions = []
    url = "https://example.org/remote.wav"

    def download(*, target_temp_dir, **kwargs):
        path = Path(target_temp_dir) / "remote.wav"
        path.write_bytes(context.wav)
        return str(path)

    async def check(owner, size, *, raise_on_exceed):
        checks.append((owner, size, raise_on_exceed))
        return allowed, {"current_usage_mb": 1, "new_size_mb": 1, "quota_mb": 1, "available_mb": 0}

    monkeypatch.setattr(audio, "download_audio_file", download)
    monkeypatch.setattr(audio, "convert_to_wav", lambda *args, **kwargs: conversions.append(args))
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", lambda: SimpleNamespace(check_quota=check))
    response = context.client.post(
        "/api/v1/media/process-audios",
        data={"urls": url, "perform_analysis": "false", "perform_chunking": "false"},
    )
    assert checks == [(2, len(context.wav), False)], response.text
    body = response.json()
    assert not conversions
    assert len(context.transcriptions) == int(allowed)
    assert response.status_code == (200 if allowed else 207), response.text
    assert body["results"][0]["input_ref"] == url
    if allowed:
        assert not body["errors"]
    else:
        assert body["results"][0]["status"] == "Error"
        assert "Storage quota exceeded" in body["results"][0]["error"]
        assert len(body["errors"]) == 1


@pytest.mark.asyncio
async def test_remote_audio_quota_check_runs_on_caller_event_loop(monkeypatch, tmp_path):
    """Download quota checks execute on the caller's event loop instead of an ephemeral worker loop."""
    import asyncio
    from tldw_Server_API.app.core.Ingestion_Media_Processing.audio_batch import run_audio_batch
    from tldw_Server_API.app.services import storage_quota_service

    caller_loop = asyncio.get_running_loop()
    observed_loops = []
    payload = b"ID3" + b"\x00" * 64
    url = "https://example.org/remote.mp3"

    def download(*, target_temp_dir, **kwargs):
        path = Path(target_temp_dir) / "remote.mp3"
        path.write_bytes(payload)
        return str(path)

    async def check(owner, size, *, raise_on_exceed):
        observed_loops.append((asyncio.get_running_loop(), owner, size, raise_on_exceed))
        return False, {"current_usage_mb": 1, "new_size_mb": 1, "quota_mb": 1, "available_mb": 0}

    conversions = []
    monkeypatch.setattr(audio, "download_audio_file", download)
    monkeypatch.setattr(audio, "convert_to_wav", lambda *args, **kwargs: conversions.append(args))
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", lambda: SimpleNamespace(check_quota=check))

    form_data = SimpleNamespace(
        transcription_model="whisper-1",
        transcription_language="en",
        hotwords=None,
        perform_chunking=False,
        chunk_method=None,
        chunk_size=500,
        chunk_overlap=200,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        chunk_language=None,
        diarize=False,
        vad_use=False,
        timestamp_option=True,
        perform_analysis=False,
        api_name=None,
        custom_prompt=None,
        system_prompt=None,
        summarize_recursively=False,
        use_cookies=False,
        cookies=None,
        title=None,
        author=None,
    )

    result = await run_audio_batch(
        form_data=form_data,
        all_inputs=[url],
        saved_files=[],
        file_errors_raw=[],
        temp_path_to_original_name={},
        temp_dir=str(tmp_path),
        user_id=2,
    )
    assert observed_loops == [(caller_loop, 2, len(payload), False)]
    assert not conversions
    assert result["errors_count"] == 1
    assert "Storage quota exceeded" in result["results"][0]["error"]


@pytest.mark.parametrize(
    "quota_exc_factory",
    [
        lambda owner: __import__(
            "tldw_Server_API.app.core.AuthNZ.exceptions", fromlist=["UserNotFoundError"]
        ).UserNotFoundError(f"User {owner} missing during quota check"),
        lambda _owner: __import__("sqlite3").OperationalError("database is locked"),
    ],
    ids=["user-not-found", "sqlite-locked"],
)
def test_remote_mp3_quota_gating_conversion_and_mixed_batch_db_error_isolation(
    context, monkeypatch, quota_exc_factory
):
    """#4840: non-wav .mp3 exercises convert_to_wav gating and quota DB errors stay per-item in mixed batches."""
    from tldw_Server_API.app.services import storage_quota_service

    context.owner = 2
    conversions: list[tuple] = []
    failing_url = "https://example.org/quota_db_error.mp3"

    def download(*, target_temp_dir, **kwargs):
        path = Path(target_temp_dir) / "remote.mp3"
        path.write_bytes(b"ID3" + b"\x00" * 64)
        return str(path)

    async def failing_check(owner, size, *, raise_on_exceed):
        raise quota_exc_factory(owner)

    monkeypatch.setattr(audio, "download_audio_file", download)
    monkeypatch.setattr(audio, "convert_to_wav", lambda *args, **kwargs: conversions.append(args) or args[0])
    monkeypatch.setattr(
        storage_quota_service,
        "get_storage_quota_service",
        lambda: SimpleNamespace(check_quota=failing_check),
    )

    response = context.client.post(
        "/api/v1/media/process-audios",
        data={"urls": failing_url, "perform_analysis": "false", "perform_chunking": "false"},
        files=[("files", ("local.wav", context.wav, "audio/wav"))],
    )
    assert response.status_code == 207, response.text
    body = response.json()
    by_ref = {r["input_ref"]: r for r in body["results"]}
    assert by_ref[failing_url]["status"] == "Error"
    assert not conversions
    # The uploaded file in the same mixed batch must still succeed instead of aborting the batch.
    upload_results = [r for ref, r in by_ref.items() if ref != failing_url]
    assert len(upload_results) == 1
    assert upload_results[0]["status"] == "Success"
