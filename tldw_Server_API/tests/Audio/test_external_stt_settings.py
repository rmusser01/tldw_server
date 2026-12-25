"""Exercise the documented named STT provider through the application settings loader."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_External_Provider as external,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_provider_adapter import SttProviderRegistry

_SECTION = """[external_providers.myapi]
base_url = https://speech.example.test/v1/audio/transcriptions
api_key = file-placeholder
model = test-model
timeout = 31.5
max_retries = 4
verify_ssl = no
response_format = verbose_json
temperature = 0.8
language = fr
prompt = 100% français
"""


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the actual config.txt cache, isolated from the process configuration."""
    path = tmp_path / "config.txt"
    path.write_text(_SECTION, encoding="utf-8")
    monkeypatch.setattr(config, "resolve_config_file", lambda: path)
    monkeypatch.setattr(config, "_CONFIG_PARSER_CACHE", None)
    monkeypatch.setattr(config, "_CONFIG_SOURCE_METADATA", {})
    monkeypatch.setattr(external, "_provider_configs", {})
    for key in (
        "BASE_URL",
        "MODEL",
        "API_KEY",
        "MAX_RETRIES",
        "TIMEOUT",
        "VERIFY_SSL",
        "RESPONSE_FORMAT",
        "TEMPERATURE",
        "PROMPT",
        "LANGUAGE",
    ):
        monkeypatch.delenv(f"EXTERNAL_TRANSCRIPTION_MYAPI_{key}", raising=False)
    return path


@pytest.mark.integration
@pytest.mark.parametrize("override", [None, "https://other.example.test"])
def test_registry_posts_per_field_settings(
    settings: Path, monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    if override:
        monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_BASE_URL", override)
    transport = AsyncMock(return_value=SimpleNamespace(status_code=200, json=lambda: {"text": "bonjour"}))
    monkeypatch.setattr(external, "afetch", transport)
    audio = settings.with_name("sample.wav")
    audio.write_bytes(b"sample")
    registry = SttProviderRegistry()
    provider, model, _ = registry.resolve_provider_for_model("external:myapi")
    result = registry.get_adapter(provider).transcribe_batch(str(audio), model=model, base_dir=audio.parent)
    assert result["text"] == "bonjour"
    transport.assert_awaited_once()
    kwargs = transport.await_args.kwargs
    assert kwargs["url"] == (override or "https://speech.example.test") + "/v1/audio/transcriptions"
    assert kwargs["headers"] == {"Authorization": "Bearer file-placeholder"}
    assert kwargs["timeout"] == 31.5
    assert kwargs["retry"].attempts == 4
    assert kwargs["verify"] is False
    assert kwargs["data"] == {
        "model": "test-model",
        "temperature": "0.8",
        "response_format": "verbose_json",
        "language": "fr",
        "prompt": "100% français",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_zero_overrides_disable_retry_and_sampling(settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for option, value in {"MAX_RETRIES": "0", "TEMPERATURE": "0", "VERIFY_SSL": "true"}.items():
        monkeypatch.setenv(f"EXTERNAL_TRANSCRIPTION_MYAPI_{option}", value)
    transport = AsyncMock(return_value=SimpleNamespace(status_code=429))
    monkeypatch.setattr(external, "afetch", transport)
    audio = settings.with_name("sample.wav")
    audio.write_bytes(b"sample")
    result = await external.transcribe_with_external_provider_async(audio, provider_name="myapi")
    assert "after 1 attempt" in result
    assert transport.await_args.kwargs["retry"].attempts == 1
    assert transport.await_args.kwargs["data"]["temperature"] == "0.0"
    assert transport.await_args.kwargs["verify"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout", "0"),
        ("timeout", "NaN"),
        ("timeout", "inf"),
        ("max_retries", "-1"),
        ("max_retries", "no-count"),
        ("temperature", "2.1"),
        ("temperature", "nan"),
        ("verify_ssl", "nonsense"),
    ],
)
def test_invalid_setting_rejected(settings: Path, field: str, value: str) -> None:
    settings.write_text(f"[external_providers.myapi]\nbase_url = https://speech.example.test\n{field} = {value}\n")
    with pytest.raises(ValueError, match=field):
        external.load_external_provider_config("myapi")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_environment_is_sanitized(settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_TIMEOUT", "secret-placeholder")
    transport = AsyncMock()
    monkeypatch.setattr(external, "afetch", transport)
    with pytest.raises(ValueError) as failure:
        external.load_external_provider_config("myapi")
    assert "secret-placeholder" not in str(failure.value)
    assert "timeout" in str(failure.value)
    result = await external.transcribe_with_external_provider_async(settings, provider_name="myapi")
    assert result == "[Error: Invalid external provider configuration]"
    transport.assert_not_awaited()


@pytest.mark.unit
def test_explicit_registration_wins_then_removal_exposes_environment(
    settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.write_text("[other]\nbase_url = https://ignored.example.test\n")
    assert external.load_external_provider_config("myapi") is None
    monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_BASE_URL", "https://env.example.test")
    monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_MAX_RETRIES", "0")
    direct = external.ExternalProviderConfig("https://registered.example.test")
    assert external.add_external_provider("myapi", direct)
    assert external.load_external_provider_config("myapi") is direct
    assert external.remove_external_provider("myapi")
    assert external.load_external_provider_config("myapi") == external.ExternalProviderConfig(
        "https://env.example.test", max_retries=0
    )


@pytest.mark.unit
def test_resolved_file_values_do_not_become_permanent_registrations(
    settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = external.load_external_provider_config("myapi")
    assert initial.api_key == "file-placeholder"
    assert "file-placeholder" not in repr(initial)
    monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_API_KEY", "different-placeholder")
    monkeypatch.setenv("EXTERNAL_TRANSCRIPTION_MYAPI_MODEL", "   ")
    current = external.load_external_provider_config("myapi")
    assert current.api_key == "different-placeholder"
    assert current.model == "test-model"
    assert initial.api_key == "file-placeholder"


@pytest.mark.unit
@pytest.mark.parametrize("options", [{"timeout": float("inf")}, {"max_retries": -1}])
def test_registration_rejects_invalid_attempts_and_timeout(settings: Path, options: dict) -> None:
    provider = external.ExternalProviderConfig("https://speech.example.test", **options)
    assert external.add_external_provider("myapi", provider) is False
    assert external.load_external_provider_config("myapi").model == "test-model"


@pytest.mark.unit
def test_config_saved_in_the_windows_encoding_still_loads(settings: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings.write_text(_SECTION, encoding="cp1252")
    monkeypatch.setattr(config.locale, "getpreferredencoding", lambda _do_setlocale=True: "cp1252")
    parser = config._load_config_parser(reload=True)
    assert parser.get("external_providers.myapi", "prompt", raw=True) == "100% français"
