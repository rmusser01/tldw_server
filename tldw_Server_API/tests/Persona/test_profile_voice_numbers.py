"""Profile writes reject ambiguous turn detection settings while old rows remain readable."""

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints.persona import _persona_profile_to_response
from tldw_Server_API.app.api.v1.schemas.persona import PersonaProfileCreate, PersonaProfileUpdate
from tldw_Server_API.tests.Persona import test_persona_profiles_api as profiles

persona_db = profiles.persona_db


@pytest.mark.parametrize("schema", [PersonaProfileCreate, PersonaProfileUpdate])
@pytest.mark.parametrize("field", ["vad_threshold", "min_silence_ms", "turn_stop_secs", "min_utterance_secs"])
@pytest.mark.parametrize("value", ["NaN", "-Infinity", float("inf"), True, "text", "", "  ", {}])
def test_profile_rejects_invalid_voice_numbers(schema, field, value):
    with pytest.raises(ValidationError) as error:
        schema.model_validate({"name": "Test", "voice_defaults": {field: value}})
    assert error.value.errors()[0]["loc"] == ("voice_defaults", field)


@pytest.mark.parametrize("value", [51.9, 49.9, "50.000000000000001", "10000.01"])
def test_fractional_silence_is_rejected_before_clamping(value):
    with pytest.raises(ValidationError):
        PersonaProfileCreate(name="Test", voice_defaults={"min_silence_ms": value})


def test_valid_numeric_strings_and_defaults():
    profile = PersonaProfileCreate(
        name="Test", voice_defaults={"min_silence_ms": "120", "turn_stop_secs": "0.5", "vad_threshold": "1.5"}
    )
    assert profile.voice_defaults.min_silence_ms == 120
    assert profile.voice_defaults.turn_stop_secs == 0.5
    assert profile.voice_defaults.vad_threshold == 1.0
    assert profile.voice_defaults.min_utterance_secs is None


def test_legacy_voice_defaults_keep_independent_valid_settings():
    raw = {"tts_voice": "saved", "vad_threshold": "NaN", "min_silence_ms": 52.1, "turn_stop_secs": 2.5}
    response = _persona_profile_to_response({"id": "legacy", "name": "Legacy", "voice_defaults": raw})
    assert response.voice_defaults.vad_threshold is None
    assert response.voice_defaults.min_silence_ms is None
    assert response.voice_defaults.turn_stop_secs == 2.5
    assert response.voice_defaults.tts_voice == "saved"
    assert raw["vad_threshold"] == "NaN"


def test_voice_write_errors_do_not_replace_saved_values(persona_db):
    with profiles._client_for_user(1, persona_db) as client:
        path = "/api/v1/persona/profiles"
        bad = {"name": "Bad", "voice_defaults": {"vad_threshold": "NaN"}}
        assert client.post(path, json=bad).status_code == 422
        created = client.post(path, json={"name": "Good", "voice_defaults": {"min_silence_ms": 150}})
        assert created.status_code == 201, created.text
        profile = f"{path}/{created.json()['id']}"
        invalid = client.patch(profile, json={"voice_defaults": {"min_silence_ms": 51.9}})
        assert invalid.status_code == 422
        assert client.get(profile).json()["voice_defaults"]["min_silence_ms"] == 150
