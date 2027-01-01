import pytest

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSValidationError
from tldw_Server_API.app.core.TTS.tts_validation import validate_tts_request

pytestmark = pytest.mark.unit
def _req(voice):
    return TTSRequest(text="hello", voice=voice, format=AudioFormat.MP3, speed=1.0)

@pytest.mark.parametrize("provider", [None, "kokoro"])
@pytest.mark.parametrize("voice", ["af_nicole+af_aoede(0.2)", "af_bella(2)+af_sky(1)", "af_bella+af_sky"])
def test_recipe_passes(provider, voice):
    validate_tts_request(_req(voice), provider=provider)

@pytest.mark.parametrize("voice", ["mix:../x", "af_bella(-1)", "af_bella;rm", "a" * 300])
def test_malformed_voices_rejected_for_kokoro(voice):
    with pytest.raises(TTSValidationError):
        validate_tts_request(_req(voice), provider="kokoro")

def test_recipe_rejected_for_other_known_provider():
    with pytest.raises(TTSValidationError):
        validate_tts_request(_req("af_bella+af_sky"), provider="openai")
