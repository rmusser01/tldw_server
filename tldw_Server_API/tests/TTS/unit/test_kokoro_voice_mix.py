import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.kokoro_voice_mix import (
    KOKORO_ENGLISH_VOICES,
    MixTerm,
    blend_styles,
    describe_kokoro_voice,
    format_recipe,
    is_recipe,
    normalize_voice_mix_config,
    parse_recipe,
)
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError

pytestmark = pytest.mark.unit
KNOWN = {"af_bella", "af_sky", "af_nicole", "af_aoede", "bm_lewis", "am_onyx"}

def test_parse_recipe_defaults_missing_weight_to_one():
    assert parse_recipe("af_nicole+af_aoede(0.2)", KNOWN) == [
        MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)]

def test_parse_recipe_accepts_legacy_integer_weights():
    assert parse_recipe("af_bella(2)+af_sky(1)", KNOWN)[0] == MixTerm("af_bella", 2.0)

@pytest.mark.parametrize("bad", [
    "", "af_bella+", "af_bella(0)", "af_bella(-1)", "af_bella(nan)", "af_bella(inf)",
    "af_bella+af_bella", "af_bella(2", "af_nope",
    "af_bella+af_sky+af_nicole+af_aoede+bm_lewis+am_onyx",  # 6 terms
])
def test_parse_recipe_rejects(bad):
    with pytest.raises(TTSInvalidInputError):
        parse_recipe(bad, KNOWN)

def test_parse_recipe_unknown_voice_is_named():
    with pytest.raises(TTSInvalidInputError, match="af_nope"):
        parse_recipe("af_bella+af_nope", KNOWN)

def test_format_recipe_omits_unit_weight():
    assert format_recipe([MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)]) == "af_nicole+af_aoede(0.2)"

def test_blend_styles_is_weighted_mean():
    styles = {"af_bella": np.full((510, 1, 256), 1.0, np.float32),
              "af_sky": np.full((510, 1, 256), 4.0, np.float32)}
    out = blend_styles(parse_recipe("af_bella(2)+af_sky(1)", styles), styles.__getitem__)
    assert out.shape == (510, 1, 256) and np.allclose(out, 2.0)

def test_blend_styles_survives_huge_weights():
    styles = {"af_bella": np.full((2, 1, 4), 1.0, np.float64), "af_sky": np.full((2, 1, 4), 4.0, np.float64)}
    terms = [MixTerm("af_bella", 1e308), MixTerm("af_sky", 1e308)]
    out = blend_styles(terms * 3, styles.__getitem__)
    assert np.isfinite(out).all() and np.allclose(out, 2.5)


def test_is_recipe():
    assert not is_recipe("af_bella") and is_recipe("af_bella+af_sky") and is_recipe("af_bella(2)")

def test_describe_kokoro_voice_and_english_list():
    assert describe_kokoro_voice("bf_lily") == {
        "name": "Lily", "gender": "female", "language": "en-gb", "description": "British female voice"}
    assert len(KOKORO_ENGLISH_VOICES) == 28 and "am_santa" in KOKORO_ENGLISH_VOICES


@pytest.mark.parametrize("weight", [0.00001, 0.123456789, 5e-324, 100.0])
def test_saved_weight_round_trip(weight: float) -> None:
    """The recipe must preserve both tiny and high-precision saved weights."""
    voices = [{"id": "af_bella", "weight": weight}, {"id": "af_sky", "weight": 1}]
    normalized = normalize_voice_mix_config({"voices": voices})
    terms = [MixTerm(item["id"], item["weight"]) for item in normalized["voices"]]
    assert parse_recipe(format_recipe(terms)) == [MixTerm("af_bella", weight), MixTerm("af_sky", 1)]


@pytest.mark.parametrize("field", ["speed", "weight"])
def test_oversized_integer_is_validation_error(field: str) -> None:
    """A JSON integer outside float range must not escape preset validation."""
    voice = {"id": "af_bella"}
    config = {"voices": [voice]}
    target = voice if field == "weight" else config
    target[field] = 10**400
    with pytest.raises(ValueError, match="finite number"):
        normalize_voice_mix_config(config)
