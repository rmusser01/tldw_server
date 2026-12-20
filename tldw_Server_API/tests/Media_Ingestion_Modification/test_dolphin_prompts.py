"""Count inference calls and verify structured Dolphin output per page."""

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import dolphin_ocr as dolphin

pytestmark = pytest.mark.unit


@pytest.fixture
def calls(monkeypatch):
    for key in ("DOLPHIN_PROMPT", "DOLPHIN_JSON_PROMPT", "DOLPHIN_DISABLE_JSON", "DOLPHIN_PROMPT_PRESET"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DOLPHIN_MODE", "remote")
    monkeypatch.setenv("DOLPHIN_URL", "http://ocr.invalid")
    seen = []

    def infer(image, prompt):
        seen.append((image, prompt))
        return "unparsed" if image == b"plain" else '{"text":"page text"}'

    monkeypatch.setattr(dolphin, "_run_prompt", infer)
    return seen


@pytest.mark.parametrize("prompt", [None, "custom JSON"])
def test_matching_passes_infer_once_per_page(calls, prompt, monkeypatch):
    if prompt:
        monkeypatch.setenv("DOLPHIN_PROMPT", prompt)
        monkeypatch.setenv("DOLPHIN_JSON_PROMPT", prompt)
    backend = dolphin.DolphinOCRBackend()
    for page in (b"one", b"two"):
        result = backend.ocr_image_structured(page, output_format="json")
        assert result.format == "json" and result.text == "page text"
        assert result.raw == {"text": "page text"}
        assert not result.warnings
    expected = prompt or dolphin._PROMPT_PRESETS["json"]
    assert calls == [(b"one", expected), (b"two", expected)]


def test_unparseable_shared_response_retains_warning_and_original_text(calls):
    result = dolphin.DolphinOCRBackend().ocr_image_structured(b"plain", output_format="json")
    assert len(calls) == 1
    assert result.format == "markdown" and result.text == "unparsed"
    assert result.raw == {"raw_json": "unparsed"}
    assert "could not be parsed" in result.warnings[0]


@pytest.mark.parametrize("secondary", ["structured", ""])
def test_distinct_or_disabled_secondary_prompt(calls, secondary, monkeypatch):
    monkeypatch.setenv("DOLPHIN_PROMPT", "main")
    monkeypatch.setenv("DOLPHIN_JSON_PROMPT", secondary)
    result = dolphin.DolphinOCRBackend().ocr_image_structured(b"one", output_format="json")
    if secondary:
        assert calls == [(b"one", "main"), (b"one", "structured")]
        assert result.format == "json"
        assert result.raw == {"text": "page text"}
    else:
        assert calls == [(b"one", "main")]
        assert result.raw is None and result.warnings
        assert result.format == "markdown"
