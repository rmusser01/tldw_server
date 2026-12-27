"""Golden contracts for OCR response decoding without models or network calls."""

from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import (
    chatllm_ocr,
    dolphin_ocr,
    hunyuan_ocr,
    llamacpp_ocr,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("backend", [chatllm_ocr, llamacpp_ocr])
@pytest.mark.parametrize(
    ("choices", "text"),
    [
        ([], ""),
        (None, ""),
        (["first", "ignore"], "first"),
        ([{"message": "direct"}], "direct"),
        ([{"message": {"content": "  literal\n"}}], "  literal\n"),
        (
            [
                {
                    "message": {
                        "content": [
                            " alpha ",
                            {"type": "image_url", "url": "unused"},
                            {"type": "text", "text": "beta"},
                            "",
                            {"type": "text", "text": 7},
                            None,
                        ]
                    }
                }
            ],
            " alpha \nbeta\n7",
        ),
    ],
)
def test_openai_message_content(backend, choices, text):
    assert backend._extract_message_content({"choices": choices}) == text


@pytest.mark.parametrize("backend", [chatllm_ocr, llamacpp_ocr])
@pytest.mark.parametrize(
    ("payload", "text"),
    [
        ({"text": "  ", "markdown": "other"}, "  "),
        ({"text": "", "markdown": "# header", "content": "other"}, "# header"),
        ({"output": " x "}, " x "),
        ({"blocks": [{"text": " first "}, "omit", {}, {"text": "  "}, {"text": 2}]}, "first\n2"),
        ([" a ", "", " ", 3], "a\n3"),
        (" literal ", " literal "),
        (False, ""),
    ],
)
def test_cli_json_text_extraction(backend, payload, text):
    assert backend._extract_text_from_json(payload) == text


@pytest.mark.parametrize(
    ("raw", "cli", "embedded"),
    [
        (' \n{\n "text": " x "\n}\t', {"text": " x "}, {"text": " x "}),
        ("[1, 2]", [1, 2], [1, 2]),
        ('{"old": 1}\nlog\n{"new": 2}\nfinished', {"new": 2}, None),
        ('prefix {"text":"page"} suffix', None, {"text": "page"}),
        ('```json\n{\n"text":"page"\n}\n```', None, {"text": "page"}),
        ('before ["x","y"] after', None, ["x", "y"]),
        ('before [{"text":"item"}] after', None, {"text": "item"}),
        ("log\nfalse\n", False, None),
        ('malformed { "x": }', None, None),
        (" \n\t", None, None),
    ],
)
def test_json_strategies_have_distinct_recovery_rules(raw, cli, embedded):
    for backend in (chatllm_ocr, llamacpp_ocr):
        assert backend._parse_cli_json(raw) == cli
    for backend in (dolphin_ocr, hunyuan_ocr):
        assert backend._try_parse_json(raw) == embedded


def test_hunyuan_keeps_embedded_blocks_tables_prompt_and_raw(monkeypatch):
    monkeypatch.setenv("HUNYUAN_MODE", "vllm")
    monkeypatch.setenv("HUNYUAN_VLLM_URL", "http://localhost:1")
    monkeypatch.delenv("HUNYUAN_PROMPT", raising=False)
    monkeypatch.delenv("HUNYUAN_PROMPT_PRESET", raising=False)
    payload = {
        "blocks": [{"text": " first ", "bbox": [1, 2, 3, 4], "type": "line"}, "second"],
        "tables": ["<table/>", {"format": "markdown", "content": "|A|"}],
    }
    prompts = []

    def respond(image, prompt):
        prompts.append(prompt)
        return "prefix " + json.dumps(payload) + " suffix"

    monkeypatch.setattr(hunyuan_ocr, "_ocr_via_vllm", respond)
    result = hunyuan_ocr.HunyuanOCRBackend().ocr_image_structured(b"x", output_format="json")
    assert prompts == [hunyuan_ocr._PROMPT_PRESETS["json"]]
    assert (result.format, result.text, result.raw, result.warnings) == ("json", " first \nsecond", payload, [])
    assert [(b.text, b.bbox, b.block_type) for b in result.blocks] == [
        (" first ", [1, 2, 3, 4], "line"),
        ("second", None, None),
    ]
    assert [(table.format, table.content) for table in result.tables] == [("html", "<table/>"), ("markdown", "|A|")]


def test_hunyuan_env_preset_sets_the_unparsed_fallback(monkeypatch):
    monkeypatch.setenv("HUNYUAN_MODE", "vllm")
    monkeypatch.setenv("HUNYUAN_VLLM_URL", "http://localhost:1")
    monkeypatch.delenv("HUNYUAN_PROMPT", raising=False)
    monkeypatch.setenv("HUNYUAN_PROMPT_PRESET", "table")
    monkeypatch.setattr(hunyuan_ocr, "_ocr_via_vllm", lambda image, prompt: "| A |")
    result = hunyuan_ocr.HunyuanOCRBackend().ocr_image_structured(b"x", output_format="json")
    assert (result.format, result.meta["prompt_preset"]) == ("markdown", "table")
    assert result.warnings == ["JSON output requested but could not be parsed; returning markdown."]


@pytest.mark.parametrize(
    ("requested", "preset", "actual", "warns"),
    [
        ("json", None, "text", True),
        ("json", "table", "markdown", True),
        (None, "json", "text", True),
        ("markdown", "json", "markdown", True),
        (None, "doc", "markdown", False),
        ("markdown", None, "markdown", False),
        ("text", None, "text", False),
    ],
)
def test_hunyuan_fallback_preserves_unparsed_output(requested, preset, actual, warns):
    raw = "  plain output {broken}\n"
    meta = {"backend": "hunyuan", "output_format": requested}
    result = hunyuan_ocr._build_result_from_output(raw, requested, preset, meta)
    assert (result.format, result.text, result.raw, result.meta) == (actual, raw, raw, meta)
    if warns:
        [warning] = result.warnings
        assert "JSON" in warning and "could not be parsed" in warning and actual in warning
    else:
        assert not result.warnings


def test_dolphin_retains_distinct_markdown_and_unparsed_json(monkeypatch):
    monkeypatch.setenv("DOLPHIN_MODE", "remote")
    monkeypatch.setenv("DOLPHIN_URL", "http://localhost:1")
    monkeypatch.setenv("DOLPHIN_PROMPT", "primary")
    monkeypatch.setenv("DOLPHIN_JSON_PROMPT", "structured")
    monkeypatch.delenv("DOLPHIN_DISABLE_JSON", raising=False)
    replies = {"primary": "# heading", "structured": " {invalid} "}
    monkeypatch.setattr(dolphin_ocr, "_run_prompt", lambda image, prompt: replies[prompt])
    result = dolphin_ocr.DolphinOCRBackend().ocr_image_structured(b"x", output_format="json")
    assert (result.format, result.text) == ("markdown", "# heading")
    assert result.raw == {"raw_json": replies["structured"]}
    assert result.warnings == ["JSON output requested but could not be parsed; returning markdown."]
