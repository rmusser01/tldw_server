"""Compatibility of native character formats and indexed book diagnostics."""

import json

import pytest

from tldw_Server_API.app.core.Character_Chat.modules.character_io import import_character_card_from_json_string
from tldw_Server_API.app.core.Character_Chat.modules.character_validation import (
    parse_v1_card,
    validate_character_book,
    validate_v2_card,
)

pytestmark = pytest.mark.unit


def read_card(payload: dict) -> tuple[dict | None, list[str]]:
    return import_character_card_from_json_string(json.dumps(payload), include_validation_errors=True)


@pytest.mark.parametrize(
    "source,prefix,description,personality,scenario,greeting,example",
    [
        ({"context": "forest", "greeting": "Hi"}, "TextGen-", "forest", "forest", "forest", "Hi", ""),
        (
            {"context": "forest", "greeting": "Hi", "example_dialogue": None},
            "TextGen-",
            "forest",
            "forest",
            "forest",
            "Hi",
            "",
        ),
        (
            {"context": "forest", "greeting": "Hi", "example_dialogue": "Hello"},
            "TextGen-",
            "forest",
            "forest",
            "forest",
            "Hi",
            "Hello",
        ),
        ({"instruction": "Guide"}, "Alpaca-", "Guide", "Guide", "Guide", "Guide", ""),
        ({"instruction": "Guide", "input": None}, "Alpaca-", "Guide", "Guide", "Guide", "Guide", ""),
        (
            {"instruction": "Guide", "input": None, "output": "Answer"},
            "Alpaca-",
            "Guide",
            "Guide",
            "Guide",
            "Answer",
            "Answer",
        ),
        ({"input": "Trail"}, "Alpaca-", "", "Trail", "", "", "Trail"),
        ({"instruction": "Guide", "mes_example": "Keep"}, "Alpaca-", "Guide", "Guide", "Guide", "Guide", "Keep"),
    ],
)
def test_native_card_defaults_are_stable(source, prefix, description, personality, scenario, greeting, example):
    result, errors = read_card(source)
    assert not errors
    assert result["name"].startswith(prefix)
    assert result["name"] == read_card(source)[0]["name"]
    assert result["description"] == description
    assert result["personality"] == personality
    assert result["scenario"] == scenario
    assert result["first_message"] == greeting
    assert result["message_example"] == example


def test_incomplete_v1_still_requires_its_example():
    card = {"name": "Guide", "description": "", "personality": "", "scenario": "", "first_mes": "Hi"}
    with pytest.raises(ValueError, match="Missing required field in V1 card: mes_example"):
        parse_v1_card(card)
    assert read_card(card) == (None, ["Missing required field in V1 card: mes_example"])


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "gpt-4o", "input": [{"role": "user", "content": "hi"}]},
        {"id": "resp_1", "model": "gpt-4o", "input": "Hello", "output": [{"type": "message", "content": "Hi"}]},
        {"instruction": "Summarize", "input": [{"role": "user", "content": "hi"}]},
        {"input": {"a": 1}},
        {"context": ["forest"], "greeting": "Hi"},
        {"context": "forest", "greeting": "Hi", "example_dialogue": ["a", "b"]},
    ],
)
def test_non_text_identifying_fields_are_still_rejected(payload):
    result, errors = read_card(payload)
    assert result is None and errors


def test_book_validation_reports_both_bad_ids_and_a_real_duplicate():
    book = {
        "entries": [
            {"keys": ["x"], "content": "val", "enabled": True, "insertion_order": i, "id": value}
            for i, value in enumerate(([], {}, True, 1, 7, 7))
        ]
    }
    card = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": "Guide",
            "description": "",
            "personality": "",
            "scenario": "",
            "first_mes": "Hi",
            "mes_example": "",
            "character_book": book,
        },
    }
    for valid, messages in (validate_character_book(book), validate_v2_card(card), read_card(card)):
        assert not valid
        for index in (0, 1, 2):
            assert any(f"(index {index}): Field 'id' must be of type" in msg for msg in messages)
        assert not any("Duplicate entry ID '1'" in msg for msg in messages)
        assert sum("Duplicate entry ID '7'" in msg for msg in messages) == 1
