"""Bounded parsing contracts for TSV, JSON arrays, envelopes, and JSON Lines."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Flashcards.text_import import iter_import_lines, normalize_json_card, parse_json_import


@given(st.text(max_size=300))
def test_import_line_boundaries_match_splitlines(text):
    assert list(iter_import_lines(text)) == text.splitlines()


@given(st.lists(st.dictionaries(st.text(max_size=8), st.text(max_size=16), max_size=3), max_size=12),
       st.integers(min_value=1, max_value=8))
def test_import_array_prefix_matches_standard_json(rows, cap):
    for document in (rows, {"metadata": {"items": 1}, "items": rows, "other": "[,]"}):
        for jsonl_hint in (True, False):
            result, truncated = parse_json_import(json.dumps(document, indent=2), cap, jsonl=jsonl_hint)
            assert result == rows[:cap]
            assert truncated is (len(rows) > cap)


@pytest.mark.parametrize("text", [
    '[{}, {}, {}, unread]',
    '{"metadata":"items", "items":[{}, {}, {}, unread]}',
    '{}\n\n{}\n{}\nunread',
])
def test_overflow_does_not_decode_records_past_the_limit(text):
    assert parse_json_import(text, 2) == ([{}, {}], True)


@pytest.mark.parametrize("text", [
    '[{},]', '{"items":[],}', '{"items":[]} ignored', '{} {}', '[{}', '{"items":1}', '{}',
])
def test_invalid_document_within_the_limit_is_a_client_error(text):
    with pytest.raises(ValueError):
        parse_json_import(text, 2)


def test_single_row_jsonl_and_regular_envelope_preserve_literal_text():
    row = {"front": "a}\u2028{", "back": '["items"]'}
    assert parse_json_import(json.dumps(row), 1, jsonl=True) == ([row], False)
    assert parse_json_import(json.dumps({"items": [row]}, ensure_ascii=False), 1) == ([row], False)


def test_implicit_default_deck_uses_the_same_field_budget_as_an_explicit_name():
    with pytest.raises(ValueError, match="Field too long: Deck"):
        normalize_json_card({"front": "a"}, 6)
    assert normalize_json_card({"front": "a"}, 7)[0] == "Default"


def test_jsonl_items_metadata_in_first_card_does_not_truncate_its_batch():
    first = {"front": "one", "items": [1, 2, 3]}
    second = {"front": "two"}
    text = json.dumps(first) + "\r\n\r\n" + json.dumps(second)
    assert parse_json_import(text, 2) == ([first, second], False)


def test_jsonl_preserves_literal_unicode_line_separator_inside_a_card():
    rows = [{"front": "a\u2028b"}, {"front": "two"}]
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    assert parse_json_import(text, 2) == (rows, False)
