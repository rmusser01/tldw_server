import json

import pytest

from tldw_Server_API.app.core.exceptions import (
    StructuredOutputNoPayloadError as CoreStructuredOutputNoPayloadError,
)
from tldw_Server_API.app.core.exceptions import (
    StructuredOutputParseError as CoreStructuredOutputParseError,
)
from tldw_Server_API.app.core.exceptions import (
    StructuredOutputSchemaError as CoreStructuredOutputSchemaError,
)
from tldw_Server_API.app.core.LLM_Calls import structured_output
from tldw_Server_API.app.core.LLM_Calls.structured_output import (
    StructuredOutputNoPayloadError,
    StructuredOutputOptions,
    StructuredOutputParseError,
    StructuredOutputSchemaError,
    extract_items,
    parse_structured_output,
)


def test_structured_output_exceptions_are_centralized():
    assert StructuredOutputParseError is CoreStructuredOutputParseError  # nosec B101
    assert StructuredOutputNoPayloadError is CoreStructuredOutputNoPayloadError  # nosec B101
    assert StructuredOutputSchemaError is CoreStructuredOutputSchemaError  # nosec B101


def test_structured_output_raises_centralized_exceptions():
    with pytest.raises(CoreStructuredOutputNoPayloadError):
        parse_structured_output(None)

    with pytest.raises(CoreStructuredOutputSchemaError):
        extract_items("not a list or object", strict=True)


def test_parse_structured_output_strips_multiple_think_blocks_leniently():
    payload = (
        "<think>internal one</think>\n"
        "<think>internal two</think>\n"
        '{"items":[{"value":"ok"}]}'
    )

    parsed = parse_structured_output(
        payload,
        options=StructuredOutputOptions(parse_mode="lenient", strip_think_tags=True),
    )

    assert parsed == {"items": [{"value": "ok"}]}  # nosec B101


def test_parse_structured_output_accepts_fenced_json_without_regex_parser():
    payload = "```json\n{\"items\":[{\"value\":\"ok\"}]}\n```"

    parsed = parse_structured_output(
        payload,
        options=StructuredOutputOptions(parse_mode="lenient", strip_think_tags=True),
    )

    assert parsed == {"items": [{"value": "ok"}]}  # nosec B101


@pytest.mark.parametrize("draft", ['{"draft":1}', '```json\n{"draft":1}\n```'])
def test_only_visible_answers_are_recovered(draft: str) -> None:
    hidden = f"İ <THINK>{draft}</THINK> <think>{draft}</think>"
    with pytest.raises(StructuredOutputNoPayloadError):
        parse_structured_output(hidden)
    assert parse_structured_output(hidden + ' result {"final":2}') == {"final": 2}  # nosec B101


def test_visible_fences_win_over_prose_and_later_fences() -> None:
    payload = "<think>```[0]```</think> [1] ```json\n[2]\n``` ```[3]```"
    assert parse_structured_output(payload) == [2]  # nosec B101


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "answer {}."])
def test_think_text_in_json_strings_is_data(wrapper: str) -> None:
    value = {"message": 'say "hi" <think>literal</think> [}]'}
    payload = "<think>[0]</think>" + wrapper.format(json.dumps(value))
    assert parse_structured_output(payload) == value  # nosec B101


@pytest.mark.parametrize(
    "options", [StructuredOutputOptions(parse_mode="strict"), StructuredOutputOptions(strip_think_tags=False)]
)
def test_explicit_modes_keep_original_fences(options: StructuredOutputOptions) -> None:
    assert parse_structured_output("<think>```[0]```</think> [1]", options=options) == [0]  # nosec B101


@pytest.mark.parametrize("payload", ["[1]", "```json\n[1]\n```"])
def test_valid_candidates_skip_fragment_scan(payload: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("a higher-priority candidate already succeeded")

    monkeypatch.setattr(structured_output, "_extract_balanced_json_fragments", unexpected)
    assert parse_structured_output(payload) == [1]  # nosec B101


def test_fragment_budget_counts_completed_containers_in_opening_order() -> None:
    payload = 'truncated [ {bad: {"nested":"} ["}} [3]'
    with pytest.raises(StructuredOutputNoPayloadError):
        parse_structured_output(payload, options=StructuredOutputOptions(max_fragments=1))
    assert parse_structured_output(payload, options=StructuredOutputOptions(max_fragments=2)) == {
        "nested": "} ["
    }  # nosec B101


@pytest.mark.parametrize("size", [128, 512, 2048])
def test_truncated_output_scanned_in_linear_work(size: int) -> None:
    class CountedText(str):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

        def __iter__(self):
            for char in super().__iter__():
                self.reads += 1
                yield char

    text = CountedText("[" * size + "{}")
    found = structured_output._extract_balanced_json_fragments(text, max_fragments=2)
    assert list(found) == ["{}"]  # nosec B101
    assert 0 < text.reads <= 3 * len(text)  # nosec B101


def test_deep_unfinished_json_still_recovers_completed_child() -> None:
    payload = "[" * 5000 + '{"done": true}'
    assert parse_structured_output(payload) == {"done": True}  # nosec B101


def test_nested_think_and_quoted_closing_tag_do_not_expose_draft() -> None:
    payload = '<think>{"text":"</think>"} <think>inner</think> ```[0]```</think> [1]'
    assert parse_structured_output(payload) == [1]  # nosec B101


def test_intact_json_with_fence_and_tags_keeps_literal_text() -> None:
    value = {"text": "<think>```[0]```</think>"}
    assert parse_structured_output(json.dumps(value)) == value  # nosec B101


@pytest.mark.parametrize("prose", ['size 5"', 'write " for inches'])
@pytest.mark.parametrize("draft", ["[0]", "```[0]```"])
def test_unpaired_prose_quote_cannot_hide_the_end_of_reasoning(prose: str, draft: str) -> None:
    """The first quote in the final object starts a JSON key, not a string in the draft."""
    answer = {"final": "keep <think>literal</think>"}
    payload = f"<think>{draft} {prose}</think>{json.dumps(answer)}"
    assert parse_structured_output(payload) == answer  # nosec B101


def test_quoted_closing_tag_in_reasoning_prose_keeps_draft_hidden() -> None:
    """A balanced quotation in the reasoning must not cut the reasoning short."""
    payload = '<think>The tag "</think>" means stop. Draft [0]</think>[1]'
    assert parse_structured_output(payload) == [1]  # nosec B101


@pytest.mark.parametrize("draft", ["[0]", "```json\n[0]\n```"])
@pytest.mark.parametrize(
    "phrase",
    ["literal </think> token", "Use </THINK> to end.", 'say "stop" with </think>', "return [1] after </think>"],
)
def test_quoted_phrases_cannot_end_reasoning(phrase: str, draft: str) -> None:
    """A tag inside an example sentence cannot make a draft visible."""
    hidden = f'<think>The phrase {json.dumps(phrase)} means stop. Draft {draft}</think>'
    assert parse_structured_output(hidden + "[1]") == [1]  # nosec B101
    with pytest.raises(StructuredOutputNoPayloadError):
        parse_structured_output(hidden)
