"""Occurrence limits and escaping across persisted and standalone chat dictionaries."""

from typing import Any

import pytest

from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryEntry, process_dictionary_entries
from tldw_Server_API.app.core.Chat.chat_dictionary import ChatDictionary, process_user_input
from tldw_Server_API.tests.Chat.unit.test_chat_dictionary_endpoints import (
    chacha_db,  # noqa: F401 -- pytest discovers the imported fixture by name.
    dictionary_processor,  # noqa: F401 -- pytest discovers the imported fixture by name.
    process_dictionaries,
)


def _process(text: str, *entries: ChatDictionaryEntry) -> tuple[str, dict[str, Any]]:
    """Use the normal iterative service loop with no token limit."""
    return process_dictionary_entries(
        text, list(entries), max_iterations=5, token_budget=None, count_tokens=lambda value: len(value.split())
    )


@pytest.mark.unit
@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.parametrize("key", ["word", "/word/"])
def test_per_input_cap_counts_occurrences_in_both_engines(key: str, limit: int) -> None:
    text = "word word word word word"
    expected = " ".join(["new"] * limit + ["word"] * (5 - limit))
    service = ChatDictionaryEntry(key, "new", max_replacements=limit)
    standalone = ChatDictionary(key, "new", max_replacements=limit)
    for _ in range(2):
        output, stats = _process(text, service)
        assert (output, stats["replacements"]) == (expected, limit)  # nosec B101
        assert process_user_input(text, [standalone]) == expected  # nosec B101
    assert service.trigger_count == 2 * limit  # nosec B101
    assert service.max_replacements == standalone.max_replacements == limit  # nosec B101


@pytest.mark.unit
def test_zero_and_default_limits_follow_the_selected_engine() -> None:
    text = "word word word"
    assert _process(text, ChatDictionaryEntry("word", "new"))[0] == "new new new"  # nosec B101
    assert process_user_input(text, [ChatDictionary("word", "new", max_replacements=0)]) == text  # nosec B101
    assert process_user_input(text, [ChatDictionary("word", "new")]) == "new word word"  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("content", [r"C:\Users\Ada\new", r"\1 and \g<2>", r"\t\n\\"])
def test_literal_replacements_bypass_backslash_expansion(content: str) -> None:
    sensitive = ChatDictionaryEntry("word", content, case_sensitive=True)
    insensitive = ChatDictionaryEntry("word", content, case_sensitive=False)
    assert _process("word WORD", sensitive)[0] == f"{content} WORD"  # nosec B101
    assert _process("word WORD", insensitive)[0] == f"{content} {content}"  # nosec B101
    standalone = ChatDictionary("word", content, max_replacements=2)
    assert process_user_input("word WORD sword", [standalone]) == f"{content} {content} sword"  # nosec B101


@pytest.mark.unit
def test_capture_and_template_rendering_still_obey_occurrence_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_DICT_TEMPLATES_ENABLED", "1")
    text = "item-a item-b item-c"
    service = ChatDictionaryEntry(r"/item-(\w)/", r"got-\1", max_replacements=2)
    assert _process(text, service)[0] == "got-a got-b item-c"  # nosec B101
    regex = ChatDictionary(r"/item-(\w)/", r"got-\{{ match.group(1)|upper }}", max_replacements=2)
    assert process_user_input(text, [regex]) == r"got-\A got-\B item-c"  # nosec B101
    literal = ChatDictionary("tag", r"C:\{{ matched_text|upper }}\new", max_replacements=1)
    assert process_user_input("tag TAG", [literal]) == r"C:\TAG\new TAG"  # nosec B101


@pytest.mark.unit
def test_later_rules_can_feed_remaining_occurrences_to_an_earlier_rule() -> None:
    finish = ChatDictionaryEntry("step", "done", max_replacements=2)
    begin = ChatDictionaryEntry("make", "step", max_replacements=2)
    output, stats = _process("step make make", finish, begin)
    assert (output, stats["replacements"]) == ("done done step", 4)  # nosec B101
    assert (finish.trigger_count, begin.trigger_count) == (2, 2)  # nosec B101


@pytest.mark.unit
def test_standalone_group_winner_and_cascade_keep_distinct_limits() -> None:
    entries = [
        ChatDictionary("a", "b", max_replacements=2),
        ChatDictionary("b", "c", group="choice", max_replacements=2),
        ChatDictionary("longer", "out", group="choice", max_replacements=1),
        ChatDictionary("b", "done", max_replacements=2),
    ]
    assert process_user_input("a a b a longer longer", entries) == "done done b a out longer"  # nosec B101


@pytest.mark.unit
def test_self_reintroducing_rule_consumes_only_its_remaining_count() -> None:
    entry = ChatDictionary("cat", "cat cat", max_replacements=2)
    assert process_user_input("cat", [entry]) == "cat cat cat"  # nosec B101


@pytest.mark.unit
def test_repeated_reference_to_the_same_rule_shares_its_allowance() -> None:
    service = ChatDictionaryEntry("one", "two", max_replacements=1)
    renderer = ChatDictionary("one", "two", max_replacements=1)
    assert _process("one one", service, service)[0] == "two one"  # nosec B101
    assert process_user_input("one one", [renderer, renderer]) == "two one"  # nosec B101


@pytest.mark.integration
def test_persisted_occurrences_match_http_stats_and_usage(
    dictionary_processor: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
) -> None:
    """The route, usage counter and activity record agree on accepted occurrences."""
    service, client = dictionary_processor
    dictionary_id = service.create_dictionary("Occurrence limits")
    entry = service.add_entry(dictionary_id, "key", r"C:\Users\Ada", max_replacements=2, case_sensitive=False)
    result = process_dictionaries(client, text="KEY key KEY key key", dictionary_id=dictionary_id)
    assert result["processed_text"] == r"C:\Users\Ada C:\Users\Ada KEY key key"  # nosec B101
    assert (result["replacements"], result["entries_used"]) == (2, [entry])  # nosec B101
    assert service.get_entry(entry)["usage_count"] == 2  # nosec B101
    activity, total = service.list_transform_activity(dictionary_id)
    assert total == 1 and activity[0]["replacements"] == 2  # nosec B101


@pytest.mark.integration
def test_json_import_without_a_limit_replaces_every_occurrence(
    dictionary_processor: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
) -> None:
    """A JSON entry that omits max_replacements is unlimited, as entries created through the API are."""
    service, _client = dictionary_processor
    dictionary_id = service.import_from_json(
        {"name": "Imported without limits", "entries": [{"pattern": "brb", "replacement": "be right back"}]}
    )
    assert service.process_text("brb brb brb", dictionary_id=dictionary_id) == (  # nosec B101
        "be right back be right back be right back"
    )
