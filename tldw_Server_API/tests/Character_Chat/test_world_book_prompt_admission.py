"""Prompt admission across the history window, matcher index, and token budgets."""

import tracemalloc

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Character_Chat.world_book_manager import (
    WorldBookEntry,
    process_loaded_world_book_context,
)
from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import build_recent_world_book_scan_text


def test_full_recent_message_skips_older_conversions():
    class EarlierContent:
        def __str__(self):
            pytest.fail("The recent suffix was already available")

    messages = [
        {"role": "user", "content": EarlierContent()},
        {"role": "assistant", "content": [EarlierContent(), "last reply"]},
    ]
    assert build_recent_world_book_scan_text(messages, window_chars=5) == "reply"


def test_multipart_scan_allocates_only_the_suffix():
    part = {"text": "x" * 4096}
    messages = [{"role": "user", "content": [part] * 2048}]
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        assert build_recent_world_book_scan_text(messages, window_chars=23) == "x" * 23
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak - before < 256 * 1024


def test_scan_preserves_string_payloads_and_coerces_non_strings():
    class StoredText(str):
        def __str__(self):
            return "display label"

    history = [{"role": "user", "content": 42}, {"role": "assistant", "content": StoredText("body")}]
    assert build_recent_world_book_scan_text(history, window_chars=6) == "2 body"


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["user", "Assistant", "tool"]),
            st.lists(st.text(alphabet="a ß界🌻", max_size=12), max_size=5),
        ),
        max_size=12,
    ),
    st.integers(-1, 50),
)
def test_history_scan_equals_join_then_slice(turns, limit):
    messages = []
    eligible = []
    for role, parts in turns:
        messages.append({"role": role, "content": [{"text": part} for part in parts]})
        joined = " ".join(part for part in parts if part)
        if role.lower() != "tool" and joined:
            eligible.append(joined)
    original = " ".join(eligible)
    assert build_recent_world_book_scan_text(messages, window_chars=limit) == (
        original[-limit:] if limit > 0 else original
    )


def _entry(key, word, content, *, book=1, priority=1, appendable=False, regex=False):
    return WorldBookEntry(
        entry_id=key,
        world_book_id=book,
        keywords=[word],
        content=content,
        priority=priority,
        regex_match=regex,
        metadata={"appendable": appendable},
    )


@pytest.mark.parametrize("needle,source", [("s", "ſ"), ("i", "ı"), ("i", "İ"), ("k", "K"), ("ς", "Σ")])
def test_index_agrees_with_matcher_on_unicode_and_retains_priority(needle, source, monkeypatch):
    text = f"{source} red fox"
    candidates = [
        _entry(1, needle, "a", priority=4),
        _entry(2, "red fox", "b", priority=4),
        _entry(3, "fox", "c", priority=1),
        _entry(4, "red", "d", priority=2, regex=True),
    ]
    reference = [e for e in sorted(candidates, key=lambda e: -e.priority) if e.matches(text)]
    extras = [_entry(100 + i, f"nonmatching{i}", "other") for i in range(500)]
    checked = []
    original = WorldBookEntry.get_first_match_info

    def track(entry, *args, **kwargs):
        checked.append(entry.entry_id)
        return original(entry, *args, **kwargs)

    monkeypatch.setattr(WorldBookEntry, "get_first_match_info", track)
    result, _ = process_loaded_world_book_context(
        text,
        [{"id": 1}],
        {1: [*extras, *candidates]},
        count_tokens=len,
        scan_depth=1,
        token_budget=1,
    )
    assert result["entry_ids"] == [reference[0].entry_id]
    assert len(checked) <= len(candidates)


def test_book_and_request_budgets_measure_rendered_blocks_and_report_skips():
    entries = [
        _entry(1, "key", "a" * 50, priority=10),
        _entry(2, "key", "b" * 50, priority=9),
        _entry(3, "key", "c" * 50, book=2, priority=8),
    ]
    books = [{"id": 1, "token_budget": 50}, {"id": 2, "token_budget": 50}]  # nosec B105 - numeric token limit
    rows = {1: entries[:2], 2: entries[2:]}
    for cap, accepted, skipped in [(500, [1, 3], [2]), (101, [1], [2, 3])]:
        result, _ = process_loaded_world_book_context(
            "key",
            books,
            rows,
            token_budget=cap,
            count_tokens=len,
            include_diagnostics=True,
        )
        assert result["entry_ids"] == accepted
        assert result["tokens_used"] == len(result["processed_context"])
        assert result["skipped_entry_ids"] == skipped


def test_recursive_appendable_insert_uses_final_rendered_order():
    entries = [
        _entry(1, "key", "go", priority=2, appendable=True),
        _entry(2, "go", "X", priority=4, appendable=True),
        _entry(3, "go", "Z", priority=3),
    ]
    result, _ = process_loaded_world_book_context(
        "key",
        [{"id": 1, "token_budget": 4}],  # nosec B105 - numeric token limit
        {1: entries},
        count_tokens=len,
        recursive_scanning=True,
        include_diagnostics=True,
        token_budget=100,
    )
    assert result["entry_ids"] == [2, 1]
    assert result["processed_context"] == "Xgo"
    assert result["tokens_used"] == 3
    assert result["skipped_entry_ids"] == [3]


@pytest.mark.parametrize("length,expected", [(490, False), (488, True)])
def test_live_and_frozen_chat_measure_the_system_message(monkeypatch, length, expected):
    import json
    from unittest.mock import Mock

    from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        FrozenWorldBookPlan,
        build_frozen_world_book_prompt_context,
        build_world_book_prompt_context,
    )
    from tldw_Server_API.app.core.Utils import tokenizer

    # Whitespace trimmed from the content is not sent to the provider.
    entry = _entry(1, "key", " " + "x" * length + " ")
    book = {"id": 1, "token_budget": 500, "entries": [entry.to_api_dict()]}  # nosec B105 - numeric token limit
    monkeypatch.setattr(WorldBookService, "_init_tables", lambda self: None)
    db = Mock()
    db.execute_query.return_value.fetchall.return_value = []
    service = WorldBookService(db)
    monkeypatch.setattr(service, "get_character_world_books", lambda *args, **kwargs: [book])
    service._entry_cache[1] = [entry]
    monkeypatch.setattr(service, "count_tokens", len)
    monkeypatch.setattr(tokenizer, "count_tokens", len)
    history = [{"role": "user", "content": "key"}]
    plan = FrozenWorldBookPlan(json.dumps([book]).encode())
    contexts = [
        build_world_book_prompt_context(history, world_book_service=service, character_id=1),
        build_frozen_world_book_prompt_context(history, plan),
    ]
    for context in contexts:
        assert bool(context.system_message) == expected
        assert context.diagnostics["tokens_used"] == len(context.text)
