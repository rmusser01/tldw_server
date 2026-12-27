"""Caller-supplied length bounds for automatic Notes titles."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Writing.note_title import generate_note_title_heuristic


@given(st.integers(min_value=1, max_value=1000), st.sampled_from(["界", "x", "🗒"]))
def test_unbroken_titles_fit_exactly(limit: int, letter: str) -> None:
    assert generate_note_title_heuristic(letter * (limit + 2), max_len=limit) == letter * limit


@pytest.mark.parametrize(("limit", "expected"), [(3, "One"), (6, "One"), (7, "One two")])
def test_keep_complete_words(limit: int, expected: str) -> None:
    assert generate_note_title_heuristic("One two three", max_len=limit) == expected


def test_timestamp_fallback_obeys_short_caps() -> None:
    assert generate_note_title_heuristic("", max_len=1) == "N"
    assert generate_note_title_heuristic("   ").startswith("Note from ")
