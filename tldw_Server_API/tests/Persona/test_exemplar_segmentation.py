"""Transcript candidates keep their original boundaries under a bounded scan."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Persona import exemplar_ingestion as ingestion

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("separator", ["\n", " "], ids=["multiline", "single-line"])
def test_one_candidate_does_not_normalize_the_tail(monkeypatch: pytest.MonkeyPatch, separator: str) -> None:
    lines = [f"Speaker: Here is a qualifying segment number {i:04d}." for i in range(1000)]
    original = ingestion._normalize_text
    seen = []

    def record(value: object) -> str:
        if value:
            seen.append(value)
        return original(value)

    monkeypatch.setattr(ingestion, "_normalize_text", record)
    rows = ingestion.build_transcript_exemplar_candidates(transcript=separator.join(lines), max_candidates=1)
    assert [row["content"] for row in rows] == [lines[0].removeprefix("Speaker: ")]  # nosec B101
    assert len(seen) <= 4  # nosec B101
    assert not any("0002" in value for value in seen)  # nosec B101


def test_single_usable_line_splits_sentences_and_filters_duplicates() -> None:
    first = "Here is my first complete sentence."
    last = "Here is another qualifying sentence!"
    rows = ingestion.build_transcript_exemplar_candidates(
        transcript=f"\r\n Host: {first}\tHi!  {first.upper()} {last}\n   ",
        max_candidates=3,
    )
    assert [(row["content"], row["priority"]) for row in rows] == [(first, 3), (last, 2)]  # nosec B101


@pytest.mark.parametrize(
    "separator", ["\r\n", "\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
)
def test_short_second_speaker_line_still_selects_multiline_mode(separator: str) -> None:
    first = "Here is my first complete sentence. Here is the rest."
    rows = ingestion.build_transcript_exemplar_candidates(
        transcript=f"Host: {first}{separator}Guest: yes",
        max_candidates=1,
    )
    assert [row["content"] for row in rows] == [first]  # nosec B101


@given(st.lists(st.integers(min_value=0, max_value=15), min_size=2, max_size=40), st.integers(1, 12))
def test_only_unique_qualifying_segments_consume_priority(numbers: list[int], limit: int) -> None:
    segments = [f"Here is qualifying segment number {n}." if n else "short" for n in numbers]
    transcript = "\n".join(f"Host: {segment}" for segment in segments)
    rows = ingestion.build_transcript_exemplar_candidates(transcript=transcript, max_candidates=limit)
    count = min(limit, 10)
    expected = list(dict.fromkeys(segment for segment in segments if len(segment) >= 24))[:count]
    assert [row["content"] for row in rows] == expected  # nosec B101
    assert [row["priority"] for row in rows] == list(range(count, count - len(expected), -1))  # nosec B101
