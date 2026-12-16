"""Regressions for terminal overlap and sentence-trimmed windows."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import Chunker
from tldw_Server_API.app.core.Chunking.strategies.ebook_chapters import EbookChapterChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.json_xml import JSONChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.paragraphs import ParagraphChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.propositions import PropositionChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.rolling_summarize import RollingSummarizeStrategy
from tldw_Server_API.app.core.Chunking.strategies.sentences import SentenceChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.tokens import FallbackTokenizer, TokenChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.words import WordChunkingStrategy

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a", ["a"]),
        ("a a a", ["a a a"]),
        ("a b c d", ["a b c", "c d"]),
        ("a b c d e", ["a b c", "c d e"]),
    ],
)
def test_lazy_word_windows_stop_after_covering_the_source(source: str, expected: list[str]) -> None:
    """Keep short inputs and partial tails, even when the last word repeats."""
    strategy = WordChunkingStrategy()
    assert list(strategy.chunk_generator(source, max_size=3, overlap=1)) == expected
    assert strategy.chunk(source, max_size=3, overlap=1) == expected


@pytest.mark.parametrize("overlap", [0, 1, 3, 4])
@pytest.mark.parametrize("minimum", [0, 4])
def test_trimmed_word_chunks_reconstruct_the_source(overlap: int, minimum: int) -> None:
    source = "The quick brown rhinoceros. A tiny bird flew past it. More words here."
    options = {
        "method": "words",
        "max_size": 5,
        "overlap": overlap,
        "preserve_sentences": True,
        "min_chunk_size": minimum,
    }
    chunker = Chunker()
    rows = chunker.chunk_text_with_metadata(source, **options)
    assert rows[0].text == "The quick brown rhinoceros."
    assert [row.text for row in rows] == chunker.chunk_text(source, **options)
    assert list(chunker.chunk_text_generator(source, **options)) == [row.text for row in rows]
    recovered = []
    previous_end = 0
    for index, row in enumerate(rows):
        meta = row.metadata
        assert row.text == source[meta.start_char : meta.end_char]
        assert meta.end_char > previous_end
        shared = len(source[meta.start_char : previous_end].split())
        assert meta.overlap_with_previous == shared <= overlap
        if index:
            assert rows[index - 1].metadata.overlap_with_next == shared
        recovered.extend(row.text.split()[shared:])
        previous_end = meta.end_char
    assert recovered == source.split()
    assert rows[-1].metadata.overlap_with_next == 0


@given(total=st.integers(1, 60), width=st.integers(1, 16), requested=st.integers(0, 15))
def test_each_word_window_adds_new_source_units(total: int, width: int, requested: int) -> None:
    words = [f"term-{i}." if i % 3 == 0 else f"w{i}" for i in range(total)]
    overlap = min(requested, width - 1)
    chunks = WordChunkingStrategy().chunk(" ".join(words), width, overlap, preserve_sentences=True)
    end = 0
    for chunk in chunks:
        units = chunk.split()
        start = words.index(units[0])
        assert 0 <= end - start <= overlap
        assert end < start + len(units) <= start + width
        end = start + len(units)
        assert words[start:end] == units
    assert end == total


@pytest.mark.parametrize("count", [2, 4, 5])
@pytest.mark.parametrize("kind", ["words", "paragraphs", "sentences", "propositions", "ebook", "tokens"])
def test_windows_stop_on_first_complete_coverage(kind: str, count: int) -> None:
    strategy = {
        "words": WordChunkingStrategy,
        "paragraphs": ParagraphChunkingStrategy,
        "sentences": SentenceChunkingStrategy,
        "propositions": PropositionChunkingStrategy,
        "ebook": EbookChapterChunkingStrategy,
        "tokens": TokenChunkingStrategy,
    }[kind]()
    if kind == "tokens":
        strategy._tokenizer = FallbackTokenizer()
        strategy._tokenizer.tokens_per_word["fallback"] = 1
    if kind in {"sentences", "propositions"}:
        source = " ".join(f"Example number {i} is meaningful." for i in range(count))
    else:
        sep = "\n\n" if kind == "paragraphs" else " "
        source = sep.join(f"word{i}" for i in range(count))
    rows = strategy.chunk_with_metadata(source, 4, 3)
    assert len(rows) == len(strategy.chunk(source, 4, 3)) == max(1, count - 3)
    ends = [row.metadata.end_char for row in rows]
    assert ends == sorted(set(ends))
    assert ends[-1] == len(source)
    assert rows[-1].metadata.overlap_with_next == 0


@pytest.mark.parametrize("kind,separator", [("words", " "), ("paragraphs", "\n\n")])
@pytest.mark.parametrize("count", [2, 4, 5])
def test_incremental_windows_consume_only_new_units(tmp_path: Path, kind: str, separator: str, count: int) -> None:
    source = separator.join(f"word{i}" for i in range(count))
    path = tmp_path / "source.txt"
    path.write_text(source)
    chunks = list(Chunker().chunk_file_stream(path, method=kind, max_size=4, overlap=3, buffer_size=1))
    assert len(chunks) == max(1, count - 3)
    assert chunks[-1].endswith(f"word{count - 1}")


@pytest.mark.parametrize("data", [[1, 2, 3, 4], {"a": 1, "b": 2, "c": 3, "d": 4}, {"data": [1, 2, 3, 4]}])
def test_json_windows_stop_after_final_member(data: object) -> None:
    source = json.dumps(data)
    strategy = JSONChunkingStrategy()
    rows = strategy.chunk_with_metadata(source, 3, 2)
    assert len(rows) == len(strategy.chunk(source, 3, 2)) == 2
    assert rows[-1].metadata.overlap_with_next == 0


@pytest.mark.parametrize("method", ["chunk", "chunk_with_metadata"])
def test_rolling_summarize_avoids_repeating_a_completed_segment(method: str) -> None:
    summarize = Mock(return_value="Verified summary")
    strategy = RollingSummarizeStrategy(llm_call_func=summarize)
    source = "First sentence here. Second sentence here. Third sentence here."
    results = getattr(strategy, method)(source, 3, 2)
    assert len(results) == summarize.call_count == 1


def test_trailing_special_token_does_not_create_an_overlap_only_chunk() -> None:
    """A final token with no source width cannot extend previous content."""
    source = "abcdef"
    offsets = [(i, i + 1) for i in range(len(source))] + [(0, 0)]
    tokenizer = Mock(return_value={"input_ids": list(range(len(offsets))), "offset_mapping": offsets})
    strategy = TokenChunkingStrategy()
    strategy._tokenizer = Mock(tokenizer=tokenizer)
    rows = strategy.chunk_with_metadata(source, 4, 2, add_special_tokens=True)
    assert [row.text for row in rows] == ["abcd", "cdef"]
    assert rows[-1].metadata.overlap_with_next == 0
    assert rows[0].metadata.overlap_with_next == rows[1].metadata.overlap_with_previous == 2
