"""Source offsets and rendering cost for RAG highlights."""

from itertools import combinations, product
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.RAG.rag_service import quick_wins


@pytest.mark.asyncio
async def test_pipeline_highlight_metadata_preserves_source_and_result_order():
    docs = [SimpleNamespace(content=text, metadata={}) for text in ("xx BaNaNa [A].", "a ba")]
    context = SimpleNamespace(query="ANA ban ana [a]", config={}, documents=docs)
    await quick_wins.highlight_results(context)
    assert [d.metadata["highlighted"] for d in docs] == ["xx **BaNaNa** **[A]**.", "a ba"]
    assert [d.metadata["match_count"] for d in docs] == [2, 0]
    assert [d.metadata["highlighted"].replace("**", "") for d in docs] == [d.content for d in docs]


def test_case_sensitive_literal_and_adjacent_matches():
    highlighter = quick_wins.ResultHighlighter("|", case_sensitive=True)
    result = highlighter.highlight_document("CAT catcat .+", ["", "cat", "cat", ".+"])
    assert result["highlighted_text"] == "CAT |cat||cat| |.+|"
    assert result["matches"] == 3
    assert highlighter.highlight_document("cat", [""])["snippets"] == []


def test_dense_matches_slice_source_once_and_bound_snippets():
    class TracedText(str):
        sliced = 0

        def __getitem__(self, key):
            value = super().__getitem__(key)
            self.sliced += len(value)
            return value

    source = TracedText(("." * 97 + "hit") * 1000)
    highlighter = quick_wins.ResultHighlighter()
    with patch.object(highlighter, "_extract_context", wraps=highlighter._extract_context) as extract:
        result = highlighter.highlight_document(source, ["hit", "hit"], context_window=10)
    assert result["highlighted_text"] == source.replace("hit", "**hit**")
    assert result["matches"] == 1000
    assert len(result["snippets"]) == extract.call_count == 5
    assert source.sliced <= len(source) + 5 * 23


def test_rendered_ranges_cover_exactly_the_original_literal_matches():
    terms = ("a", "b", ".", "aa", "ab", "ba", "a.", "aba")
    highlighter = quick_wins.ResultHighlighter("|")
    for length in range(5):
        for chars in product("ab.", repeat=length):
            source = "".join(chars)
            for pair in combinations(terms, 2):
                result = highlighter.highlight_document(source, list(pair))
                _assert_literal_coverage(source, pair, result)


def _assert_literal_coverage(source, terms, result):
    covered = {
        i
        for start in range(len(source))
        for term in terms
        if term and source.startswith(term, start)
        for i in range(start, start + len(term))
    }
    offset = 0
    for index, segment in enumerate(result["highlighted_text"].split("|")):
        assert source[offset : offset + len(segment)] == segment
        assert all((pos in covered) == bool(index % 2) for pos in range(offset, offset + len(segment)))
        offset += len(segment)
    assert offset == len(source)
    assert result["highlighted_text"].count("|") == 2 * result["matches"]
