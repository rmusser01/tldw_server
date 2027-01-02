"""Exact quotes and one-hop external leads for Radar passage inspection."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit


def test_rank_local_by_distinct_question_terms_and_bound_quotes():
    from tldw_Server_API.app.core.Research.discovery.passages import local_spans

    text = "🌽 Growth in plots.\n\nGrowth under drought improved maize yield.\n\n" + "yield " * 1500
    pairs, limited = local_spans(text, "How did drought affect maize yield?")
    assert text[slice(*pairs[0])] == "Growth under drought improved maize yield."
    assert len(pairs) == 4 and limited
    assert local_spans(text, "What about wheat?") == ([], False)


@given(st.text(min_size=1, max_size=1300))
def test_unicode_offsets_reproduce_exact_excerpt(prefix):
    from tldw_Server_API.app.core.Research.discovery.passages import local_spans

    text = prefix + "\n\n🌱 Drought changed maize yield."
    spans, _ = local_spans(text, "drought")
    assert any("Drought" in text[start:end] for start, end in spans)
    assert all(0 <= start < end <= len(text) and end - start <= 480 for start, end in spans)


def envelope(**changes):
    return {
        "success": True,
        "query": "growth",
        "paperId": "314",
        "paper": {"paperId": "314", "ids": {"doi": ["10.1234/Seed"]}, "title": "Study", "abstract": "private"},
        "passages": [{"text": "Some growth", "score": 1.0}],
        **changes,
    }


@pytest.mark.asyncio
async def test_external_results_are_bounded_unverified_leads(monkeypatch):
    from tldw_Server_API.app.core.Research.discovery import passages
    from tldw_Server_API.app.core.Third_Party import firecrawl_research

    sample = {"text": "A" * 600, "score": 0.2, "url": "https://invalid.example"}
    reader = AsyncMock(return_value=envelope(passages=[None, sample, sample, {"text": "  ", "score": 1}]))
    monkeypatch.setattr(firecrawl_research, "read_paper", reader)
    result = await passages.external({"doi": "10.1234/seed"}, "growth")
    reader.assert_awaited_once_with(seed_id="doi:10.1234/seed", question="growth", limit=4)
    assert result["items"] == [{"excerpt": "A" * 480, "verified": False, "rank": 2}]
    assert result["truncated"] and result["paper_id"] == "314"
    assert "private" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"query": "other"},
        {"paperId": "unknown"},
        {"paper": {"paperId": "314", "ids": {"doi": ["10.1234/other"]}}},
        {"paper": {}},
        {"passages": [{}]},
        {"passages": "bad"},
    ],
)
async def test_mismatched_or_malformed_result_is_rejected(monkeypatch, bad):
    from tldw_Server_API.app.core.Research.discovery import passages
    from tldw_Server_API.app.core.Third_Party import firecrawl_research

    monkeypatch.setattr(firecrawl_research, "read_paper", AsyncMock(return_value=envelope(**bad)))
    with pytest.raises(firecrawl_research.FirecrawlError) as error:
        await passages.external({"doi": "10.1234/seed"}, "growth")
    assert error.value.status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize("doi", ["10.1234/Seed", "https://doi.org/10.1234/Seed", "doi:10.1234/Seed"])
async def test_matching_arxiv_does_not_override_conflicting_retained_doi(monkeypatch, doi):
    """A matching first alias alone cannot establish which paper the excerpt belongs to."""
    from tldw_Server_API.app.core.Research.discovery import passages
    from tldw_Server_API.app.core.Third_Party import firecrawl_research

    raw = envelope()
    raw["paper"]["ids"]["arxiv"] = ["2401.01234"]
    raw["paper"]["ids"]["doi"] = [doi]
    monkeypatch.setattr(firecrawl_research, "read_paper", AsyncMock(return_value=raw))
    with pytest.raises(firecrawl_research.FirecrawlError):
        await passages.external({"arxiv": "2401.01234", "doi": "10.1234/other"}, "growth")
