"""Reference parsing and external enrichment must preserve order and charge only actual calls."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints.media import document_references as refs
from tldw_Server_API.app.api.v1.schemas.document_references import ReferenceEntry
from tldw_Server_API.app.api.v1.utils import cache as api_cache
from tldw_Server_API.app.core.Third_Party import Arxiv, Crossref, Semantic_Scholar


def test_partition_classifies_each_reference_once_and_keeps_duplicates():
    class Counted(str):
        comparisons = 0

        def __eq__(self, other):
            type(self).comparisons += 1
            return super().__eq__(other)

    rows = [Counted(f"Paper {i}") for i in range(5000)]
    rows.extend([rows[17], Counted("noise")])
    calls = []

    def credible(row):
        calls.append(row)
        return row.startswith("Paper")

    kept, rejected = refs._partition_reference_candidates(rows, credible)
    assert Counted.comparisons <= len(rows)
    assert calls == rows
    assert kept == rows[:-1]
    assert rejected == rows[-1:]


def test_large_bibliography_preserves_prefix_and_total():
    papers = [f"[{i}] Author, A. 2024. Published study number {i}." for i in range(5000)]
    result, total, truncated = refs._split_references_with_meta("\n".join(papers), max_references=3)
    assert total == len(papers)
    assert truncated
    assert result == papers[:3]


@pytest.mark.parametrize("valid_count", [0, 1, 3])
def test_sparse_bibliography_preserves_fallback_and_order(valid_count):
    papers = [f"Author, A. 2024. Published study number {i}." for i in range(valid_count)]
    ambiguous = "Unclassified manuscript without bibliographic identifiers."
    candidates = [ambiguous, *papers, ambiguous]
    text = "\n\n".join(candidates)
    result, total, truncated = refs._split_references_with_meta(text, max_references=None)
    expected = papers if valid_count >= 3 else candidates
    assert (result, total, truncated) == (expected, len(expected), False)


@pytest.fixture
def external_cache(monkeypatch):
    store: dict[str, str] = {}
    client = SimpleNamespace(
        get=store.get,
        setex=lambda key, _ttl, value: store.__setitem__(key, value),
    )
    monkeypatch.setattr(api_cache, "_REDIS_ENABLED", True)
    monkeypatch.setattr(api_cache, "_CACHE_CLIENT", client)
    return store


@pytest.mark.parametrize("provider", ["semantic_scholar", "crossref", "arxiv"])
@pytest.mark.parametrize("misses", [1, 3])
@pytest.mark.asyncio
async def test_enrichment_paces_only_actual_requests(monkeypatch, external_cache, provider, misses):
    entries = []
    events = []
    delay = {
        "semantic_scholar": refs.SEMANTIC_SCHOLAR_DELAY,
        "crossref": refs.CROSSREF_DELAY,
        "arxiv": refs.ARXIV_DELAY,
    }[provider]

    async def sleep(duration):
        assert duration == delay
        events.append("wait")

    def fetch(identifier, **kwargs):
        events.append(identifier)
        paper = {"title": identifier, "paperId": identifier}
        return ({"data": [paper]} if provider == "semantic_scholar" else paper), None

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(Semantic_Scholar, "search_papers_semantic_scholar", fetch)
    monkeypatch.setattr(Crossref, "get_crossref_by_doi", fetch)
    monkeypatch.setattr(Arxiv, "get_arxiv_by_id", fetch)
    for i in range(5):
        name = f"paper-{i}"
        if provider == "semantic_scholar":
            entry = ReferenceEntry(raw_text=name, title=name)
            key = refs._make_external_cache_key("semantic_scholar_search", name)
            data = {"data": [{"paperId": name, "title": name}]}
        elif provider == "crossref":
            entry = ReferenceEntry(raw_text=name, doi=name)
            key = refs._make_external_cache_key("crossref", f"doi:{name}")
            data = {"title": name}
        else:
            entry = ReferenceEntry(raw_text=name, arxiv_id=name)
            key = refs._make_external_cache_key("arxiv", f"id:{name}")
            data = {"title": name}
        if i not in [0, 2, 4][:misses]:
            refs._set_cached_external(key, data, None)
        entries.append(entry)

    enriched, performed = await getattr(refs, "_enrich_with_" + provider)(entries)
    assert events == (["paper-0"] if misses == 1 else ["paper-0", "wait", "paper-2", "wait", "paper-4"])
    assert performed
    assert [entry.title for entry in enriched] == [entry.raw_text for entry in entries]


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_error", [None, "HTTP 503"], ids=["cached-miss", "retry-error"])
async def test_mixed_scholar_fallback_paces_uncached_identifiers_only(monkeypatch, external_cache, prior_error):
    first = ReferenceEntry(raw_text="first", doi="known", arxiv_id="missing", title="Fallback title")
    second = ReferenceEntry(raw_text="second", doi="other", arxiv_id="found")
    refs._set_cached_external(refs._make_external_cache_key("semantic_scholar", "doi:known"), None, prior_error)
    refs._set_cached_external(
        refs._make_external_cache_key("semantic_scholar", "arxiv:found"),
        {"paperId": "two"},
        None,
    )
    calls = []

    def details(identifier, **options):
        calls.append(identifier)
        return None, "No match"

    def search(title, *, limit, **options):
        calls.append(title)
        return {"data": [{"title": title, "paperId": "one"}]}, None

    pause = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", pause)
    monkeypatch.setattr(Semantic_Scholar, "get_paper_details_semantic_scholar", details)
    monkeypatch.setattr(Semantic_Scholar, "search_papers_semantic_scholar", search)
    enriched, _ = await refs._enrich_with_semantic_scholar([first, second])
    # Only a definitive miss may suppress a lookup. Errors must be retried.
    expected = ["ARXIV:missing", "Fallback title", "DOI:other"]
    if prior_error:
        expected.insert(0, "DOI:known")
    assert calls == expected
    assert pause.await_count == len(expected) - 1
    assert [entry.semantic_scholar_id for entry in enriched] == ["one", "two"]


@pytest.mark.parametrize(
    ("doi", "arxiv", "external", "expected"),
    [
        ("original", None, {"DOI": "other", "ArXiv": "preprint"}, ("original", "preprint")),
        (None, "original", {"DOI": "article", "ArXiv": "other"}, ("article", "original")),
        ("one", "two", {"DOI": "other", "ArXiv": "other"}, ("one", "two")),
        (None, None, None, (None, None)),
        ("original", None, ["invalid"], ("original", None)),
        (None, None, {"DOI": "article"}, ("article", None)),
        (None, None, {"ArXiv": "preprint"}, (None, "preprint")),
    ],
)
def test_provider_only_fills_missing_identifiers(doi, arxiv, external, expected):
    entry = ReferenceEntry(raw_text="reference", doi=doi, arxiv_id=arxiv)
    paper = {"externalIds": external} if external is not None else {}
    result = refs._apply_semantic_scholar_data(entry, paper)
    assert (result.doi, result.arxiv_id) == expected


@pytest.mark.asyncio
async def test_doi_lookup_can_supply_next_provider_with_arxiv_id(monkeypatch, external_cache):
    doi = "10.1234/source"
    entry = ReferenceEntry(raw_text="reference", doi=doi)
    refs._set_cached_external(
        refs._make_external_cache_key("semantic_scholar", f"doi:{doi}"),
        {"paperId": "x", "externalIds": {"DOI": "other", "ArXiv": "2401.12345"}},
        None,
    )
    calls = []

    def get_preprint(identifier, **options):
        calls.append(identifier)
        return {"pdf_url": "https://example.org/preprint.pdf"}, None

    monkeypatch.setattr(Arxiv, "get_arxiv_by_id", get_preprint)
    enriched, _ = await refs._enrich_with_semantic_scholar([entry])
    finished, performed = await refs._enrich_with_arxiv(enriched)
    assert calls == ["2401.12345"]
    assert performed
    assert finished[0].doi == doi
    assert finished[0].open_access_pdf == "https://example.org/preprint.pdf"
