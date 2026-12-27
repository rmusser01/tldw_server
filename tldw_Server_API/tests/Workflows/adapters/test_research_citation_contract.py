"""Research workflow catalog and production citation hand-offs, with local provider doubles."""

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.research import bibliography

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Capture the actual prompt passed to the chat service."""
    call = AsyncMock(return_value={"choices": [{"message": {"content": "Review text"}}]})
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", call)
    return call


def _catalog_config(name: str, **fields: Any) -> dict[str, Any]:
    """Keep defaults, including an explicitly null entry type."""
    return registry.get_spec(name).config_model.model_validate(fields).model_dump()


def _papers(count: int) -> list[dict[str, Any]]:
    return [{"title": f"Work-{i:03}", "summary": "Findings", "year": 2001} for i in range(count)]


async def test_catalog_limits_review_and_reports_actual_coverage(chat: AsyncMock) -> None:
    config = _catalog_config(
        "literature_review",
        topic="{{ inputs.area }}",
        papers=_papers(20),
        max_papers=18,
        style="systematic",
        sections=["Eligibility", "Results"],
        provider="example",
        model="model-a",
    )
    result = await registry.get_adapter("literature_review")(config, {"inputs": {"area": "Orchards"}})
    request = chat.await_args.kwargs
    prompt = request["messages"][0]["content"]
    assert prompt.count("Work-") == 18
    assert "Work-017" in prompt and "Work-018" not in prompt
    assert "Orchards" in prompt and prompt.index("Eligibility") < prompt.index("Results")
    assert "systematic" in prompt.lower()
    assert (request["api_provider"], request["model"], request["llm_surface"]) == (
        "example",
        "model-a",
        "workflows.step",
    )
    assert (result["paper_count"], result["supplied_paper_count"], result["omitted_paper_count"]) == (18, 20, 2)
    assert result["truncated"] is True
    assert result["review"] == result["text"] == "Review text"


async def test_review_budget_stops_before_a_partial_paper(chat: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> None:
    papers = _papers(20)
    config = _catalog_config("literature_review", topic="Review", sections=["The evidence"])
    adapter = registry.get_adapter("literature_review")
    prior = await adapter(config, {"prev": {"papers": papers[:18]}})
    prompt = chat.await_args.kwargs["messages"][0]["content"]
    assert prior["paper_count"] == prompt.count("Work-") == 18
    monkeypatch.setattr(bibliography, "_REVIEW_PROMPT_MAX_CHARS", len(prompt))
    result = await adapter(config, {"last": {"papers": papers}})
    assert chat.await_args.kwargs["messages"][0]["content"] == prompt
    assert result["paper_count"] == 18 and result["omitted_paper_count"] == 2
    assert result["truncated"] is True
    assert "The evidence" in prompt


async def test_review_rejects_a_prompt_without_space_for_evidence(chat: AsyncMock) -> None:
    result = await registry.get_adapter("literature_review")(
        _catalog_config("literature_review", topic="t" * 100_000, papers=_papers(1)), {}
    )
    assert result["error"] == "review_prompt_too_large"
    assert result["paper_count"] == 0
    chat.assert_not_awaited()


@pytest.mark.parametrize(
    ("style", "phrase"),
    [
        ("narrative", "narrative"),
        ("scoping", "scoping"),
        ("systematic", "systematic"),
        ("brief", "concise 2-3 paragraph"),
        ("detailed", "comprehensive review"),
        ("comparative", "compare and contrast"),
    ],
)
async def test_review_styles_reach_provider(chat: AsyncMock, style: str, phrase: str) -> None:
    config = {"topic": "Biographies", "style": style, "papers": _papers(20)}
    result = await registry.get_adapter("literature_review")(config, {})
    prompt = chat.await_args.kwargs["messages"][0]["content"]
    assert phrase in prompt.lower()
    assert result["style"] == style
    assert result["paper_count"] == prompt.count("Work-") == 20
    assert result["truncated"] is False


async def test_reference_and_bibtex_catalog_match_legacy_aliases(chat: AsyncMock) -> None:
    parsed = {"authors": ["Jane Taylor"], "year": 2025, "title": "Orchards"}
    chat.return_value = {
        "choices": [{"message": {"content": '{"authors":["Jane Taylor"],"year":2025,"title":"Orchards"}'}}]
    }
    context = {"inputs": {"ref": "Taylor, J. (2025). Orchards."}}
    parse = registry.get_adapter("reference_parse")
    config = _catalog_config("reference_parse", reference="{{ inputs.ref }}", format="apa")
    result = await parse(config, context)
    assert result["parsed"] == parsed
    prompt = chat.await_args.kwargs["messages"][0]["content"]
    assert prompt.count(context["inputs"]["ref"]) == 1
    assert "apa" in prompt.lower()
    assert await parse({"citation": "{{ inputs.ref }}"}, context) == result
    generate = registry.get_adapter("bibtex_generate")
    entry = await generate(_catalog_config("bibtex_generate", source=result["parsed"], key="myref"), {})
    assert entry == await generate({"metadata": parsed, "cite_key": "myref"}, {})
    assert entry["cite_key"] == "myref" and entry["text"].startswith("@article{myref,")
    assert entry == await generate({"key": "myref"}, {"prev": result})


async def test_csl_dates_and_journal_survive_doi_and_bibtex(monkeypatch: pytest.MonkeyPatch) -> None:
    csl = {
        "title": "An Orchard",
        "author": [{"given": "Jane", "family": "Taylor"}, {"literal": "Tree Group"}],
        "container-title": "Fruit Research",
        "issued": {"date-parts": [[2024, 3, 1]]},
        "volume": "8",
        "issue": "2",
        "page": "1-3",
        "type": "article-journal",
        "DOI": "10.1234/orchard",
        "URL": "https://doi.org/10.1234/orchard",
    }
    response = httpx.Response(200, request=httpx.Request("GET", csl["URL"]), json=csl)
    fetch = AsyncMock(return_value=response)
    monkeypatch.setattr(bibliography, "is_test_mode", lambda: False)
    monkeypatch.setattr(bibliography, "_managed_afetch", fetch)
    resolved = await registry.get_adapter("doi_resolve")(_catalog_config("doi_resolve", doi=csl["URL"]), {})
    assert fetch.await_args.kwargs["url"] == csl["URL"]
    metadata = resolved["metadata"]
    assert metadata["issued"] == [2024, 3, 1] and metadata["year"] == 2024
    assert metadata["container_title"] == metadata["journal"] == "Fruit Research"
    generate = registry.get_adapter("bibtex_generate")
    entry = await generate({}, {"prev": resolved})
    assert entry == await generate(_catalog_config("bibtex_generate", source=csl), {})
    assert entry["cite_key"] == "taylor2024"
    for field in (
        "author = {Jane Taylor and Tree Group}",
        "year = {2024}",
        "journal = {Fruit Research}",
        "pages = {1-3}",
        "number = {2}",
        "doi = {10.1234/orchard}",
    ):
        assert field in entry["bibtex"]


async def test_older_resolution_and_bare_sources_need_no_duplicate_fields() -> None:
    metadata = {"title": "Proceedings", "issued": [2018], "container_title": "Journal"}
    entry = await registry.get_adapter("bibtex_generate")({"metadata": metadata}, {})
    assert "year = {2018}" in entry["bibtex"]
    assert "journal = {Journal}" in entry["bibtex"]
    assert entry["cite_key"] == "unknown2018"


async def test_maximum_review_reports_abstract_clipping_independently(chat: AsyncMock) -> None:
    papers = _papers(100)
    papers[0]["abstract"] = "x" * 500 + "unseen"
    config = _catalog_config("literature_review", topic="Fruit", papers=papers, max_papers=100)
    result = await registry.get_adapter("literature_review")(config, {})
    prompt = chat.await_args.kwargs["messages"][0]["content"]
    assert result["paper_count"] == prompt.count("Work-") == 100
    assert result["abstracts_truncated"] == 1 and "unseen" not in prompt
    assert result["omitted_paper_count"] == 0 and result["truncated"] is False


async def test_malformed_optional_csl_fields_do_not_drop_a_valid_title() -> None:
    source = {"title": "Fruit", "type": [], "issued": {"date-parts": {"year": 2024}}}
    entry = await registry.get_adapter("bibtex_generate")(_catalog_config("bibtex_generate", source=source), {})
    assert "title = {Fruit}" in entry["bibtex"]
    assert "year =" not in entry["bibtex"]
