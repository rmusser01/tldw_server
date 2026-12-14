"""Literal examples must survive article extraction across transport boundaries."""

from dataclasses import replace
from html import escape
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping, extraction, handlers
from tldw_Server_API.app.core.Web_Scraping.content import ContentMetadataHandler, convert_html_to_markdown
from tldw_Server_API.app.core.Web_Scraping.orchestration import article
from tldw_Server_API.app.core.Web_Scraping.runtime import FetchResponse
from tldw_Server_API.tests.Web_Scraping.test_phase4_article_orchestration import URL, _harness

pytestmark = pytest.mark.unit
PROSE = "A short example uses <strong>words</strong> to emphasize the middle of a sentence."
HTML = f"<html><body><article><p>{escape(PROSE)}</p></article></body></html>"


@pytest.mark.parametrize("backend", ["httpx", "playwright"])
@pytest.mark.parametrize("use_handler", [True, False])
async def test_article_transports_preserve_literal_markup(backend: str, use_handler: bool) -> None:
    harness = _harness(
        backend=backend,
        fetch_outcomes=[FetchResponse(URL, 200, {}, HTML, "httpx")],
        browser_outcomes=[HTML],
    )
    deps = replace(
        harness.dependencies,
        extract=extraction.extract_article_with_pipeline,
        convert_content=convert_html_to_markdown,
        resolve_handler=handlers.resolve_handler if use_handler else harness.dependencies.resolve_handler,
    )
    result = await article._run_article(URL, None, False, dependencies=deps)
    assert bool(harness.browser.calls) == (backend == "playwright")  # nosec B101
    assert PROSE in result["content"]  # nosec B101


async def test_legacy_browser_preserves_extracted_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(legacy._LegacyGuardedBrowserSession, "acquire", AsyncMock(return_value=HTML))
    result = await legacy.scrape_article_async(None, URL, allow_llm_extraction=False)
    assert PROSE in result["content"]  # nosec B101


def test_enhanced_markdown_preserves_extracted_text() -> None:
    scraper = enhanced_web_scraping.EnhancedWebScraper.__new__(enhanced_web_scraping.EnhancedWebScraper)
    result = scraper._extract_from_html_with_pipeline(HTML, URL, postprocess_markdown=True, allow_llm_extraction=False)
    assert PROSE in result["content"]  # nosec B101


@pytest.mark.parametrize("content_type", [None, "text/plain", "text/markdown", "text/html; charset=utf-8"])
def test_only_explicit_html_is_converted(monkeypatch: pytest.MonkeyPatch, content_type: str | None) -> None:
    raw = content_type == "text/html; charset=utf-8"
    body = f"<article>{escape(PROSE)}</article>" if raw else f"**Example** {PROSE}"
    data = {"extraction_successful": True, "content": body}
    if content_type:
        data["content_type"] = content_type
    monkeypatch.setattr(extraction, "extract_article_data_from_html", lambda *_args, **_kwargs: data)
    result = handlers.handle_generic_html(HTML, URL)
    assert result["content"] == (PROSE if raw else body)  # nosec B101
    assert result.get("content_type") == ("text/plain" if raw else content_type)  # nosec B101


def test_metadata_and_article_text_remain_byte_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ContentMetadataHandler.format_content_with_metadata(
        URL, PROSE, additional_metadata={"author": "Editor <contact>"}
    )
    data = {"extraction_successful": True, "content": original}
    monkeypatch.setattr(extraction, "extract_article_data_from_html", lambda *_args, **_kwargs: data)
    assert handlers.handle_generic_html(HTML, URL)["content"] == original  # nosec B101
