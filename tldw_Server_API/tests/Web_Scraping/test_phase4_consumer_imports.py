from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LEGACY_MODULE = "tldw_Server_API.app.core.Web_Scraping.Article_Extractor_Lib"
FILTERS_MODULE = "tldw_Server_API.app.core.Web_Scraping.filters"
CONTENT_MODULE = "tldw_Server_API.app.core.Web_Scraping.content"
EXTRACTION_MODULE = "tldw_Server_API.app.core.Web_Scraping.extraction"
ORCHESTRATION_MODULE = "tldw_Server_API.app.core.Web_Scraping.orchestration"

CONSUMER_IMPORTS = {
    "tldw_Server_API/app/core/Collections/reading_service.py": {
        CONTENT_MODULE: {"ContentMetadataHandler", "convert_html_to_markdown"},
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Evaluations/article_extraction_benchmark.py": {
        CONTENT_MODULE: {"ContentMetadataHandler"},
        EXTRACTION_MODULE: {"extract_article_data_from_html"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/RAG/rag_service/research_agent.py": {
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Watchlists/fetchers.py": {
        CONTENT_MODULE: {"ContentMetadataHandler"},
        ORCHESTRATION_MODULE: {"scrape_article_blocking"},
        FILTERS_MODULE: {"is_content_page"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Workflows/adapters/rag/search.py": {
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/WebSearch/Web_Search.py": {
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Web_Scraping/search/workflow.py": {
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Web_Scraping/handlers.py": {
        CONTENT_MODULE: {"convert_html_to_markdown"},
        EXTRACTION_MODULE: {"extract_article_data_from_html"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/core/Web_Scraping/enhanced_web_scraping.py": {
        CONTENT_MODULE: {"convert_html_to_markdown"},
        EXTRACTION_MODULE: {"extract_article_with_pipeline"},
        ORCHESTRATION_MODULE: {"scrape_article"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/services/enhanced_web_scraping_service.py": {
        CONTENT_MODULE: {"ContentMetadataHandler"},
        FILTERS_MODULE: {"is_content_page"},
        LEGACY_MODULE: set(),
    },
    "tldw_Server_API/app/services/web_scraping_service.py": {
        ORCHESTRATION_MODULE: {"scrape_article"},
        f"{ORCHESTRATION_MODULE}.crawl": {"execute_crawl"},
        LEGACY_MODULE: set(),
    },
}


def _imported_names(path: Path) -> dict[str, set[str]]:
    imported: dict[str, set[str]] = {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.setdefault(node.module, set()).update(alias.name for alias in node.names)
    return imported


def _legacy_module_imports(path: Path) -> set[str]:
    imports: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(
                alias.name
                for alias in node.names
                if alias.name == "Article_Extractor_Lib" or alias.name.endswith(".Article_Extractor_Lib")
            )
        elif isinstance(node, ast.ImportFrom):
            imports.update(alias.name for alias in node.names if alias.name == "Article_Extractor_Lib")
    return imports


@pytest.mark.parametrize(
    "source",
    [
        f"import {LEGACY_MODULE} as legacy\n",
        ("from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy\n"),
    ],
)
def test_legacy_module_alias_imports_are_detected(tmp_path: Path, source: str) -> None:
    consumer = tmp_path / "consumer.py"
    consumer.write_text(source, encoding="utf-8")

    assert _legacy_module_imports(consumer)


def test_phase4_consumers_import_only_canonical_article_owners() -> None:
    for relative_path, expected_imports in CONSUMER_IMPORTS.items():
        consumer_path = REPO_ROOT / relative_path
        actual_imports = _imported_names(consumer_path)
        assert not _legacy_module_imports(consumer_path), relative_path
        for module, expected_names in expected_imports.items():
            actual_names = actual_imports.get(module, set())
            if module == LEGACY_MODULE:
                assert actual_names <= expected_names, relative_path
            else:
                assert expected_names <= actual_names, relative_path


@pytest.mark.parametrize("path", [path for path, imports in CONSUMER_IMPORTS.items() if FILTERS_MODULE in imports])
def test_content_page_import_scope(path: str) -> None:
    tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == FILTERS_MODULE
        and any(alias.name == "is_content_page" for alias in node.names)
    ]
    assert len(imports) == 1
    if path.endswith("/fetchers.py"):
        fetch = next(
            node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "fetch_site_top_links"
        )
        assert any(
            imports[0] in guard.body
            and any(
                isinstance(node, ast.ImportFrom) and node.module == "tldw_Server_API.app.core.http_client"
                for node in guard.body
            )
            for guard in fetch.body
            if isinstance(guard, ast.Try)
        )
    else:
        assert imports[0] in tree.body


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("reason", ["budget_exhausted", "deadline_exhausted", "queue_stopping"])
async def test_watchlist_sitemap_preserves_parent_stop_and_partial_report(monkeypatch, tmp_path, partial, reason):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced
    from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlInterrupted, CrawlReport

    url = "https://example.com/sitemap.xml"
    articles = [{"url": "https://example.com/article", "content": "Retained facts", "custom_extra": {"rank": 7}}]
    report = CrawlReport.interrupted(articles if partial else [], reason)
    calls, transports, scrapers = [], [], []
    original = enhanced.EnhancedWebScraper

    def scraper():
        value = original({})
        scrapers.append(value)
        return value

    async def execute(request, **kwargs):
        calls.append((request.base_url, kwargs["profile"]))
        return report

    async def unexpected_transport(**kwargs):
        transports.append(kwargs)
        raise AssertionError("stopped crawl must not refetch or fall back")

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("TLDW_TEST_MODE", "false")
    monkeypatch.setattr(enhanced, "EnhancedWebScraper", scraper)
    monkeypatch.setattr(enhanced, "execute_crawl", execute)
    monkeypatch.setattr(enhanced, "get_database_dir", lambda: str(tmp_path))
    monkeypatch.setattr(http_client, "afetch", unexpected_transport)
    try:
        with pytest.raises(CrawlInterrupted) as raised:
            await fetchers.fetch_site_top_links(url, top_n=3, method="sitemap")
        assert raised.value.report is report
        assert list(raised.value.report.articles) == (articles if partial else [])
        assert calls == [(url, "enhanced_sitemap")] and transports == []
    finally:
        for value in scrapers:
            await value.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("ordinary failure"), asyncio.CancelledError()])
async def test_watchlist_sitemap_keeps_ordinary_fallback_but_not_cancellation(monkeypatch, tmp_path, failure):
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced

    url = "https://example.com/sitemap.xml"
    calls = []

    async def sitemap(self, *args, **kwargs):
        calls.append(args[0])
        raise failure

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("TLDW_TEST_MODE", "false")
    monkeypatch.setattr(enhanced.EnhancedWebScraper, "scrape_sitemap", sitemap)
    monkeypatch.setattr(enhanced, "get_database_dir", lambda: str(tmp_path))
    if isinstance(failure, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await fetchers.fetch_site_top_links(url, method="sitemap")
    else:
        assert await fetchers.fetch_site_top_links(url, method="sitemap") == [url]
    assert calls == [url]
