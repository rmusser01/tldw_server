"""Batch 6 Stage 5+7 performance tests (TASK-13518).

Stage 5: contextual chunking fan-out with bounded thread concurrency
(order-preserving, per-chunk fallback semantics unchanged).

Stage 7: sitemap scrapes with bounded thread concurrency (URL order
preserved) and cluster extraction strategy building a single DOM per
article with Counter-based tag scoring identical to per-keyword counts.
"""

import random
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as ael
from tldw_Server_API.app.core.Web_Scraping.extraction.strategies import (
    cluster as cluster_strategy,
)

SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"


def _sitemap_xml(urls) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<urlset xmlns="{SITEMAP_NS}">',
    ]
    for url in urls:
        parts.append(f"<url><loc>{url}</loc></url>")
    parts.append("</urlset>")
    return "".join(parts)


class _InFlightTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def enter(self):
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)

    def exit(self):
        with self._lock:
            self.in_flight -= 1


class TestContextualChunkingConcurrency:
    """Stage 5: situate_context fan-out is bounded, ordered, and fast."""

    @pytest.fixture
    def mock_config(self, tmp_path):
        return {
            "USER_DB_BASE_DIR": str(tmp_path / "b6_db"),
            "embedding_config": {
                "default_model_id": "test-model",
                "enable_contextual_chunking": False,
                "contextual_llm_model": "gpt-3.5-turbo",
                "models": {
                    "test-model": {"provider": "openai", "dimension": 1536},
                },
            },
            "chroma_client_settings": {
                "anonymized_telemetry": False,
                "allow_reset": True,
            },
        }

    @pytest.fixture
    def manager(self, mock_config):
        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chromadb'):
            mgr = ChromaDBManager(user_id="b6_user", user_embedding_config=mock_config)
        try:
            yield mgr
        finally:
            mgr.close()

    def _run_contextual(self, mgr, chunks, side_effect):
        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chunk_for_embedding') as mock_chunk, \
                patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embeddings_batch') as mock_embed:
            mock_chunk.return_value = chunks
            mock_embed.return_value = [[0.1] * 1536] * len(chunks)
            collection = MagicMock()
            collection.count.return_value = 0
            collection.metadata = {}
            mgr.get_or_create_collection = MagicMock(return_value=collection)
            with patch.object(mgr, 'situate_context', side_effect=side_effect):
                mgr.process_and_store_content(
                    content="b6 test content " * 50,
                    media_id=7,
                    file_name="b6.txt",
                    create_contextualized=True,
                )
            return mock_embed.call_args[1]['texts']

    @staticmethod
    def _distinct_chunk_texts(count):
        # Distinct token soup per chunk so ingest-time near-duplicate dedup
        # never interferes with index alignment.
        return [
            f"chunk-{i} " + " ".join(f"tok{i}_{j}" for j in range(8))
            for i in range(count)
        ]

    def test_order_preserved_bounded_and_fast(self, manager):
        chunk_texts = self._distinct_chunk_texts(24)
        chunks = [
            {"text": chunk_texts[i], "metadata": {"start_char": i * 20, "end_char": i * 20 + 18}}
            for i in range(24)
        ]
        tracker = _InFlightTracker()
        rng = random.Random(20261011)
        durations = []
        durations_lock = threading.Lock()

        def fake_situate(provider, model, doc, chunk, temp=None, **kwargs):
            duration = rng.uniform(0.010, 0.050)
            with durations_lock:
                durations.append(duration)
            tracker.enter()
            time.sleep(duration)
            tracker.exit()
            return f"summary::{chunk}"

        start = time.monotonic()
        texts = self._run_contextual(manager, chunks, fake_situate)
        elapsed = time.monotonic() - start

        # All 24 results present, reassembled in original chunk order.
        assert len(texts) == 24
        for i, text in enumerate(texts):
            assert text.endswith(f"Contextual Summary: summary::{chunk_texts[i]}")

        # Concurrency capped at the default of 8 workers.
        assert tracker.max_in_flight <= 8

        # Wall time well below half the sequential cost.
        sequential = sum(durations)
        assert sequential > 0
        assert elapsed < sequential / 2

    def test_per_chunk_failure_fallback_matches_sequential(self, manager, monkeypatch):
        chunk_texts = self._distinct_chunk_texts(6)
        chunks = [{"text": chunk_texts[i], "metadata": {}} for i in range(6)]

        def fake_situate(provider, model, doc, chunk, temp=None, **kwargs):
            if chunk == chunk_texts[3]:
                raise RuntimeError("LLM exploded")
            return f"ok-{chunk}"

        concurrent_texts = self._run_contextual(manager, chunks, fake_situate)

        monkeypatch.setenv("EMBEDDINGS_CONTEXTUAL_CONCURRENCY", "1")
        sequential_texts = self._run_contextual(manager, chunks, fake_situate)

        # Failing chunk keeps the pre-change fallback content: empty summary.
        assert concurrent_texts == sequential_texts
        assert concurrent_texts[3] == (
            "Doc: b6.txt | Section: Unknown | Summary: \n\n"
            f"{chunk_texts[3]}\n\nContextual Summary: "
        )
        assert concurrent_texts[0].endswith(f"Contextual Summary: ok-{chunk_texts[0]}")

    def test_env_cap_respected(self, manager, monkeypatch):
        monkeypatch.setenv("EMBEDDINGS_CONTEXTUAL_CONCURRENCY", "2")
        tracker = _InFlightTracker()

        def fake_situate(provider, model, doc, chunk, temp=None, **kwargs):
            tracker.enter()
            time.sleep(0.02)
            tracker.exit()
            return f"s-{chunk}"

        jobs = [(f"doc-{i}", f"c-{i}", None) for i in range(6)]
        with patch.object(manager, 'situate_context', side_effect=fake_situate):
            summaries = manager._situate_contexts_concurrently("openai", "gpt-test", jobs)

        assert summaries == [f"s-c-{i}" for i in range(6)]
        assert tracker.max_in_flight <= 2

    def test_contextual_concurrency_clamped_to_max(self, monkeypatch):
        from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import (
            _resolve_contextual_concurrency,
        )

        monkeypatch.setenv("EMBEDDINGS_CONTEXTUAL_CONCURRENCY", "999")
        assert _resolve_contextual_concurrency() == 64
        monkeypatch.setenv("EMBEDDINGS_CONTEXTUAL_CONCURRENCY", "1")
        assert _resolve_contextual_concurrency() == 1


class TestSitemapBoundedConcurrency:
    """Stage 7: the filtered-sitemap scrape runs with bounded thread concurrency.

    ``scrape_from_sitemap`` itself now runs through the crawl pipeline, which
    owns its own concurrency.
    """

    @staticmethod
    def _install_fake_scrape(monkeypatch, per_url_delay, tracker):
        def fake_scrape(url, *args, **kwargs):
            tracker.enter()
            time.sleep(per_url_delay)
            tracker.exit()
            return {"url": url, "title": f"T-{url}"}

        monkeypatch.setattr(ael, "scrape_article_blocking", fake_scrape)

    def test_scrape_from_filtered_sitemap_ordered_and_bounded(self, tmp_path, monkeypatch):
        urls = [f"https://example.com/post/{i}" for i in range(10)]
        tracker = _InFlightTracker()
        self._install_fake_scrape(monkeypatch, 0.04, tracker)

        sitemap_file = tmp_path / "sitemap.xml"
        sitemap_file.write_text(_sitemap_xml(urls), encoding="utf-8")

        start = time.monotonic()
        results = ael.scrape_from_filtered_sitemap(str(sitemap_file), lambda u: True)
        elapsed = time.monotonic() - start

        assert [r["url"] for r in results] == urls
        # 10 URLs at 40ms with concurrency 4 -> ~120ms; bound generously.
        assert elapsed < 0.35
        assert tracker.max_in_flight <= 4

    def test_scrape_from_filtered_sitemap_respects_the_env_cap(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SCRAPER_SITEMAP_CONCURRENCY", "2")
        urls = [f"https://example.com/post/{i}" for i in range(6)]
        tracker = _InFlightTracker()
        self._install_fake_scrape(monkeypatch, 0.03, tracker)

        sitemap_file = tmp_path / "sitemap.xml"
        sitemap_file.write_text(_sitemap_xml(urls), encoding="utf-8")

        results = ael.scrape_from_filtered_sitemap(str(sitemap_file), lambda u: True)

        assert [r["url"] for r in results] == urls
        assert tracker.max_in_flight <= 2

    def test_scrape_from_filtered_sitemap_applies_the_filter_and_skips_failures(self, tmp_path, monkeypatch):
        """Only URLs passing the filter are scraped; a failed URL is dropped, order kept."""
        urls = [f"https://example.com/post/{i}" for i in range(5)]

        def fake_scrape(url, *args, **kwargs):
            if url.endswith("/3"):
                raise RuntimeError("simulated scrape failure")
            return {"url": url, "title": f"T-{url}"}

        monkeypatch.setattr(ael, "scrape_article_blocking", fake_scrape)
        sitemap_file = tmp_path / "sitemap.xml"
        sitemap_file.write_text(_sitemap_xml(urls), encoding="utf-8")

        results = ael.scrape_from_filtered_sitemap(str(sitemap_file), lambda u: not u.endswith("/0"))

        assert [r["url"] for r in results] == [urls[1], urls[2], urls[4]]

    def test_sitemap_concurrency_clamped_and_error_logs_url(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SCRAPER_SITEMAP_CONCURRENCY", "999")
        assert ael._sitemap_worker_count() == 64

        monkeypatch.setenv("SCRAPER_SITEMAP_CONCURRENCY", "2")
        urls = ["https://example.com/ok", "https://example.com/failing-item"]
        logged: list[str] = []

        def fake_scrape(url, *args, **kwargs):
            if url.endswith("/failing-item"):
                raise RuntimeError("boom")
            return {"url": url, "title": "ok"}

        monkeypatch.setattr(ael, "scrape_article_blocking", fake_scrape)
        monkeypatch.setattr(ael.logging, "error", lambda msg, *a, **k: logged.append(str(msg)))

        results = ael._scrape_sitemap_urls_concurrently(urls)
        assert results == [{"url": urls[0], "title": "ok"}, None]
        assert any("https://example.com/failing-item" in msg for msg in logged)


class TestClusterSingleDomAndTagScores:
    """Stage 7: cluster strategy builds one DOM and scores tags in one pass."""

    HTML = (
        "<html><head><title>B6 Cluster Fixture</title></head><body>"
        "<p>Pricing update: the new price list shows prices rising after each reprice event "
        "for the product feature roadmap release.</p>"
        "<p>Security research study covering oauth token encrypt flows and the dataset paper "
        "behind the marketing promotion budget of $100 and $5.</p>"
        "<p>Subscribe to the newsletter for cost breakdowns and deeper analysis of these systems.</p>"
        "</body></html>"
    )

    def test_single_soup_construction_and_title(self):
        calls = {"n": 0}
        real_bs = cluster_strategy.BeautifulSoup

        class CountingBS(real_bs):
            def __init__(self, markup, features=None, **kwargs):
                calls["n"] += 1
                super().__init__(markup, features, **kwargs)

        with patch.object(cluster_strategy, "BeautifulSoup", CountingBS):
            result = cluster_strategy.extract_cluster_entities(self.HTML, "https://example.com/a")

        # Exactly one BeautifulSoup construction per article.
        assert calls["n"] == 1
        assert result["extraction_successful"] is True
        # Title taken from the first (shared) soup.
        assert result["title"] == "B6 Cluster Fixture"

        # Tag scores identical to the per-keyword count() reference on the
        # extracted fixture content.
        content_lower = result["content"].lower()
        reference = {}
        for tag, keywords in cluster_strategy._DEFAULT_CLUSTER_TAG_KEYWORDS.items():
            score = sum(content_lower.count(str(kw).lower()) for kw in keywords if kw)
            if score > 0:
                reference[tag] = score
        assert result["cluster_tag_scores"] == reference

    def test_tag_scores_identical_on_adversarial_substrings(self):
        text = (
            "Pricing update: the new price list shows prices rising; reprice events happened. "
            "Security research study on oauth token encrypt usage. Subscribe to the newsletter. "
            "Cost of the product feature roadmap release. Marketing promotion. Dataset paper. $100 $5"
        )
        text_lower = text.lower()
        reference = {}
        for tag, keywords in cluster_strategy._DEFAULT_CLUSTER_TAG_KEYWORDS.items():
            score = sum(text_lower.count(str(kw).lower()) for kw in keywords if kw)
            if score > 0:
                reference[tag] = score

        tags, scores = cluster_strategy._tag_cluster_text(
            text,
            tag_keywords=cluster_strategy._DEFAULT_CLUSTER_TAG_KEYWORDS,
            top_k=5,
        )

        assert scores == reference
        expected_ranked = [
            tag for tag, _score in sorted(reference.items(), key=lambda kv: (-kv[1], kv[0]))
        ][:5]
        assert tags == expected_ranked
