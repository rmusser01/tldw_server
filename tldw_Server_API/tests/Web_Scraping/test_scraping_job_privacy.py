"""Exercise the enhanced scraper's diagnostic and process-local status boundaries."""

import asyncio
import json
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import web_scraping
from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import ContentDeduplicator
from tldw_Server_API.app.core.Web_Scraping.jobs.models import JobPriority
from tldw_Server_API.app.core.Web_Scraping.jobs.queue import ProcessLocalJobQueue
from tldw_Server_API.app.core.Web_Scraping.observability import scrape_url_for_log
from tldw_Server_API.app.services import enhanced_web_scraping_service as services
from tldw_Server_API.tests.Web_Scraping.phase5_fakes import make_harness
from tldw_Server_API.tests.Web_Scraping.phase5_queue_fakes import Executor, job, page, settle
from tldw_Server_API.tests.Web_Scraping.test_phase3_enhanced_preflight_facade import install_enhanced_defaults

URL = "https://user:private-password@example.com/story?key=private-query#private-ref"
OPTIONS = {
    "api_key": "private-key",
    "custom_cookies": [{"name": "example", "value": "private-cookie"}],
    "custom_headers": {"X-Fixture": "private-header"},
    "custom_prompt": "private-prompt",
    "system_prompt": "private-system",
    "summary_prompt_overrides": {"summary": "private-override"},
    "user_agent": "private-agent",
}


@pytest.fixture
def logs():
    records = []
    sink = logger.add(lambda m: records.append((m.record["level"].name, m.record["message"])), level="TRACE")
    try:
        yield records
    finally:
        logger.remove(sink)


def test_duplicate_logs_bound_display_and_omit_malformed_userinfo(logs, tmp_path):
    dedupe = ContentDeduplicator(tmp_path / "hashes.json")
    dedupe.add_content(URL, "fixture")
    for url in (
        "https://example.com/" + "s" * 2048 + "?q=private-query",
        "https://user:private-password@[invalid/x?q=private-query",
        "//user:private-password@example.com/story",
    ):
        assert dedupe.is_duplicate(url, "fixture")
    duplicates = [msg for level, msg in logs if level == "INFO" and "Duplicate content" in msg]
    assert len(duplicates) == 3
    assert all("example.com" in line and "private-" not in line and len(line) <= 600 for line in duplicates)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["preflight", "extraction"])
async def test_timeout_preserves_target_outside_logs(logs, monkeypatch, phase):
    harness = install_enhanced_defaults(monkeypatch)
    stage = harness.run_preflight if phase == "preflight" else harness.trafilatura
    stage.side_effect = TimeoutError(f"private-diagnostic {URL}")
    result = await harness.scraper.scrape_article(URL)
    assert result["url"] == URL
    assert "private-" not in str(logs)
    assert any(level == "ERROR" and "example.com" in line and "TimeoutError" in line for level, line in logs)


@pytest.mark.asyncio
async def test_crawl_decisions_drop_query_and_fragment(logs):
    base = "http://example.com/docs"
    link = base + "/article?source=private-query#private-ref"
    fixture = make_harness(profile="enhanced_recursive", outcomes=[{"url": base, "links": [link, link]}, {"url": link}])
    await fixture.run(max_pages=4, max_depth=1, crawl_strategy="default")
    assert "private-" not in str(logs)
    for label in ("Accept URL", "Skip URL"):
        assert any(level == "DEBUG" and label in line and "example.com" in line for level, line in logs)


@pytest.mark.asyncio
async def test_batch_logging_has_a_fixed_sample_size(logs):
    service = services.WebScrapingService()
    batch = AsyncMock(side_effect=RuntimeError("stop after submission"))
    service.scraper = SimpleNamespace(_batch_report=batch)
    urls = [URL.replace("story", "story" + str(i)) for i in range(100)]
    with pytest.raises(RuntimeError, match="stop after submission"):
        await service._scrape_individual_urls(
            "\n".join(urls), None, False, None, None, None, "", None, 0.1, None, JobPriority.NORMAL, None, None
        )
    assert batch.await_args.args[0] == urls
    assert "private-" not in str(logs)
    samples = [line for level, line in logs if level == "DEBUG" and "example.com" in line]
    assert 0 < sum(line.count("example.com") for line in samples) <= 5


def test_legacy_job_serializer_excludes_execution_options():
    submitted = job(metadata=OPTIONS.copy())
    assert submitted.to_dict()["metadata"] == {}
    assert submitted.metadata == OPTIONS
    assert "private-" not in repr(submitted)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["COMPLETED", "FAILED", "CANCELLED"])
async def test_status_and_cancel_keep_inputs_private_and_release_them_after_drain(monkeypatch, terminal):
    executor = Executor()
    queue = ProcessLocalJobQueue(execute=executor)
    service = services.WebScrapingService()
    service._initialized = True
    service.scraper = SimpleNamespace(job_queue=queue)
    monkeypatch.setattr(services, "get_web_scraping_service", lambda: service)
    app = FastAPI()
    app.include_router(web_scraping.router)
    owner = SimpleNamespace(id=7, roles=["user"])
    admin = SimpleNamespace(id=9, roles=["admin"])
    path = "/web-scraping/job/job"
    await queue.start()
    submitted = job(metadata=OPTIONS.copy(), user_id="7", max_retries=0)
    submitted.url = URL
    future = await queue.add_job(submitted)
    attempt = await executor.started.get()
    try:
        assert attempt.payload.options == OPTIONS
        assert attempt.payload.url == URL
        assert queue.get_job("job").url == "https://example.com/story"
        private_payload = weakref.ref(attempt.payload)
        attempt.payload = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            app.dependency_overrides[web_scraping.get_request_user] = lambda: current_user
            for principal in (owner, admin):
                current_user = principal
                active = await client.get(path)
                assert active.status_code == 200
                assert active.json()["status"] == "IN_PROGRESS"
                assert "private-" not in active.text
            if terminal == "CANCELLED":
                response = await client.delete(path)
                assert response.status_code == 200
                assert response.json()["status"] == "cancelled"
                assert "private-" not in response.text
            elif terminal == "FAILED":
                attempt.result.set_exception(ValueError("private-error"))
            else:
                attempt.result.set_result(page(url=URL, metadata={**OPTIONS, "labels": ["public"]}))
            await asyncio.gather(future, return_exceptions=True)
            response = await client.get(path)
            assert response.status_code == 200
            data = response.json()
            assert (data["job_id"], data["status"], data["metadata"]) == ("job", terminal, {})
            assert "private-" not in response.text
            if terminal == "COMPLETED":
                assert data["result"]["content"] == "body"
                assert data["result"]["metadata"] == {"labels": ["public"]}
            assert queue.get_status()["live_jobs"] == 1
            assert "private-" not in json.dumps(queue.get_job("job").to_dict())
    finally:
        attempt.finish()
        await settle(queue)
        await queue.stop()
    assert private_payload() is None
    assert queue.get_status()["payload_bytes"] == 0
    assert "private-" not in json.dumps(queue.get_job("job").to_dict())


@pytest.mark.parametrize(
    ("value", "display"),
    [
        (None, "[invalid-url]"),
        ("https://[invalid/foo", "[invalid-url]"),
        ("https://user:private-password@[::1]:8080/test?x=private-query#private-ref", "https://[::1]:8080/test"),
        ("https://example.com/" + "x" * 140, "https://example.com/" + "x" * 94 + "…"),
    ],
)
def test_diagnostic_url_display(value, display):
    assert scrape_url_for_log(value) == display


@pytest.mark.asyncio
async def test_governor_errors_log_only_the_exception_category(logs, monkeypatch):
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced

    reserve = AsyncMock(side_effect=RuntimeError("private-diagnostic " + URL))
    governor = SimpleNamespace(reserve=reserve)
    monkeypatch.setattr(enhanced, "_get_web_scraping_rg_governor", AsyncMock(return_value=governor))
    assert await enhanced._maybe_enforce_with_rg_web_scraping() is None
    reserve.assert_awaited_once()
    assert "private-" not in str(logs)
    assert any(level == "DEBUG" and "RuntimeError" in line for level, line in logs)
