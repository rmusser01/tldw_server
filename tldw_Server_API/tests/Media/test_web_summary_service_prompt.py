"""Owner web-summary instructions through real HTTP, storage and model assembly."""

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.schemas.media_request_models import IngestWebContentRequest
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Context_Integrity import prompt_loader
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as scraper_mod
from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlOutcome, CrawlReport
from tldw_Server_API.app.services import enhanced_web_scraping_service as enhanced
from tldw_Server_API.app.services import web_scraping_service as service
from tldw_Server_API.app.services.ephemeral_store import ephemeral_storage
from tldw_Server_API.tests.helpers.llm_quota import (
    assert_llm_quota_402,
    own_keys_for_every_provider,
    refuse_llm_work,
)

pytestmark = pytest.mark.integration
PROMPT_ID = "media.web.summarization"
METHODS = ["Individual URLs", "Sitemap", "URL Level", "Recursive Scraping"]
INGEST_METHODS = ["individual", "sitemap", "url_level", "recursive_scraping"]


def article(url: str = "https://example.com/a") -> dict[str, Any]:
    """Return an extracted page without contacting its origin."""
    return {
        "url": url,
        "title": "A report",
        "content": "Article facts.",
        "author": "Writer",
        "extraction_successful": True,
    }


@pytest.fixture
def context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client_with_single_user: tuple[TestClient, object]
) -> Iterator[SimpleNamespace]:
    """Keep orchestration and summarization real; substitute external fetch/model operations."""
    client, _ = client_with_single_user
    state = SimpleNamespace(
        client=client,
        article=article,
        owner=1,
        calls=[],
        reads=[],
        fetches=[],
        metadata=[],
        databases={owner: PromptsDatabase(tmp_path / f"{owner}.sqlite", "web-test") for owner in (1, 2)},
    )

    async def user() -> User:
        """Capture the authenticated identity for each request."""
        return User(id=state.owner, username=f"owner-{state.owner}")

    async def database(request: Request, owner: User) -> PromptsDatabase:
        """Provide real per-owner storage and record acquisition."""
        state.reads.append(owner.id)
        return state.databases[owner.id]

    async def queue(job: Any) -> dict[str, Any]:
        """Complete the external fetch job with an extracted page."""
        state.fetches.append(job.url)
        state.metadata.append(json.loads(json.dumps(job.metadata)))
        return state.article(job.url)

    async def pages(*args: Any, **kwargs: Any) -> CrawlReport:
        """Replace remote discovery and extraction for crawl methods."""
        state.fetches.append(args[0] if args else kwargs["base_url"])
        return CrawlReport(
            (state.article(), state.article("https://example.com/b")), CrawlOutcome("completed", "frontier_exhausted", False)
        )

    async def page(url: str, **kwargs: Any) -> dict[str, Any]:
        """Replace the legacy external article fetch."""
        state.fetches.append(url)
        return state.article(url)

    async def progress(*args: Any, **kwargs: Any) -> None:
        """Avoid creating a crawl progress artifact for fake network work."""

    def model(self: OpenAIAdapter, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Return model output through the public adapter contract."""
        state.calls.append(request)
        return {"choices": [{"message": {"role": "assistant", "content": "Summary result."}, "finish_reason": "stop"}]}

    monkeypatch.setitem(client.app.dependency_overrides, get_request_user, user)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps.get_prompts_db_for_user", database, raising=False)
    monkeypatch.setattr(scraper_mod, "get_database_dir", lambda: str(tmp_path))
    state.scraper = scraper_mod.EnhancedWebScraper({})
    monkeypatch.setattr(state.scraper.job_queue, "_execute_job", queue)
    monkeypatch.setattr(state.scraper, "_crawl_report", pages)
    monkeypatch.setattr(state.scraper, "save_progress", progress)
    state.service = enhanced.WebScrapingService()
    state.service.scraper = state.scraper
    state.service._initialized = True
    monkeypatch.setattr(service, "get_web_scraping_service", lambda: state.service)
    monkeypatch.setattr(legacy, "scrape_article", page)
    monkeypatch.setattr(service, "scrape_article", page)

    async def sitemap(request: Any, **kwargs: Any) -> CrawlReport:
        """Replace only canonical discovery/acquisition, before list conversion."""
        return await pages(request.base_url)

    monkeypatch.setattr(service, "execute_crawl", sitemap)
    monkeypatch.setattr(summary, "loaded_config_data", {"openai_api": {"model": "test-model"}})
    monkeypatch.setattr(
        prompt_loader, "_prompts_dir", lambda: str(Path(__file__).resolve().parents[2] / "Config_Files" / "Prompts")
    )
    monkeypatch.setattr(prompt_loader, "get_global_context_integrity_resolver", lambda: None)
    monkeypatch.setattr(OpenAIAdapter, "chat", model)
    yield state
    for database in state.databases.values():
        database.close_connection()


def save(context: SimpleNamespace, owner: int = 1) -> Any:
    """Save the atomic pair in real owner storage."""
    return context.databases[owner].save_service_prompt_override(
        PROMPT_ID, {"system": f"Owner {owner} system {{literal}}", "user": f"Owner {owner} summary {{literal}}"}, None
    )


def process(context: SimpleNamespace, method: str = "Individual URLs", **options: Any) -> dict[str, Any]:
    """Exercise the authenticated synchronous JSON endpoint."""
    response = context.client.post(
        "/api/v1/media/process-web-scraping",
        json={
            "scrape_method": method,
            "url_input": "https://example.com/a\nhttps://example.com/b"
            if method == "Individual URLs"
            else "https://example.com",
            "url_level": 1,
            "max_pages": 2,
            "summarize_checkbox": True,
            "api_name": "openai",
            "mode": "ephemeral",
            "perform_chunking": False,
            **options,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    if "ephemeral_id" in result:
        return ephemeral_storage.get_data(result["ephemeral_id"])["result"]
    return {"articles": result["results"]}


def ingest(context: SimpleNamespace, method: str = "individual", **options: Any) -> dict[str, Any]:
    """Exercise ingestion without replacing its prompt, crawl or result orchestration."""
    response = context.client.post(
        "/api/v1/media/ingest-web-content",
        headers={"token": "test-token"},
        json={
            "urls": ["https://example.com/a", "https://example.com/b"],
            "scrape_method": method,
            "max_pages": 2,
            "perform_analysis": True,
            "api_name": "openai",
            "perform_chunking": False,
            **options,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("method", INGEST_METHODS)
def test_ingest_saved_pair_and_real_crawl_results(context: SimpleNamespace, method: str) -> None:
    """Saved owner instructions must reach every article, including stored crawl results."""
    save(context, 1)
    save(context, 2)
    context.owner = 2
    result = ingest(context, method)
    assert [item["analysis"] for item in result["results"]] == ["Summary result."] * 2
    assert all(item.get("ingested_at") for item in result["results"])
    assert context.reads == [2]
    assert len(context.calls) == 2
    assert {call["system_message"] for call in context.calls} == {"Owner 2 system {literal}"}
    assert {call["messages"][0]["content"] for call in context.calls} == {
        "Article facts.\n\n\n\nOwner 2 summary {literal}"
    }


@pytest.mark.parametrize("method", INGEST_METHODS)
@pytest.mark.parametrize("part", ["system_prompt", "custom_prompt"])
@pytest.mark.parametrize("value", ["Explicit {literal}", ""])
def test_ingest_explicit_parts_win_independently(context: SimpleNamespace, method: str, part: str, value: str) -> None:
    """Empty strings are explicit overrides, not requests to restore saved defaults."""
    save(context)
    result = ingest(context, method, **{part: value})
    assert len(result["results"]) == 2
    assert {call["system_message"] for call in context.calls} == {
        value if part == "system_prompt" else "Owner 1 system {literal}"
    }
    suffix = value if part == "custom_prompt" else "Owner 1 summary {literal}"
    assert {call["messages"][0]["content"] for call in context.calls} == {
        "Article facts." + ("\n\n\n\n" + suffix if suffix else "")
    }


@pytest.mark.parametrize("method", INGEST_METHODS)
@pytest.mark.parametrize("disabled", [False, True])
def test_ingest_irrelevant_storage_is_not_read(context: SimpleNamespace, method: str, disabled: bool) -> None:
    """Disabled or fully explicit ingestion must work even with corrupt saved prompts."""
    context.databases[1].save_service_prompt_override(PROMPT_ID, {"bad": "corrupt"}, None)
    options = {"perform_analysis": False} if disabled else {"system_prompt": "", "custom_prompt": ""}
    result = ingest(context, method, **options)
    assert len(result["results"]) == 2
    assert context.reads == []
    if disabled:
        assert context.calls == []
    else:
        assert {call["system_message"] for call in context.calls} == {""}
        assert {call["messages"][0]["content"] for call in context.calls} == {"Article facts."}


@pytest.mark.parametrize("method", INGEST_METHODS)
def test_ingest_snapshot_survives_mid_request_edit(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A settings/account change after the first model call must not affect later pages."""
    row = save(context)
    original = OpenAIAdapter.chat

    def edit(self: OpenAIAdapter, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Change real storage and current identity while the request is running."""
        if not context.calls:
            db = context.databases[1]
            try:
                db.save_service_prompt_override(PROMPT_ID, {"system": "Future", "user": "Future"}, row.revision)
            finally:
                db.close_connection()
            context.owner = 2
        return original(self, request, timeout=timeout)

    monkeypatch.setattr(OpenAIAdapter, "chat", edit)
    result = ingest(context, method)
    assert len(result["results"]) == 2
    assert context.reads == [1]
    assert {call["system_message"] for call in context.calls} == {"Owner 1 system {literal}"}


@pytest.mark.parametrize("method", INGEST_METHODS)
def test_ingest_reset_restores_engine_defaults(context: SimpleNamespace, method: str) -> None:
    """Reset keeps friendly-ingest defaults distinct from enhanced crawl defaults."""
    row = save(context)
    context.databases[1].reset_service_prompt_override(PROMPT_ID, row.revision)
    result = ingest(context, method)
    assert len(result["results"]) == 2
    if method in ("individual", "sitemap"):
        system = "Act as a professional summarizer."
        user = "Summarize this article."
    else:
        system = "You are a professional summarizer who produces accurate, concise summaries of web content."
        user = "Summarize this article concisely. Focus on the main points, facts, and any actionable insights."
    assert {call["system_message"] for call in context.calls} == {system}
    assert {call["messages"][0]["content"] for call in context.calls} == {"Article facts.\n\n\n\n" + user}


@pytest.mark.parametrize("method", METHODS)
def test_saved_pair_reaches_all_pages(context: SimpleNamespace, method: str) -> None:
    """Every supported engine/method must consume both owner instructions."""
    save(context)
    result = process(context, method)
    assert [item["summary"] for item in result["articles"]] == ["Summary result."] * 2
    assert len(context.calls) == 2
    assert {call["system_message"] for call in context.calls} == {"Owner 1 system {literal}"}
    assert {call["messages"][0]["content"] for call in context.calls} == {
        "Article facts.\n\n\n\nOwner 1 summary {literal}"
    }
    assert all("summary_prompt_overrides" not in metadata for metadata in context.metadata)


@pytest.mark.parametrize("method", ["Individual URLs", "Sitemap"])
@pytest.mark.parametrize("part", ["system_prompt", "custom_prompt"])
@pytest.mark.parametrize("value", ["Explicit {literal}", ""])
def test_explicit_parts_win_independently(context: SimpleNamespace, method: str, part: str, value: str) -> None:
    """Explicit empty and literal instructions must not be replaced by saved parts."""
    save(context)
    process(context, method, **{part: value})
    assert {call["system_message"] for call in context.calls} == {
        value if part == "system_prompt" else "Owner 1 system {literal}"
    }
    suffix = value if part == "custom_prompt" else "Owner 1 summary {literal}"
    expected = "Article facts." + ("\n\n\n\n" + suffix if suffix else "")
    assert {call["messages"][0]["content"] for call in context.calls} == {expected}


@pytest.mark.parametrize("options", [{"summarize_checkbox": False}, {"system_prompt": "", "custom_prompt": ""}])
def test_irrelevant_corrupt_storage_is_not_read(context: SimpleNamespace, options: dict[str, Any]) -> None:
    """Disabled analysis or fully explicit parts must bypass saved storage."""
    context.databases[1].save_service_prompt_override(PROMPT_ID, {"bad": "corrupt"}, None)
    process(context, **options)
    assert context.reads == []
    if options.get("summarize_checkbox") is False:
        assert context.calls == []


def test_owner_isolation(context: SimpleNamespace) -> None:
    """The request identity, not a database wrapper attribute, selects saved prompts."""
    save(context, 1)
    save(context, 2)
    context.owner = 2
    process(context)
    assert context.reads == [2]
    assert {call["system_message"] for call in context.calls} == {"Owner 2 system {literal}"}


def test_snapshot_survives_mid_request_edit(context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """All pages use the revision captured before the first fetch."""
    row = save(context)
    original = context.scraper.job_queue._execute_job

    async def edit(job: Any) -> dict[str, Any]:
        """Edit settings while external scraping is in progress."""
        if not context.fetches:
            db = context.databases[1]
            try:
                db.save_service_prompt_override(PROMPT_ID, {"system": "Future", "user": "Future"}, row.revision)
            finally:
                db.close_connection()
            context.owner = 2
        return await original(job)

    monkeypatch.setattr(context.scraper.job_queue, "_execute_job", edit)
    process(context)
    assert context.reads == [1]
    assert {call["system_message"] for call in context.calls} == {"Owner 1 system {literal}"}


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("ingestion", [False, True])
def test_lookup_connection_closes_on_worker(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, corrupt: bool, ingestion: bool
) -> None:
    """Prompt storage cleanup runs on its read thread even when validation fails."""
    database = context.databases[1]
    if corrupt:
        database.save_service_prompt_override(PROMPT_ID, {"bad": "corrupt"}, None)
    else:
        save(context)
    reads, closes = [], []
    read, close = database.get_service_prompt_override, database.close_connection

    def track_read(definition_id: str) -> Any:
        """Record the worker performing a real database lookup."""
        reads.append(threading.get_ident())
        return read(definition_id)

    def track_close() -> None:
        """Record cleanup after closing the actual connection."""
        close()
        closes.append(threading.get_ident())

    monkeypatch.setattr(database, "get_service_prompt_override", track_read)
    monkeypatch.setattr(database, "close_connection", track_close)
    if corrupt:
        response = context.client.post(
            "/api/v1/media/ingest-web-content" if ingestion else "/api/v1/media/process-web-scraping",
            headers={"token": "test-token"},
            json={"urls": ["https://example.com"], "api_name": "openai"}
            if ingestion
            else {
                "scrape_method": "Individual URLs",
                "url_input": "https://example.com",
                "summarize_checkbox": True,
                "api_name": "openai",
            },
        )
        assert response.status_code >= 400
        assert context.fetches == []
    else:
        ingest(context) if ingestion else process(context)
    assert len(reads) == 1
    assert closes == reads


@pytest.mark.parametrize("method", METHODS)
def test_reset_restores_engine_defaults(context: SimpleNamespace, method: str) -> None:
    """Saving and resetting must not unify the engines' different no-override prompts."""
    row = save(context)
    context.databases[1].reset_service_prompt_override(PROMPT_ID, row.revision)
    process(context, method)
    if method == "Individual URLs":
        assert {call["system_message"] for call in context.calls} == {"Summarize this article concisely."}
        assert {call["messages"][0]["content"] for call in context.calls} == {"Article facts."}
    else:
        assert {call["system_message"] for call in context.calls} == {
            "You are a professional summarizer who produces accurate, concise summaries of web content."
        }
        assert {call["messages"][0]["content"] for call in context.calls} == {
            "Article facts.\n\n\n\nSummarize this article concisely. Focus on the main points, facts, and any actionable insights."
        }


def test_saved_pair_does_not_load_unused_deployment_defaults(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid saved pair must not depend on loading fallback prompt files."""
    save(context)

    def unavailable(*args: Any, **kwargs: Any) -> str:
        """Fail only when the unused fallback source is accessed."""
        raise ValueError("deployment prompt unavailable")

    monkeypatch.setattr(enhanced, "load_prompt", unavailable)
    result = process(context, "Sitemap")
    assert [item["summary"] for item in result["articles"]] == ["Summary result."] * 2


@pytest.mark.parametrize("method", METHODS)
def test_reset_restores_builtin_defaults(context: SimpleNamespace, method: str) -> None:
    """After reset, the enhanced engine serves its builtin defaults (no saved pair)."""
    row = save(context)
    context.databases[1].reset_service_prompt_override(PROMPT_ID, row.revision)
    process(context, method)
    if method == "Individual URLs":
        expected_system = "Summarize this article concisely."
        expected_user = "Article facts."
    else:
        expected_system = "You are a professional summarizer who produces accurate, concise summaries of web content."
        expected_user = (
            "Article facts.\n\n\n\n"
            "Summarize this article concisely. Focus on the main points, facts, and any actionable insights."
        )
    assert {call["system_message"] for call in context.calls} == {expected_system}
    assert {call["messages"][0]["content"] for call in context.calls} == {expected_user}


def test_missing_deployment_assets_preserves_builtin_defaults(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Existing literal fallbacks still work without deployment prompt assets."""
    monkeypatch.setattr(prompt_loader, "_prompts_dir", lambda: str(tmp_path))
    process(context, "Sitemap")
    assert {call["system_message"] for call in context.calls} == {"You are a professional summarizer."}
    assert {call["messages"][0]["content"] for call in context.calls} == {
        "Article facts.\n\n\n\nSummarize this article concisely."
    }


def test_explicit_system_reaches_individual_scraper_without_saved_override(
    context: SimpleNamespace,
) -> None:
    """The HTTP system_prompt name reaches the individual scraper's model call."""
    process(context, system_prompt="Explicit system")
    assert {call["system_message"] for call in context.calls} == {"Explicit system"}


@pytest.mark.asyncio
async def test_direct_ingestion_does_not_acquire_owner_prompts(context: SimpleNamespace) -> None:
    """Direct ingestion retains historical defaults even when the HTTP owner has saved prompts."""
    save(context)
    result = await service.ingest_web_content_orchestrate(
        IngestWebContentRequest(urls=["https://example.com/a"], api_name="openai", perform_chunking=False),
        db=SimpleNamespace(client_id="unscoped"),
        usage_log=SimpleNamespace(),
    )
    assert [item["analysis"] for item in result] == ["Summary result."]
    assert context.reads == []
    assert {call["system_message"] for call in context.calls} == {"Act as a professional summarizer."}
    assert {call["messages"][0]["content"] for call in context.calls} == {
        "Article facts.\n\n\n\nSummarize this article."
    }


@pytest.mark.asyncio
async def test_unscoped_caller_keeps_defaults_without_owner_lookup(context: SimpleNamespace) -> None:
    """Direct service calls stay outside account-specific prompt resolution."""
    save(context)
    await context.service.process_web_scraping_task(
        scrape_method="Sitemap",
        url_input="https://example.com",
        summarize_checkbox=True,
        api_name="openai",
        mode="ephemeral",
        perform_chunking=False,
    )
    assert context.reads == []
    assert {call["system_message"] for call in context.calls} == {
        "You are a professional summarizer who produces accurate, concise summaries of web content."
    }


def test_persistence_uses_authenticated_prompt_owner(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Saved instructions and persisted media must belong to the same authenticated user."""
    save(context, 2)
    context.owner = 2
    owners = []

    def path(owner: int) -> str:
        """Route real persistence into a per-owner temporary media database."""
        owners.append(owner)
        return str(tmp_path / f"media-{owner}.db")

    monkeypatch.setattr(enhanced, "get_user_media_db_path", path)
    response = context.client.post(
        "/api/v1/media/process-web-scraping",
        json={
            "scrape_method": "Individual URLs",
            "url_input": "https://example.com/a",
            "api_name": "openai",
            "summarize_checkbox": True,
            "mode": "persist",
            "perform_chunking": False,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["stored_articles"] == 1
    assert owners == [2]
    assert {call["system_message"] for call in context.calls} == {"Owner 2 system {literal}"}


WEB_SUMMARY_REQUESTS = [
    pytest.param(
        "/api/v1/media/ingest-web-content",
        {
            "urls": ["https://example.com/a"],
            "scrape_method": "individual",
            "api_name": "openai",
            "perform_chunking": False,
        },
        "perform_analysis",
        id="ingest-web-content",
    ),
    # The crawl methods summarize with a default provider when none is named (TASK-13864 review I1).
    pytest.param(
        "/api/v1/media/ingest-web-content",
        {"urls": ["https://example.com/a"], "scrape_method": "url_level", "perform_chunking": False},
        "perform_analysis",
        id="ingest-web-content-url-level-default-provider",
    ),
    pytest.param(
        "/api/v1/media/ingest-web-content",
        {"urls": ["https://example.com/a"], "scrape_method": "recursive_scraping", "perform_chunking": False},
        "perform_analysis",
        id="ingest-web-content-recursive-default-provider",
    ),
    # No provider named: LLM extraction can still run, and its refusal would discard the scraped pages (TASK-13889).
    pytest.param(
        "/api/v1/media/ingest-web-content",
        {"urls": ["https://example.com/a"], "scrape_method": "individual", "perform_chunking": False},
        "perform_analysis",
        id="ingest-web-content-individual-no-provider",
    ),
    pytest.param(
        "/api/v1/media/ingest-web-content",
        {"urls": ["https://example.com/a"], "scrape_method": "sitemap", "perform_chunking": False},
        "perform_analysis",
        id="ingest-web-content-sitemap-no-provider",
    ),
    pytest.param(
        "/api/v1/media/process-web-scraping",
        {
            "scrape_method": "Individual URLs",
            "url_input": "https://example.com/a",
            "api_name": "openai",
            "mode": "ephemeral",
            "perform_chunking": False,
        },
        "summarize_checkbox",
        id="process-web-scraping",
    ),
]


@pytest.mark.parametrize(("path", "body", "summarize_flag"), WEB_SUMMARY_REQUESTS)
def test_summaries_for_an_over_quota_user_are_refused_before_any_page_is_fetched(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, path: str, body: dict[str, Any], summarize_flag: str
) -> None:
    """The 402 comes first, so no page is fetched and then discarded (TASK-13864); summaries run on the
    server's key, so a key the user stored does not lift it (TASK-13956)."""
    refuse_llm_work(monkeypatch)
    asked = own_keys_for_every_provider(monkeypatch)
    response = context.client.post(path, json={**body, summarize_flag: True})
    assert_llm_quota_402(response)
    assert context.fetches == []
    assert context.calls == []
    assert asked == []


@pytest.mark.parametrize(("path", "body", "summarize_flag"), WEB_SUMMARY_REQUESTS)
def test_scraping_without_summaries_is_not_refused(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, path: str, body: dict[str, Any], summarize_flag: str
) -> None:
    """Without summaries there is no LLM work to refuse, so the page comes back."""
    refuse_llm_work(monkeypatch)
    response = context.client.post(path, json={**body, summarize_flag: False})
    assert response.status_code == 200, response.text
    assert context.fetches == ["https://example.com/a"]


@pytest.mark.parametrize("method", INGEST_METHODS)
@pytest.mark.parametrize("option", ["perform_translation", "perform_confabulation_check_of_analysis"])
def test_unsupported_stage_fails_before_scraping(context: SimpleNamespace, method: str, option: str) -> None:
    response = context.client.post(
        "/api/v1/media/ingest-web-content",
        json={"urls": ["https://example.com/a"], "scrape_method": method, "api_name": "openai", option: True},
    )
    assert response.status_code == 422, response.text
    assert option in response.text
    assert context.reads == context.fetches == context.calls == []


def long_article(url: str = "https://example.com/a") -> dict[str, Any]:
    """Produce enough real sentences for multiple rolling summary chunks."""
    return {**article(url), "content": " ".join(f"Observed event number {i}." for i in range(601))}


@pytest.mark.parametrize("method", INGEST_METHODS)
def test_rolling_summary_feeds_previous_result_to_next_chunk(context: SimpleNamespace, method: str) -> None:
    context.article = long_article
    result = ingest(context, method, perform_rolling_summarization=True)
    assert [item["analysis"] for item in result["results"]] == ["Summary result."] * 2
    assert sum(call["messages"][0]["content"].startswith("Summary result.\n\n---\n\n") for call in context.calls) >= 2


@pytest.mark.parametrize("mode", ["individual", "sitemap", "url_level", "recursive_scraping"])
def test_rolling_summary_requires_analysis(context: SimpleNamespace, mode: str) -> None:
    response = context.client.post(
        "/api/v1/media/ingest-web-content",
        json={
            "urls": ["https://example.com"],
            "scrape_method": mode,
            "perform_analysis": False,
            "perform_rolling_summarization": True,
        },
    )
    assert response.status_code == 422
    assert "perform_analysis" in response.text
    assert context.fetches == context.calls == []


@pytest.mark.parametrize("mode", ["individual", "sitemap"])
def test_rolling_summary_requires_a_direct_analysis_provider(context: SimpleNamespace, mode: str) -> None:
    response = context.client.post(
        "/api/v1/media/ingest-web-content",
        json={"urls": ["https://example.com"], "scrape_method": mode, "perform_rolling_summarization": True},
    )
    assert response.status_code == 422
    assert "api_name" in response.text
    assert context.fetches == context.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["ingest", "enhanced", "queue", "legacy"])
async def test_summary_capacity_and_cancellation_across_batches(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """While a provider is busy, a second batch completes and cancellation owns the original call."""
    from tldw_Server_API.app.core.LLM_Calls import bounded_daemon

    urls = ["https://example.com/a", "https://example.com/b"]
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "SYNC_ADAPTER_CALL_POOL", pool)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []

    def model(self: OpenAIAdapter, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        calls.append(request)
        if len(calls) == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(10), "the event loop could not run alongside the model"
        return {"choices": [{"message": {"role": "assistant", "content": "Summary result."}, "finish_reason": "stop"}]}

    monkeypatch.setattr(OpenAIAdapter, "chat", model)

    async def run(enabled: bool = True) -> tuple[list[dict[str, Any]], str]:
        if path == "ingest":
            request = IngestWebContentRequest(
                urls=urls, titles=["A", "B"], api_name="openai", perform_chunking=False, perform_analysis=enabled
            )
            return await service.ingest_web_content_orchestrate(
                request, db=SimpleNamespace(client_id="test"), usage_log=SimpleNamespace()
            ), "analysis"
        if path == "enhanced":
            result = await context.service.process_web_scraping_task(
                scrape_method="Sitemap",
                url_input=urls[0],
                summarize_checkbox=enabled,
                api_name="openai",
                mode="ephemeral",
                perform_chunking=False,
            )
            return ephemeral_storage.get_data(result["ephemeral_id"])["result"]["articles"], "summary"
        if path == "queue":
            return await context.scraper.scrape_multiple(urls, summarize=enabled, api_name="openai"), "summary"
        return await legacy.scrape_and_summarize_multiple(
            "\n".join(urls), "", "openai", None, "", "A\nB", summarize_checkbox=enabled
        ), "summary"

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        crowded, field = await asyncio.wait_for(run(), timeout=5)
        assert len(calls) == 1
        disabled, disabled_field = await run(False)
        assert all(row.get(disabled_field) is None and "analysis_error" not in row for row in disabled)
        assert not task.done()
        assert [item["url"] for item in crowded] == urls
        assert all(item[field] is None and "capacity" in item["analysis_error"].lower() for item in crowded)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    results, field = await run()
    assert [(row["url"], row["title"], row[field]) for row in results] == [
        (url, title, "Summary result.")
        for url, title in zip(urls, ["A", "B"] if path in {"ingest", "legacy"} else ["A report"] * 2, strict=True)
    ]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_cancelled_rolling_article_stops_before_next_provider_call(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    released = threading.Event()
    calls = []

    original_chat = OpenAIAdapter.chat

    def model(self: OpenAIAdapter, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        calls.append(request)
        loop.call_soon_threadsafe(started.set)
        assert released.wait(10)
        return original_chat(self, request, timeout=timeout)

    context.article = long_article
    monkeypatch.setattr(OpenAIAdapter, "chat", model)
    task = asyncio.create_task(
        service.ingest_web_content_orchestrate(
            IngestWebContentRequest(
                urls=["https://example.com/a"], api_name="openai", perform_rolling_summarization=True
            ),
            db=SimpleNamespace(client_id="test"),
            usage_log=SimpleNamespace(),
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        released.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cancel_requested_by_fetch_does_not_launch_a_legacy_summary(
    context: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def page(url: str, **options: Any) -> dict[str, Any]:
        asyncio.current_task().cancel()
        return article(url)

    monkeypatch.setattr(legacy, "scrape_article", page)
    task = asyncio.create_task(
        legacy.scrape_and_summarize_multiple(
            "https://example.com/a", "", "openai", None, "", None, summarize_checkbox=True
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await task
    assert context.calls == []
