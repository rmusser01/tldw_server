from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

import tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping as scraper_mod
import tldw_Server_API.app.services.enhanced_web_scraping_service as svc_mod
from tldw_Server_API.app.core.DB_Management.media_db.api import get_paginated_trash_files, managed_media_database
from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.services.enhanced_web_scraping_service import WebScrapingService


def _article(
    url: str = "https://example.com/a",
    title: str = "Article A",
    **overrides: Any,
) -> dict[str, Any]:
    article = {
        "url": url,
        "title": title,
        "author": "Alice",
        "date": "2024-10-01",
        "content": "Extracted article content.",
        "extraction_successful": True,
        "summary": "Article summary",
        "method": "enhanced",
    }
    article.update(overrides)
    return article


async def _persist(
    articles: list[dict[str, Any]],
    *,
    service: WebScrapingService | None = None,
    keywords: str = "",
    user_id: int | None = 7,
) -> dict[str, Any]:
    return await (service or WebScrapingService())._store_persistent(
        result={"method": "Individual URLs", "articles": articles},
        keywords=keywords,
        user_id=user_id,
        perform_chunking=False,
        chunking_mode=None,
        auto_chunking_goal="balanced",
        auto_chunking_use_llm=False,
    )


def _patch_db(monkeypatch: pytest.MonkeyPatch, *responses: Any) -> None:
    pending = list(responses)

    class _StaticDB:
        def update_media_reprocess_state(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def add_media_with_keywords(self, **_kwargs: Any) -> tuple[Any, Any, Any]:
            response = pending.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response

    class _StaticDBContext:
        def __enter__(self) -> _StaticDB:
            return _StaticDB()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

    monkeypatch.setattr(svc_mod, "get_user_media_db_path", lambda _user_id: "unused.db")
    monkeypatch.setattr(svc_mod, "managed_media_database", lambda **_kwargs: _StaticDBContext())


def _patch_real_db_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        svc_mod,
        "get_user_media_db_path",
        lambda _user_id: str(tmp_path / "media_test.db"),
    )


@contextmanager
def _captured_logs() -> Iterator[list[str]]:
    records: list[str] = []
    sink_id = logger.add(records.append, level="DEBUG", format="{message}")
    try:
        yield records
    finally:
        logger.remove(sink_id)


# The user-visible wording, written out independently of the service's table.
_PUBLIC_FAILURE_MESSAGES = {
    "source_access_denied": "Source access was blocked by the website or outbound access policy.",
    "empty_extraction": "No readable content was extracted from the source.",
    "extraction_timeout": "Source extraction timed out.",
    "extraction_failed": "Source extraction failed. Check the server logs for details.",
}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ({"policy_reason": "robots_disallowed", "error": "Blocked by outbound policy"}, "source_access_denied"),
        ({"error": "Article retrieval failed: HTTP 403 (expected terminal 2xx response)"}, "source_access_denied"),
        ({"error": "No content extracted"}, "empty_extraction"),
        ({"error": "Request timed out"}, "extraction_timeout"),
        ({"error_code": "extraction_timeout", "error": ""}, "extraction_timeout"),
        ({"error": "<html>upstream-private-secret</html>"}, "extraction_failed"),
        ({"error": "<html>Our deadline for submissions was yesterday</html>"}, "extraction_failed"),
        ({"error": "Unsupported content at https://example.com/timeout"}, "extraction_failed"),
    ],
)
async def test_persistence_reports_safe_extraction_failure_without_storing(
    monkeypatch: pytest.MonkeyPatch,
    failure: dict[str, Any],
    code: str,
):
    _patch_db(monkeypatch)
    response = await _persist(
        [
            _article(
                url="https://example.com/private?token=source-private-secret",
                content="",
                extraction_successful=False,
                **failure,
            )
        ]
    )
    # Users need to see which source failed: host plus path, never the query.
    assert response["extraction_failures"] == [{"code": code, "source": "example.com/private"}]
    assert response["errors"] == [f"example.com/private: {_PUBLIC_FAILURE_MESSAGES[code]}"]
    assert response["stored_articles"] == 0
    assert "private-secret" not in str(response)
    assert "<html>" not in str(response)
    assert response["errors"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_persistence_classifies_empty_success_payload_without_storing(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_db(monkeypatch)
    response = await _persist([_article(content=" \n\t")])
    assert response["extraction_failures"] == [{"code": "empty_extraction", "source": "example.com/a"}]
    assert response["stored_articles"] == 0


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["OpaqueTransportFailure", ""])
async def test_queued_timeout_reaches_persistence_with_its_safe_category(monkeypatch, message):
    _patch_db(monkeypatch)
    scraper = scraper_mod.EnhancedWebScraper(config={"max_concurrent": 1})

    async def timeout_fetch(*_args, **_kwargs):
        raise NetworkError(message, classification="timeout")

    monkeypatch.setattr(scraper_mod, "afetch", timeout_fetch)

    job_ids = []

    async def scrape_without_preflight(url, *_args, **_kwargs):
        return await scraper._scrape_with_trafilatura(url)

    submit = scraper.job_queue.submit_page

    async def capture_job(job, **kwargs):
        job_ids.append(job.job_id)
        return await submit(job, **kwargs)

    monkeypatch.setattr(scraper.job_queue, "submit_page", capture_job)
    monkeypatch.setattr(scraper, "scrape_article", scrape_without_preflight)
    await scraper.job_queue.start()
    try:
        articles = await scraper.scrape_multiple(["https://example.com/article"])
        response = await _persist(articles)
        assert response["extraction_failures"] == [{"code": "extraction_timeout", "source": "example.com/article"}]
        assert response["stored_articles"] == 0
        assert len(job_ids) == 1
        assert scraper.job_queue.get_job(job_ids[0]).status == scraper_mod.JobStatus.FAILED
    finally:
        await scraper.job_queue.stop()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_stores_successful_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_real_db_path(monkeypatch, tmp_path)

    response = await _persist(
        [
            _article(),
            _article(
                "https://example.com/b",
                "Article B",
                author="Bob",
                content="Second extracted article.",
            ),
        ],
        keywords="foo,bar",
    )

    assert response["status"] == "persist-ok"
    assert response["total_articles"] == 2
    assert len(response["media_ids"]) == 2
    assert response["stored_articles"] == 2
    assert response["errors"] is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_disabled_web_chunking_is_skipped_and_trash_keeps_its_date(tmp_path, monkeypatch):
    _patch_real_db_path(monkeypatch, tmp_path)
    response = await _persist([_article()])
    media_id = response["media_ids"][0]
    with managed_media_database(client_id="web-test", db_path=str(tmp_path / "media_test.db"), initialize=False) as db:
        media = db.get_media_by_id(media_id)
        assert media["chunking_status"] == "skipped"
        assert db.mark_as_trash(media_id)
        rows, _, _, _ = get_paginated_trash_files(db)
        assert rows[0]["trash_date"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_repeated_real_repository_write_is_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_real_db_path(monkeypatch, tmp_path)
    article = _article(
        "https://example.com/repeated",
        "Repeated Article",
        content="The same persisted article content.",
    )
    service = WebScrapingService()

    first = await _persist([article], service=service, keywords="foo,bar")
    second = await _persist([article], service=service, keywords="foo,bar")

    assert first["stored_articles"] == 1
    assert second["status"] == "duplicate"
    assert second["media_ids"] == []
    assert second["media_id"] == first["media_ids"][0]
    assert second["article_results"] == [
        {"status": "duplicate", "code": "duplicate_content", "media_id": second["media_id"]}
    ]
    assert second["stored_articles"] == 0
    assert second["skipped_articles"] == 1
    assert second["duplicate_articles"] == 1
    assert second["errors"] is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "duplicate_fields",
    [{"is_duplicate": True}, {"error_code": "duplicate_content"}],
    ids=["duplicate-flag", "duplicate-error-code"],
)
async def test_enhanced_webscraping_persist_uses_structured_extraction_duplicate_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duplicate_fields: dict[str, Any],
):
    _patch_real_db_path(monkeypatch, tmp_path)

    response = await _persist(
        [
            _article(
                "https://example.com/a?repeat=1",
                extraction_successful=False,
                content="",
                error="Extraction skipped",
                **duplicate_fields,
            )
        ]
    )

    assert response["status"] == "duplicate"
    assert response.get("media_id") is None
    assert response["media_ids"] == []
    assert response["stored_articles"] == 0
    assert response["skipped_articles"] == 1
    assert response["duplicate_articles"] == 1
    assert response["errors"] is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_does_not_infer_duplicate_from_error_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_real_db_path(monkeypatch, tmp_path)

    response = await _persist(
        [
            _article(
                "https://example.com/unavailable",
                extraction_successful=False,
                content="",
                error="deduplicate worker unavailable",
            )
        ]
    )

    assert response["status"] == "persist-error"
    assert response["duplicate_articles"] == 0
    assert response["errors"] == [
        "example.com/unavailable: Source extraction failed. Check the server logs for details."
    ]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Media 'Article A' already exists. Overwrite not enabled.",
        "Media 'Article A' already exists (concurrent insert). Overwrite not enabled.",
    ],
)
async def test_enhanced_webscraping_persist_recognizes_exact_repository_duplicate_messages(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
):
    _patch_db(monkeypatch, (42, "existing-uuid", message))

    response = await _persist([_article(content="Existing content")])

    assert response["status"] == "duplicate"
    assert response["media_ids"] == []
    assert response["stored_articles"] == 0
    assert response["skipped_articles"] == 1
    assert response["duplicate_articles"] == 1
    assert response["errors"] is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Media 'Article A' URL canonicalized.",
        "Media 'Article A' already exists (handled concurrent insert).",
        "Media 'Other Article' already exists. Overwrite not enabled.",
    ],
)
async def test_enhanced_webscraping_persist_does_not_expand_repository_duplicate_messages(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
):
    _patch_db(monkeypatch, (42, "stored-uuid", message))

    response = await _persist([_article(content="Stored content")])

    assert response["status"] == "persist-ok"
    assert response["media_ids"] == [42]
    assert response["stored_articles"] == 1
    assert response["skipped_articles"] == 0
    assert response["duplicate_articles"] == 0
    assert response["errors"] is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_mixed_duplicate_and_failure_retains_error(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_db(
        monkeypatch,
        (42, "existing-uuid", "Media 'Article A' already exists. Overwrite not enabled."),
    )

    response = await _persist(
        [
            _article(content="Existing content"),
            _article(
                "https://example.com/b",
                "Article B",
                extraction_successful=False,
                content="",
                error="extractor unavailable",
            ),
        ]
    )

    assert response["status"] == "persist-error"
    assert response["media_ids"] == []
    assert response["stored_articles"] == 0
    assert response["skipped_articles"] == 1
    assert response["duplicate_articles"] == 1
    assert response["errors"] == ["example.com/b: Source extraction failed. Check the server logs for details."]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_null_media_id_is_storage_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_db(monkeypatch, (None, None, "No media stored"))

    response = await _persist([_article()])

    assert response["media_ids"] == []
    assert response["stored_articles"] == 0
    assert response["errors"] == ["Storage failed for article"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_mixed_stored_and_null_id_accounts_for_both(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_db(
        monkeypatch,
        (101, "stored-uuid", "Media stored successfully"),
        (None, None, "No media stored"),
    )

    response = await _persist([_article(), _article("https://example.com/b", "Article B")])

    assert response["status"] == "persist-partial"
    assert response["total_articles"] == 2
    assert response["media_ids"] == [101]
    assert response["stored_articles"] == 1
    assert response["errors"] == ["Storage failed for article"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_redacts_article_urls_from_logs(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_db(monkeypatch, (None, None, "No media stored"))
    secret = "secret-value"
    url = f"https://example.com/private?token={secret}"

    with _captured_logs() as records:
        await _persist(
            [
                _article(url, extraction_successful=False, content="", is_duplicate=True),
                _article(
                    url,
                    "Failed Article",
                    extraction_successful=False,
                    content="",
                    error="extractor unavailable",
                ),
                _article(url, "Unstored Article"),
            ]
        )

    captured = "\n".join(records)
    assert "https://example.com/private" in captured
    assert secret not in captured


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enhanced_webscraping_persist_redacts_storage_exception_from_logs(
    monkeypatch: pytest.MonkeyPatch,
):
    secret = "secret-value"
    url = f"https://example.com/private?token={secret}"
    _patch_db(monkeypatch, RuntimeError(f"storage failed for {url}"))

    with _captured_logs() as records:
        response = await _persist([_article(url)])

    assert response["errors"] == ["Storage failed for article"]
    assert secret not in "\n".join(records)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("backend_name", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("user_id,effective_owner", [(2, 2), (None, 1)])
async def test_persisted_web_article_is_searchable_only_by_its_effective_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user_id: int | None,
    effective_owner: int,
    backend_name: str,
    request: pytest.FixtureRequest,
):
    from tldw_Server_API.app.core.DB_Management.media_db.api import search_media
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = request.getfixturevalue("pg_restricted_backend") if backend_name == "postgres" else None
    if backend is not None:

        @contextmanager
        def postgres_manager(**kwargs: Any):
            with managed_media_database(**kwargs, backend=backend) as db:
                yield db

        monkeypatch.setattr(svc_mod, "managed_media_database", postgres_manager)
    _patch_real_db_path(monkeypatch, tmp_path)
    with scoped_context(user_id=effective_owner):
        response = await _persist(
            [
                _article(title="Owned searchable article", content="A05SearchOwnerBoundary article body."),
            ],
            user_id=user_id,
        )
        media_id = response["media_ids"][0]
        with managed_media_database(
            client_id=str(effective_owner),
            db_path=str(tmp_path / "media_test.db"),
            backend=backend,
            initialize=False,
            existing_only=True,
        ) as db:
            stored_owner = db.get_media_by_id(media_id)["owner_user_id"]
            own_rows, own_total = search_media(db, "A05SearchOwnerBoundary", search_fields=["title", "content"])
    with scoped_context(user_id=effective_owner + 1):
        with managed_media_database(
            client_id=str(effective_owner + 1),
            db_path=str(tmp_path / "media_test.db"),
            backend=backend,
            initialize=False,
            existing_only=True,
        ) as db:
            foreign_rows, foreign_total = search_media(db, "A05SearchOwnerBoundary", search_fields=["title", "content"])
    assert (stored_owner, [row["id"] for row in own_rows], own_total, foreign_rows, foreign_total) == (  # nosec B101 - Real persistence/search owner-isolation regression oracle.
        effective_owner,
        [media_id],
        1,
        [],
        0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_id", [0, -1, True, "unexpected-private-text"])
async def test_malformed_storage_identity_never_confirms_a_save(monkeypatch, invalid_id):
    """The repository contract requires a positive Media row ID."""
    _patch_db(monkeypatch, (invalid_id, None, "unconfirmed"))
    receipt = await _persist([_article()])
    assert receipt["status"] == "persist-error"
    assert receipt["article_results"] == [{"status": "error", "code": "missing_media_id"}]
    assert receipt["media_ids"] == []
    assert "unexpected-private-text" not in str(receipt)
