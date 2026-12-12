"""Mounted web persistence receipts match independently read Media DB records."""

import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import (
    DatabaseError,
    get_media_by_url,
    managed_media_database,
)
from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlOutcome, CrawlReport
from tldw_Server_API.app.services import enhanced_web_scraping_service as enhanced
from tldw_Server_API.app.services import web_scraping_service

PRIVATE = "upstream-private-detail-1660"


def _article(index, kind):
    """Create distinct content and a URL whose private query must never appear in receipts."""
    article = {
        "url": f"https://example.org/source-{index}?token={PRIVATE}",
        "title": kind,
        "content": f"Article {index} for {kind}",
        "extraction_successful": True,
    }
    if kind in {"duplicate", "extraction_failed"}:
        article.update(content="", extraction_successful=False, error=PRIVATE, is_duplicate=kind == "duplicate")
    if kind == "empty_extraction":
        article["content"] = " "
    return article


@contextmanager
def _database_with_faults(**kwargs):
    """Keep real transactions and inject failures only at the requested repository calls."""
    with managed_media_database(**kwargs) as db:
        write = db.add_media_with_keywords
        update = db.update_media_reprocess_state
        failed_updates = set()

        def save(**values):
            title = values["title"]
            if title == "storage_failed":
                raise DatabaseError(PRIVATE)
            if title == "sqlite_failure":
                raise sqlite3.OperationalError(PRIVATE)
            if title == "missing_media_id":
                return None, None, PRIVATE
            result = write(**values)
            if title == "chunking_state_failed":
                failed_updates.add(result[0])
            return result

        def publish_state(media_id, **values):
            if media_id in failed_updates:
                raise DatabaseError(PRIVATE)
            return update(media_id, **values)

        db.add_media_with_keywords = save
        db.update_media_reprocess_state = publish_state
        yield db


@pytest.mark.parametrize(
    "kinds,status",
    [
        (["extraction_failed", "empty_extraction"], "persist-error"),
        (["storage_failed", "sqlite_failure"], "persist-error"),
        (["missing_media_id"], "persist-error"),
        (
            ["stored", "missing_media_id", "storage_failed", "duplicate", "extraction_failed", "stored"],
            "persist-partial",
        ),
        (["stored", "duplicate"], "persist-partial"),
        (["duplicate", "storage_failed"], "persist-error"),
        (["chunking_state_failed"], "persist-partial"),
        (["duplicate"], "duplicate"),
        (["stored", "stored"], "persist-ok"),
        ([], "persist-error"),
    ],
)
def test_mounted_persistence_receipt(client_user_only, tmp_path, monkeypatch, kinds, status):
    articles = [_article(i, kind) for i, kind in enumerate(kinds)]
    report = CrawlReport(tuple(articles), CrawlOutcome("completed", "frontier_exhausted", False))
    service = enhanced.WebScrapingService()
    service._initialized = True
    service.scraper = SimpleNamespace(_batch_report=AsyncMock(return_value=report), _set_progress=Mock())
    path = str(tmp_path / "receipt.db")
    monkeypatch.setattr(web_scraping_service, "get_web_scraping_service", lambda: service)
    monkeypatch.setattr(enhanced, "get_user_media_db_path", lambda _: path)
    monkeypatch.setattr(enhanced, "managed_media_database", _database_with_faults)
    response = client_user_only.post(
        "/api/v1/media/process-web-scraping",
        json={
            "url_input": "\n".join(row["url"] for row in articles) or "https://example.org/empty",
            "scrape_method": "Individual URLs",
            "mode": "persist",
            "perform_chunking": False,
        },
    )
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert PRIVATE not in response.text
    assert receipt["status"] == status
    assert receipt["crawl_outcome"]["state"] == "completed"
    assert receipt["service_status"] == "completed"

    expected = []
    ids = []
    with managed_media_database(client_id="readback", db_path=path, initialize=False, existing_only=True) as db:
        for article, kind in zip(articles, kinds, strict=True):
            row = get_media_by_url(db, article["url"])
            if kind in {"stored", "chunking_state_failed"}:
                assert row is not None and article["content"] in row["content"]
                ids.append(row["id"])
                item = {"status": "stored", "media_id": row["id"]}
                if kind == "chunking_state_failed":
                    item["code"] = kind
                expected.append(item)
            else:
                assert row is None
                if kind == "duplicate":
                    expected.append({"status": "duplicate", "code": "duplicate_content"})
                else:
                    expected.append({"status": "error", "code": "storage_failed" if kind == "sqlite_failure" else kind})

    assert receipt["article_results"] == expected
    assert receipt["media_ids"] == ids
    assert receipt["stored_articles"] == len(ids)
    assert receipt["total_articles"] == len(kinds)
    assert receipt["skipped_articles"] == receipt["duplicate_articles"] == kinds.count("duplicate")
    assert receipt["failed_articles"] == len(kinds) - len(ids) - kinds.count("duplicate")
    if kinds:
        assert len(receipt["errors"] or []) == receipt["failed_articles"]
    else:
        assert receipt["errors"] == ["No articles were returned."]
    if "chunking_state_failed" in kinds:
        assert receipt["warnings"] == ["Article saved but chunking status could not be updated."]
