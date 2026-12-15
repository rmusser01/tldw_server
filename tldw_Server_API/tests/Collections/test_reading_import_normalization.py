from contextlib import contextmanager
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.Collections.reading_importers import (
    ReadingImportItem,
    normalize_import_items,
)
from tldw_Server_API.app.core.Collections.reading_service import ReadingImportService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Web_Scraping.url_utils import normalize_for_crawl


def test_normalize_import_items_merges_equivalent_urls():
    items = [
        ReadingImportItem(
            url="HTTPS://Example.COM:443/article/?utm_source=a#top",
            title=None,
            tags=["AI"],
            status="saved",
            favorite=False,
            notes=None,
            read_at=None,
            metadata={"import_source": "pocket"},
        ),
        ReadingImportItem(
            url="https://example.com/article?utm_source=b",
            title="Explicit Title",
            tags=["ai", "Research"],
            status="read",
            favorite=True,
            notes="important",
            read_at="2026-02-20T10:00:00+00:00",
            metadata={"import_source": "instapaper"},
        ),
    ]

    normalized = normalize_import_items(items)
    assert len(normalized) == 1
    merged = normalized[0]
    assert merged.url == "https://example.com/article"
    assert merged.title == "Explicit Title"
    assert merged.status == "read"
    assert merged.favorite is True
    assert merged.tags == ["AI", "Research"]
    assert merged.notes == "important"
    assert merged.metadata["import_normalized_url"] == "https://example.com/article"


def test_normalize_import_items_derives_title_from_url_when_missing():
    items = [
        ReadingImportItem(
            url="https://example.com/deep-dive_on-testing",
            title=None,
            tags=[],
            status=None,
            favorite=False,
            notes=None,
            read_at=None,
            metadata={},
        )
    ]

    normalized = normalize_import_items(items)
    assert len(normalized) == 1
    assert normalized[0].title == "deep dive on testing"
    assert normalized[0].status == "saved"


def _case_variant_items() -> list[ReadingImportItem]:
    base = ReadingImportItem(
        url="https://example.com/News?key=AbC",
        title=None,
        tags=["First"],
        status="saved",
        favorite=False,
        notes=None,
        read_at=None,
        metadata={},
    )
    return [
        base,
        replace(
            base,
            url="HTTPS://Example.COM:443/News/?utm_source=x&key=AbC#top",
            title="Alias title",
            tags=["Second"],
            status="read",
            favorite=True,
            notes="Alias note",
        ),
        replace(base, url="https://example.com/news?key=AbC", tags=["Path"]),
        replace(base, url="https://example.com/News?key=abc", tags=["Value"]),
        replace(base, url="https://example.com/News?Key=AbC", tags=["Key"]),
        replace(base, url="https://example.com:8443/News?key=AbC", tags=["Port"]),
    ]


_EXPECTED_TAGS = {
    "https://example.com/News?key=AbC": ["First", "Second"],
    "https://example.com/news?key=AbC": ["Path"],
    "https://example.com/News?key=abc": ["Value"],
    "https://example.com/News?Key=AbC": ["Key"],
    "https://example.com:8443/News?key=AbC": ["Port"],
}


def test_batch_keeps_case_sensitive_resources_and_merges_only_canonical_aliases():
    normalized = normalize_import_items(_case_variant_items())
    assert [(item.url, item.tags) for item in normalized] == list(_EXPECTED_TAGS.items())  # nosec B101
    assert normalized[0].metadata["import_normalized_url"] == normalized[0].url  # nosec B101
    assert (normalized[0].title, normalized[0].status, normalized[0].favorite, normalized[0].notes) == (  # nosec B101
        "Alias title",
        "read",
        True,
        "Alias note",
    )


@pytest.mark.integration
@pytest.mark.parametrize("backend_type", [BackendType.SQLITE, BackendType.POSTGRESQL])
def test_reading_import_identity_survives_reopen_and_repeat(backend_type, request, tmp_path):
    config = (
        DatabaseConfig(backend_type=backend_type, sqlite_path=str(tmp_path / "reading.db"))
        if backend_type == BackendType.SQLITE
        else request.getfixturevalue("pg_database_config")
    )

    @contextmanager
    def open_store():
        # Own each pool so reopening uses a fresh connection to the same store.
        backend = SQLiteBackend(config) if backend_type == BackendType.SQLITE else PostgreSQLBackend(config)
        try:
            yield CollectionsDatabase.from_backend("1", backend)
        finally:
            backend.get_pool().close_all()

    source = _case_variant_items()
    urls = list(_EXPECTED_TAGS)
    with open_store() as store:
        result = ReadingImportService(collections=store, normalize_url=normalize_for_crawl).import_items(items=source)
        assert (result.imported, result.updated, result.errors) == (5, 0, [])  # nosec B101
        ids = [store.get_content_item_by_url(url).id for url in urls]
        assert len(set(ids)) == len(urls)  # nosec B101
    with open_store() as reopened:
        items = [reopened.get_content_item_by_url(url) for url in urls]
        assert [item.id for item in items] == ids  # nosec B101
        assert [set(item.tags) for item in items] == [set(tags) for tags in _EXPECTED_TAGS.values()]  # nosec B101
        assert [item.status for item in items] == ["read", "saved", "saved", "saved", "saved"]  # nosec B101
        repeated = ReadingImportService(collections=reopened, normalize_url=normalize_for_crawl).import_items(
            items=source
        )
        assert (repeated.imported, repeated.updated, repeated.errors) == (0, 5, [])  # nosec B101
        assert [reopened.get_content_item_by_url(url).id for url in urls] == ids  # nosec B101
