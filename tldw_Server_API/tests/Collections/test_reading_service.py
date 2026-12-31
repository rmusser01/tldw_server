from __future__ import annotations

import importlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

import tldw_Server_API.app.core.Collections.reading_service as reading_service_module
from tldw_Server_API.app.core.Collections.reading_importers import ReadingImportItem
from tldw_Server_API.app.core.Collections.reading_service import ReadingService, _contains_html_tag
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Web_Scraping.url_utils import normalize_for_crawl

TEST_USER_ID = 456
pytestmark = pytest.mark.unit


@pytest.fixture()
def reading_env(monkeypatch, tmp_path: Path):
    """Give each test a distinct root even when a previous user connection is still cached."""
    base_dir = tmp_path
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("TEST_MODE", "1")
    try:
        yield base_dir
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_contains_html_tag_basic_cases():
    assert _contains_html_tag("<a>hello</a>") is True
    assert _contains_html_tag("<A>") is True
    assert _contains_html_tag("plain text") is False
    assert _contains_html_tag("<>") is False
    assert _contains_html_tag("<1>") is False
    assert _contains_html_tag("<a") is False


@hyp_settings(max_examples=50)
@given(
    value=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126, blacklist_characters=">"),
        max_size=200,
    )
)
def test_contains_html_tag_false_without_gt(value):
    assert _contains_html_tag(value) is False


@pytest.mark.asyncio
async def test_reading_save_and_list(reading_env):
    service = ReadingService(TEST_USER_ID)
    result = await service.save_url(
        url="https://example.org/article",
        tags=["reading", "demo"],
        status="saved",
        favorite=True,
        title_override="Reading Demo",
        summary_override="Example reading summary.",
        content_override="Example reading content body.",
        notes="Example reading notes.",
    )

    assert result.item.title == "Reading Demo"
    assert result.item.favorite is True
    assert set(result.item.tags) == {"reading", "demo"}
    assert result.item.notes == "Example reading notes."

    rows, total = service.list_items(page=1, size=10)
    assert total >= 1
    assert any(row.title == "Reading Demo" for row in rows)

    coll_db = CollectionsDatabase.for_user(TEST_USER_ID)
    items, count = coll_db.list_content_items(origin="reading", q="Reading")
    assert count >= 1
    assert any(it.title == "Reading Demo" for it in items)


def test_reading_list_page_uses_one_snapshot_during_concurrent_insert(
    reading_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count, rows, and tags never straddle a concurrent Reading write."""
    user_id = TEST_USER_ID + 40
    coll_db = CollectionsDatabase.for_user(user_id)
    for index in range(21):
        coll_db.upsert_content_item(
            origin="reading",
            url=f"https://example.org/snapshot-{index}",
            canonical_url=f"https://example.org/snapshot-{index}",
            domain="example.org",
            title=f"Snapshot {index:02d}",
            summary=None,
            content_hash=None,
            word_count=None,
            published_at=None,
            status="saved",
            tags=["before"],
        )

    before_rows, before_total = coll_db.list_content_items(
        origin="reading",
        page=1,
        size=20,
        sort="created_desc",
    )
    before_ids = tuple(row.id for row in before_rows)
    assert before_total == 21

    count_read = threading.Event()
    writer_committed = threading.Event()
    writer_errors: list[BaseException] = []
    db_path = DatabasePaths.get_media_db_path(user_id)
    with sqlite3.connect(db_path) as setup_connection:
        setup_connection.execute("PRAGMA journal_mode=WAL")

    def insert_newest_item() -> None:
        if not count_read.wait(5):
            writer_errors.append(AssertionError("reader did not reach count query"))
            writer_committed.set()
            return

        params = (
            str(user_id),
            "reading",
            "https://example.org/snapshot-new",
            "https://example.org/snapshot-new",
            "Snapshot newest",
            "saved",
            0,
            "9999-01-01T00:00:00+00:00",
            "9999-01-01T00:00:00+00:00",
        )

        try:
            with sqlite3.connect(db_path, isolation_level=None, timeout=1) as connection:
                connection.execute(
                    """
                    INSERT INTO content_items (
                        user_id, origin, url, canonical_url, title, status, favorite,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
        except BaseException as exc:  # noqa: BLE001 - retained for the test thread
            writer_errors.append(exc)
        finally:
            writer_committed.set()

    original_execute = coll_db.backend.execute
    intercepted_count = False

    def interleaved_execute(
        query: str,
        params: Any = None,
        connection: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Pause after count so the writer commits between page reads."""
        nonlocal intercepted_count
        result = original_execute(query, params, connection=connection, **kwargs)
        if not intercepted_count and "SELECT COUNT(*) AS cnt" in query and "content_items" in query:
            intercepted_count = True
            count_read.set()
            if not writer_committed.wait(5):
                raise AssertionError("writer did not commit the concurrent insert")
        return result

    writer = threading.Thread(target=insert_newest_item, daemon=True)
    writer.start()
    monkeypatch.setattr(coll_db.backend, "execute", interleaved_execute)
    rows, total = coll_db.list_content_items(
        origin="reading",
        page=1,
        size=20,
        sort="created_desc",
    )
    writer.join(timeout=5)

    after_rows, after_total = coll_db.list_content_items(
        origin="reading",
        page=1,
        size=20,
        sort="created_desc",
    )
    assert writer.is_alive() is False
    assert writer_errors == []
    assert after_total == 22
    assert (total, tuple(row.id for row in rows)) == (21, before_ids)


def test_reading_list_snapshot_preserves_outer_sqlite_transaction(
    reading_env: Path,
) -> None:
    """A nested public list read must not own or roll back its caller's write."""
    coll_db = CollectionsDatabase.for_user(TEST_USER_ID + 43)
    url = "https://example.org/outer-transaction"

    with coll_db.transaction():
        coll_db.upsert_content_item(
            origin="reading",
            url=url,
            canonical_url=url,
            domain="example.org",
            title="Outer transaction",
            summary=None,
            content_hash=None,
            word_count=None,
            published_at=None,
            status="saved",
            favorite=False,
            tags=[],
        )

        rows, total = coll_db.list_content_items(origin="reading", page=1, size=20)

        assert total == 1
        assert rows[0].title == "Outer transaction"

    persisted, persisted_total = coll_db.list_content_items(
        origin="reading",
        page=1,
        size=20,
    )
    assert persisted_total == 1
    assert persisted[0].url == url


def test_reading_list_snapshot_reuses_transaction_connection_for_tags(
    reading_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count, page, and tag reads all use one pinned connection."""
    coll_db = CollectionsDatabase.for_user(TEST_USER_ID + 41)
    coll_db.upsert_content_item(
        origin="reading",
        url="https://example.org/snapshot-tags",
        canonical_url="https://example.org/snapshot-tags",
        domain="example.org",
        title="Snapshot tags",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
        status="saved",
        tags=["snapshot"],
    )

    original_execute = coll_db.backend.execute
    observed_connections: list[object | None] = []

    def tracked_execute(
        query: str,
        params: Any = None,
        connection: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Record the connection used by each snapshot query."""
        normalized = " ".join(query.split())
        if (
            "SELECT COUNT(*) AS cnt" in normalized
            or ("FROM content_items ci" in normalized and "LIMIT ? OFFSET ?" in normalized)
            or "FROM content_item_tags cit" in normalized
        ):
            observed_connections.append(connection)
        return original_execute(query, params, connection=connection, **kwargs)

    monkeypatch.setattr(coll_db.backend, "execute", tracked_execute)

    rows, total = coll_db.list_content_items(origin="reading", page=1, size=20)

    assert total == 1
    assert rows[0].tags == ["snapshot"]
    assert len(observed_connections) == 3
    assert observed_connections[0] is not None
    assert all(connection is observed_connections[0] for connection in observed_connections)


def test_reading_list_snapshot_requests_repeatable_read_on_postgres(
    reading_env: Path,
) -> None:
    """PostgreSQL pages explicitly request one repeatable read snapshot."""
    coll_db = CollectionsDatabase.for_user(TEST_USER_ID + 42)
    coll_db.upsert_content_item(
        origin="reading",
        url="https://example.org/snapshot-postgres",
        canonical_url="https://example.org/snapshot-postgres",
        domain="example.org",
        title="Snapshot postgres",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
        status="saved",
        tags=[],
    )
    sqlite_backend = coll_db.backend

    class LifecycleConnection:
        """Record PostgreSQL-style snapshot lifecycle calls."""

        def __init__(self) -> None:
            """Initialize lifecycle counters and failure controls."""
            self.scope_query_open = True
            self.commits = 0
            self.rollbacks = 0
            self._autocommit = False
            self.autocommit_changes: list[bool] = []
            self.snapshot_statements: list[str] = []
            self.rollback_error = False

        @property
        def autocommit(self) -> bool:
            """Return the simulated autocommit state."""
            return self._autocommit

        @autocommit.setter
        def autocommit(self, value: bool) -> None:
            """Record each simulated autocommit transition."""
            self._autocommit = value
            self.autocommit_changes.append(value)

        def commit(self) -> None:
            """Record scope-query transaction cleanup."""
            self.commits += 1
            self.scope_query_open = False

        def rollback(self) -> None:
            """Record snapshot rollback or raise the controlled cleanup error."""
            self.rollbacks += 1
            if self.rollback_error:
                raise RuntimeError("cleanup failed")

        def cursor(self) -> Any:
            """Return a minimal cursor that records the explicit BEGIN."""
            connection = self

            class Cursor:
                """Implement the cursor context used by the snapshot helper."""

                def __enter__(self) -> Cursor:
                    """Enter the simulated cursor context."""
                    return self

                def __exit__(
                    self,
                    exc_type: Any,
                    exc: Any,
                    traceback: Any,
                ) -> None:
                    """Exit the simulated cursor context."""
                    return None

                def execute(self, query: str) -> None:
                    """Validate and record the explicit snapshot statement."""
                    normalized = " ".join(query.split())
                    if connection.scope_query_open:
                        raise RuntimeError("BEGIN before scope commit")
                    if not connection.autocommit:
                        raise RuntimeError("psycopg would emit a plain BEGIN first")
                    connection.snapshot_statements.append(normalized)

            return Cursor()

    class LifecyclePool:
        """Return one instrumented connection and record its release."""

        def __init__(self, connection: LifecycleConnection) -> None:
            """Initialize the pool around the instrumented connection."""
            self.connection = connection
            self.returned: list[LifecycleConnection] = []

        def get_connection(self) -> LifecycleConnection:
            """Return the instrumented connection."""
            return self.connection

        def return_connection(self, connection: LifecycleConnection) -> None:
            """Record that the snapshot returned its connection."""
            self.returned.append(connection)

    class PostgreSQLModeBackend:
        """Proxy SQLite queries through a PostgreSQL lifecycle surface."""

        backend_type = BackendType.POSTGRESQL

        def __init__(self) -> None:
            """Initialize the proxy connection, pool, and failure control."""
            self.connection = LifecycleConnection()
            self.pool = LifecyclePool(self.connection)
            self.fail_execute = False

        def get_pool(self) -> LifecyclePool:
            """Return the instrumented lifecycle pool."""
            return self.pool

        def execute(
            self,
            query: str,
            params: Any = None,
            connection: Any = None,
            **kwargs: Any,
        ) -> Any:
            """Delegate data reads or raise the controlled primary failure."""
            if self.fail_execute:
                raise ValueError("primary failure")
            return sqlite_backend.execute(query, params, **kwargs)

    proxy = PostgreSQLModeBackend()
    coll_db._backend = proxy

    rows, total = coll_db.list_content_items(origin="reading", page=1, size=20)

    assert total == 1
    assert rows[0].title == "Snapshot postgres"
    assert proxy.connection.commits == 1
    assert proxy.connection.rollbacks == 1
    assert proxy.connection.autocommit_changes == [True, False]
    assert proxy.connection.autocommit is False
    assert proxy.pool.returned == [proxy.connection]
    assert proxy.connection.snapshot_statements == [
        "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
    ]

    proxy.fail_execute = True
    proxy.connection.rollback_error = True
    with pytest.raises(ValueError, match="primary failure"):
        coll_db.list_content_items(origin="reading", page=1, size=20)
    assert proxy.connection.autocommit is False
    assert proxy.pool.returned == [proxy.connection, proxy.connection]


@pytest.mark.asyncio
async def test_reading_save_bounds_metadata_text(reading_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Saving long reading content stores bounded metadata text with diagnostics."""
    monkeypatch.setattr(reading_service_module, "READING_CONTENT_METADATA_MAX_CHARS", 24)
    service = ReadingService(TEST_USER_ID + 20)
    content = "A" * 100

    result = await service.save_url(
        url="https://example.org/large-metadata",
        title_override="Large Metadata",
        content_override=content,
    )

    metadata = json.loads(result.item.metadata_json or "{}")
    assert len(metadata["text"]) <= 24
    assert metadata["text_truncated"] is True
    assert metadata["text_char_count"] == len(content)


@pytest.mark.asyncio
async def test_reading_save_merges_tags_on_duplicate(reading_env):
    service = ReadingService(TEST_USER_ID + 10)
    first = await service.save_url(
        url="https://example.org/dupe",
        tags=["alpha"],
        status="saved",
        favorite=False,
        title_override="Dupe Item",
        content_override="Dupe content body.",
    )
    assert set(first.item.tags) == {"alpha"}

    second = await service.save_url(
        url="https://example.org/dupe",
        tags=["beta"],
        status="saved",
        favorite=False,
        title_override="Dupe Item",
        content_override="Dupe content body.",
    )
    assert set(second.item.tags) == {"alpha", "beta"}


@pytest.mark.asyncio
async def test_reading_status_is_normalized_on_save_and_update(reading_env: Path) -> None:
    """Invalid save/update reading statuses normalize to the default status."""
    service = ReadingService(TEST_USER_ID + 21)
    saved = await service.save_url(
        url="https://example.org/status-normalized",
        status="not-a-status",
        title_override="Status Normalized",
        content_override="Status body.",
    )
    assert saved.item.status == "saved"

    updated = service.update_item(saved.item.id, status="also-invalid")
    assert updated.status == "saved"


@pytest.mark.asyncio
async def test_reading_update_status_and_filters(reading_env):
    service = ReadingService(TEST_USER_ID + 1)
    save_result = await service.save_url(
        url="https://example.org/update",
        tags=["initial"],
        status="saved",
        favorite=False,
        title_override="Update Item",
        content_override="Initial content body",
    )

    updated = service.update_item(
        item_id=save_result.item.id,
        status="read",
        favorite=False,
        tags=["archive"],
        notes="Updated notes text.",
    )
    assert updated.status == "saved" and updated.is_read
    assert updated.favorite is False
    assert updated.tags == ["archive"]
    assert updated.notes == "Updated notes text."

    rows, total = service.list_items(status=["read"], page=1, size=10)
    assert total >= 1
    assert any(row.id == save_result.item.id for row in rows)


def test_reading_service_uses_focused_helpers(reading_env: Path) -> None:
    """ReadingService wires focused archive and import helper services."""
    service = ReadingService(TEST_USER_ID + 22)

    assert type(service._archive_service).__name__ == "ReadingArchiveService"
    assert type(service._import_service).__name__ == "ReadingImportService"


def test_reading_import_items_normalize_domain_and_read_at(reading_env):
    service = ReadingService(TEST_USER_ID + 11)
    result = service.import_items(
        items=[
            ReadingImportItem(
                url="https://example.org/path/to-article/?utm_source=newsletter",
                title=None,
                tags=["ImportTag"],
                status="read",
                favorite=False,
                notes=None,
                read_at=None,
                metadata={},
            )
        ]
    )

    assert result.imported == 1
    rows, total = service.list_items(page=1, size=10)
    assert total == 1
    row = rows[0]
    assert row.url == "https://example.org/path/to-article"
    assert row.canonical_url == "https://example.org/path/to-article"
    assert row.domain == "example.org"
    assert row.status == "saved" and row.is_read
    assert row.read_at is not None


def test_reading_import_skips_non_http_urls(reading_env: Path) -> None:
    """Reading imports skip unsupported URL schemes while preserving valid rows."""
    service = ReadingService(TEST_USER_ID + 23)
    result = service.import_items(
        items=[
            ReadingImportItem(
                url="javascript:alert(1)",
                title="Bad link",
                tags=[],
                status="saved",
                favorite=False,
                notes=None,
                read_at=None,
                metadata={},
            ),
            ReadingImportItem(
                url="https://example.org/good",
                title="Good link",
                tags=[],
                status="saved",
                favorite=False,
                notes=None,
                read_at=None,
                metadata={},
            ),
        ]
    )

    rows, total = service.list_items(page=1, size=10)
    assert result.skipped == 1
    assert total == 1
    assert rows[0].url == "https://example.org/good"


@pytest.mark.asyncio
async def test_reading_save_triggers_embedding(reading_env, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "0")

    captured = {}

    async def fake_enqueue_embeddings_job_for_item(**kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Collections.reading_service.enqueue_embeddings_job_for_item",
        fake_enqueue_embeddings_job_for_item,
    )

    service = ReadingService(TEST_USER_ID + 2)
    await service.save_url(
        url="https://example.org/embed",
        tags=["embed"],
        status="saved",
        favorite=False,
        title_override="Embed Item",
        content_override="Embedding content body",
    )

    assert "kwargs" in captured
    assert captured["kwargs"]["user_id"] == TEST_USER_ID + 2
    assert "Embedding content body" in captured["kwargs"]["content"]
    metadata = captured["kwargs"]["metadata"]
    assert metadata["origin"] == "reading"
    assert metadata["item_id"] == captured["kwargs"]["item_id"]
    assert metadata["url"] == "https://example.org/embed"
    assert metadata["canonical_url"] == "https://example.org/embed"
    assert metadata["title"] == "Embed Item"


@pytest.mark.asyncio
async def test_reading_save_dedupes_canonical_url(reading_env, monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {"content-type": "text/html", "content-length": "512"}
        url = "https://example.org/article"

        def close(self):
            return None

    async def fake_afetch(**_kwargs):
        return FakeResponse()

    async def fake_scrape_article(url: str, custom_cookies=None):
        return {
            "url": url,
            "title": "Example Article",
            "content": "Example content body",
            "summary": "Example summary",
            "author": "Example Author",
            "extraction_successful": True,
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Collections.reading_service.afetch",
        fake_afetch,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Web_Scraping.orchestration.scrape_article",
        fake_scrape_article,
    )

    service = ReadingService(TEST_USER_ID + 3)
    first = await service.save_url(
        url="https://example.org/article?utm_source=alpha",
        tags=["dedupe"],
    )
    second = await service.save_url(
        url="https://example.org/article?utm_source=beta",
        tags=["dedupe"],
    )

    assert first.item.id == second.item.id
    assert first.created is True
    assert second.created is False


@pytest.mark.asyncio
async def test_reading_save_routes_non_html_to_ingestion(reading_env, monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {"content-type": "application/pdf", "content-length": "1024"}
        url = "https://example.org/document.pdf"

        def close(self):
            return None

    async def fake_afetch(**_kwargs):
        return FakeResponse()

    called = {}

    async def fake_process_document_like_item(*_args, **kwargs):
        called["media_type"] = kwargs.get("media_type")
        return {
            "status": "Success",
            "content": "PDF content body",
            "summary": "PDF summary",
            "metadata": {"title": "PDF Title", "author": "PDF Author"},
            "db_id": 42,
            "media_uuid": "media-uuid-42",
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Collections.reading_service.afetch",
        fake_afetch,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.persistence.process_document_like_item",
        fake_process_document_like_item,
    )

    service = ReadingService(TEST_USER_ID + 4)
    result = await service.save_url(
        url="https://example.org/document.pdf",
        tags=["doc"],
    )

    assert called["media_type"] == "pdf"
    assert result.item.media_id == 42
    assert result.item.title == "PDF Title"
    metadata = json.loads(result.item.metadata_json or "{}")
    assert metadata["media_uuid"] == "media-uuid-42"
    assert metadata["content_type"] == "application/pdf"


@pytest.mark.asyncio
async def test_reading_save_records_fetch_error(reading_env, monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {"content-type": "text/html", "content-length": "512"}
        url = "https://example.org/bad"

        def close(self):
            return None

    async def fake_afetch(**_kwargs):
        return FakeResponse()

    async def fake_scrape_article(url: str, custom_cookies=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Collections.reading_service.afetch",
        fake_afetch,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Web_Scraping.orchestration.scrape_article",
        fake_scrape_article,
    )

    service = ReadingService(TEST_USER_ID + 5)
    result = await service.save_url(url="https://example.org/bad")

    assert result.item.title == "https://example.org/bad"
    metadata = json.loads(result.item.metadata_json or "{}")
    assert "fetch_error" in metadata


@pytest.mark.asyncio
async def test_archive_mode_always_creates_archive_artifact(reading_env, monkeypatch):
    monkeypatch.setenv("READING_ARCHIVE_ON_SAVE_DEFAULT", "0")
    service = ReadingService(TEST_USER_ID + 8)

    result = await service.save_url(
        url="https://example.org/archive-always",
        title_override="Archive Always",
        content_override="Archive body text",
        archive_mode="always",
    )

    assert result.archive_requested is True
    assert result.archive_output_id is not None
    metadata = json.loads(result.item.metadata_json or "{}")
    assert metadata.get("archive_requested") is True
    assert metadata.get("has_archive_copy") is True

    rows, total = service.collections.list_output_artifacts(
        type_="reading_archive",
        limit=10,
        offset=0,
    )
    assert total >= 1
    assert any(row.id == result.archive_output_id for row in rows)


@pytest.mark.asyncio
async def test_archive_mode_never_overrides_enabled_default(reading_env, monkeypatch):
    monkeypatch.setenv("READING_ARCHIVE_ON_SAVE_DEFAULT", "1")
    service = ReadingService(TEST_USER_ID + 9)

    result = await service.save_url(
        url="https://example.org/archive-never",
        title_override="Archive Never",
        content_override="Archive body text",
        archive_mode="never",
    )

    assert result.archive_requested is False
    assert result.archive_output_id is None
    metadata = json.loads(result.item.metadata_json or "{}")
    assert metadata.get("archive_requested") is False

    rows, total = service.collections.list_output_artifacts(
        type_="reading_archive",
        limit=10,
        offset=0,
    )
    assert total == 0
    assert rows == []


def test_archive_env_values_fallback_on_invalid(monkeypatch):
    monkeypatch.setenv("READING_ARCHIVE_MAX_BYTES", "not-a-number")
    monkeypatch.setenv("READING_ARCHIVE_RETENTION_DAYS", "oops")
    reloaded = importlib.reload(reading_service_module)
    try:
        assert reloaded.READING_ARCHIVE_MAX_BYTES == 5 * 1024 * 1024
        assert reloaded.READING_ARCHIVE_RETENTION_DAYS == 30
    finally:
        monkeypatch.setenv("READING_ARCHIVE_MAX_BYTES", str(5 * 1024 * 1024))
        monkeypatch.setenv("READING_ARCHIVE_RETENTION_DAYS", "30")
        importlib.reload(reading_service_module)


@pytest.mark.asyncio
async def test_archive_creation_uses_asyncio_to_thread_for_fs_io(reading_env, monkeypatch):
    service = ReadingService(TEST_USER_ID + 12)
    output_dir = reading_service_module.DatabasePaths.get_user_outputs_dir(service.user_id)
    loop_thread = threading.get_ident()
    directory_threads = []
    write_threads = []
    mkdir = Path.mkdir
    write_text = Path.write_text

    def observe_mkdir(path, *args, **kwargs):
        if path == output_dir:
            directory_threads.append(threading.get_ident())
        return mkdir(path, *args, **kwargs)

    def observe_write(path, *args, **kwargs):
        if path.parent == output_dir:
            write_threads.append(threading.get_ident())
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", observe_mkdir)
    monkeypatch.setattr(Path, "write_text", observe_write)

    result = await service.save_url(
        url="https://example.org/archive-threaded",
        title_override="Archive Threaded",
        content_override="Archive body text",
        archive_mode="always",
    )

    assert result.archive_output_id is not None
    assert directory_threads and loop_thread not in directory_threads
    assert write_threads and loop_thread not in write_threads


@pytest.mark.asyncio
async def test_archive_metadata_update_failure_is_reported(reading_env, monkeypatch):
    service = ReadingService(TEST_USER_ID + 13)

    def fail_update_content_item(*_args, **_kwargs):
        raise RuntimeError("metadata-db-down")

    monkeypatch.setattr(service.collections, "update_content_item", fail_update_content_item)

    result = await service.save_url(
        url="https://example.org/archive-metadata-fail",
        title_override="Archive Metadata Failure",
        content_override="Archive body text",
        archive_mode="always",
    )

    assert result.archive_requested is True
    assert result.archive_error is not None
    assert "archive_metadata_update_failed" in result.archive_error


@pytest.mark.asyncio
async def test_reading_save_sanitizes_html_content(reading_env, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "0")

    captured = {}

    async def fake_enqueue_embeddings_job_for_item(**kwargs):
        captured["content"] = kwargs.get("content")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Collections.reading_service.enqueue_embeddings_job_for_item",
        fake_enqueue_embeddings_job_for_item,
    )

    service = ReadingService(TEST_USER_ID + 6)
    await service.save_url(
        url="https://example.org/sanitize",
        content_override="<html><body>Hello<script>alert(1)</script></body></html>",
    )

    assert "content" in captured
    assert "alert" not in captured["content"]
    assert "Hello" in captured["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "user_offset"),
    [
        ("C++/Rust: Intro? [Guide]", 7),
        ("C++/Rust (Intro)", 8),
        ('C++/Rust "Intro"', 9),
        ("C++/Rust Intro*", 10),
    ],
)
async def test_reading_search_handles_punctuation(
    reading_env,
    query: str,
    user_offset: int,
):
    service = ReadingService(TEST_USER_ID + user_offset)
    saved = await service.save_url(
        url=f"https://example.org/punct-{user_offset}",
        tags=["c++", "rust"],
        status="saved",
        favorite=False,
        title_override=query,
        content_override="Content about C++ and Rust.",
    )

    coll_db = CollectionsDatabase.for_user(TEST_USER_ID + user_offset)
    items, total = coll_db.list_content_items(origin="reading", q=query)
    assert total >= 1
    assert any(item.id == saved.item.id for item in items)


@hyp_settings(max_examples=50)
@given(
    path=st.from_regex(r"[a-zA-Z0-9/_-]{1,30}", fullmatch=True),
    params=st.dictionaries(
        keys=st.from_regex(r"[a-zA-Z0-9_]{1,8}", fullmatch=True),
        values=st.from_regex(r"[a-zA-Z0-9_-]{0,8}", fullmatch=True),
        max_size=5,
    ),
)
def test_normalize_for_crawl_idempotent(path, params):
    base_url = "https://example.org"
    path = f"/{path.lstrip('/')}"
    url = f"{base_url}{path}"
    if params:
        url = f"{url}?{urlencode(params)}"
    normalized = normalize_for_crawl(url, url)
    assert normalize_for_crawl(normalized, normalized) == normalized


@pytest.mark.asyncio
async def test_reingestion_preserves_archive_and_explicit_unread(reading_env: Path) -> None:
    """Historical reads cannot replace the user's current unread or archive decision."""
    service = ReadingService(TEST_USER_ID + 45)
    url = "https://example.org/archive"
    original = await service.save_url(url=url, content_override="original", status="archived")
    service.update_item(original.item.id, is_read=False)
    service.import_items(
        items=[
            ReadingImportItem(
                url=url,
                title="Imported",
                tags=[],
                status="read",
                favorite=False,
                notes=None,
                read_at="2025-01-02T01:00:00+00:00",
                metadata={},
            )
        ]
    )
    current = service.get_item(original.item.id)
    assert current.status == "archived"
    assert current.read_at is None and current.read_version == 1
    saved = await service.save_url(url=url, content_override="refresh")
    assert saved.item.status == "archived" and not saved.item.is_read
    read = await service.save_url(url=url, content_override="refresh", status="read")
    assert read.item.status == "archived" and read.item.is_read and read.item.read_version == 2


@pytest.mark.asyncio
async def test_fresh_read_save_cannot_select_a_different_article_by_hash(reading_env: Path) -> None:
    """Only an explicitly selected article can receive a read transition."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict

    service = ReadingService(TEST_USER_ID + 46)
    first = await service.save_url(url="https://example.org/read", content_override="matching text", status="read")
    assert first.item.status == "saved" and first.item.read_version == 1 and first.item.is_read
    with pytest.raises(ReaderConflict):
        await service.save_url(url="https://example.org/different", content_override="matching text", status="unread")
    unchanged = service.get_item(first.item.id)
    assert unchanged.url == first.item.url and unchanged.read_version == 1 and unchanged.is_read
