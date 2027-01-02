"""Legacy items and template contexts use scoped, page-level media reads."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.endpoints import items, outputs, outputs_templates
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import reset_scope, set_scope

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def media(request, tmp_path):
    """Use the production media facade and the project's isolated database fixture."""
    backend = None
    if request.param == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(str(tmp_path / "items.db"), client_id="42", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend:
            backend.get_pool().close_all()


@pytest.fixture
def collections_store(tmp_path, monkeypatch):
    """Use a real SQLite CollectionsDatabase and isolated user outputs directory."""
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda _uid: outputs_dir))
    db = CollectionsDatabase.from_backend(42, backend)
    try:
        yield db, outputs_dir
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


def _insert_media(
    db: MediaDatabase,
    urls: list[str | None],
    *,
    client_id: str = "42",
    owner_user_id: int = 42,
) -> list[int]:
    """Give every item the same timestamp to exercise the ID tie-breaker."""
    before = {row["id"] for row in db.execute_query("SELECT id FROM Media").fetchall()}
    db.execute_many(
        """INSERT INTO Media (url, title, type, content, ingestion_date, content_hash, uuid, last_modified, client_id, owner_user_id)
        VALUES (?, ?, 'article', ?, '2026-01-02', ?, ?, '2026-01-03', ?, ?)""",
        [
            (
                url,
                f"Article {index}",
                "x" * 502 if index else "",
                f"{client_id}:{owner_user_id}:{index}:{uuid4()}",
                str(uuid4()),
                client_id,
                owner_user_id,
            )
            for index, url in enumerate(urls)
        ],
        commit=True,
    )
    return [
        row["id"]
        for row in db.execute_query("SELECT id FROM Media ORDER BY id").fetchall()
        if row["id"] not in before
    ]


async def _list(db: MediaDatabase, collections_db: CollectionsDatabase, *, domain=None, job_id=None, run_id=None, page=1, size=2):
    """Run GET /api/v1/items handler against real Media and Collections databases."""
    return await items.list_items(
        ids=None,
        q=None,
        tags=None,
        domain=domain,
        date_from=None,
        date_to=None,
        status_filter=None,
        favorite=None,
        origin=None,
        job_id=job_id,
        run_id=run_id,
        page=page,
        size=size,
        current_user=SimpleNamespace(id=42),
        db=db,
        collections_db=collections_db,
    )


def _seed_page_media(media: MediaDatabase, size: int) -> tuple[list[int], list[int]]:
    ids = _insert_media(media, [f"https://sample.example/{i}" for i in range(size)])
    api.update_keywords_for_media(media, ids[1], ["bravo", "alpha"])
    api.create_document_version(media, ids[1], "old", analysis_content="old")
    api.create_document_version(
        media, ids[1], "new", analysis_content="new", safe_metadata='{"published_at":"2026-01-01"}'
    )
    deleted = api.create_document_version(media, ids[1], "removed", analysis_content="removed")
    media.soft_delete_document_version(deleted["uuid"])
    api.create_document_version(media, ids[2], "version", safe_metadata='{"published_at":12345,"date":"2025-02-03"}')
    api.create_document_version(media, ids[3], "non-string-date", safe_metadata='{"published_at":"","date":""}')
    expected = [
        r["id"] for r in media.execute_query("SELECT id FROM Media ORDER BY last_modified DESC, id DESC").fetchall()
    ]
    return ids, expected


def _record_media_queries(media: MediaDatabase, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], dict[str, int]]:
    sql_log: list[str] = []
    counts = {"single_version": 0, "single_tags": 0, "batch": 0}
    orig_execute = media.execute_query
    orig_batch = api.fetch_keywords_for_media_batch

    def traced_execute(query, *args, **kwargs):
        sql_log.append(str(query).lower())
        return orig_execute(query, *args, **kwargs)

    def traced_single_version(*_args, **_kwargs):
        counts["single_version"] += 1
        return None

    def traced_single_tags(*_args, **_kwargs):
        counts["single_tags"] += 1
        return []

    def traced_batch(*args, **kwargs):
        counts["batch"] += 1
        return orig_batch(*args, **kwargs)

    monkeypatch.setattr(media, "execute_query", traced_execute)
    monkeypatch.setattr(api, "get_document_version", traced_single_version)
    monkeypatch.setattr(api, "fetch_keywords_for_media", traced_single_tags)
    monkeypatch.setattr(api, "fetch_keywords_for_media_batch", traced_batch)
    return sql_log, counts


@pytest.mark.parametrize("filters", [{"job_id": 0}, {"run_id": 5}])
async def test_unmapped_filters_never_return_legacy_media(media, collections_store, filters):
    collections_db, _ = collections_store
    _insert_media(media, ["https://other.example/"])
    result = await _list(media, collections_db, **filters)
    assert result.total == 0 and result.items == [] and not result.pagination.has_more  # nosec B101


async def test_domain_scopes_count_pages_and_continuation(media, collections_store):
    collections_db, _ = collections_store
    ids = _insert_media(
        media,
        [
            "//target.example/first",
            "https://example.net/?target.example",
            "https://user@TARGET.example:8443/second",
            "https://target.example/third",
            "https://target.example@other.example/",
            "https://sub.target.example/",
            "https://[2001:db8::1]:443/test",
            "relative/path",
            None,
        ],
    )
    if media.backend_type == BackendType.SQLITE:
        _insert_media(media, ["https://target.example/other-tenant"], client_id="99", owner_user_id=99)

    token = set_scope(user_id=42, is_admin=False)
    try:
        first = await _list(media, collections_db, domain="TARGET.example")
        second = await _list(media, collections_db, domain=" target.example ", page=2)
        assert first.total == second.total == 3  # nosec B101
        assert first.pagination.has_more and not second.pagination.has_more  # nosec B101
        assert [item.id for item in first.items + second.items] == [ids[3], ids[2], ids[0]]  # nosec B101
        assert all(item.domain == "target.example" for item in first.items + second.items)  # nosec B101
        ipv6 = await _list(media, collections_db, domain="[2001:db8::1]")
        assert [item.id for item in ipv6.items] == [ids[6]]  # nosec B101
        missing = await _list(media, collections_db, domain="absent.example")
        assert missing.total == 0 and missing.items == []  # nosec B101
        for empty_like in ("[]", "   "):
            empty_res = await _list(media, collections_db, domain=empty_like)
            assert empty_res.total == 0 and empty_res.items == []  # nosec B101
        unfiltered = await _list(media, collections_db)
        assert unfiltered.total == len(ids) and unfiltered.items[0].domain == ""  # nosec B101
    finally:
        reset_scope(token)


async def test_items_route_uses_page_scoped_reads(media, collections_store, monkeypatch):
    collections_db, _ = collections_store
    ids, expected = _seed_page_media(media, 200)
    sql, counts = _record_media_queries(media, monkeypatch)

    result = await _list(media, collections_db, size=200)
    rows = [item.model_dump() for item in result.items]
    assert [row["id"] for row in rows] == expected  # nosec B101
    assert counts == {"single_version": 0, "single_tags": 0, "batch": 1}  # nosec B101
    assert sum("documentversions" in query for query in sql) == 1  # nosec B101
    assert sum("mediakeywords" in query for query in sql) == 1  # nosec B101

    by_id = {row["id"]: row for row in rows}
    blank, latest, no_analysis, non_string_pub, missing = [by_id[mid] for mid in ids[:5]]
    assert latest["tags"] == ["alpha", "bravo"] and latest["summary"] == "new"  # nosec B101
    assert latest["published_at"] == "2026-01-01" and no_analysis["published_at"] == "2025-02-03"  # nosec B101
    assert non_string_pub["published_at"] is None  # nosec B101
    assert no_analysis["summary"] == missing["summary"] == "x" * 500 + "..."  # nosec B101
    assert missing["tags"] == [] and blank["summary"] is None and missing["published_at"] is None  # nosec B101
    assert latest["status"] == "saved" and latest["type"] == "article"  # nosec B101


@pytest.mark.parametrize("route", ["preview", "saved"])
async def test_output_template_routes_use_page_scoped_reads(media, collections_store, monkeypatch, route):
    collections_db, outputs_dir = collections_store
    size = 1000
    ids, expected = _seed_page_media(media, size)
    template = collections_db.create_output_template(
        name=f"test-{route}",
        type_="briefing",
        format_="md",
        body="{{ items | tojson }}",
        description=None,
        is_default=False,
    )
    user = SimpleNamespace(id=42)
    sql, counts = _record_media_queries(media, monkeypatch)

    if route == "preview":
        preview = outputs_templates.TemplatePreviewRequest(template_id=template.id, item_ids=ids, limit=size)
        response = await outputs_templates.preview_output_template(template.id, preview, user, collections_db, media)
        rows = json.loads(response.rendered)
    else:
        request = outputs.OutputCreateRequest(template_id=template.id, item_ids=ids)
        created = await outputs.create_output(request, user, collections_db, media)
        rows = json.loads((outputs_dir / created.storage_path).read_text(encoding="utf-8"))

    assert [row["id"] for row in rows] == expected  # nosec B101
    assert counts == {"single_version": 0, "single_tags": 0, "batch": 1}  # nosec B101
    assert sum("documentversions" in query for query in sql) == 1  # nosec B101
    assert sum("mediakeywords" in query for query in sql) == 1  # nosec B101

    by_id = {row["id"]: row for row in rows}
    blank, latest, no_analysis, non_string_pub, missing = [by_id[mid] for mid in ids[:5]]
    assert latest["tags"] == ["alpha", "bravo"] and latest["summary"] == "new"  # nosec B101
    assert latest["published_at"] == "2026-01-01" and no_analysis["published_at"] == "2025-02-03"  # nosec B101
    assert no_analysis["summary"] == missing["summary"] == "x" * 500 + "..."  # nosec B101
    assert missing["tags"] == []  # nosec B101
    # Templates only use string ingestion dates. PostgreSQL returns a datetime.
    fallback = "2026-01-02" if media.backend_type == BackendType.SQLITE else ""
    assert blank["summary"] == "" and missing["published_at"] == fallback  # nosec B101
    assert non_string_pub["published_at"] == fallback  # nosec B101
    assert set(latest) == {"id", "title", "url", "domain", "summary", "published_at", "tags"}  # nosec B101


async def test_output_template_context_degrades_gracefully_on_media_database_error(
    media, monkeypatch
):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    def _boom(*_args, **_kwargs):
        raise DatabaseError("boom")

    monkeypatch.setattr(media, "execute_query", _boom)
    assert outputs_templates._build_items_context_from_media_ids(media, [1], 10) == []  # nosec B101
