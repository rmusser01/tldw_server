"""Legacy items and template contexts use scoped, page-level media reads."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.endpoints import items, outputs, outputs_templates
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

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


def _insert_media(db, urls: list[str | None]) -> list[int]:
    """Give every item the same timestamp to exercise the ID tie-breaker."""
    db.execute_many(
        """INSERT INTO Media (url, title, type, content, ingestion_date, content_hash, uuid, last_modified, client_id)
        VALUES (?, ?, 'article', ?, '2026-01-02', ?, ?, '2026-01-03', '42')""",
        [
            (url, f"Article {index}", "x" * 502 if index else "", str(index), str(uuid4()))
            for index, url in enumerate(urls)
        ],
        commit=True,
    )
    return [row["id"] for row in db.execute_query("SELECT id FROM Media ORDER BY id").fetchall()]


async def _list(db, *, domain=None, job_id=None, run_id=None, page=1, size=2):
    """An empty Collections result allows only supported legacy filters."""
    collections = Mock()
    collections.list_content_items.return_value = ([], 0)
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
        current_user=object(),
        db=db,
        collections_db=collections,
    )


@pytest.mark.parametrize("filters", [{"job_id": 0}, {"run_id": 5}])
async def test_unmapped_filters_never_return_legacy_media(media, filters):
    _insert_media(media, ["https://other.example/"])
    result = await _list(media, **filters)
    assert result.total == 0 and result.items == [] and not result.pagination.has_more  # nosec B101


async def test_domain_scopes_count_pages_and_continuation(media):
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
    first = await _list(media, domain="target.example")
    second = await _list(media, domain="target.example", page=2)
    assert first.total == second.total == 3  # nosec B101
    assert first.pagination.has_more and not second.pagination.has_more  # nosec B101
    assert [item.id for item in first.items + second.items] == [ids[3], ids[2], ids[0]]  # nosec B101
    assert all(item.domain == "target.example" for item in first.items + second.items)  # nosec B101
    ipv6 = await _list(media, domain="2001:db8::1")
    assert [item.id for item in ipv6.items] == [ids[6]]  # nosec B101
    missing = await _list(media, domain="absent.example")
    assert missing.total == 0 and missing.items == []  # nosec B101
    unfiltered = await _list(media)
    assert unfiltered.total == len(ids) and unfiltered.items[0].domain == ""  # nosec B101


@pytest.mark.parametrize(("route", "size"), [("items", 200), ("preview", 1000), ("saved", 1000)])
async def test_items_and_template_context_use_page_scoped_reads(media, monkeypatch, tmp_path, route, size):
    ids = _insert_media(media, [f"https://sample.example/{i}" for i in range(size)])
    api.update_keywords_for_media(media, ids[1], ["bravo", "alpha"])
    api.create_document_version(media, ids[1], "old", analysis_content="old")
    api.create_document_version(
        media, ids[1], "new", analysis_content="new", safe_metadata='{"published_at":"2026-01-01"}'
    )
    deleted = api.create_document_version(media, ids[1], "removed", analysis_content="removed")
    media.soft_delete_document_version(deleted["uuid"])
    api.create_document_version(media, ids[2], "version", safe_metadata='{"date":"2025-02-03"}')
    expected = [
        r["id"] for r in media.execute_query("SELECT id FROM Media ORDER BY last_modified DESC, id DESC").fetchall()
    ]
    queries = Mock(wraps=media.execute_query)
    monkeypatch.setattr(media, "execute_query", queries)
    single_version = Mock(return_value=None)
    single_tags = Mock(return_value=[])
    batch = Mock(wraps=api.fetch_keywords_for_media_batch)
    monkeypatch.setattr(api, "get_document_version", single_version)
    monkeypatch.setattr(api, "fetch_keywords_for_media", single_tags)
    monkeypatch.setattr(api, "fetch_keywords_for_media_batch", batch)
    if route == "items":
        result = await _list(media, size=size)
        rows = [item.model_dump() for item in result.items]
    else:
        cdb = Mock()
        template = SimpleNamespace(id=1, name="Test", type="briefing", format="md", body="{{ items|length }}")
        cdb.get_output_template.return_value = template
        user = SimpleNamespace(id=42)
        render = Mock(wraps=outputs_templates.render_output_template)
        if route == "preview":
            monkeypatch.setattr(outputs_templates, "render_output_template", render)
            preview = outputs_templates.TemplatePreviewRequest(template_id=1, item_ids=ids, limit=size)
            response = await outputs_templates.preview_output_template(1, preview, user, cdb, media)
            assert response.rendered == str(size)  # nosec B101
        else:
            monkeypatch.setattr(outputs._outputs_service, "render_output_template", render)
            monkeypatch.setattr(outputs, "_outputs_dir_for_user", lambda uid: tmp_path)
            monkeypatch.setattr(
                outputs._outputs_service, "_resolve_output_path_for_user", lambda uid, name: tmp_path / name
            )
            cdb.create_output_artifact.return_value = SimpleNamespace(
                id=2,
                title=template.name,
                type=template.type,
                storage_path="test.md",
                media_item_id=None,
                created_at="2026-01-02",
            )
            request = outputs.OutputCreateRequest(template_id=1, item_ids=ids)
            await outputs.create_output(request, user, cdb, media)
            output_name = cdb.create_output_artifact.call_args.kwargs["storage_path"]
            assert (tmp_path / output_name).read_text() == str(size)  # nosec B101
        rows = render.call_args.args[1]["items"]
    assert [row["id"] for row in rows] == expected  # nosec B101
    assert single_version.call_count == single_tags.call_count == 0  # nosec B101
    batch.assert_called_once()
    sql = [call.args[0].lower() for call in queries.call_args_list]
    assert sum("documentversions" in query for query in sql) == 1  # nosec B101
    assert sum("mediakeywords" in query for query in sql) == 1  # nosec B101
    by_id = {row["id"]: row for row in rows}
    blank, latest, no_analysis, missing = [by_id[mid] for mid in ids[:4]]
    assert latest["tags"] == ["alpha", "bravo"] and latest["summary"] == "new"  # nosec B101
    assert latest["published_at"] == "2026-01-01" and no_analysis["published_at"] == "2025-02-03"  # nosec B101
    assert no_analysis["summary"] == missing["summary"] == "x" * 500 + "..."  # nosec B101
    assert missing["tags"] == []  # nosec B101
    if route == "items":
        assert blank["summary"] is None and missing["published_at"] is None  # nosec B101
        assert latest["status"] == "saved" and latest["type"] == "article"  # nosec B101
    else:
        # Templates only use string ingestion dates. PostgreSQL returns a datetime.
        fallback = "2026-01-02" if media.backend_type == BackendType.SQLITE else ""
        assert blank["summary"] == "" and missing["published_at"] == fallback  # nosec B101
        assert set(latest) == {"id", "title", "url", "domain", "summary", "published_at", "tags"}  # nosec B101
