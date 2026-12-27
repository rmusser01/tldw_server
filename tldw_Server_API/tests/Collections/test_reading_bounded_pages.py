"""Bounded Reading List digest and download work through real Collections stores."""

from __future__ import annotations

import io
import json
import tempfile
import weakref
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from starlette.requests import ClientDisconnect

from tldw_Server_API.app.api.v1.endpoints import reading
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
_OWNER = SimpleNamespace(id=1)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path) -> Iterator[CollectionsDatabase]:
    config = (
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "reading.db"))
        if request.param == "sqlite"
        else request.getfixturevalue("pg_database_config")
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield CollectionsDatabase.from_backend(1, backend)
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


async def test_digest_page_only_decodes_and_builds_its_window(db, monkeypatch):
    schedule = "weekly_%'☀"
    metadata = (
        None,
        "{bad",
        "{}",
        '["not an object"]',
        json.dumps({"schedule_id": schedule}, indent=2),
        '{"schedule_id":"other"}',
        '{"schedule_id":17}',
        '{"schedule_id":null}',
        '{"schedule_id":"other"}',
        '{"schedule_id":"other"}',
    )
    db.backend.execute_many(
        """INSERT INTO outputs (id, user_id, type, title, format, storage_path, metadata_json, created_at, deleted)
           VALUES (?, ?, ?, ?, 'md', 'unused', ?, '2026-01-01', ?)""",
        [
            (
                i,
                "2" if i % 10 == 8 else "1",
                "reading_archive" if i % 10 == 9 else "reading_digest",
                str(i),
                metadata[i % 10],
                i % 10 == 7,
            )
            for i in range(1, 10_001)
        ],
    )
    execute = db.backend.execute
    executed: list[tuple[str, int]] = []

    def record_execute(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        rows = getattr(result, "rows", None)
        executed.append((str(query), len(rows) if rows is not None else 0))
        return result

    monkeypatch.setattr(db.backend, "execute", record_execute)
    for selected, remainder in [(schedule, 4), ("other", 5), ("17", 6), ("None", None), (None, None)]:
        expected = [i for i in range(10_000, 0, -1) if (i % 10 < 7 if remainder is None else i % 10 == remainder)]
        if selected == "None":
            # The original filter compared str(metadata.get("schedule_id")).
            expected = [i for i in expected if i % 10 in {0, 1, 2, 3}]
        for offset, limit in [(0, 1), (len(expected) - 3, 5), (len(expected), 1), (10**24, 1)]:
            executed.clear()
            page = await reading.list_reading_digest_outputs(selected, limit, offset, _OWNER, db)
            ids = expected[offset : offset + limit]
            assert page.total == page.pagination.total == len(expected)  # nosec B101
            assert [item.output_id for item in page.items] == ids  # nosec B101
            assert all(item.download_url == f"/api/v1/outputs/{item.output_id}/download" for item in page.items)  # nosec B101
            assert all(item.schedule_id == (None if selected == "None" else selected) for item in page.items)  # nosec B101
            # Older PostgreSQL sessions also prepare the local JSON parser once per request.
            setup = sum("CREATE OR REPLACE FUNCTION pg_temp." in sql for sql, _ in executed)
            data_rows = sum(count for sql, count in executed if "COUNT(*)" not in sql.upper() and "CREATE OR REPLACE FUNCTION pg_temp." not in sql)
            assert data_rows == len(ids)  # nosec B101
            assert setup <= 1 and len(executed) - setup <= 2  # nosec B101


@pytest.mark.parametrize("schedule_id", [None, "weekly"])
async def test_digest_page_shares_snapshot_with_total_during_deletion(db, monkeypatch, schedule_id):
    digest = db.create_output_artifact(
        type_="reading_digest",
        title="Weekly",
        format_="md",
        storage_path="weekly.md",
        metadata_json='{"schedule_id":"weekly"}',
    )
    execute = db.backend.execute
    deleted = False

    def delete_after_count(query, *args, **kwargs):
        nonlocal deleted
        result = execute(query, *args, **kwargs)
        if not deleted and "COUNT(*)" in query.upper() and "FROM outputs" in query:
            # Commit from a separate connection while the page reader is still active.
            with ThreadPoolExecutor(max_workers=1) as writer:
                writer.submit(execute, "UPDATE outputs SET deleted = 1 WHERE id = ?", (digest.id,)).result()
            deleted = True
        return result

    monkeypatch.setattr(db.backend, "execute", delete_after_count)
    page = await reading.list_reading_digest_outputs(schedule_id, 1, 0, _OWNER, db)
    assert deleted  # nosec B101  # pytest assertion
    assert (page.total, [item.output_id for item in page.items]) == (1, [digest.id])  # nosec B101  # pytest assertion
    after = await reading.list_reading_digest_outputs(schedule_id, 1, 0, _OWNER, db)
    assert (after.total, after.items) == (0, [])  # nosec B101  # pytest assertion


def _seed_items(db, count: int) -> None:
    db.backend.execute_many(
        """INSERT INTO content_items (id,user_id,origin,title,status,notes,metadata_json,created_at,updated_at)
           VALUES (?, '1', 'reading', ?, ?, 'memo', ?, '2026-03-01', '2026-03-01')""",
        [
            (
                i,
                f"Article {i}",
                "saved" if i % 2 else "archived",
                json.dumps({"clean_html": "<b>☀</b>", "text": str(i)}),
            )
            for i in range(1, count + 1)
        ],
    )
    db.backend.execute_many(
        """INSERT INTO reading_highlights (user_id,item_id,quote,created_at)
           SELECT ?,id,?,? FROM content_items""",
        [("1", "last", "2026-03-02"), ("1", "first", "2026-03-01"), ("2", "foreign", "2026-03-01")],
    )


async def _download(db, monkeypatch, **options):
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    kwargs = {
        "status": None,
        "tags": None,
        "favorite": None,
        "q": None,
        "domain": None,
        "page": 1,
        "size": 10000,
        "include_metadata": True,
        "include_clean_html": True,
        "include_text": True,
        "include_highlights": True,
        "include_notes": True,
        "format": "jsonl",
        "current_user": _OWNER,
    }
    return await reading.export_reading_items(**(kwargs | options))


async def test_full_download_order_and_batch_bounds(db, monkeypatch):
    _seed_items(db, 10_000)
    queries = 0
    hydrated = 0
    live = weakref.WeakValueDictionary()
    original = db._row_to_content_item
    execute = db.backend.execute

    def observe_row(*args, **kwargs):
        nonlocal hydrated
        item = original(*args, **kwargs)
        live[item.id] = item
        hydrated += 1
        assert len(live) <= 200  # nosec B101
        return item

    def observe_query(sql, *args, **kwargs):
        nonlocal queries
        queries += int("FROM reading_highlights" in sql)
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db, "_row_to_content_item", observe_row)
    monkeypatch.setattr(db.backend, "execute", observe_query)
    response = await _download(db, monkeypatch)
    assert response.media_type == "application/x-ndjson"  # nosec B101
    assert response.headers["Content-Disposition"].endswith(".jsonl")  # nosec B101
    expected = []
    async for line in response.body_iterator:
        if not expected:
            assert 0 < hydrated <= 200  # nosec B101
            db.backend.execute("UPDATE content_items SET updated_at='2025-01-01' WHERE id=10000")
        row = json.loads(line)
        assert row["id"] == 10_000 - len(expected)  # nosec B101
        assert row["notes"] == "memo" and row["metadata"]["text"] == row["text"] == str(row["id"])  # nosec B101
        assert row["clean_html"] == "<b>☀</b>"  # nosec B101
        assert [h["quote"] for h in row["highlights"]] == ["first", "last"]  # nosec B101
        expected.append(line.encode() if isinstance(line, str) else line)
    assert len(expected) == 10_000 and 0 < queries <= 50  # nosec B101
    db.backend.execute("UPDATE content_items SET updated_at='2026-03-01' WHERE id=10000")
    queries = 0
    response = await _download(db, monkeypatch, format="zip")
    assert response.media_type == "application/zip"  # nosec B101
    assert response.headers["Content-Disposition"].endswith(".zip")  # nosec B101
    data = b"".join([chunk async for chunk in response.body_iterator])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["reading_export.jsonl"]  # nosec B101
        assert archive.read("reading_export.jsonl") == b"".join(expected)  # nosec B101
    assert 0 < queries <= 50  # nosec B101


async def test_filtered_second_page_with_short_final_batch_and_toggles(db, monkeypatch):
    _seed_items(db, 1000)
    response = await _download(
        db,
        monkeypatch,
        status=["saved"],
        page=2,
        size=211,
        include_highlights=False,
        include_notes=False,
        include_metadata=False,
        include_clean_html=False,
    )
    rows = [json.loads(line) async for line in response.body_iterator]
    assert [row["id"] for row in rows] == list(range(999, 0, -2))[211:422]  # nosec B101
    assert all(row["text"] == str(row["id"]) for row in rows)  # nosec B101
    assert all(not {"metadata", "notes", "highlights", "clean_html"}.intersection(row) for row in rows)  # nosec B101


async def test_zip_spool_closed_on_failed_send_or_serialization(db, monkeypatch):
    _seed_items(db, 2)
    files = []
    original = tempfile.SpooledTemporaryFile

    def track(*args, **kwargs):
        assert 0 < kwargs["max_size"] <= 1024 * 1024  # nosec B101
        output = original(*args, **kwargs)
        files.append(output)
        return output

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", track)
    response = await _download(db, monkeypatch, format="zip")

    async def disconnect(message):
        if message["type"] == "http.response.body":
            raise OSError("disconnected")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnect)
    assert len(files) == 1 and files[0].closed  # nosec B101

    def fail_hydrate(*_args, **_kwargs):
        raise ValueError("encoding")

    monkeypatch.setattr(db, "list_content_items", fail_hydrate)
    with pytest.raises(ValueError, match="encoding"):
        await _download(db, monkeypatch, format="zip")
    assert len(files) == 2 and files[1].closed  # nosec B101


async def test_jsonl_releases_hydrated_rows_on_disconnect(db, monkeypatch):
    _seed_items(db, 405)
    live = weakref.WeakValueDictionary()
    original = db._row_to_content_item

    def observe_row(*args, **kwargs):
        item = original(*args, **kwargs)
        live[item.id] = item
        return item

    monkeypatch.setattr(db, "_row_to_content_item", observe_row)
    response = await _download(db, monkeypatch)

    async def disconnect(message):
        if message["type"] == "http.response.body":
            raise OSError("disconnected")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnect)
    assert not live  # nosec B101


async def test_export_matches_reading_list_search_and_filters(db, monkeypatch):
    for index, title in enumerate(("Needle Needle", "Needle and thread", "Another", "Needle")):
        db.upsert_content_item(
            origin="reading",
            url=f"https://example.test/{index}",
            canonical_url=None,
            domain="example.test",
            title=title,
            summary=None,
            content_hash=None,
            word_count=None,
            published_at=None,
            tags=["Sewing"] if index != 3 else [],
            favorite=True,
        )
    for filters in ({"q": "Needle"}, {"q": "Needle", "domain": "example.test", "tags": ["Sewing"], "favorite": True}):
        expected, _ = db.list_content_items(origin="reading", **filters)
        response = await _download(db, monkeypatch, **filters)
        actual = [json.loads(line) async for line in response.body_iterator]
        assert expected and [(row["id"], row["tags"]) for row in actual] == [(row.id, row.tags) for row in expected]  # nosec B101


async def test_malformed_digest_fields_do_not_discard_other_metadata(db):
    metadata = {"schedule_id": "legacy", "schedule_name": [], "item_count": "unknown", "retained": True}
    db.backend.execute(
        """INSERT INTO outputs (user_id, type, title, format, storage_path, metadata_json, created_at)
           VALUES ('1', 'reading_digest', 'Legacy', 'html', 'unused', ?, '2026-02-01')""",
        (json.dumps(metadata),),
    )
    response = await reading.list_reading_digest_outputs("legacy", 1, 0, _OWNER, db)
    [item] = response.items
    assert item.metadata == metadata  # nosec B101
    assert item.schedule_name is None and item.item_count is None  # nosec B101


@pytest.mark.postgres
async def test_pre16_digest_filter_handles_invalid_json_on_one_connection(pg_database_config, monkeypatch):
    """Exercise the legacy SQL branch even when CI provides a newer PostgreSQL."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        store = CollectionsDatabase.from_backend(1, backend)
        for title, metadata in (("invalid", "{"), ("weekly", '{"schedule_id":"weekly"}')):
            store.create_output_artifact(
                type_="reading_digest", title=title, format_="md", storage_path=title, metadata_json=metadata
            )
        with store.transaction() as conn:
            monkeypatch.setattr(type(conn.info), "server_version", property(lambda self: 150000))
        execute = backend.execute

        def legacy_execute(query, *args, **kwargs):
            if "pg_input_is_valid" in query:
                pytest.fail("PostgreSQL before 16 has no pg_input_is_valid")
            return execute(query, *args, **kwargs)

        monkeypatch.setattr(backend, "execute", legacy_execute)
        for schedule, title in (("weekly", "weekly"), ("None", "invalid")):
            page = await reading.list_reading_digest_outputs(schedule, 1, 0, _OWNER, store)
            assert page.total == 1 and page.items[0].title == title  # nosec B101
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


@pytest.mark.parametrize("export_format", ["jsonl", "zip"])
async def test_export_highlight_failure_is_confined_to_one_item(db, monkeypatch, export_format):
    _seed_items(db, 3)
    original = db.list_highlights_by_items

    def read_batch(item_ids):
        if 2 in item_ids:
            raise RuntimeError("unavailable highlights for one item")
        return original(item_ids)

    monkeypatch.setattr(db, "list_highlights_by_items", read_batch)
    response = await _download(db, monkeypatch, format=export_format)
    data = b"".join([chunk async for chunk in response.body_iterator])
    if export_format == "zip":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            data = archive.read("reading_export.jsonl")
    quotes = {}
    for line in data.splitlines():
        row = json.loads(line)
        quotes[row["id"]] = [highlight["quote"] for highlight in row["highlights"]]
    assert quotes == {1: ["first", "last"], 2: [], 3: ["first", "last"]}  # nosec B101
