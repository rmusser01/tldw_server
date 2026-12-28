"""Navigation read contracts across Media DB state, cache hits and bounded projections."""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import navigation
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.main import app
from tldw_Server_API.tests.Media.test_cache_index import _FakeRedis


@pytest.fixture
def database(tmp_path):
    with ExitStack() as resources:

        def make(name, media_type="document", content="sample " * 100):
            path = str(tmp_path / (name + ".sqlite"))
            backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
            db = MediaDatabase(db_path=path, client_id=name, backend=backend)
            resources.callback(backend.get_pool().close_all)
            resources.callback(db.close_connection)
            media_id, *_ = db.add_media_with_keywords(
                url="https://example.test/navigation",
                title="Reader",
                media_type=media_type,
                content=content,
                keywords=[],
            )
            return db, media_id

        yield make


def insert_transcript(db, ident, run):
    content = json.dumps({"text": f"Version {run}", "segments": [{"text": f"Version {run}", "start": 1.5, "end": 3.5}]})
    db.execute_query(
        """INSERT INTO Transcripts (media_id, transcription, created_at, transcription_run_id, uuid,
           last_modified, version, client_id, deleted) VALUES (?, ?, '2026-01-01', ?, ?, '2026-01-01', 1, ?, 0)""",
        (ident, content, run, str(uuid4()), db.client_id),
        commit=True,
    )


@pytest.mark.parametrize("selected, expected", [(7, 7), (None, 50), (999, 50)])
def test_navigation_returns_one_transcript_body(database, monkeypatch, selected, expected):
    db, ident = database("audio", media_type="audio")
    for run in range(1, 51):
        insert_transcript(db, ident, run)
    db.execute_query(
        "UPDATE Media SET latest_transcription_run_id = ?, version = version + 1 WHERE id = ?",
        (selected, ident),
        commit=True,
    )
    transferred = []
    for name in ("_fetchone_with_connection", "_fetchall_with_connection"):
        original = getattr(db, name)

        def traced(*args, original=original, **kwargs):
            result = original(*args, **kwargs)
            rows = result if isinstance(result, list) else [result]
            transferred.extend(row["transcription"] for row in rows if row and "transcription" in row)
            return result

        monkeypatch.setattr(db, name, traced)
    nodes = navigation._extract_transcript_segment_nodes(ident, db, {"type": "audio"})
    assert [(row["title"], row["target_start"], row["target_end"]) for row in nodes] == [
        (f"Version {expected}", 1.5, 3.5)
    ]
    assert len(transferred) == 1
    assert len(api.get_media_transcripts(db, ident)) == 50


@pytest.fixture
def reader(monkeypatch):
    state = {}
    monkeypatch.setitem(
        app.dependency_overrides, get_request_user, lambda: SimpleNamespace(id=state["owner"], username="reader")
    )
    monkeypatch.setitem(app.dependency_overrides, get_media_db_for_user, lambda: state["db"])
    return state


def _pdf_storage_stub(content: bytes):
    async def exists(_path):
        return storage.available

    async def get_size(_path):
        return len(content)

    async def retrieve(_path):
        return io.BytesIO(content)

    storage = SimpleNamespace(available=True, exists=exists, get_size=get_size, retrieve=retrieve)
    return storage


def _count_calls(fn):
    def wrapped(*args, **kwargs):
        wrapped.call_count += 1
        return fn(*args, **kwargs)

    wrapped.call_count = 0
    return wrapped


def _attach_pdf(db, ident, pages, bookmarks, monkeypatch, *, titles=None):
    """Give the reader an original PDF whose page boundaries are known to the test."""
    import pymupdf

    from tldw_Server_API.app.core import Storage

    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        doc.set_toc([[1, (titles or {}).get(page, f"Chapter {page}"), page] for page in bookmarks])
        content = doc.tobytes()
    db.execute_query(
        """INSERT INTO MediaFiles (media_id, file_type, storage_path, mime_type, uuid, last_modified, client_id)
           VALUES (?, 'original', 'book.pdf', 'application/pdf', ?, '2026-01-01', ?)""",
        (ident, str(uuid4()), db.client_id),
        commit=True,
    )
    storage = _pdf_storage_stub(content)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    return storage


@pytest.mark.parametrize(
    "source, page, expected",
    [
        ("pdf_outline", 1, "Beginning\nContinuation"),
        ("generated_toc", 3, "Final page"),
        ("page", 1, "Beginning"),
        ("page", 4, None),
    ],
)
def test_page_markers_respect_bookmarks_and_single_pages(source, page, expected):
    from tldw_Server_API.app.core.Document_Workspace.navigation_excerpts import page_stop, stored_page_excerpt

    content = "## Page 1\n\nBeginning\n\n---\n\n## Page 2\n\nContinuation\n---\n## Page 3\n\nFinal page\n---\n"
    assert stored_page_excerpt(content, page, page_stop(page, [1, 3], source), 3) == expected


@pytest.mark.parametrize("content", ["## Page 1\n\nBody", "## Page 1\n\nFirst\n## Page 3\n\nThird", "A\fB"])
def test_incomplete_stored_page_map_cannot_supply_a_section(content):
    from tldw_Server_API.app.core.Document_Workspace.navigation_excerpts import stored_page_excerpt

    assert stored_page_excerpt(content, 1, None, 3) is None


@pytest.mark.asyncio
async def test_sparse_pdf_preserves_native_and_generated_excerpts(database, reader, monkeypatch):
    db, ident = database("sparse", media_type="pdf", content="# Stored text\nGenerated alternative.")
    db.delete_document_structure_for_media(ident)
    reader.update(db=db, owner=1)
    _attach_pdf(db, ident, ["Intro", "A much longer second chapter.", "Closing paragraph."], [1, 2], monkeypatch)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        native = (await client.get(base)).json()["nodes"]
        generated = (await client.get(base, params={"include_generated_fallback": True})).json()["nodes"]
        assert [item["source"] for item in native] == ["pdf_outline", "pdf_outline"]
        assert generated[0]["source"] == "generated"
        for node, text in zip(
            [*native, generated[0]],
            ["Intro", "A much longer second chapter.\nClosing paragraph.", "# Stored text\nGenerated alternative."],
            strict=True,
        ):
            excerpt = await client.get(f"{base}/{node['id']}/content")
            assert excerpt.status_code == 200
            payload = excerpt.json()
            assert payload["content"] == text
            assert payload["node_id"] == node["id"]
            assert payload["target"]["target_start"] == node["target_start"]


@pytest.mark.asyncio
async def test_repeated_bookmark_title_cannot_select_another_pages_index(database, reader, monkeypatch):
    from tldw_Server_API.app.api.v1.utils import cache as response_cache

    db, ident = database("repeated", media_type="pdf", content="First summary. Middle chapter. Final summary.")
    db.write_document_structure_index(ident, [heading("Summary", 0, len("First summary."))])
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    pages = ["First summary.", "Middle chapter.", "Final summary."]
    _attach_pdf(db, ident, pages, [1, 2, 3], monkeypatch, titles={1: "Summary", 3: "Summary"})
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        nodes = (await client.get(base)).json()["nodes"]
        for index in (2, 0):
            result = await client.get(f"{base}/{nodes[index]['id']}/content")
            assert result.status_code == 200
            assert result.json()["content"] == pages[index]


@pytest.mark.asyncio
async def test_pdf_page_prefers_source_excerpt_over_unanchored_heading_index(database, reader, monkeypatch):
    db, ident = database("page-first", media_type="pdf", content="Stale indexed excerpt.")
    db.write_document_structure_index(ident, [heading("Overview", 0, len("Stale indexed excerpt."))])
    reader.update(db=db, owner=1)
    _attach_pdf(
        db,
        ident,
        ["Authoritative PDF page text.", "Second page.", "Third page."],
        [1, 2, 3],
        monkeypatch,
        titles={1: "Overview", 2: "Details", 3: "Appendix"},
    )
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        nodes = (await client.get(base)).json()["nodes"]
        assert nodes[0]["source"] == "pdf_outline"
        result = await client.get(f"{base}/{nodes[0]['id']}/content")
        assert result.status_code == 200
        assert result.json()["content"] == "Authoritative PDF page text."


def test_coerce_transcript_payload_bounds_nested_structures():
    cyclic: dict[str, object] = {}
    cyclic["text"] = cyclic
    assert navigation._coerce_transcript_payload(cyclic) == ("", [])

    nested: object = "leaf"
    for _ in range(12):
        nested = {"text": nested}
    assert navigation._coerce_transcript_payload(nested) == ("", [])

    nested_json = '{"text":' * 12 + '"ok"' + "}" * 12
    assert navigation._coerce_transcript_payload(nested_json) == ("", [])

    deeply_nested = '{"text":' * 2000 + '"ok"' + "}" * 2000
    text, segments = navigation._coerce_transcript_payload(deeply_nested)
    assert segments == []
    assert text in {"", deeply_nested}


@pytest.mark.asyncio
async def test_missing_pdf_source_does_not_fall_back_to_flat_document(database, reader, monkeypatch):
    from tldw_Server_API.app.api.v1.utils import cache as response_cache

    db, ident = database("missing", media_type="pdf", content="Unrelated unpaginated text")
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    storage = _attach_pdf(db, ident, ["One", "Two", "Three"], [1, 2, 3], monkeypatch)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        node = (await client.get(base)).json()["nodes"][1]
        storage.available = False
        unavailable = await client.get(f"{base}/{node['id']}/content")
        assert unavailable.status_code == 200
        assert unavailable.json()["content"] == ""
        assert unavailable.json()["available_formats"] == []
        storage.available = True
        recovered = await client.get(f"{base}/{node['id']}/content")
        assert recovered.json()["content"] == "Two"


@pytest.mark.asyncio
async def test_transcript_content_uses_normalized_segment_identity(database, reader):
    db, ident = database("spoken", media_type="audio", content="Unrelated document text")
    words = "Many words in a very short burst, " * 5 + "then silence."
    transcript = json.dumps(
        {
            "text": "A full transcript must never become a segment.",
            "segments": [
                {"text": "No timestamp, not a node"},
                {"start": 0, "end": 1, "text": words, "speaker": "A"},
                {"start_ms": 540000, "end_ms": 590000, "text": "Yes."},
                {"start": 592, "end_ms": 593000, "text": "Briefly."},
                {"start_ms": 595000, "end": 598, "text": "Again."},
                {"start": 599, "text": ""},
            ],
        }
    )
    db.execute_query(
        """INSERT INTO Transcripts (media_id, transcription, created_at, uuid, last_modified, version, client_id)
           VALUES (?, ?, '2026-01-01', ?, '2026-01-01', 1, ?)""",
        (ident, transcript, str(uuid4()), db.client_id),
        commit=True,
    )
    reader.update(db=db, owner=1)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        nodes = (await client.get(base)).json()["nodes"]
        expected = [(0, 1, words), (540, 590, "Yes."), (592, 593, "Briefly."), (595, 598, "Again."), (599, None, "")]
        for node, (start, end, text) in zip(nodes, expected, strict=True):
            excerpt = await client.get(f"{base}/{node['id']}/content", params={"format": "plain"})
            assert excerpt.status_code == 200
            payload = excerpt.json()
            assert payload["content"] == text
            assert payload["target"]["target_start"] == node["target_start"] == start
            assert payload["target"]["target_end"] == node["target_end"] == end
            assert payload["available_formats"] == (["plain"] if text else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        [{"start": 50, "end": 51, "text": "Just the words."}],
        [{"Text": "Just the"}, {"text": "words."}],
        {"transcription": [{"Text": "Just the"}, {"text": "words."}]},
        {"segments": [{"text": "Just the"}, {"start": 50, "text": "words."}]},
    ],
)
async def test_audio_fallback_uses_transcript_text_instead_of_serialized_segments(database, reader, payload):
    raw = json.dumps(payload)
    db, ident = database("fallback", media_type="audio", content=raw)
    reader.update(db=db, owner=1)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        node = (await client.get(base, params={"include_generated_fallback": True})).json()["nodes"][0]
        result = await client.get(f"{base}/{node['id']}/content")
        assert result.json()["content"] == "Just the words."


@pytest.mark.asyncio
async def test_invalid_structure_bounds_leave_content_unavailable(database, reader):
    db, ident = database("bounds", content="   Some unrelated text.")
    db.write_document_structure_index(ident, [heading("Blank", 0, 3), heading("Outside", 300, 305)])
    reader.update(db=db, owner=1)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        nodes = (await client.get(base)).json()["nodes"]
        assert len(nodes) == 2
        for node in nodes:
            result = await client.get(f"{base}/{node['id']}/content?format=html&include_alternates=true")
            assert result.status_code == 200
            payload = result.json()
            assert payload["node_id"] == node["id"]
            assert payload["target"]["target_start"] == node["target_start"]
            assert payload["content_format"] == "html"
            assert payload["content"] == ""
            assert payload["available_formats"] == []
            assert payload["alternate_content"] is None


@pytest.mark.asyncio
async def test_ten_pdf_excerpts_share_one_parse_and_filtered_tree(database, reader, monkeypatch):
    pages = [f"Page {n}: " + "words " * n + "end." for n in range(1, 11)]
    db, ident = database("pdf", media_type="pdf", content="\f".join(pages))
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(navigation._cache, "get_cache_client", lambda: cache)
    _attach_pdf(db, ident, pages, range(1, 11), monkeypatch)
    parse = _count_calls(navigation._extract_pdf_outline)
    monkeypatch.setattr(navigation, "_extract_pdf_outline", parse)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        tree = (await client.get(base, params={"max_nodes": 2})).json()
        assert [n["title"] for n in tree["nodes"]] == ["Chapter 1", "Chapter 2"]
        assert tree["stats"]["node_count"] == 10
        for i in range(10):
            result = await client.get(f"{base}/pdf_outline:{i}/content")
            assert result.status_code == 200
            assert result.json()["title"] == f"Chapter {i + 1}"
            assert result.json()["content"] == pages[i]
        assert (await client.get(f"{base}/unknown/content")).status_code == 404
    assert parse.call_count == 1


@pytest.mark.asyncio
async def test_replacing_transcript_without_touching_media_refreshes_snapshot(database, reader, monkeypatch):
    db, ident = database("audio", media_type="audio")
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(navigation._cache, "get_cache_client", lambda: cache)
    insert_transcript(db, ident, 1)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        old = (await client.get(base)).json()
        path = f"{base}/{old['nodes'][0]['id']}/content"
        assert (await client.get(path)).json()["content"] == "Version 1"
        insert_transcript(db, ident, 2)
        new = (await client.get(base)).json()
        assert (await client.get(path)).json()["content"] == "Version 2"
    assert [row["title"] for row in new["nodes"]] == ["Version 2"]
    assert new["navigation_version"] != old["navigation_version"]


def test_cache_scope_partitions_the_authorized_owner_and_database(database):
    left, _ = database("left")
    right, _ = database("right")
    scopes = {
        navigation._navigation_cache_scope(db, SimpleNamespace(id=user))
        for user, db in ((1, left), (2, left), (1, right), (2, right))
    }
    assert len(scopes) == 4
    assert all(scope and ".sqlite" not in scope for scope in scopes)


def heading(title="Section", start=0, end=6):
    return {"kind": "section", "level": 1, "title": title, "start_char": start, "end_char": end, "order_index": 0}


@pytest.mark.asyncio
async def test_authorized_readers_reuse_their_own_entries_and_invalidation_index(database, reader, monkeypatch):
    cache = _FakeRedis()
    monkeypatch.setattr(navigation._cache, "get_cache_client", lambda: cache)
    first = database("one", content="initial")
    second = database("two", content="initial")
    # A restored Media DB can retain every source identifier and version stamp.
    with (
        closing(sqlite3.connect(first[0].db_path_str)) as source,
        closing(sqlite3.connect(second[0].db_path_str)) as destination,
    ):
        source.backup(destination)
    pairs = []
    for owner, (db, ident), text in [(11, first, "aaaaaa"), (12, second, "bbbbbb")]:
        api.create_document_version(db, ident, text)
        db.execute_query(
            "UPDATE Media SET last_modified = ?, version = version + 1 WHERE id = ?", ("2026-01-01", ident), commit=True
        )
        db.write_document_structure_index(ident, [heading()])
        db.execute_query(
            "UPDATE DocumentVersions SET last_modified = ?, version = version + 1 WHERE media_id = ?",
            ("2026-01-01", ident),
            commit=True,
        )
        db.execute_query(
            "UPDATE DocumentStructureIndex SET last_modified = ?, version = version + 1 WHERE media_id = ?",
            ("2026-01-01", ident),
            commit=True,
        )
        pairs.append((owner, db, ident, text))
    assert pairs[0][2] == pairs[1][2]
    addresses = [
        navigation._navigation_cache(
            db, SimpleNamespace(id=owner), ident, db.get_media_by_id(ident), False,
            cache_provider=navigation._cache.get_cache_client,
        )
        for owner, db, ident, _ in pairs
    ]
    assert addresses[0].revision == addresses[1].revision
    assert addresses[0].prefix != addresses[1].prefix
    select = AsyncMock(wraps=navigation._select_source_nodes)
    monkeypatch.setattr(navigation, "_select_source_nodes", select)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for owner, db, ident, content in pairs * 2:
            reader.update(db=db, owner=owner)
            tree = (await client.get(f"/api/v1/media/{ident}/navigation")).json()
            assert tree["nodes"][0]["title"] == "Section"
            node_id = tree["nodes"][0]["id"]
            excerpt = (await client.get(f"/api/v1/media/{ident}/navigation/{node_id}/content")).json()
            assert (excerpt["node_id"], excerpt["content"]) == (node_id, content)
        assert select.await_count == 2
        owner, db, ident, _ = pairs[0]
        scope = navigation._navigation_cache_scope(db, SimpleNamespace(id=owner))
        navigation._cache.invalidate_media_cache(ident, media_scope=scope)
        assert all(f":scope:{scope}:" not in key for key in cache.kv)
        assert cache.kv
        reader.update(db=db, owner=owner)
        await client.get(f"/api/v1/media/{ident}/navigation")
        assert select.await_count == 3
        db.execute_query("UPDATE Media SET is_trash = 1, version = version + 1 WHERE id = ?", (ident,), commit=True)
        assert (await client.get(f"/api/v1/media/{ident}/navigation")).status_code == 404
        assert (await client.get(f"/api/v1/media/{ident}/navigation/{node_id}/content")).status_code == 404


@pytest.mark.asyncio
async def test_new_content_version_and_rebuilt_structure_supersede_caches(database, reader, monkeypatch):
    db, ident = database("versions", content="old text")
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(navigation._cache, "get_cache_client", lambda: cache)
    db.write_document_structure_index(ident, [heading("First", end=3)])
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = (await client.get(base)).json()
        old_id = first["nodes"][0]["id"]
        assert (await client.get(f"{base}/{old_id}/content")).json()["content"] == "old"
        api.create_document_version(db, ident, "updated")
        assert (await client.get(f"{base}/{old_id}/content")).json()["content"] == "upd"
        assert (await client.get(base)).json()["navigation_version"] != first["navigation_version"]
        db.write_document_structure_index(ident, [heading("Second", end=4)])
        new = (await client.get(base)).json()
        assert new["navigation_version"] != first["navigation_version"]
        assert new["nodes"][0]["title"] == "Second"
        assert (await client.get(f"{base}/{old_id}/content")).status_code == 404


@pytest.mark.integration
def test_postgres_navigation_generations_and_database_scope(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=":memory:", client_id="navigation-pg", backend=backend)
    try:
        ident, *_ = db.add_media_with_keywords(
            url="https://example.test/nav", title="Reader", media_type="document", content="body", keywords=[]
        )
        before = api.get_navigation_source_revision(db, ident)
        db.write_document_structure_index(ident, [heading()])
        after = api.get_navigation_source_revision(db, ident)
        assert len(after) == 5
        assert before != after
        assert navigation._navigation_cache_scope(db, SimpleNamespace(id=1))
        assert api.get_latest_transcript_row(db, ident) is None
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def test_null_run_legacy_entries_break_timestamp_ties_by_id(database):
    db, ident = database("legacy", media_type="audio")
    for label in ("first", "last"):
        db.execute_query(
            """INSERT INTO Transcripts (media_id, transcription, created_at, uuid, last_modified, version, client_id)
               VALUES (?, ?, '2026-01-01', ?, '2026-01-01', 1, ?)""",
            (ident, label, str(uuid4()), db.client_id),
            commit=True,
        )
    assert api.get_latest_transcript_row(db, ident)["transcription"] == "last"
    assert [row["transcription"] for row in api.get_media_transcripts(db, ident)] == ["last", "first"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content, kind",
    [
        ("# First chapter\n\nHello reader\n\n## Inside\n\nNested details\n\n# Last chapter\n\nThe end", "heading"),
        ("Paragraph one. " * 200 + "Paragraph two. " * 200, "chunk"),
    ],
)
async def test_generated_fallback_is_scoped_and_cache_disabled_routes_agree(
    database, reader, monkeypatch, content, kind
):
    db, ident = database("generated", content=content)
    db.delete_document_structure_for_media(ident)
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    base = f"/api/v1/media/{ident}/navigation"
    responses = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for selected_cache in (cache, None):
            monkeypatch.setattr(
                navigation._cache, "get_cache_client", lambda selected_cache=selected_cache: selected_cache
            )
            generated = (await client.get(base, params={"include_generated_fallback": True})).json()
            assert len(generated["nodes"]) >= 2
            assert not (await client.get(base)).json()["available"]
            for node in generated["nodes"]:
                assert node["id"].startswith(f"generated:{kind}:")
                result = await client.get(f"{base}/{node['id']}/content")
                assert result.status_code == 200
                start, end = int(node["target_start"]), int(node["target_end"])
                assert result.json()["content"] == content[start:end]
                assert result.json()["target"]["target_end"] == end
            assert not (await client.get(base)).json()["available"]
            responses.append(generated)
        assert responses[0] == responses[1]
        db.write_document_structure_index(ident, [heading("Native structure")])
        old_id = generated["nodes"][0]["id"]
        stale = await client.get(f"{base}/{old_id}/content")
        assert stale.status_code == 404
        assert stale.json()["detail"]["error_code"] == "NAVIGATION_NODE_NOT_FOUND"


def test_postgres_scope_identifies_libpq_service_and_ignores_password_rotation():
    def scope(service, password):
        config = DatabaseConfig(
            backend_type=BackendType.POSTGRESQL, connection_string=f"service={service} password={password}"
        )
        pg = SimpleNamespace(backend_type=BackendType.POSTGRESQL, backend=SimpleNamespace(config=config))
        return navigation._navigation_cache_scope(pg, SimpleNamespace(id=1))

    assert scope("primary", "first") == scope("primary", "second")
    assert scope("primary", "first") != scope("archive", "first")


@pytest.mark.asyncio
async def test_invalid_cached_node_position_rebuilds_snapshot(database, reader, monkeypatch):
    db, ident = database("corrupt", content="sample")
    db.write_document_structure_index(ident, [heading()])
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(navigation._cache, "get_cache_client", lambda: cache)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        tree = (await client.get(base)).json()
        node_id = tree["nodes"][0]["id"]
        key = next(key for key in cache.kv if key.endswith(":snapshot"))
        _, stored = cache.kv[key].split("|", 1)
        snapshot = json.loads(stored)
        snapshot["positions"][node_id] = 100
        navigation._cache.cache_response(key, snapshot, client=cache)
        excerpt = await client.get(f"{base}/{node_id}/content")
        assert excerpt.status_code == 200
        assert excerpt.json()["content"] == "sample"
