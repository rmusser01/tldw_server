"""Navigation read contracts across Media DB state, cache hits and bounded projections."""

from __future__ import annotations

import hashlib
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
from tldw_Server_API.app.api.v1.utils import cache as response_cache
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    DocumentVersionsRepository,
)
from tldw_Server_API.app.core.Media import navigation as navigation_core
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
        return True

    async def get_size(_path):
        return len(content)

    async def retrieve(_path):
        return io.BytesIO(content)

    return SimpleNamespace(exists=exists, get_size=get_size, retrieve=retrieve)


def _count_calls(fn):
    def wrapped(*args, **kwargs):
        wrapped.call_count += 1
        return fn(*args, **kwargs)

    wrapped.call_count = 0
    return wrapped


@pytest.mark.asyncio
async def test_ten_pdf_excerpts_share_one_parse_and_filtered_tree(database, reader, monkeypatch):
    db, ident = database("pdf", media_type="pdf", content="0123456789" * 100)
    text = "0123456789" * 100
    api.create_document_version(db, ident, text, safe_metadata=json.dumps({
        "page_map_content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "page_map": [
            {"page_number": i + 1, "start_char": i * 100, "end_char": (i + 1) * 100}
            for i in range(10)
        ],
    }))
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    import pymupdf

    with pymupdf.open() as doc:
        for _ in range(10):
            doc.new_page()
        doc.set_toc([[1, f"Chapter {page}", page] for page in range(1, 11)])
        content = doc.tobytes()
    db.execute_query(
        """INSERT INTO MediaFiles (media_id, file_type, storage_path, mime_type, uuid, last_modified, client_id)
           VALUES (?, 'original', 'book.pdf', 'application/pdf', ?, '2026-01-01', ?)""",
        (ident, str(uuid4()), db.client_id),
        commit=True,
    )
    storage = _pdf_storage_stub(content)
    monkeypatch.setattr("tldw_Server_API.app.core.Storage.get_storage_backend", lambda: storage)
    parse = _count_calls(navigation_core._extract_pdf_outline)
    monkeypatch.setattr(navigation_core, "_extract_pdf_outline", parse)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        tree = (await client.get(base, params={"max_nodes": 2})).json()
        assert [n["title"] for n in tree["nodes"]] == ["Chapter 1", "Chapter 2"]
        assert tree["stats"]["node_count"] == 10
        for i in range(10):
            result = await client.get(f"{base}/pdf_outline:{i}/content")
            assert result.status_code == 200
            assert result.json()["title"] == f"Chapter {i + 1}"
            assert result.json()["content"] == "0123456789" * 10
        assert (await client.get(f"{base}/unknown/content")).status_code == 404
    assert parse.call_count == 1


@pytest.mark.asyncio
async def test_replacing_transcript_without_touching_media_refreshes_snapshot(database, reader, monkeypatch):
    db, ident = database("audio", media_type="audio")
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    insert_transcript(db, ident, 1)
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        old = (await client.get(base)).json()
        insert_transcript(db, ident, 2)
        new = (await client.get(base)).json()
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
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    # The equal revisions below need versions that differ from the item's own text.
    monkeypatch.setattr(navigation_core, "_stored_offsets_fit_text", lambda *_: True)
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
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
    db.write_document_structure_index(ident, [heading("First", end=3)])
    base = f"/api/v1/media/{ident}/navigation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = (await client.get(base)).json()
        sections = await navigation_core.load_navigation_sections(ident, db)
        assert first["navigation_version"] == sections["navigation_version"]
        old_id = first["nodes"][0]["id"]
        assert (await client.get(f"{base}/{old_id}/content")).json()["content"] == "old"
        api.create_document_version(db, ident, "updated")
        assert (await client.get(f"{base}/{old_id}/content")).status_code == 404
        assert (await client.get(base)).json()["navigation_version"] != first["navigation_version"]
        db.apply_media_item_update(media_id=ident, fields={"content": "updated"})
        db.write_document_structure_index(ident, [heading("Second", end=4)])
        new = (await client.get(base)).json()
        assert new["navigation_version"] != first["navigation_version"]
        assert new["nodes"][0]["title"] == "Second"
        assert (await client.get(f"{base}/{old_id}/content")).status_code == 404


def test_repeated_flat_titles_keep_their_own_ranges(monkeypatch):
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    titles = ["Article One", "Introduction", "Introduction", "Methods", "Article Two", "Introduction", "Methods"]
    rows = [
        {"chunk_index": index, "start_char": index * 10, "end_char": index * 10 + 10,
         "metadata": json.dumps({"ancestry_titles": [title]})}
        for index, title in enumerate(titles)
    ]
    monkeypatch.setattr(navigation_core, "list_chunk_metadata", lambda *_: rows)
    nodes = navigation_core._extract_chunk_metadata_nodes(1, object())
    assert [(node["title"], resolve_navigation_span(node, nodes, [], 70)) for node in nodes] == [
        ("Article One", (0, 10)), ("Introduction", (10, 30)), ("Methods", (30, 40)),
        ("Article Two", (40, 50)), ("Introduction", (50, 60)), ("Methods", (60, 70)),
    ]
    assert len({node["id"] for node in nodes}) == len(nodes)


BODY = "".join(f"# Chapter {n}\n\n" + f"Chapter {n} text. " * 9 + "\n\n" for n in range(1, 4))


def chapter_chunks(text):
    """One chunk for each chapter, as ingestion stores them."""
    starts = [text.index(f"# Chapter {n}") for n in range(1, 4)] + [len(text)]
    return [
        {"text": text[start:end].rstrip(), "start_char": start, "end_char": start + len(text[start:end].rstrip()),
         "chunk_type": "text", "metadata": {"ancestry_titles": [f"Chapter {n}"]}}
        for n, (start, end) in enumerate(zip(starts, starts[1:]), 1)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    "none", "same text", "edited version", "edited item", "edited item, then indexed", "rollback", "synced", "reprocessed",
])
@pytest.mark.parametrize("structure_index", [True, False])
async def test_sections_are_never_cut_at_the_offsets_of_an_earlier_text(database, monkeypatch, change, structure_index):
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    db, ident = database("edited", content="A short first text.")
    db.add_media_with_keywords(
        url="https://example.test/navigation", title="Reader", media_type="document", content=BODY, keywords=[],
        chunks=chapter_chunks(BODY), overwrite=True,
    )
    if not structure_index:
        db.delete_document_structure_for_media(ident)
    edited = "A new preface. " * 5 + "\n\n" + BODY
    if change == "same text":
        api.create_document_version(db, ident, BODY)
    elif change == "edited version":
        api.create_document_version(db, ident, edited)
    elif change == "synced":
        db.apply_synced_document_content_update(media_id=ident, content=edited)
    elif change == "rollback":
        assert "success" in db.rollback_to_version(ident, 1)
    elif change != "none":
        db.apply_media_item_update(media_id=ident, fields={"content": edited})
    if change == "edited item, then indexed":
        mark_media_as_processed(db, ident)
    elif change == "reprocessed":
        media = db.get_media_by_id(ident)
        rows = [{"chunk_text": row["text"], "chunk_index": n, **row} for n, row in enumerate(chapter_chunks(edited))]
        db.update_media_reprocess_state(
            ident, chunking_status="completed", reset_vector_processing=False, replacement_chunks=rows,
            source_revision=(media["uuid"], media["version"]),
        )

    snapshot = await navigation_core.load_navigation_sections(ident, db)
    nodes, content = snapshot["nodes"], snapshot["content"]
    spans = [resolve_navigation_span(node, nodes, snapshot["page_map"], len(content), content=content) for node in nodes]
    if change in {"none", "same text", "reprocessed"}:
        assert [node["title"] for node in nodes] == ["Chapter 1", "Chapter 2", "Chapter 3"]
        assert all(content[start:].startswith(f"# {node['title']}\n") for node, (start, _) in zip(nodes, spans))
    else:
        assert nodes == []


@pytest.mark.parametrize("change, keeps_pages", [
    ("new version", True), ("new version with metadata", True), ("item update", True), ("rollback", True),
    ("older text again", True), ("metadata replaced", True), ("edited version", False), ("deleted version", False),
])
def test_page_map_stays_with_its_exact_text(database, change, keeps_pages):
    db, ident = database("pages", content="page one page two")
    text = "Page one.\n\nPage two."
    pages = [{"page_number": 1, "start_char": 0, "end_char": 9}, {"page_number": 2, "start_char": 11, "end_char": 20}]
    metadata = {
        "page_map": pages, "page_map_content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "page_map_source_hash": "a" * 64,
    }
    db.apply_synced_document_content_update(media_id=ident, content=text, safe_metadata=json.dumps(metadata))
    if change == "new version":
        api.create_document_version(db, ident, text)
    elif change == "new version with metadata":
        api.create_document_version(db, ident, text, safe_metadata=json.dumps({"doi": "10.1/x"}))
    elif change == "item update":
        db.apply_media_item_update(media_id=ident, fields={"content": text}, prompt="p")
    elif change == "metadata replaced":
        DocumentVersionsRepository.from_legacy_db(db).update_metadata(ident, {"doi": "10.1/x"}, merge=False)
    else:
        db.apply_media_item_update(media_id=ident, fields={"content": "Edited. " + text})
        if change == "rollback":
            assert "success" in db.rollback_to_version(ident, 2)
        elif change == "older text again":
            api.create_document_version(db, ident, text)
        elif change == "deleted version":
            api.soft_delete_document_version(db, api.get_active_document_version_uuid(db, ident, 2))
            api.create_document_version(db, ident, text)

    media = navigation_core.load_navigation_document(ident, db.get_media_by_id(ident), db)
    content = navigation_core._get_media_text(ident, media, db)
    assert navigation_core.get_media_page_map(media, content, db) == (pages if keeps_pages else [])
    saved = json.loads(media["_navigation_document"]["safe_metadata"] or "{}")
    assert saved.get("page_map_source_hash") == ("a" * 64 if keeps_pages else None)
    if change in {"new version with metadata", "metadata replaced"}:
        assert saved["doi"] == "10.1/x"


def edition(*titles):
    """A PDF with one page and one bookmark for each title, and the item that an upload of it saves."""
    import pymupdf

    with pymupdf.open() as doc:
        for title in titles:
            doc.new_page().insert_text((72, 72), title)
        doc.set_toc([[1, title, page] for page, title in enumerate(titles, 1)])
        data = doc.tobytes()
    text, pages = "", []
    for number, title in enumerate(titles, 1):
        start = len(text)
        text += f"{title} text.\n\n"
        pages.append({"page_number": number, "start_char": start, "end_char": len(text)})
    return SimpleNamespace(data=data, text=text, digest=hashlib.sha256(data).hexdigest(), metadata={
        "page_map": pages, "page_map_content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "page_map_source_hash": hashlib.sha256(data).hexdigest(),
    })


@pytest.mark.asyncio
@pytest.mark.parametrize("names_file", [True, False], ids=["file named", "older version"])
@pytest.mark.parametrize("change, outline_fits", [
    ("none", True), ("new analysis", True), ("new edition", True), ("rollback", False),
    ("rollback, first edition deleted", False), ("another original", False),
])
async def test_sections_come_only_from_the_file_of_the_shown_text(
    database, monkeypatch, names_file, change, outline_fits,
):
    """A stored PDF's bookmarks say nothing about the text of another edition."""
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    first, second = edition("Introduction", "Taxes"), edition("Foreword", "Introduction", "Taxes")
    files = {"first.pdf": first.data, "second.pdf": second.data}

    async def available(_path):
        return True

    async def size(path):
        return len(files[path])

    async def content_of(path):
        return io.BytesIO(files[path])

    storage = SimpleNamespace(exists=available, get_size=size, retrieve=content_of)
    monkeypatch.setattr("tldw_Server_API.app.core.Storage.get_storage_backend", lambda: storage)
    db, ident = database("editions", media_type="pdf", content="Saved before the first upload.")

    def upload(item, path):
        metadata = item.metadata if names_file else without(item.metadata, "page_map_source_hash")
        db.add_media_with_keywords(
            url="https://example.test/navigation", title="Reader", media_type="pdf", content=item.text, keywords=[],
            safe_metadata=json.dumps(metadata), source_hash=item.digest, overwrite=True,
        )
        add_original(item, path)

    def add_original(item, path):
        db.insert_media_file(ident, "original", path, mime_type="application/pdf", checksum=item.digest)

    upload(first, "first.pdf")
    if change == "new analysis":
        api.create_document_version(db, ident, first.text, analysis_content="Brief")
    elif change == "another original":
        add_original(second, "second.pdf")
    elif change != "none":
        upload(second, "second.pdf")
    if change.startswith("rollback"):
        assert "success" in db.rollback_to_version(ident, 2)
    if change == "rollback, first edition deleted":
        api.soft_delete_document_version(db, api.get_active_document_version_uuid(db, ident, 2))

    snapshot = await navigation_core.load_navigation_sections(ident, db)
    shown, nodes = second if change == "new edition" else first, snapshot["nodes"]
    assert snapshot["content"] == shown.text
    assert len(snapshot["page_map"]) == len(shown.metadata["page_map"])
    assert [node["source"] for node in nodes] == ["pdf_outline"] * (len(snapshot["page_map"]) if outline_fits else 0)
    for node in nodes:
        start, _ = resolve_navigation_span(
            node, nodes, snapshot["page_map"], len(shown.text), content=shown.text,
        )
        assert shown.text[start:].startswith(f"{node['title']} text.")


def without(metadata, *keys):
    return {key: value for key, value in metadata.items() if key not in keys}


def test_an_inherited_page_map_never_names_the_file_of_another_text(database):
    db, ident = database("mixed", content="Saved before the first upload.")
    first, second = edition("Introduction"), edition("Foreword", "Introduction")
    api.create_document_version(
        db, ident, first.text, safe_metadata=json.dumps(without(first.metadata, "page_map_source_hash")),
    )
    api.create_document_version(db, ident, second.text, safe_metadata=json.dumps(second.metadata))
    DocumentVersionsRepository.from_legacy_db(db).update_metadata(
        ident, {"doi": "10.1/x"}, new_version=True, content=first.text,
    )
    saved = json.loads(api.get_document_version(db, media_id=ident)["safe_metadata"])
    assert saved == {**without(first.metadata, "page_map_source_hash"), "doi": "10.1/x"}


def test_empty_latest_version_falls_back_to_the_saved_text(database):
    db, ident = database("empty", content="The saved text.")
    api.create_document_version(db, ident, "")
    assert navigation_core._get_media_text(ident, db.get_media_by_id(ident), db) == "The saved text."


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
async def test_generated_fallback_is_scoped_and_cache_disabled_routes_agree(database, reader, monkeypatch):
    db, ident = database("generated", content="# Alpha\n\nHello reader")
    db.delete_document_structure_for_media(ident)
    reader.update(db=db, owner=1)
    cache = _FakeRedis()
    base = f"/api/v1/media/{ident}/navigation"
    responses = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for selected_cache in (cache, None):
            monkeypatch.setattr(
                response_cache, "get_cache_client", lambda selected_cache=selected_cache: selected_cache
            )
            generated = (await client.get(base, params={"include_generated_fallback": "true"})).json()
            assert generated["available"]
            assert not (await client.get(base)).json()["available"]
            assert (await client.get(f"{base}/{generated['nodes'][0]['id']}/content")).status_code == 404
            responses.append(generated)
    assert responses[0] == responses[1]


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
    monkeypatch.setattr(response_cache, "get_cache_client", lambda: cache)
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
