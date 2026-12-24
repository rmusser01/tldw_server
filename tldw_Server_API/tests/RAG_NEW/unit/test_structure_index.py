import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever, RetrievalConfig


def build_content_and_chunks():


     # Minimal two-section document with one paragraph each
    content = (
        "# Introduction\n"
        "Intro para one.\n\n"
        "# Methods\n"
        "Methods para one.\n"
    )
    # Compute paragraph spans
    p1 = "Intro para one."
    p2 = "Methods para one."
    s1 = content.index(p1)
    e1 = s1 + len(p1)
    s2 = content.index(p2)
    e2 = s2 + len(p2)
    chunks = [
        {
            "text": content[s1:e1],
            "start_char": s1,
            "end_char": e1,
            "chunk_type": "text",
            "metadata": {"section_path": ["Introduction"]},
        },
        {
            "text": content[s2:e2],
            "start_char": s2,
            "end_char": e2,
            "chunk_type": "text",
            "metadata": {"section_path": ["Methods"]},
        },
    ]
    return content, chunks, (s1, e1), (s2, e2)


def build_nested_content_and_chunk():
    content = (
        "# Part I\n"
        "## Chapter 1\n"
        "### Section A\n"
        "Nested paragraph text.\n"
    )
    paragraph = "Nested paragraph text."
    start = content.index(paragraph)
    end = start + len(paragraph)
    chunk = {
        "text": content[start:end],
        "start_char": start,
        "end_char": end,
        "chunk_type": "text",
        "metadata": {"section_path": ["Part I", "Chapter 1", "Section A"]},
    }
    return content, [chunk], (start, end)


def test_structure_index_write_and_lookup(monkeypatch):


     # Enable structure index population
    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    db = MediaDatabase(db_path=":memory:", client_id="test")

    content, chunks, p1, p2 = build_content_and_chunks()
    mid, muuid, msg = db.add_media_with_keywords(
        url="local://test-structure",
        title="Struct Doc",
        media_type="web_document",
        content=content,
        keywords=["test"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert mid is not None

    # Ensure sections present
    rows = db.execute_query(
        "SELECT COUNT(*) AS c FROM DocumentStructureIndex WHERE media_id = ? AND kind IN ('section','header')",
        (mid,),
    ).fetchone()
    assert (rows["c"] if rows else 0) >= 2

    # Ensure paragraphs present
    rows = db.execute_query(
        "SELECT COUNT(*) AS c FROM DocumentStructureIndex WHERE media_id = ? AND kind = 'paragraph'",
        (mid,),
    ).fetchone()
    assert (rows["c"] if rows else 0) >= 2

    # Lookup section by offset for first paragraph
    sec = db.lookup_section_for_offset(mid, p1[0])
    assert sec and isinstance(sec, dict) and "title" in sec and sec["title"].lower().startswith("intro")


def test_structure_index_lookup_by_heading(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    db = MediaDatabase(db_path=":memory:", client_id="test")

    content, chunks, _p1, _p2 = build_content_and_chunks()
    mid, _muuid, _msg = db.add_media_with_keywords(
        url="local://test-structure-heading",
        title="Struct Doc Heading",
        media_type="web_document",
        content=content,
        keywords=["test"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert mid is not None

    section = db.lookup_section_by_heading(mid, "methods")
    assert section is not None
    assert section[0] < section[1]
    assert section[2] == "Methods"


def test_structure_index_persists_parent_section_hierarchy(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    db = MediaDatabase(db_path=":memory:", client_id="test")

    content, chunks, paragraph_span = build_nested_content_and_chunk()
    mid, _muuid, _msg = db.add_media_with_keywords(
        url="local://test-structure-hierarchy",
        title="Nested Struct Doc",
        media_type="web_document",
        content=content,
        keywords=["hierarchy"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert mid is not None

    section_rows = db.execute_query(
        "SELECT id, path, parent_id FROM DocumentStructureIndex "
        "WHERE media_id = ? AND kind IN ('section','header')",
        (mid,),
    ).fetchall()
    by_path = {row["path"]: row for row in section_rows}

    assert "Part I" in by_path
    assert "Part I / Chapter 1" in by_path
    assert "Part I / Chapter 1 / Section A" in by_path

    root = by_path["Part I"]
    chapter = by_path["Part I / Chapter 1"]
    section = by_path["Part I / Chapter 1 / Section A"]
    assert root["parent_id"] is None
    assert chapter["parent_id"] == root["id"]
    assert section["parent_id"] == chapter["id"]

    paragraph_row = db.execute_query(
        "SELECT path, parent_id FROM DocumentStructureIndex "
        "WHERE media_id = ? AND kind = 'paragraph' AND start_char = ? LIMIT 1",
        (mid, paragraph_span[0]),
    ).fetchone()
    assert paragraph_row is not None
    assert paragraph_row["path"] == "Part I / Chapter 1 / Section A"
    assert paragraph_row["parent_id"] == section["id"]


@pytest.mark.asyncio
async def test_chunk_retrieval_enriches_section_metadata(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    db = MediaDatabase(db_path=":memory:", client_id="test")
    content, chunks, p1, p2 = build_content_and_chunks()
    mid, muuid, msg = db.add_media_with_keywords(
        url="local://test-retrieval",
        title="Struct Doc 2",
        media_type="web_document",
        content=content,
        keywords=["test"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert mid

    retr = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(max_results=5, use_fts=True, fts_level='chunk'),
        media_db=db,
        user_id="unit",
    )
    # Monkeypatch db.execute_query to simulate FTS results while still using real structure lookups
    original_execute = db.execute_query

    class _CursorStub:
        def __init__(self, rows):
            self._rows = rows
        def fetchall(self):
            return self._rows
        def fetchone(self):
            return self._rows[0] if self._rows else None

    def fake_execute_query(query: str, params=None, *, commit: bool = False):
        q = (query or "").lower()
        if "from unvectorized_chunks_fts" in q and "join" in q:
            # Simulate one chunk row resulting from FTS
            rows = [{
                'chunk_uuid': 'stub-uuid-1',
                'chunk_rowid': 1,
                'media_id': mid,
                'chunk_text': chunks[0]['text'],
                'start_char': chunks[0]['start_char'],
                'end_char': chunks[0]['end_char'],
                'chunk_type': chunks[0]['chunk_type'],
                'chunk_index': 0,
                'title': 'Struct Doc 2',
                'media_type': 'web_document',
                'url': 'local://test-retrieval',
                'rank': 1.0,
            }]
            return _CursorStub(rows)
        if "select count(*) as c from unvectorized_chunks_fts" in q:
            return _CursorStub([{"c": 1}])
        return original_execute(query, params, commit=commit)

    db.execute_query = fake_execute_query  # type: ignore

    docs = await retr.retrieve(query="Intro", media_type="web_document")
    assert docs, "expected some docs from simulated chunk-FTS"
    md = docs[0].metadata or {}
    assert "section_title" in md and md["section_title"], "missing section_title enrichment"
    assert "section_start" in md and md["section_end"] is not None


@pytest.fixture(params=["sqlite", "postgres"])
def structure_store(request, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory

    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="41", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def span(start, end, path=None, kind="text", text="needle"):
    return {
        "text": text,
        "start_char": start,
        "end_char": end,
        "chunk_type": kind,
        "metadata": {"section_path": path} if path is not None else {},
    }


def ingest(db, chunks=None, *, content="needle " * 24, url="local://indexed", overwrite=False):
    media_id, _, _ = db.add_media_with_keywords(
        url=url,
        title="Navigation",
        media_type="web_document",
        content=content,
        chunks=chunks,
        overwrite=overwrite,
    )
    assert media_id is not None  # nosec B101
    return media_id


def indexed_rows(db, media_id):
    rows = db.execute_query(
        "SELECT id, parent_id, kind, path, start_char, end_char, order_index "
        "FROM DocumentStructureIndex WHERE media_id = ? ORDER BY id",
        (media_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def test_navigation_tracks_changed_and_identical_content_replacements(structure_store):
    db = structure_store
    original = ingest(db, [span(0, 32, ["Old", "Chapter"])])
    other = ingest(db, [span(0, 10, ["Keep"])], content="other file", url="local://unrelated")
    unrelated = indexed_rows(db, other)
    for start, end, path in [(12, 27, ["New", "First"]), (42, 60, ["New", "Final"])]:
        assert ingest(db, [span(start, end, path)], content="a new document " * 6, overwrite=True) == original  # nosec B101
        selected = db.lookup_section_for_offset(original, start)
        assert selected is not None and selected["title"] == path[-1]  # nosec B101
        assert (selected["start_char"], selected["end_char"]) == (start, end)  # nosec B101
        assert db.lookup_section_for_offset(original, start - 1) is None  # nosec B101
        assert db.lookup_section_for_offset(original, end) is None  # nosec B101
        assert db.lookup_section_by_heading(original, "Old") is None  # nosec B101
        rows = indexed_rows(db, original)
        root, leaf, paragraph = rows
        assert (root["path"], leaf["path"], paragraph["path"]) == ("New", " / ".join(path), " / ".join(path))  # nosec B101
        assert (root["parent_id"], leaf["parent_id"], paragraph["parent_id"]) == (None, root["id"], leaf["id"])  # nosec B101
        assert indexed_rows(db, other) == unrelated  # nosec B101


def test_omitted_empty_and_disabled_snapshots_preserve_scope(structure_store, monkeypatch):
    db = structure_store
    media_id = ingest(db, [span(0, 32, ["Old"])])
    db.write_document_structure_index(
        media_id,
        [
            {"kind": "header", "level": 1, "title": "Historical", "start_char": 0, "end_char": 32},
        ],
    )
    historical = indexed_rows(db, media_id)
    ingest(db, overwrite=True)
    assert indexed_rows(db, media_id) == historical  # nosec B101
    with monkeypatch.context() as flags:
        flags.setenv("RAG_ENABLE_STRUCTURE_INDEX", "0")
        ingest(db, [span(2, 8, ["Disabled"])], overwrite=True)
        assert indexed_rows(db, media_id) == historical  # nosec B101
        new_id = ingest(db, [span(0, 4, ["Never indexed"])], url="local://flagged", content="flagged content")
        assert indexed_rows(db, new_id) == []  # nosec B101
    ingest(db, [span(7, 21)], overwrite=True)
    rows = indexed_rows(db, media_id)
    assert [(r["kind"], r["parent_id"], r["start_char"]) for r in rows] == [("paragraph", None, 7)]  # nosec B101
    assert db.lookup_section_for_offset(media_id, 10) is None  # nosec B101
    ingest(db, [], overwrite=True)
    assert indexed_rows(db, media_id) == []  # nosec B101
    assert not db.has_unvectorized_chunks(media_id)  # nosec B101


@pytest.mark.parametrize("failure", ["clear", "section", "parent", "paragraph"])
@pytest.mark.parametrize("change_text", [False, True])
def test_structure_failure_rolls_back_the_chunk_and_media_snapshot(structure_store, monkeypatch, failure, change_text):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    db = structure_store
    media_id = ingest(db, [span(0, 30, ["Old"])])
    original = indexed_rows(db, media_id)

    def snapshot():
        media = db.execute_query("SELECT content, version FROM Media WHERE id = ?", (media_id,)).fetchone()
        chunks = db.execute_query(
            "SELECT uuid, chunk_text FROM UnvectorizedMediaChunks WHERE media_id = ? ORDER BY chunk_index",
            (media_id,),
        ).fetchall()
        return dict(media), [dict(row) for row in chunks]

    before = snapshot()
    execute = db._execute_with_connection

    def fail_stage(conn, sql, params=None):
        query = " ".join(sql.lower().split())
        if "documentstructureindex" in query:
            is_insert = query.startswith("insert")
            targeted = {
                "clear": query.startswith("delete"),
                "section": is_insert and ("section" in (params or ()) or "'section'" in query),
                "parent": query.startswith("update") or bool(is_insert and params and params[1] is not None),
                "paragraph": is_insert and ("'paragraph'" in query or "paragraph" in (params or ())),
            }
            if targeted[failure]:
                raise DatabaseError("injected structure write failure")
        return execute(conn, sql, params)

    with monkeypatch.context() as fault:
        fault.setattr(db, "_execute_with_connection", fail_stage)
        with pytest.raises(DatabaseError, match="injected structure write failure"):
            ingest(
                db,
                [span(3, 18, ["New", "Child"], text="replacement")],
                overwrite=True,
                content="changed text " * 6 if change_text else "needle " * 24,
            )
    assert snapshot() == before  # nosec B101
    assert indexed_rows(db, media_id) == original  # nosec B101
    assert db.lookup_section_for_offset(media_id, 4)["title"] == "Old"  # nosec B101


@pytest.mark.parametrize("shape", ["none", "disjoint", "overlap"])
def test_parent_selection_matches_position_priority_with_bounded_work(
    structure_store, monkeypatch, shape, record_property
):
    db = structure_store
    size = 48
    headers = []
    if shape == "disjoint":
        headers = [span(i * 10, i * 10 + 6, ["Root", f"Heading {i}"], "heading") for i in range(size)]
    elif shape == "overlap":
        headers = [span(i, 2 * size - i, [f"Part {i}", "Repeated"], "heading") for i in range(size)]
        headers += [
            span(9, 95, ["Broad", "Repeated"], "heading"),
            span(9, 95, ["Another", "Repeated"], "heading"),
            span(8, 22, ["Deep", "Repeated", "Leaf"], "heading"),
        ]
    conversions = 0

    class ObservedOffset(int):
        def __int__(self):
            nonlocal conversions
            conversions += 1
            return super().__int__()

    paragraphs = [span(ObservedOffset(i), i + 1, kind=("text", "list", "code")[i % 3]) for i in range(2 * size, -1, -1)]
    if shape == "overlap":
        paragraphs.extend([span(11, 13, ["Broad", "Repeated"]), span(9, 10, ["Another", "Repeated"])])
    reads = []
    parent_updates = []
    execute = db._execute_with_connection

    def count_structure_reads(conn, sql, params=None):
        query = " ".join(sql.lower().split())
        if query.startswith("select") and "from documentstructureindex" in query:
            reads.append(query)
        if query.startswith("update documentstructureindex set parent_id"):
            parent_updates.append(query)
        return execute(conn, sql, params)

    with monkeypatch.context() as instrumentation:
        instrumentation.setattr(db, "_execute_with_connection", count_structure_reads)
        media_id = ingest(db, headers + paragraphs)
    record_property("structure_reads", len(reads))
    record_property("section_parent_updates", len(parent_updates))
    record_property("offset_conversions", conversions)
    assert not reads and not parent_updates  # nosec B101
    assert conversions < 12 * len(paragraphs), conversions  # nosec B101
    rows = indexed_rows(db, media_id)
    sections = {r["id"]: r for r in rows if r["kind"] == "section"}
    actual = sorted((r for r in rows if r["kind"] == "paragraph"), key=lambda r: r["order_index"])
    assert len(actual) == len(paragraphs)  # nosec B101
    # Independent SQL oracle is the public RAG navigation contract for stored offsets.
    for paragraph in actual:
        selected = db.lookup_section_for_offset(media_id, paragraph["start_char"])
        assert paragraph["parent_id"] == (selected["id"] if selected else None)  # nosec B101
        if paragraph["parent_id"] is not None:
            assert sections[paragraph["parent_id"]]["kind"] == "section"  # nosec B101
    if shape == "overlap":
        assert sections[actual[-2]["parent_id"]]["path"] == "Deep / Repeated / Leaf"  # nosec B101


def test_rag_toolbox_navigates_the_replacement_section(structure_store, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import agentic_execution
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    db = structure_store
    content = "unaltered prose without the metadata headings"
    media_id = ingest(db, [span(0, 6, ["Intro"])], content=content)
    doc = Document(id=str(media_id), content=content, metadata={"media_id": media_id})
    toolbox = agentic_execution.AgenticToolbox([doc], agentic_execution.AgenticConfig())
    monkeypatch.setattr(agentic_execution, "_STRUCT_DB", db)
    assert toolbox.open_section(doc, "Intro") == (0, 6)  # nosec B101
    ingest(db, [span(10, 25, ["Evidence"])], content=content, overwrite=True)
    assert toolbox.open_section(doc, "Evidence") == (10, 25)  # nosec B101
    assert toolbox.open_section(doc, "Intro") is None  # nosec B101


def test_equal_depth_and_start_preserve_first_heading_priority(structure_store):
    db = structure_store
    chunks = [
        span(0, 20, ["Root", "First"], "heading"),
        span(0, 20, ["Root", "Second"], "heading"),
        span(5, 10, ["Fork", "Later"], "heading"),
        span(0, 2, ["Root", "Second"]),
        span(5, 7),
        span(10, 11),
        span(20, 21),
    ]
    media_id = ingest(db, chunks)
    rows = indexed_rows(db, media_id)
    paths = {r["id"]: r["path"] for r in rows if r["kind"] == "section"}
    parents = [paths.get(r["parent_id"]) for r in rows if r["kind"] == "paragraph"]
    assert parents == ["Root / First", "Fork / Later", "Root / First", None]  # nosec B101


def test_caller_can_catch_failed_structure_write_and_commit_other_work(structure_store, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    db = structure_store
    mid = ingest(db, [span(0, 20, ["Original"])])
    previous = indexed_rows(db, mid)
    execute = db._execute_with_connection

    def fail_insert(conn, sql, params=None):
        if "INSERT INTO DocumentStructureIndex" in sql:
            raise DatabaseError("structure unavailable")
        return execute(conn, sql, params)

    with db.transaction():
        with monkeypatch.context() as fault:
            fault.setattr(db, "_execute_with_connection", fail_insert)
            with pytest.raises(DatabaseError, match="structure unavailable"):
                ingest(db, [span(8, 10, ["Changed"])], content="new body", overwrite=True)
        other = ingest(db, [span(0, 3, ["Other"])], content="other body", url="local://outer")
    assert indexed_rows(db, mid) == previous  # nosec B101
    assert db.lookup_section_for_offset(other, 0)["title"] == "Other"  # nosec B101


def mounted_reprocess_client(db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.endpoints.media import reprocess
    from tldw_Server_API.tests.Media.test_media_reprocess_endpoint import _principal_override

    app = FastAPI()
    app.include_router(reprocess.router, prefix="/api/v1/media")
    app.dependency_overrides[reprocess.get_request_user] = lambda: reprocess.User(id=41, username="reader")
    app.dependency_overrides[reprocess.get_media_db_for_user] = lambda: db
    app.dependency_overrides[get_auth_principal] = _principal_override()
    return TestClient(app, raise_server_exceptions=False)


def test_mounted_reprocess_replaces_full_structure_and_rolls_back_failed_index(structure_store, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

    db = structure_store
    mid = ingest(db, [span(0, 21, ["Before"])])
    result = [span(0, 18, ["First"], text="replacement body")]
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chunking.improved_chunking_process",
        lambda *_args, **_kwargs: result,
    )
    request = {"perform_chunking": True, "chunk_method": "sentences", "chunk_size": 10, "generate_embeddings": False}
    url = f"/api/v1/media/{mid}/reprocess"
    with mounted_reprocess_client(db) as http:
        reply = http.post(url, json=request)
        assert reply.status_code == 200, reply.text  # nosec B101
        assert db.lookup_section_for_offset(mid, 0)["title"] == "First"  # nosec B101
        before = indexed_rows(db, mid)
        execute = db._execute_with_connection

        def fail_insert(conn, sql, params=None):
            if "INSERT INTO DocumentStructureIndex" in sql:
                raise DatabaseError("structure unavailable")
            return execute(conn, sql, params)

        with monkeypatch.context() as fault:
            fault.setattr(db, "_execute_with_connection", fail_insert)
            result[:] = [span(2, 6, ["Failed"], text="must roll back")]
            assert http.post(url, json=request).status_code == 500  # nosec B101
        assert indexed_rows(db, mid) == before  # nosec B101
        chunks = db.get_unvectorized_chunks_in_range(mid, 0, 1)
        assert [row["chunk_text"] for row in chunks] == ["replacement body"]  # nosec B101
        result.clear()
        assert http.post(url, json=request).status_code == 200  # nosec B101
    assert indexed_rows(db, mid) == []  # nosec B101


def test_mounted_plain_chunker_publishes_paragraph_offsets(structure_store):
    db = structure_store
    content = "Some words about apples. Next come pears. Plums and cherries follow."
    mid = ingest(db, [span(0, 12, ["Obsolete"])], content=content)
    with mounted_reprocess_client(db) as http:
        result = http.post(
            f"/api/v1/media/{mid}/reprocess",
            json={"chunk_method": "words", "chunk_size": 4, "chunk_overlap": 1, "generate_embeddings": False},
        )
    assert result.status_code == 200, result.text  # nosec B101
    chunks = db.execute_query(
        "SELECT start_char, end_char FROM UnvectorizedMediaChunks WHERE media_id = ? ORDER BY chunk_index", (mid,)
    ).fetchall()
    assert len(chunks) > 1 and chunks[0]["start_char"] == 0  # nosec B101
    assert [(r["kind"], r["parent_id"], r["start_char"], r["end_char"]) for r in indexed_rows(db, mid)] == [  # nosec B101
        ("paragraph", None, ch["start_char"], ch["end_char"]) for ch in chunks
    ]


def test_quote_and_explicit_paragraph_kinds_keep_their_parent(structure_store):
    db = structure_store
    mid = ingest(db, [
        span(0, 30, ["Heading"], "heading"),
        span(2, 8, kind="quote"),
        span(12, 19, kind="paragraph"),
        span(21, 25, kind="table"),
    ])
    rows = indexed_rows(db, mid)
    assert [(r["start_char"], r["end_char"], r["parent_id"]) for r in rows if r["kind"] == "paragraph"] == [  # nosec B101
        (2, 8, rows[0]["id"]), (12, 19, rows[0]["id"])
    ]


def test_repeated_heading_starts_a_new_section_with_its_own_parent():
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.structure_index_ops import _structure_from_chunks

    paths = [["One"], ["One", "Notes"], ["One", "Notes"], ["Two"], ["Two", "Notes"], ["One"], ["One", "Notes"]]
    chunks = [
        {"text": "x", "start_char": n * 10, "end_char": n * 10 + 10, "metadata": {"section_path": path}}
        for n, path in enumerate(paths)
    ]
    sections, paragraphs = _structure_from_chunks(chunks, "text")
    assert [(s["path"], s["start_char"], s["end_char"], s["parent"] and s["parent"]["start_char"]) for s in sections] == [
        ("One", 0, 30, None), ("Two", 30, 50, None), ("One", 50, 70, None),
        ("One / Notes", 10, 30, 0), ("Two / Notes", 40, 50, 30), ("One / Notes", 60, 70, 50),
    ]
    assert [p["path"] for p in paragraphs] == [" / ".join(path) for path in paths]


def test_literal_slash_heading_is_distinct_from_a_nested_path(structure_store):
    from tldw_Server_API.app.api.v1.endpoints.media import navigation

    db = structure_store
    content = "# Input / Output\n\nLiteral title.\n\n# Input\n\n## Output\n\nNested title.\n"
    mid = ingest(db, [span(0, 12, ["Obsolete"])], content=content)
    with mounted_reprocess_client(db) as http:
        response = http.post(
            f"/api/v1/media/{mid}/reprocess",
            json={
                "hierarchical_chunking": True, "chunk_method": "words", "chunk_size": 18,
                "chunk_overlap": 1, "generate_embeddings": False,
            },
        )
    assert response.status_code == 200, response.text  # nosec B101
    for nodes in (
        navigation._extract_document_structure_nodes(mid, db),
        navigation._extract_chunk_metadata_nodes(mid, db),
    ):
        by_title = {node["title"]: node for node in nodes}
        assert set(by_title) == {"Input / Output", "Input", "Output"}  # nosec B101
        assert by_title["Input / Output"]["parent_id"] is None  # nosec B101
        assert by_title["Output"]["parent_id"] == by_title["Input"]["id"]  # nosec B101
    assert db.lookup_section_for_offset(mid, content.index("Literal"))["title"] == "Input / Output"  # nosec B101
    assert db.lookup_section_for_offset(mid, content.index("Nested"))["title"] == "Output"  # nosec B101


def test_legacy_slash_path_without_structured_ancestry_keeps_its_levels(structure_store):
    db = structure_store
    mid = ingest(db, [span(0, 10, "Legacy/Child")])
    root, child, paragraph = indexed_rows(db, mid)
    assert (root["path"], child["path"], paragraph["path"]) == ("Legacy", "Legacy / Child", "Legacy / Child")  # nosec B101
    assert child["parent_id"] == root["id"] and paragraph["parent_id"] == child["id"]  # nosec B101


def test_mounted_sqlite_structure_trigger_failure_returns_the_safe_storage_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_STRUCTURE_INDEX", "1")
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="41")
    try:
        mid = ingest(db, [span(0, 12, ["Original"])])
        before = indexed_rows(db, mid)
        db.execute_query(
            "CREATE TRIGGER reject_structure BEFORE DELETE ON DocumentStructureIndex "
            "BEGIN SELECT RAISE(ABORT, 'private-marker'); END", commit=True
        )
        with mounted_reprocess_client(db) as http:
            result = http.post(f"/api/v1/media/{mid}/reprocess", json={"generate_embeddings": False})
        assert result.status_code == 500  # nosec B101
        assert result.json() == {"detail": "Failed to update media chunks"}  # nosec B101
        assert indexed_rows(db, mid) == before  # nosec B101
    finally:
        db.close_connection()


def test_incremental_append_keeps_existing_navigation_and_invalid_replacement_rolls_back(structure_store):
    from tldw_Server_API.app.core.DB_Management.media_db.errors import InputError

    db = structure_store
    mid = ingest(db, [span(0, 12, ["Original"])])
    before = indexed_rows(db, mid)
    db.process_unvectorized_chunks(mid, [{"chunk_text": "appended", "chunk_index": 1}])
    with pytest.raises(InputError):
        db.replace_unvectorized_chunk_snapshot(mid, [{"chunk_text": "incomplete"}])
    assert indexed_rows(db, mid) == before  # nosec B101
    assert db.get_unvectorized_chunk_count(mid) == 2  # nosec B101


@settings(max_examples=60, derandomize=True)
@given(st.lists(st.tuples(st.integers(-12, 12), st.integers(-12, 12), st.integers(1, 4)), max_size=12))
def test_prepared_lookup_agrees_with_ranked_half_open_intervals(ranges):
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.structure_index_ops import _parents_at_offsets

    sections = [
        {"id": i, "start_char": start, "end_char": end, "level": level}
        for i, (start, end, level) in enumerate(ranges, 1)
    ]
    ranked = sorted(sections, key=lambda s: (-s["level"], -s["start_char"], s["id"]))
    offsets = range(14, -15, -1)
    expected = {}
    for pos in offsets:
        for row in ranked:
            if row["start_char"] <= pos < row["end_char"]:
                expected[pos] = row["id"]
                break
    assert _parents_at_offsets(ranked, offsets) == expected  # nosec B101


@pytest.mark.parametrize("second_index", [0, 1])
def test_concurrent_complete_publishers_leave_one_chunk_and_matching_structure(structure_store, monkeypatch, second_index):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event

    db = structure_store
    mid = ingest(db, [])
    other = MediaDatabase(db.db_path_str, client_id=db.client_id, backend=db.backend)
    first_cleared, release, second_entered = Event(), Event(), Event()
    clear = db.clear_unvectorized_chunks

    def hold_after_clear(media_id):
        count = clear(media_id)
        first_cleared.set()
        assert release.wait(15)  # nosec B101
        return count

    def publish(store, title):
        chunk = {
            "chunk_text": title,
            "chunk_index": second_index if store is other else 0,
            "chunk_type": "text",
            "start_char": 0,
            "end_char": len(title),
            "metadata": {"section_path": [title]},
        }
        if store is other:
            second_entered.set()
        store.replace_unvectorized_chunk_snapshot(mid, [chunk])

    monkeypatch.setattr(db, "clear_unvectorized_chunks", hold_after_clear)
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(publish, db, "first")
            try:
                assert first_cleared.wait(15)  # nosec B101
                second = workers.submit(publish, other, "second")
                assert second_entered.wait(15)  # nosec B101
                try:
                    second.result(timeout=0.5)
                except TimeoutError:
                    pass
            finally:
                release.set()
            first.result(timeout=15)
            second.result(timeout=15)
        chunks = db.get_unvectorized_chunks_in_range(mid, 0, 1)
        selected = db.lookup_section_for_offset(mid, 0)
        assert selected is not None  # nosec B101
        assert [r["chunk_text"] for r in chunks] == [selected["title"]]  # nosec B101
    finally:
        other.close_connection()
