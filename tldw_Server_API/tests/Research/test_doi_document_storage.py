"""Exercise the real Media DB behind both mounted DOI ingestion routes."""

import json
import sqlite3
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib
from tldw_Server_API.app.core.Third_Party import Unpaywall


@pytest.fixture
def ingest(tmp_path, monkeypatch, paper_search_app):
    path = tmp_path / "papers.db"
    db = MediaDatabase(db_path=str(path), client_id="paper-test")
    paper_search_app.dependency_overrides[get_media_db_for_user] = lambda: db
    pdf_url = "https://example.org/paper.pdf"
    monkeypatch.setattr(Unpaywall, "resolve_oa_pdf", lambda doi: (pdf_url, None))
    response = AsyncMock()
    response.headers = {"content-type": "application/pdf"}

    async def download(*, url, dest, **kwargs):
        assert url == pdf_url
        dest.write_bytes(b"%PDF")

    monkeypatch.setattr(http_client, "afetch", AsyncMock(return_value=response))
    monkeypatch.setattr(http_client, "adownload", download)
    processor = AsyncMock()
    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf_task", processor)
    try:
        with TestClient(paper_search_app, raise_server_exceptions=False) as client:
            def submit(route, result, *, chunking=False):
                processor.return_value = result
                doi = "10.1234/" + route
                if route == "single":
                    return client.post("/api/v1/paper-search/ingest/by-doi", params={"doi": doi, "perform_chunking": chunking})
                item = {"doi": doi}
                if route == "direct":
                    item["pdf_url"] = pdf_url
                return client.post("/api/v1/paper-search/ingest/batch", json={"items": [item], "perform_chunking": chunking})

            yield submit, path
    finally:
        db.close_connection()


@pytest.mark.parametrize("route", ["single", "batch", "direct"])
def test_doi_stores_one_json_document_and_preserves_canonical_text(ingest, route):
    submit, path = ingest
    body = "First paragraph.\n\nSecond paragraph."
    result = {"status": "Warning", "content": body, "summary": "partial extraction",
              "metadata": {"title": "Paper", "author": "Researcher"},
              "chunks": [{"text": "First paragraph."}, {"text": "paragraph.\n\nSecond paragraph."}]}
    response = submit(route, result)
    assert response.status_code == 200, response.text
    if route != "single":
        assert response.json()["succeeded"] == 1
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT content, safe_metadata, analysis_content FROM DocumentVersions").fetchall()
    assert len(rows) == 1
    content, encoded, analysis = rows[0]
    metadata = json.loads(encoded)
    assert content == body
    assert analysis == "partial extraction"
    assert metadata["doi"] == "10.1234/" + route
    assert metadata["provider"] == ("unpaywall" if route == "single" else "batch")
    assert metadata["pdf_url"] == "https://example.org/paper.pdf"


@pytest.mark.parametrize("route", ["single", "batch"])
def test_overlapping_chunks_reference_the_stored_body(ingest, route):
    submit, path = ingest
    body = "first second third fourth"
    chunks = [
        {"text": "first second third", "metadata": {"start_offset": 0, "end_offset": 18}},
        {"text": "third fourth", "metadata": {"start_offset": 13, "end_offset": 25}},
    ]
    response = submit(route, {"content": body, "chunks": chunks}, chunking=True)
    assert response.status_code == 200, response.text
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT content FROM DocumentVersions").fetchone() == (body,)
        stored = conn.execute("SELECT chunk_text, start_char, end_char FROM UnvectorizedMediaChunks ORDER BY chunk_index").fetchall()
    assert stored == [(body[:18], 0, 18), (body[13:], 13, 25)]


@pytest.mark.parametrize("route", ["single", "batch"])
@pytest.mark.parametrize(("result", "expected"), [
    ({"text": "old text"}, "old text"),
    ({"transcript": "old transcript"}, "old transcript"),
    ({"chunks": [{"text": "first"}, {"text": "second"}]}, "first\n\nsecond"),
    ({"chunks": [{"text": "first second", "metadata": {"start_index": 0, "end_index": 12}},
                 {"text": "second third", "metadata": {"start_index": 6, "end_index": 18}}]}, "first second third"),
])
def test_older_processor_shapes_remain_ingestible(ingest, route, result, expected):
    submit, path = ingest
    assert submit(route, result).status_code == 200
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT content FROM DocumentVersions").fetchall() == [(expected,)]


@pytest.mark.parametrize("route", ["single", "batch"])
@pytest.mark.parametrize("result", [
    {"status": "Warning", "content": "  ", "chunks": [{"text": "generated description"}]},
    {"status": "Error", "content": "incomplete"},
    {"chunks": [{"text": "abc", "start_char": 0, "end_char": 3},
                {"text": "xyz", "start_char": 1, "end_char": 4}]},
])
def test_unusable_extraction_does_not_create_a_media_row(ingest, route, result):
    submit, path = ingest
    response = submit(route, result)
    if route == "single":
        assert response.status_code == 422
    else:
        assert response.json()["failed"] == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM Media").fetchone() == (0,)


@pytest.mark.parametrize("route", ["single", "batch"])
def test_failed_version_write_rolls_back_parent(ingest, route):
    submit, path = ingest
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TRIGGER reject_version BEFORE INSERT ON DocumentVersions BEGIN SELECT RAISE(ABORT, 'write failed'); END")
    response = submit(route, {"content": "canonical"})
    assert response.status_code == 500 or (route == "batch" and response.json()["failed"] == 1)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM Media").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM DocumentVersions").fetchone() == (0,)
