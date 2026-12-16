"""Paper routes share one worker projection and one version of each provider record."""

import asyncio
import json
import sqlite3
import threading
from contextlib import closing
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import paper_search as api
from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase
from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

PREFIX = "/api/v1/paper-search/"
PDF = "https://example.org/article.pdf"
BODY = "# Heading\n\nFirst paragraph.\n\nSecond paragraph."
DOI = "10.1234/abc"
ROUTES = [
    ("arxiv/ingest", {"arxiv_id": "1234.5678"}),
    ("earthrxiv/ingest", {"osf_id": "abcde"}),
    ("pubmed/ingest", {"pmid": "123"}),
    ("semantic-scholar/ingest", {"paper_id": "123"}),
    ("pmc-oa/ingest-pdf", {"pmcid": "PMC123", "enrich_metadata": False}),
    ("ingest/by-doi", {"doi": DOI}),
    ("osf/ingest", {"osf_id": "abcde"}),
    ("zenodo/ingest", {"record_id": "123"}),
    ("figshare/ingest", {"article_id": "123"}),
    ("figshare/ingest-by-doi", {"doi": DOI}),
    ("hal/ingest", {"docid": "123"}),
    ("vixra/ingest", {"vid": "1901.0001"}),
    *(
        ("ingest/batch", item)
        for item in [{"pdf_url": PDF}, {"doi": DOI}, {"pmcid": "PMC123"}, {"arxiv_id": "1234.5678"}]
    ),
]
PIECE = {
    "text": "# Heading",
    "metadata": {
        "paragraph_kind": "header_atx",
        "start_offset": 0,
        "end_offset": 9,
        "ancestry_titles": ["Heading"],
        "section_path": "1",
    },
}


@pytest.fixture
def writer(monkeypatch, paper_search_app, tmp_path):
    path = tmp_path / "paper.db"
    media_db = MediaDatabase(db_path=str(path), client_id="paper-worker")
    writer = Mock(wraps=api._api.get_media_repository(media_db))
    writer.path = path
    paper_search_app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    monkeypatch.setattr(api._api, "get_media_repository", lambda db: writer)
    monkeypatch.setattr(api, "_download_pdf_bytes", AsyncMock(return_value=b"%PDF"))
    try:
        yield writer
    finally:
        media_db.close_connection()


@pytest.fixture
def parsed_pdf(monkeypatch):
    monkeypatch.setattr(pdf, "process_pdf_task", AsyncMock(return_value={"content": BODY, "chunks": [PIECE]}))


async def post(app, route, params, enabled=True):
    settings = {
        "perform_chunking": enabled,
        "perform_analysis": False,
        "chunk_method": "words",
        "chunk_size": 300,
        "chunk_overlap": 10,
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        if route == "ingest/batch":
            return await client.post(PREFIX + route, json={"items": [params], **settings})
        return await client.post(PREFIX + route, params={**settings, **params})


@pytest.mark.asyncio
@pytest.mark.parametrize("route,params", ROUTES)
@pytest.mark.parametrize("enabled", [True, False])
async def test_persist_only_processor_chunks(monkeypatch, paper_search_app, writer, parsed_pdf, route, params, enabled):
    record = {"id": "123", "title": "Version", "pdf_url": PDF, "pmcid": "PMC123", "openAccessPdf": {"url": PDF}}
    for provider, name in [
        (api.Arxiv, "get_arxiv_by_id"),
        (api.EarthRxiv, "get_item_by_id"),
        (api.PubMed, "get_pubmed_by_id"),
        (api.Semantic_Scholar, "get_paper_details_semantic_scholar"),
        (api.Figshare, "get_article_raw"),
        (api.Figshare, "get_article_by_doi"),
        (api.HAL, "by_docid"),
        (api.Vixra, "get_vixra_by_id"),
        (api.Zenodo, "get_record_by_id"),
        (api.OSF, "get_preprint_for_ingest"),
    ]:
        monkeypatch.setattr(provider, name, lambda *args, **kwargs: (record, None))
    monkeypatch.setattr(api.PMC_OA, "download_pmc_pdf", lambda *_: (b"%PDF", "file.pdf", None))
    monkeypatch.setattr(api.Figshare, "extract_pdf_download_url", lambda _: PDF)
    monkeypatch.setattr(api.Unpaywall, "resolve_oa_pdf", lambda _: (PDF, None))
    second_pass = Mock(return_value=[])
    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", second_pass)
    response = await post(paper_search_app, route, params, enabled)
    assert response.status_code == 200, response.text
    writer.add_media_with_keywords.assert_called_once()
    saved = writer.add_media_with_keywords.call_args.kwargs
    assert saved["content"] == BODY
    assert saved["chunk_options"] == ({"method": "words", "max_size": 300, "overlap": 10} if enabled else None)
    assert saved["chunks"] == (
        [{"text": "# Heading", "start_char": 0, "end_char": 9, "chunk_type": "heading", "metadata": PIECE["metadata"]}]
        if enabled
        else None
    )
    second_pass.assert_not_called()
    with closing(sqlite3.connect(writer.path)) as db:
        assert db.execute("SELECT content FROM DocumentVersions").fetchone() == (BODY,)
        assert db.execute("SELECT chunking_status FROM Media").fetchone() == ("completed" if enabled else "pending",)
        rows = db.execute(
            "SELECT chunk_text, start_char, end_char, chunk_type, metadata FROM UnvectorizedMediaChunks"
        ).fetchall()
    if enabled:
        assert len(rows) == 1
        assert rows[0][:4] == ("# Heading", 0, 9, "heading")
        assert json.loads(rows[0][4]) == PIECE["metadata"]
    else:
        assert rows == []


@pytest.mark.asyncio
async def test_worker_chunks_once_while_loop_makes_progress(monkeypatch, paper_search_app, writer):
    monkeypatch.setattr(api.Arxiv, "get_arxiv_by_id", lambda _: ({"title": "Long", "pdf_url": PDF}, None))
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda _: BODY * 3000)
    heartbeat = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []

    def hierarchy(self, text, **options):
        loop.call_soon_threadsafe(heartbeat.set)
        calls.append((heartbeat.wait(1), len(text), options))
        return [PIECE]

    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", hierarchy)
    ordinary = Mock(return_value=[PIECE])
    monkeypatch.setattr(Chunking, "improved_chunking_process", ordinary)
    response = await post(paper_search_app, *ROUTES[0])
    assert response.status_code == 200, response.text
    assert len(calls) == 1
    responsive, size, options = calls[0]
    assert responsive and size > 100000
    assert options == {"method": "words", "max_size": 300, "overlap": 10}
    ordinary.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["osf", "zenodo"])
@pytest.mark.parametrize("outcome", ["file", "missing", "missing_file", "timeout"])
async def test_single_provider_snapshot(monkeypatch, paper_search_app, writer, parsed_pdf, provider, outcome):
    requests = []

    def lookup(*, url, **kwargs):
        requests.append(url)
        version = len(requests)
        if outcome == "timeout":
            raise TimeoutError
        if outcome == "missing":
            raise ThirdPartyHTTPStatusError(404)
        metadata = {"title": f"Version {version}", "doi": f"10.1234/version{version}"}
        if provider == "osf":
            if url.endswith("/file"):
                return {"data": {"links": {"download": PDF}}}
            parent = {"id": "123", "attributes": metadata}
            if outcome == "file":
                parent["relationships"] = {"primary_file": {"links": {"related": {"href": "https://example.org/file"}}}}
            return {"data": parent}
        files: list[dict[str, object]] = [{"key": "no-link.pdf"}]
        if outcome == "file":
            files.append({"key": "work.pdf", "links": {"self": f"{PDF}?version={version}"}})
        return {"id": "123", "metadata": metadata, "files": files}

    monkeypatch.setattr(api.Zenodo, "fetch_json_checked", lookup)
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    params = {"osf_id": "123"} if provider == "osf" else {"record_id": "123"}
    response = await post(paper_search_app, provider + "/ingest", params, False)
    assert response.status_code == {"file": 200, "missing": 404, "missing_file": 404, "timeout": 504}[outcome], (
        response.text
    )
    assert len(requests) == (2 if provider == "osf" and outcome == "file" else 1)
    if outcome == "file":
        saved = writer.add_media_with_keywords.call_args.kwargs
        assert saved["title"] == "Version 1"
        assert json.loads(saved["safe_metadata"])["doi"] == "10.1234/version1"
        api._download_pdf_bytes.assert_awaited_once_with(PDF if provider == "osf" else f"{PDF}?version=1")
    else:
        api._download_pdf_bytes.assert_not_awaited()
        writer.add_media_with_keywords.assert_not_called()


@pytest.mark.parametrize("standalone", [False, True])
def test_osf_included_primary_skips_unnecessary_file_get(monkeypatch, standalone):
    lookup = Mock(
        return_value={
            "data": {
                "id": "123",
                "attributes": {"title": "Included"},
                "relationships": {
                    "primary_file": {
                        "data": {"id": "wanted"},
                        "links": {"related": {"href": "https://example.org/file"}},
                    }
                },
            },
            "included": [
                {"type": "files", "id": "other", "links": {"download": "https://example.org/wrong.pdf"}},
                {"type": "files", "id": "wanted", "links": {"meta": {"download": PDF}}},
            ],
        }
    )
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    monkeypatch.setattr(api.OSF, "fetch_json", lookup)
    if standalone:
        assert api.OSF.get_primary_file_download_url("123") == (PDF, None)
    else:
        item, error = api.OSF.get_preprint_for_ingest("123")
        assert error is None and item["pdf_url"] == PDF
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["params"] == {"include": "primary_file"}


@pytest.mark.asyncio
async def test_pdf_default_still_uses_standard_chunks(monkeypatch):
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda _: BODY)
    ordinary = Mock(return_value=[PIECE])
    hierarchy = Mock(return_value=[PIECE])
    monkeypatch.setattr(Chunking, "improved_chunking_process", ordinary)
    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", hierarchy)
    result = await pdf.process_pdf_task(b"%PDF", "direct.pdf", chunk_method="words")
    assert result["chunks"] == [PIECE]
    ordinary.assert_called_once()
    hierarchy.assert_not_called()


@pytest.mark.asyncio
async def test_osf_file_not_found_distinct_from_missing_parent(monkeypatch, paper_search_app, writer):
    parent = {
        "data": {
            "id": "123",
            "relationships": {"primary_file": {"links": {"related": {"href": "https://example.org/file"}}}},
        }
    }
    lookup = Mock(side_effect=[parent, ThirdPartyHTTPStatusError(404)])
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    response = await post(paper_search_app, "osf/ingest", {"osf_id": "123"})
    assert response.status_code == 404
    assert "No primary file" in response.json()["detail"]
    api._download_pdf_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_real_hierarchy_retains_child_path_and_offsets(monkeypatch, paper_search_app, writer):
    monkeypatch.setattr(api.Arxiv, "get_arxiv_by_id", lambda _: ({"title": "Paper", "pdf_url": PDF}, None))
    monkeypatch.setattr(
        pdf, "pymupdf4llm_parse_pdf", lambda _: "# Intro\n\nAn introductory sentence.\n\n## Child\n\nA second sentence."
    )
    response = await post(paper_search_app, *ROUTES[0])
    assert response.status_code == 200, response.text
    with closing(sqlite3.connect(writer.path)) as db:
        body = db.execute("SELECT content FROM DocumentVersions").fetchone()[0]
        rows = db.execute(
            "SELECT chunk_text, start_char, end_char, metadata FROM UnvectorizedMediaChunks ORDER BY chunk_index"
        ).fetchall()
    assert rows
    for text, start, end, _ in rows:
        assert start is not None and end is not None
        assert body[start:end] == text
    assert json.loads(rows[-1][3])["ancestry_titles"] == ["Intro", "Child"]


@pytest.mark.asyncio
@pytest.mark.parametrize("primary,expected", [(None, 404), ({"id": "original"}, 502)])
async def test_osf_never_pairs_metadata_with_an_unrelated_file(
    monkeypatch, paper_search_app, writer, parsed_pdf, primary, expected
):
    other = {"type": "files", "id": "replacement", "links": {"download": PDF}}
    parent = {
        "data": {
            "id": "123",
            "relationships": {"primary_file": {"data": primary, "links": {"related": "https://example.org/file"}}},
        },
        "included": [other],
    }
    lookup = Mock(side_effect=[parent, {"data": other}])
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    response = await post(paper_search_app, "osf/ingest", {"osf_id": "123"})
    assert response.status_code == expected, response.text
    assert lookup.call_count == (1 if primary is None else 2)
    api._download_pdf_bytes.assert_not_awaited()
    writer.add_media_with_keywords.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unusable",
    [
        {"key": "old.pdf", "links": {"self": "  "}},
        {"key": "old.pdf", "links": {"self": {"href": "unusable"}}},
        {"key": "old.pdf", "links": ["unexpected"]},
    ],
)
async def test_zenodo_skips_unusable_pdf_links(monkeypatch, paper_search_app, writer, parsed_pdf, unusable):
    files = [unusable, {"key": "article.pdf", "links": {"download": PDF}}]
    lookup = Mock(return_value={"id": "123", "metadata": {"title": "Article"}, "files": files})
    monkeypatch.setattr(api.Zenodo, "fetch_json_checked", lookup)
    response = await post(paper_search_app, "zenodo/ingest", {"record_id": "123"})
    assert response.status_code == 200, response.text
    lookup.assert_called_once()
    api._download_pdf_bytes.assert_awaited_once_with(PDF)
    assert writer.add_media_with_keywords.call_args.kwargs["title"] == "Article"


def test_zenodo_falls_back_to_download_on_the_first_pdf():
    files = [
        {"key": "article.pdf", "links": {"self": " ", "download": PDF}},
        {"key": "other.pdf", "links": {"self": "https://example.org/other.pdf"}},
    ]
    assert api.Zenodo.extract_pdf_from_raw({"files": files}) == PDF


def test_osf_related_file_matches_parent_linkage(monkeypatch):
    relation = {"data": {"id": "original"}, "links": {"related": "https://example.org/file"}}
    parent = {"data": {"id": "123", "relationships": {"primary_file": relation}}}
    file = {"data": {"id": "original", "links": {"download": PDF}}}
    lookup = Mock(side_effect=[parent, file])
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    item, error = api.OSF.get_preprint_for_ingest("123")
    assert error is None and item["pdf_url"] == PDF
    assert lookup.call_count == 2


@pytest.mark.parametrize("related", [True, False])
def test_osf_ambiguous_included_files_need_relationship(monkeypatch, related):
    relation = {"links": {"related": "https://example.org/file"}} if related else {}
    primary = {"id": "primary", "type": "files", "links": {"download": PDF}}
    other = {"id": "other", "type": "files", "links": {"download": "https://example.org/other.pdf"}}
    parent = {
        "data": {"id": "123", "relationships": {"primary_file": relation}},
        "included": [other, primary],
    }
    lookup = Mock(side_effect=[parent, {"data": primary}])
    monkeypatch.setattr(api.OSF, "fetch_json_checked", lookup)
    item, error = api.OSF.get_preprint_for_ingest("123")
    assert error is None and item["pdf_url"] == (PDF if related else None)
    assert lookup.call_count == (2 if related else 1)
