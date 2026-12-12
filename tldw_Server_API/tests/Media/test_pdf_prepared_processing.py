"""Prepared PDF worker and final-plan analysis through the mounted media route."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.Chunking.auto_boundary_assistant import (
    AutoChunkBoundaryAssistantResult,
    ChatAutoChunkBoundaryAssistant,
)
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Chunking.exceptions import ChunkingError
from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils, input_sourcing
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.tests.Media.test_media_usage_events import quota_service_stub as quota_service_stub

pytestmark = pytest.mark.integration
ROUTE = "/api/v1/media/process-pdfs"


@pytest.fixture
def document():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "# Heading\nFirst paragraph.\nSecond paragraph.")
        return doc.tobytes()


@pytest.fixture
def pdf_run(client_user_only, quota_service_stub, document, monkeypatch):
    """Observe real preparation, parsing, planning and provider inputs."""
    seen = SimpleNamespace(
        prepared=[], parsed=[], reads=[], copies=[], chunks=[], analyses=[], assisted=[], templates=[]
    )
    save = input_sourcing.save_uploaded_files
    read = Path.read_bytes
    mkdtemp = pdf.tempfile.mkdtemp

    async def upload(*args, **kwargs):
        saved, errors = await save(*args, **kwargs)
        seen.prepared.extend(Path(item["path"]).resolve() for item in saved)
        return saved, errors

    async def download(*, target_dir, url, **kwargs):
        if "missing" in url:
            return None
        path = target_dir / "download.pdf"
        path.write_bytes(document)
        seen.prepared.append(path.resolve())
        return path

    def observe_read(path):
        if path.resolve() in seen.prepared:
            seen.reads.append(path)
        return read(path)

    def observe_copy(*args, **kwargs):
        if kwargs.get("prefix") == "pdf_process_":
            seen.copies.append(kwargs["prefix"])
        return mkdtemp(*args, **kwargs)

    def parse(path):
        seen.parsed.append(Path(path).resolve())
        with pymupdf.open(path) as opened:
            return opened[0].get_text()

    def pieces(text, kind, options):
        seen.chunks.append((kind, options, threading.get_ident()))
        cut = text.index("Second") if kind == "flat" else text.index("First")
        return [{"text": part, "metadata": {"part": i}} for i, part in enumerate([text[:cut], text[cut:]])]

    def hierarchy(self, text, **kwargs):
        return pieces(text, "hierarchical", kwargs)

    def analyze(*, input_data, **kwargs):
        seen.analyses.append(input_data)
        return f"Analysis of {input_data}"

    async def refine(self, request):
        seen.assisted.append((request.source_name, request.extracted_text, threading.get_ident()))
        return AutoChunkBoundaryAssistantResult.fallback(reason="ai_assist_unavailable", rationale="Local test.")

    def template(*, name, owner_user_id):
        seen.templates.append((name, owner_user_id))
        config = {"max_size": 321, "overlap": 11, "hierarchical_template": {"levels": []}}
        return {"template_json": {"chunking": {"config": config}}}

    monkeypatch.setitem(
        client_user_only.app.dependency_overrides,
        get_media_db_for_user,
        lambda: SimpleNamespace(get_chunking_template=template),
    )
    monkeypatch.setattr(input_sourcing, "save_uploaded_files", upload)
    monkeypatch.setattr(download_utils, "download_url_async", download)
    monkeypatch.setattr(Path, "read_bytes", observe_read)
    monkeypatch.setattr(pdf.tempfile, "mkdtemp", observe_copy)
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", parse)
    monkeypatch.setattr(pdf, "analyze", analyze)
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda text, opts: pieces(text, "flat", opts))
    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", hierarchy)
    monkeypatch.setattr(ChatAutoChunkBoundaryAssistant, "refine", refine)

    def send(**opts):
        data = {
            "perform_chunking": "true",
            "perform_analysis": "true",
            "api_name": "openai",
            "system_prompt": "Read the text.",
            "summarize_recursively": "false",
            **opts,
        }
        return client_user_only.post(ROUTE, data=data, files=[("files", ("paper.pdf", document, "application/pdf"))])

    return send, seen


def test_worker_opens_upload_and_url_in_request_directory_only(pdf_run):
    send, seen = pdf_run
    url = "https://example.org/second.pdf"
    response = send(urls=[url], perform_chunking="false")
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert [row["input_ref"] for row in results] == ["paper.pdf", url]
    assert [row["processing_source"] for row in results] == ["paper.pdf", url]
    assert len(seen.prepared) == 2
    assert seen.parsed == seen.prepared
    assert not seen.reads and not seen.copies
    assert not any(path.parent.exists() for path in seen.prepared)
    assert not seen.chunks
    assert seen.analyses == [row["content"] for row in results]
    assert all(row["chunks"][0]["metadata"]["analysis"] == row["analysis"] for row in results)


@pytest.mark.parametrize(
    ("options", "kind"),
    [
        ({"chunk_method": "words", "chunk_size": "333", "chunk_overlap": "0"}, "flat"),
        ({"hierarchical_chunking": "true", "chunk_overlap": "0"}, "hierarchical"),
        ({"chunking_template_name": "chapters"}, "hierarchical"),
    ],
)
def test_analysis_uses_exactly_the_returned_boundaries(pdf_run, options, kind):
    send, seen = pdf_run
    response = send(**options)
    assert response.status_code == 200, response.text
    row = response.json()["results"][0]
    assert [entry[0] for entry in seen.chunks] == [kind]
    applied = seen.chunks[0][1]
    if "chunking_template_name" in options:
        assert seen.templates == [("chapters", "1")]
        assert (applied["max_size"], applied["overlap"], applied["template"]) == (321, 11, {"levels": []})
    else:
        assert applied["overlap"] == 0
    assert seen.analyses == [chunk["text"] for chunk in row["chunks"]]
    expected = [f"Analysis of {part}" for part in seen.analyses]
    assert [chunk["metadata"]["analysis"] for chunk in row["chunks"]] == expected
    assert row["analysis"] == "\n\n---\n\n".join(expected)


def test_assisted_plan_is_shared_across_only_successful_items(pdf_run):
    send, seen = pdf_run
    response = send(
        urls=["https://example.org/missing.pdf", "https://example.org/next.pdf"],
        chunking_mode="auto",
        auto_chunking_use_llm="true",
        auto_chunking_goal="navigation_summary",
    )
    assert response.status_code == 207, response.text
    batch = response.json()
    assert (batch["processed_count"], batch["errors_count"]) == (2, 1)
    assert len(seen.assisted) == 1
    assert seen.assisted[0][0] == "paper.pdf" and "Heading" in seen.assisted[0][1]
    assert len(seen.chunks) == 2
    assert all(tid != seen.assisted[0][2] for _, _, tid in seen.chunks)
    rows = [row for row in batch["results"] if row["status"] != "Error"]
    assert [row["metadata"]["chunking_plan"]["method"] for row in rows] == ["structure_aware"] * 2
    assert seen.analyses == [part["text"] for row in rows for part in row["chunks"]]
    assert all(part["metadata"]["analysis"] for row in rows for part in row["chunks"])


@pytest.mark.asyncio
async def test_prepared_file_rejects_unscoped_and_outside_paths_before_parsing(tmp_path, document, monkeypatch):
    root = tmp_path / "staging"
    root.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(document)
    link = root / "linked.pdf"
    link.symlink_to(outside)
    parsed = []
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda path: parsed.append(path))
    for path, base in ((outside, None), (outside, root), (link, root)):
        row = await pdf.process_pdf_task(file_bytes=None, filename="logical.pdf", prepared_path=path, base_dir=base)
        assert row["status"] == "Error"
        assert row["input_ref"] == "logical.pdf"
    assert not parsed
    assert outside.is_file()


@pytest.mark.asyncio
async def test_cancellation_drains_worker_before_releasing_prepared_path(tmp_path, document, monkeypatch):
    path = tmp_path / "live.pdf"
    path.write_bytes(document)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    finished = []

    def parse(prepared):
        loop.call_soon_threadsafe(started.set)
        release.wait(4)
        finished.append(Path(prepared).is_file())
        return "sample"

    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", parse)
    task = asyncio.create_task(
        pdf.process_pdf_task(
            file_bytes=None,
            filename="live.pdf",
            prepared_path=path,
            base_dir=tmp_path,
            perform_chunking=False,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished == [True]


@pytest.mark.parametrize("failure", ["empty", "exception", "chunking_error"])
def test_chunk_failure_is_not_retried_or_substituted_after_analysis(pdf_run, monkeypatch, failure):
    send, seen = pdf_run
    calls = []

    def unavailable(text, options):
        calls.append(text)
        if failure == "exception":
            raise ValueError("chunker unavailable")
        if failure == "chunking_error":
            raise ChunkingError("chunker unavailable")
        return []

    monkeypatch.setattr(Chunking, "improved_chunking_process", unavailable)
    response = send()
    assert response.status_code == 200, response.text
    row = response.json()["results"][0]
    assert calls == seen.analyses == [row["content"]]
    assert row["chunks"][0]["metadata"]["analysis"] == row["analysis"]
    if failure != "empty":
        assert row["status"] == "Warning"
        assert "chunker unavailable" in row["warnings"][0]
