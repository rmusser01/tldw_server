"""Code processing validates before preparation and keeps each staged file live."""

import asyncio
import json
import threading
from pathlib import Path

import pytest
from fastapi import Response

from tldw_Server_API.app.api.v1.endpoints.media.process_code import process_code_endpoint
from tldw_Server_API.app.api.v1.schemas.media_request_models import ProcessCodeForm
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Ingestion_Media_Processing import code_utils, download_utils

pytestmark = pytest.mark.integration
ROUTE = "/api/v1/media/process-code"


@pytest.fixture
def staged_code(monkeypatch):
    paths = []

    async def download(*, url, target_dir, **kwargs):
        path = target_dir / Path(url).name
        paths.append(path)
        if path.name == "bad.py":
            raise OSError("unavailable fixture")
        path.write_bytes(
            {
                "small.py": b"one\ntwo\nthree\n",
                "latin.py": b"# caf\xe9\r\ny = 1\n",
                "large.py": b"five\n" * 128,
            }[path.name]
        )
        return path

    monkeypatch.setattr(download_utils, "download_url_async", download)
    return paths


def test_multipart_window_validation_precedes_file_work(client_user_only, staged_code, monkeypatch):
    uploads = []

    def track_validate(*args, **kwargs):
        uploads.append(True)
        raise AssertionError("invalid windows must not reach file validation")

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import FileValidator

    monkeypatch.setattr(FileValidator, "validate_file", track_validate)
    url = "https://example.org/small.py"
    invalid = [
        {"chunk_method": "unknown"},
        {"chunk_size": "0"},
        {"chunk_size": "-1"},
        {"chunk_overlap": "-1"},
        {"chunk_size": "2", "chunk_overlap": "2"},
        {"chunk_size": "3", "chunk_overlap": "200"},
    ]
    for options in invalid:
        response = client_user_only.post(
            ROUTE,
            data={"urls": url, **options},
            files={"files": ("sample.py", b"print(42)", "text/x-python")},
        )
        assert response.status_code == 422, (options, response.text)
        assert response.json()["detail"]
    assert not staged_code and not uploads


def test_small_window_with_omitted_overlap_keeps_previous_stride(client_user_only, staged_code):
    response = client_user_only.post(
        ROUTE,
        data={
            "urls": "https://example.org/small.py",
            "chunk_method": "lines",
            "chunk_size": "2",
        },
    )
    assert response.status_code == 200, response.text
    chunks = response.json()["results"][0]["chunks"]
    assert [(c["text"], c["metadata"]["start_line"], c["metadata"]["end_line"]) for c in chunks] == [
        ("one\ntwo", 1, 2),
        ("two\nthree", 2, 3),
    ]


@pytest.mark.parametrize("method", ["lines", "code"])
def test_expansion_error_is_per_item_including_structural_fallback(
    client_user_only,
    monkeypatch,
    staged_code,
    method,
):
    def failed_structure(*args, **kwargs):
        raise RuntimeError("diagnostic from /private/parser")

    monkeypatch.setattr(Chunker, "chunk_text_with_metadata", failed_structure)
    monkeypatch.setattr(code_utils, "MAX_CODE_CHUNK_BYTES", 4096)
    urls = [f"https://example.org/{name}.py" for name in ("bad", "latin", "large", "small")]
    response = client_user_only.post(
        ROUTE,
        data={
            "urls": urls,
            "chunk_method": method,
            "chunk_size": "64",
            "chunk_overlap": "63",
        },
    )
    assert response.status_code == 207, response.text
    batch = response.json()
    assert (batch["processed_count"], batch["errors_count"]) == (2, 2)
    rows = batch["results"]
    assert [row["input_ref"] for row in rows] == [urls[1], urls[3], urls[0], urls[2]]
    assert rows[0]["content"] == "# café\ny = 1\n"
    assert rows[0]["chunks"][0]["metadata"]["language"] == "python"
    assert rows[1]["status"] == ("Warning" if method == "code" else "Success")
    assert "/private/parser" not in response.text
    assert rows[-1]["status"] == "Error"
    assert "Code chunk output exceeds" in rows[-1]["error"]
    assert rows[-1]["content"] is None and rows[-1]["chunks"] is None
    assert all(not path.parent.exists() for path in staged_code)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_one_worker_at_a_time_does_not_block_loop_or_outlive_staging(monkeypatch, staged_code, cancel):
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    reads, finished = [], []
    read = code_utils.read_text_safe

    def gated(path):
        reads.append((path, threading.get_ident()))
        if len(reads) == 1:
            loop.call_soon_threadsafe(entered.set)
            if threading.get_ident() != loop_thread:
                release.wait(10)
        text = read(path)
        finished.append(path)
        return text

    monkeypatch.setattr(code_utils, "read_text_safe", gated)
    urls = ["https://example.org/small.py", "https://example.org/latin.py"]
    task = asyncio.create_task(
        process_code_endpoint(
            injected_response=Response(),
            files=None,
            db=None,
            form_data=ProcessCodeForm(urls=urls, chunk_method="lines"),
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert len(reads) == 1 and reads[0][1] != loop_thread
        if cancel:
            task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert reads[0][0].is_file()
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished == staged_code[:1]
    else:
        response = await task
        assert [row["input_ref"] for row in json.loads(response.body)["results"]] == urls
        assert finished == staged_code
    assert all(not path.parent.exists() for path in staged_code)


@pytest.mark.asyncio
async def test_oversized_structure_count_is_not_retried_as_lines(staged_code, monkeypatch):
    generated = []

    def unexpected(*args, **kwargs):
        generated.append(True)
        return []

    monkeypatch.setattr(Chunker, "chunk_text_with_metadata", unexpected)
    monkeypatch.setattr(code_utils, "chunk_code_lines", unexpected)
    monkeypatch.setattr(code_utils, "MAX_CODE_CHUNKS", 1)
    response = await process_code_endpoint(
        injected_response=Response(),
        files=None,
        db=None,
        form_data=ProcessCodeForm(urls=["https://example.org/small.py"], chunk_size=2),
    )
    assert response.status_code == 207
    assert "Code chunk output exceeds" in json.loads(response.body)["results"][0]["error"]
    assert not generated
