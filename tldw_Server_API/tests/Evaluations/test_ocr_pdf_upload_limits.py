"""Mounted multipart OCR tests with a local evaluator and instrumented upload streams."""

import asyncio
import json
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest
from fastapi import FastAPI
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as route
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

URL = "/api/v1/evaluations/ocr-pdf"
pytestmark = pytest.mark.asyncio


@pytest.fixture
def mounted(monkeypatch, tmp_path):
    """Keep the production multipart parser while isolating rate accounting and OCR."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for var in ("MAX_FILES", "MAX_FILE_BYTES", "MAX_TOTAL_BYTES"):
        monkeypatch.delenv("EVALS_OCR_PDF_" + var, raising=False)
    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")
    app.dependency_overrides[route.verify_api_key] = lambda: "fixture"
    app.dependency_overrides[route.get_eval_request_user] = lambda: User(id=17, username="fixture")
    app.dependency_overrides[route.check_evaluation_rate_limit] = lambda: None
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = (True, {"reservation_id": 7})
    service = AsyncMock()
    service.evaluate_ocr.return_value = {"evaluation_id": "pdf", "evaluation_time": 0.0, "results": {}}
    monkeypatch.setattr(route._user_rate_limiter, "get_user_rate_limiter_for_user", lambda uid: limiter)
    monkeypatch.setattr(
        route._unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda uid: service
    )
    monkeypatch.setattr(route, "_apply_rate_limit_headers", AsyncMock())
    return app, service, limiter


async def post(app, payloads, **kwargs):
    """Duplicate untrusted filenames must not become staging paths."""
    files = [("files", ("../same.pdf", body, "application/pdf")) for body in payloads]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(URL, files=files, **kwargs)


def make_pdf(text):
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), text)
        return document.tobytes()


async def test_exact_limits_bound_reads_and_keep_order(mounted, monkeypatch, tmp_path):
    app, service, limiter = mounted
    bodies = [make_pdf("one") + b" " * 140000, make_pdf("two")]
    monkeypatch.setenv("EVALS_OCR_PDF_MAX_FILES", "2")
    monkeypatch.setenv("EVALS_OCR_PDF_MAX_FILE_BYTES", str(max(map(len, bodies))))
    monkeypatch.setenv("EVALS_OCR_PDF_MAX_TOTAL_BYTES", str(sum(map(len, bodies))))
    reads = []
    sources = set()
    original = tempfile.SpooledTemporaryFile.read

    def read(stream, size=-1):
        sources.add(stream)
        reads.append(size)
        return original(stream, size)

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "read", read)
    paths = []

    async def inspect(*, items, **kwargs):
        assert len(sources) == 2 and all(stream.closed for stream in sources)
        assert all("pdf_bytes" not in item for item in items)
        paths.extend(Path(item["pdf_path"]) for item in items)
        assert len(set(paths)) == len(bodies)
        assert all(tmp_path in p.parents and p.name != "same.pdf" for p in paths)
        assert [item["id"] for item in items] == ["../same.pdf", "../same.pdf"]
        assert [item["ground_truth_text"] for item in items] == ["first", "second"]
        assert [item["ground_truth_pages"] for item in items] == [["p1"], ["p2"]]
        pages = []
        for path in paths:
            with pymupdf.open(path) as document:
                pages.append(document[0].get_text().strip())
        return {"evaluation_id": "pdf", "evaluation_time": 0.0, "results": {"pages": pages}}

    service.evaluate_ocr.side_effect = inspect
    response = await post(
        app,
        bodies,
        data={
            "ground_truths_json": json.dumps(["first", "second"]),
            "ground_truths_pages_json": json.dumps([["p1"], ["p2"]]),
        },
    )
    assert response.status_code == 200
    assert response.json()["results"]["pages"] == ["one", "two"]
    assert reads and all(0 < n <= 65536 for n in reads)
    assert not any(path.parent.exists() for path in paths)


@pytest.mark.parametrize("size", [None, 1])
async def test_rate_estimate_uses_actual_bytes(mounted, monkeypatch, size):
    app, _, limiter = mounted
    monkeypatch.setattr(UploadFile, "size", property(lambda self: size, lambda self, value: None), raising=False)
    response = await post(app, [b"x" * 8, b"y" * 12])
    assert response.status_code == 200
    assert limiter.check_rate_limit.await_args.kwargs["tokens_requested"] == 5


@pytest.mark.parametrize(
    ("limit", "maximum", "payloads"),
    [
        ("MAX_FILES", 1, [b"a", b"b"]),
        ("MAX_FILE_BYTES", 5, [b"123456"]),
        ("MAX_TOTAL_BYTES", 5, [b"123", b"456"]),
    ],
)
async def test_rejection_precedes_ocr_and_token_reservation(mounted, monkeypatch, tmp_path, limit, maximum, payloads):
    app, service, limiter = mounted
    monkeypatch.setenv("EVALS_OCR_PDF_" + limit, str(maximum))
    monkeypatch.setattr(UploadFile, "size", property(lambda self: None, lambda self, value: None), raising=False)
    response = await post(app, payloads)
    assert response.status_code == 413
    service.evaluate_ocr.assert_not_awaited()
    limiter.check_rate_limit.assert_not_awaited()
    assert not list(tmp_path.glob("eval-ocr-*"))


@pytest.mark.parametrize("cancel", [False, True])
async def test_evaluator_failure_releases_staged_files(mounted, cancel):
    app, service, _ = mounted
    paths = []

    async def fail(*, items, **kwargs):
        paths.extend(Path(item["pdf_path"]) for item in items)
        if cancel:
            raise asyncio.CancelledError
        raise ValueError("failed OCR")

    service.evaluate_ocr.side_effect = fail
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await post(app, [b"one", b"two"])
    else:
        assert (await post(app, [b"one", b"two"])).status_code == 500
    assert len(paths) == 2
    assert not any(path.parent.exists() for path in paths)


async def test_cancellation_drains_active_copy_before_cleanup(mounted, monkeypatch, tmp_path):
    app, service, limiter = mounted
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = []
    original = route._stage_ocr_pdf

    def blocked(upload, path, limit):
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError("copy not released")
        size = original(upload, path, limit)
        finished.append(path.read_bytes())
        return size

    monkeypatch.setattr(route, "_stage_ocr_pdf", blocked)
    request = asyncio.create_task(post(app, [b"pending"]))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        request.cancel()
        loop.call_soon(release.set)
        with pytest.raises(asyncio.CancelledError):
            await request
    finally:
        release.set()
    assert finished == [b"pending"]
    limiter.check_rate_limit.assert_not_awaited()
    service.evaluate_ocr.assert_not_awaited()
    assert not list(tmp_path.glob("eval-ocr-*"))


async def test_quota_denial_preserves_retry_after_and_releases_files(mounted, tmp_path):
    app, service, limiter = mounted
    limiter.check_rate_limit.return_value = (False, {"retry_after": 8})
    response = await post(app, [b"one", b"two"])
    assert response.status_code == 429
    assert response.headers["retry-after"] == "8"
    service.evaluate_ocr.assert_not_awaited()
    assert not list(tmp_path.glob("eval-ocr-*"))


@pytest.mark.parametrize("configured", ["0", "-1", "invalid"])
async def test_invalid_count_setting_keeps_default_cap(mounted, monkeypatch, configured):
    app, service, _ = mounted
    monkeypatch.setenv("EVALS_OCR_PDF_MAX_FILES", configured)
    assert (await post(app, [b"one"])).status_code == 200
    assert (await post(app, [b"one"] * 17)).status_code == 413
    service.evaluate_ocr.assert_awaited_once()


@pytest.mark.parametrize("mode", ["direct", "fallback"])
async def test_cancellation_drains_ocr_worker_before_tempdir_cleanup(mounted, monkeypatch, tmp_path, mode):
    from tldw_Server_API.app.core.Evaluations.ocr_evaluator import OCREvaluator
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry as ocr_registry
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf_lib

    app, service, _ = mounted
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    worker_events: list[str] = []

    if mode == "direct":
        class _BlockingBackend:
            name = "blocking"

            def ocr_image(self, image: bytes, lang: str) -> str:
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise TimeoutError("worker not released")
                worker_events.append("ocr_done")
                return "ok"

        monkeypatch.setattr(ocr_registry, "get_backend", lambda name=None: _BlockingBackend())
    else:
        def _blocking_process_pdf(*, file_input, **kwargs):
            with Path(file_input).open("rb") as handle:
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise TimeoutError("worker not released")
                assert handle.read(4) == b"%PDF"
                assert Path(file_input).exists()
                worker_events.append("fallback_done")
            return {"content": "ok"}

        monkeypatch.setattr(ocr_registry, "get_backend", lambda name=None: None)
        monkeypatch.setattr(pdf_lib, "process_pdf", _blocking_process_pdf)

    staged_paths: list[Path] = []
    evaluator = OCREvaluator()

    async def _run_real_evaluator(*, items, **kwargs):
        staged_paths.extend(Path(item["pdf_path"]) for item in items)
        return await evaluator.evaluate(items=items)

    service.evaluate_ocr.side_effect = _run_real_evaluator
    request = asyncio.create_task(post(app, [make_pdf("page-1")]))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        request.cancel()
        await asyncio.sleep(0.05)
        assert staged_paths and all(p.exists() for p in staged_paths)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await request
    finally:
        release.set()
    assert worker_events == [f"{'ocr' if mode == 'direct' else 'fallback'}_done"]
    assert not any(p.parent.exists() for p in staged_paths)
    assert not list(tmp_path.glob("eval-ocr-*"))
