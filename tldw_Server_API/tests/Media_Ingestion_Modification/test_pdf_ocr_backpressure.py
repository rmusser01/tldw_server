"""Exercise PDF rendering under a stalled OCR provider without network calls."""

import asyncio
import json
from threading import Event, get_ident
from types import SimpleNamespace
from weakref import ref

import httpx
import pymupdf
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.core.Evaluations.ocr_evaluator import OCREvaluator
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

pytestmark = pytest.mark.integration


class PageImage(bytearray):
    """A weak-referenceable stand-in for the encoded page buffer."""


@pytest.fixture
def pages(monkeypatch, tmp_path):
    source = tmp_path / "pages.pdf"
    with pymupdf.open() as doc:
        for i in range(24):
            page = doc.new_page(width=120, height=120)
            if i == 2:
                page.insert_text((10, 50), "native text")
        doc.save(source)

    images = []
    render_threads = set()
    overflow = Event()

    def render(page, **kwargs):
        render_threads.add(get_ident())

        def encode(_format):
            image = PageImage(str(page.number + 1).encode())
            images.append(ref(image))
            if len(images) > 2:
                overflow.set()
            return image

        return SimpleNamespace(tobytes=encode)

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", render)
    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", "2")
    return SimpleNamespace(path=source, images=images, render_threads=render_threads, overflow=overflow)


class PausedOCR:
    name = "offline"

    def __init__(self):
        self.full = Event()
        self.release = Event()
        self.later_page = Event()
        self.timed_out = False

    def ocr_image_structured(self, image, lang, output_format, prompt_preset):
        page = int(image)
        if page == 2:
            self.full.set()
        if page <= 2 and not self.release.wait(5):
            self.timed_out = True
        if page == 1 and not self.later_page.wait(5):
            self.timed_out = True
        if page >= 4:
            self.later_page.set()
        return {"text": f"scan {page}", "raw": page}


@pytest.mark.asyncio
async def test_ingestion_bounds_rendering_and_preserves_native_and_out_of_order_results(pages):
    backend = PausedOCR()
    task = asyncio.create_task(
        asyncio.to_thread(
            pdf._ocr_pdf_pages,
            str(pages.path),
            "eng",
            72,
            backend,
            5,
            True,
            2,
            "json",
        )
    )
    try:
        assert await asyncio.to_thread(backend.full.wait, 5)
        assert not await asyncio.to_thread(pages.overflow.wait, 0.15)
        assert sum(image() is not None for image in pages.images) == 2
    finally:
        backend.release.set()
        text, count, scanned, structured = await task

    assert not backend.timed_out
    assert len(pages.render_threads) == 1
    assert (count, scanned) == (24, 23)
    expected = ["native text" if i == 3 else f"scan {i}" for i in range(1, 25)]
    assert [page["text"] for page in structured] == expected
    assert structured[2]["meta"]["source"] == "pdf_text"
    assert text == "".join(f"## Page {i}\n\n{s}\n\n---\n" for i, s in enumerate(expected, 1)).strip()
    assert all(image() is None for image in pages.images)


def test_provider_failure_drops_images_without_rendering_the_rest(pages):
    class FailingOCR:
        def ocr_image(self, image, lang):
            raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        pdf._ocr_pdf_pages(str(pages.path), "eng", 72, FailingOCR(), per_page_check=False, concurrency=1)

    assert len(pages.images) == 1
    assert all(image() is None for image in pages.images)


@pytest.fixture
def evaluation_app(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as endpoints
    from tldw_Server_API.app.core.Evaluations import (
        unified_evaluation_service,
        user_rate_limiter,
    )

    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    db_path = str(tmp_path / "evals.db")
    service = unified_evaluation_service.UnifiedEvaluationService(
        db_path=db_path,
        enable_webhooks=False,
        enable_caching=False,
    )
    limiter = user_rate_limiter.UserRateLimiter(db_path=db_path)
    monkeypatch.setattr(
        unified_evaluation_service,
        "get_unified_evaluation_service_for_user",
        lambda _: service,
    )
    monkeypatch.setattr(
        user_rate_limiter,
        "get_user_rate_limiter_for_user",
        lambda _: limiter,
    )
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    app.dependency_overrides[endpoints.get_eval_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[endpoints.verify_api_key] = lambda: "1"
    app.dependency_overrides[endpoints.check_evaluation_rate_limit] = lambda: None
    return app


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_token_encodings")
async def test_multipart_evaluation_allows_a_text_request_while_ocr_is_blocked(
    monkeypatch, pages, evaluation_app
):
    backend = PausedOCR()
    monkeypatch.setattr(registry, "get_backend", lambda _: backend)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=evaluation_app), base_url="http://test"
    ) as client:
        expected = [f"scan {i}" for i in range(1, 25)]
        task = asyncio.create_task(
            client.post(
                "/api/v1/evaluations/ocr-pdf",
                files={"files": ("pages.pdf", pages.path.read_bytes(), "application/pdf")},
                data={
                    "ocr_output_format": "json",
                    "ocr_dpi": "72",
                    "ground_truths": " ".join(expected),
                    "ground_truths_pages_json": json.dumps([expected]),
                },
            )
        )
        try:
            assert await asyncio.to_thread(backend.full.wait, 5)
            response = await client.post(
                "/api/v1/evaluations/ocr",
                json={
                    "items": [{"id": "ready", "extracted_text": "A", "ground_truth_text": "A"}],
                },
            )
            assert response.status_code == 200, response.text
            assert not backend.timed_out
            assert not await asyncio.to_thread(pages.overflow.wait, 0.15)
        finally:
            backend.release.set()
            response = await task

    assert response.status_code == 200, response.text
    item = response.json()["results"]["results"][0]
    assert item["cer"] == 0
    assert [(p["page"], p["cer"]) for p in item["per_page_metrics"]] == [(i, 0) for i in range(1, 25)]
    assert item["ocr_details"]["ocr_pages"] == item["ocr_details"]["total_pages"] == 24
    assert item["ocr_details"]["page_concurrency"] == 2
    assert pages.render_threads.isdisjoint({get_ident()})
    assert len(pages.render_threads) == 1
    assert all(image() is None for image in pages.images)


@pytest.mark.asyncio
async def test_cancelling_direct_evaluation_stops_rendering_after_active_calls(monkeypatch, pages):
    backend = PausedOCR()
    monkeypatch.setattr(registry, "get_backend", lambda _: backend)
    task = asyncio.create_task(
        OCREvaluator().evaluate(
            [{"id": "cancel", "pdf_path": str(pages.path)}],
            ocr_options={"ocr_output_format": "json"},
        )
    )
    try:
        assert await asyncio.to_thread(backend.full.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        backend.later_page.set()
        backend.release.set()
    # In-flight synchronous calls can finish after the cancelled response.
    for _ in range(100):
        if not any(image() is not None for image in pages.images):
            break
        await asyncio.sleep(0.01)
    assert len(pages.images) == 2
    assert all(image() is None for image in pages.images)
