"""Exact OCR metrics, async scheduling and the public threshold denominator."""

import asyncio
import json
import multiprocessing
import threading
import tracemalloc
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Evaluations import ocr_evaluator as ocr


def _oracle(left, right):
    matrix = [list(range(len(right) + 1))]
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, matrix[-1][j] + 1, matrix[-1][j - 1] + (a != b)))
        matrix.append(row)
    return matrix[-1][-1] / len(right) if right else float(bool(left))


@settings(max_examples=100, deadline=None)
@given(st.text(alphabet="a café猫\n", max_size=14), st.text(alphabet="a café猫\n", max_size=14))
def test_character_and_word_rates_match_full_matrix(hyp, ref):
    assert ocr.char_error_rate(hyp, ref) == _oracle(hyp, ref)
    assert ocr.word_error_rate(hyp, ref) == _oracle(hyp.split(), ref.split())


def _peak_distance_memory(length, reverse, by_word):
    left, right = ("word " * length, "a b c") if by_word else ("z" * length, "abc")
    denominator = length if reverse else 3
    if reverse:
        left, right = right, left
    tracemalloc.start()
    try:
        metric = ocr.word_error_rate if by_word else ocr.char_error_rate
        rate = metric(left, right)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert rate == length / denominator
    return peak_bytes


@pytest.fixture(scope="module")
def memory_worker():
    # tracemalloc counts all threads in the process. Keep API background work
    # and pytest plugin allocations out of the measurement.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        yield pool


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("by_word", [False, True])
def test_edit_distance_keeps_only_short_axis(memory_worker, reverse, by_word):
    small, large = memory_worker.starmap(_peak_distance_memory, [(128, reverse, by_word), (8192, reverse, by_word)])
    assert large < small + 48 * 1024


@pytest.fixture
def evaluation_app(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as routes
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter

    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.verify_api_key] = lambda: "test-key"
    app.dependency_overrides[routes.get_eval_request_user] = lambda: SimpleNamespace(id=1, id_str="1")
    app.dependency_overrides[routes.check_evaluation_rate_limit] = lambda: None
    service = services.UnifiedEvaluationService(str(tmp_path / "ocr.db"), enable_webhooks=False)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda uid: service)
    monkeypatch.setattr(
        user_rate_limiter,
        "get_user_rate_limiter_for_user",
        lambda uid: SimpleNamespace(
            check_rate_limit=AsyncMock(return_value=(True, {})),
        ),
    )
    monkeypatch.setattr(routes, "_estimate_tokens_from_texts", lambda *texts: 1)

    @app.get("/heartbeat")
    async def heartbeat():
        return {"alive": True}

    return app


@pytest.mark.asyncio
async def test_other_request_can_finish_during_edit_scoring(evaluation_app, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    finished_before_release = []
    actual = ocr.char_error_rate

    def held_score(*args):
        entered.set()
        finished_before_release.append(release.wait(timeout=3))
        return actual(*args)

    monkeypatch.setattr(ocr, "char_error_rate", held_score)
    body = {"items": [{"id": "a", "extracted_text": "OCR", "ground_truth_text": "OER"}], "metrics": ["cer"]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=evaluation_app), base_url="http://test") as client:
        evaluating = asyncio.create_task(client.post("/api/v1/evaluations/ocr", json=body))
        try:
            assert await asyncio.to_thread(entered.wait, 8)
            assert (await client.get("/heartbeat")).json() == {"alive": True}
        finally:
            release.set()
            result = await evaluating
    assert result.status_code == 200
    assert finished_before_release == [True]
    assert result.json()["results"]["summary"]["avg_cer"] == pytest.approx(1 / 3, abs=1e-6)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["ocr", "ocr-pdf"])
@pytest.mark.parametrize(
    ("thresholds", "expected_detail"),
    [
        ({"bogus": 0.5}, "Unknown OCR threshold: bogus"),
        ({"max_wer": 0.2}, "requires the wer metric"),
        ({"max_cer": -0.1}, "outside its valid range"),
        ({"max_cer": "nan"}, "outside its valid range"),
    ],
)
async def test_routes_reject_unusable_threshold_configuration(evaluation_app, route, thresholds, expected_detail):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=evaluation_app), base_url="http://test") as client:
        if route == "ocr":
            response = await client.post(
                "/api/v1/evaluations/ocr",
                json={
                    "items": [{"id": "t", "extracted_text": "x", "ground_truth_text": "x"}],
                    "metrics": ["cer"],
                    "thresholds": thresholds,
                },
            )
        else:
            response = await client.post(
                "/api/v1/evaluations/ocr-pdf",
                files={
                    "files": ("doc.pdf", b"%PDF-1", "application/pdf"),
                },
                data={"metrics": "cer", "thresholds_json": json.dumps(thresholds)},
            )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert expected_detail in str(detail)


@pytest.mark.asyncio
async def test_document_thresholds_count_only_assessed_items(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    def process_pdf(**kwargs):
        return {
            "content": "word",
            "analysis_details": {
                "ocr": {
                    "total_pages": 2,
                    "ocr_pages": 1,
                    "structured": {"pages": [{"text": "word"}]},
                }
            },
        }

    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf", process_pdf)
    result = await ocr.OCREvaluator().evaluate(
        [
            {"id": "perfect", "pdf_bytes": b"pdf", "ground_truth_text": "word", "ground_truth_pages": ["wo"]},
            {"id": "bad", "pdf_bytes": b"pdf", "ground_truth_text": "ward"},
            {"id": "unmeasured", "extracted_text": "word", "ground_truth_text": "word"},
        ],
        ocr_options={"ocr_backend": "mineru"},
        thresholds={"max_cer": 0, "min_page_coverage": 0.5},
    )
    good, bad, unknown = result["results"]
    assert (good["passed"], bad["passed"], unknown["passed"]) == (True, False, None)
    assert (good["cer"], bad["wer"], good["page_coverage"], unknown["coverage"]) == (0.0, 1.0, 0.5, 1.0)
    assert unknown["unavailable_metrics"] == ["page_coverage"]
    assert good["per_page_metrics"][0]["coverage"] == 2.0
    assert (result["summary"]["assessed_count"], result["summary"]["pass_rate"]) == (2, 0.5)


@pytest.mark.asyncio
async def test_no_thresholds_has_no_pass_rate():
    result = await ocr.OCREvaluator().evaluate([{"extracted_text": "a", "ground_truth_text": "b"}])
    assert result["summary"]["pass_rate"] is None
    assert result["summary"]["assessed_count"] == 0


@pytest.mark.asyncio
async def test_document_page_coverage_threshold_cannot_certify_individual_pages(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    monkeypatch.setattr(
        PDF_Processing_Lib,
        "process_pdf",
        lambda **kwargs: {
            "content": "text",
            "analysis_details": {
                "ocr": {
                    "total_pages": 1,
                    "ocr_pages": 1,
                    "structured": {"pages": [{"text": "text"}]},
                }
            },
        },
    )
    result = await ocr.OCREvaluator().evaluate(
        [
            {"pdf_bytes": b"pdf", "ground_truth_text": "text", "ground_truth_pages": ["text"]},
        ],
        ocr_options={"ocr_backend": "mineru"},
        thresholds={"min_page_coverage": 1},
    )
    (item,) = result["results"]
    assert item["passed"] is True
    assert item["per_page_metrics"][0].get("passed") is None
    assert item.get("per_page_pass_rate") is None


@pytest.mark.asyncio
async def test_missing_text_and_empty_reference_have_distinct_assessments():
    result = await ocr.OCREvaluator().evaluate(
        [
            {"id": "missing-ref", "extracted_text": "one"},
            {"id": "missing-extraction", "ground_truth_text": "one"},
            {"id": "both-empty", "extracted_text": "", "ground_truth_text": ""},
            {"id": "empty-ref", "extracted_text": "one", "ground_truth_text": ""},
        ],
        thresholds={"max_cer": 0.5},
    )
    assert [row["cer"] for row in result["results"]] == [None, None, 0.0, 1.0]
    assert [row["passed"] for row in result["results"]] == [None, None, True, False]
    assert result["summary"]["assessed_count"] == 2


@pytest.mark.asyncio
async def test_missing_pdf_text_and_page_slices_stay_unassessed(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    monkeypatch.setattr(
        PDF_Processing_Lib,
        "process_pdf",
        lambda **kwargs: {"analysis_details": {"ocr": {"structured": {"pages": [{}, {"text": ""}]}}}},
    )
    result = await ocr.OCREvaluator().evaluate(
        [{"pdf_bytes": b"pdf", "ground_truth_text": "", "ground_truth_pages": ["", ""]}],
        ocr_options={"ocr_backend": "mineru"},
        thresholds={"max_cer": 0},
    )
    (item,) = result["results"]
    assert item["cer"] is None
    assert item["passed"] is None
    assert [page["passed"] for page in item["per_page_metrics"]] == [None, True]
    assert (item["per_page_assessed_count"], item["per_page_pass_rate"]) == (1, 1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts",
    [
        {"total_pages": 2},
        {"total_pages": 0, "ocr_pages": 0},
        {"total_pages": 2, "ocr_pages": 3},
        {"total_pages": 2, "ocr_pages": "unavailable"},
        {"total_pages": 2, "ocr_pages": 0.5},
        {"total_pages": True, "ocr_pages": False},
    ],
)
async def test_unusable_backend_page_counts_are_unassessable(monkeypatch, counts):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    monkeypatch.setattr(
        PDF_Processing_Lib,
        "process_pdf",
        lambda **kwargs: {
            "content": "text",
            "analysis_details": {"ocr": counts},
        },
    )
    result = await ocr.OCREvaluator().evaluate(
        [
            {"id": "paper", "pdf_bytes": b"pdf", "ground_truth_text": "text"},
        ],
        metrics=["page_coverage"],
        ocr_options={"ocr_backend": "mineru"},
        thresholds={"min_page_coverage": 0},
    )
    (row,) = result["results"]
    assert row["page_coverage"] is None
    assert row["passed"] is None
    assert result["summary"]["assessed_count"] == 0


@pytest.mark.asyncio
async def test_public_ocr_result_reports_its_assessment_denominator(evaluation_app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=evaluation_app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/evaluations/ocr",
            json={
                "items": [
                    {"id": "scored", "extracted_text": "café", "ground_truth_text": "café"},
                    {"id": "absent", "ground_truth_text": "café"},
                ],
                "metrics": ["cer"],
                "thresholds": {"max_cer": 0.0},
            },
        )
    assert response.status_code == 200
    scores = response.json()["results"]
    assert scores["summary"]["count"] == 2
    assert (scores["summary"]["assessed_count"], scores["summary"]["pass_rate"]) == (1, 1.0)
    assert [item["passed"] for item in scores["results"]] == [True, None]
