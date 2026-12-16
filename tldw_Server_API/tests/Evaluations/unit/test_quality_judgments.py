"""Verify admission and scoring using the same provider boundary as quality evaluation."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Request
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as routes
from tldw_Server_API.app.core.Evaluations import response_quality_evaluator as quality
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
from tldw_Server_API.app.core.Evaluations import user_rate_limiter
from tldw_Server_API.app.core.Evaluations.circuit_breaker import LLMCircuitBreaker
from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool, DaemonCapacityError
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers, provider_credential_runtime

pytestmark = pytest.mark.unit


@pytest.fixture
def judge(monkeypatch):
    """Record actual provider input without network calls."""
    calls = []

    def provider(*args, **kwargs):
        calls.append(args)
        if "Expected Format:" in args[2]:
            return "COMPLIANT: yes\nISSUES: none"
        return "4"

    monkeypatch.setattr(quality, "analyze", provider)
    monkeypatch.setattr(quality, "llm_circuit_breaker", LLMCircuitBreaker())
    return calls


@pytest.fixture
def admission(monkeypatch, judge):
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = (True, {})
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda uid: limiter)
    runtime = AsyncMock()
    runtime.resolve.return_value = SimpleNamespace(
        api_key="test", app_config={}, provider="openai", credentials_resolved=True
    )
    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", lambda **kw: runtime)
    monkeypatch.setattr(byok_helpers, "derive_trusted_credential_scope", lambda *args: (27, [], [], None))
    monkeypatch.setitem(routes._webhook_managers, 27, AsyncMock())
    service = object.__new__(services.UnifiedEvaluationService)
    service.enable_webhooks = False
    service._quality_evaluator = quality.ResponseQualityEvaluator()
    service._store_evaluation_result = AsyncMock(return_value="saved")
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda uid: service)
    return limiter, service


async def _request(item, workers=0):
    kwargs = {
        "http_request": Request({"type": "http", "headers": []}),
        "current_user": SimpleNamespace(id=27, id_str="27"),
        "user_id": "27",
        "response": None,
    }
    if workers:
        req = routes.BatchEvaluationRequest(evaluation_type="response_quality", items=[item], parallel_workers=workers)
        return await routes.batch_evaluate(request=req, **kwargs)
    return await routes.evaluate_response_quality(request=routes.ResponseQualityRequest(**item), **kwargs)


def _item(**extra):
    return {"prompt": "Source material", "response": "Answer text", "model": "test", **extra}


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [0, 1, 2])
@pytest.mark.parametrize("count,formatted", [(0, False), (3, False), (3, True)])
async def test_admission_counts_every_dispatched_input(judge, admission, workers, count, formatted):
    item = _item(
        evaluation_criteria={f"check{i}": f"description {i}" for i in range(count)},
        expected_format="JSON" if formatted else None,
    )
    result = await _request(item, workers)
    assert len(judge) == 4 + count + int(formatted)
    reserved = admission[0].check_rate_limit.await_args.kwargs["tokens_requested"]
    assert reserved == sum(
        routes._estimate_tokens_from_texts(call[1], call[2], call[4], provider="openai", model="test") for call in judge
    )
    data = result.results[0]["results"] if workers else result.model_dump()
    assert data["overall_quality"] == 0.75
    assert len(data["metrics"]) == 4 + count
    if formatted and not workers:
        assert data["format_compliance"] == {"compliant": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "criteria", [{str(i): "a" for i in range(9)}, {"x" * 101: "a"}, {"a": "x" * 1001}, {"a": ""}, {"": "a"}]
)
async def test_invalid_custom_work_rejected_before_dispatch(judge, admission, criteria):
    for workers in (0, 2):
        with pytest.raises(ValidationError):
            await _request(_item(evaluation_criteria=criteria), workers)
    with pytest.raises(ValueError):
        await quality.ResponseQualityEvaluator().evaluate("p", "r", custom_criteria=criteria)
    assert not judge
    admission[0].check_rate_limit.assert_not_awaited()


@pytest.mark.asyncio
async def test_rate_limit_refusal_makes_no_provider_calls(admission, judge):
    admission[0].check_rate_limit.return_value = (False, {})
    with pytest.raises(HTTPException) as error:
        await _request(_item(evaluation_criteria={"x" * 100: "y" * 1000, **{str(i): "a" for i in range(7)}}))
    assert error.value.status_code == 429
    assert not judge


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [0, 1, 2])
async def test_partial_quality_uses_only_valid_ratings(monkeypatch, admission, workers):
    def rate(*args, **kw):
        rubric = args[2]
        if "Rate relevance" in rubric:
            return "1"
        if "Rate completeness" in rubric:
            return "5"
        if "Rate clarity" in rubric:
            return "3.5"
        if "Rate accuracy" in rubric:
            raise TimeoutError("secret")
        return "6"

    monkeypatch.setattr(quality, "analyze", rate)
    result = await _request(_item(evaluation_criteria={"extra": "extra"}, expected_format="list"), workers)
    data = result.results[0]["results"] if workers else result.model_dump()
    if workers:
        assert result.results[0]["status"] == "partial"
    assert data["status"] == "partial"
    assert set(data["unavailable_metrics"]) == {"accuracy", "custom_extra", "format_compliance"}
    assert data["format_compliance"] is None
    assert data["overall_quality"] == pytest.approx((0 + 1 + 0.625) / 3)
    assert set(data["metrics"]) == {"relevance", "completeness", "clarity"}
    assert "secret" not in json.dumps(data, allow_nan=False)
    assert admission[1]._store_evaluation_result.await_args.kwargs["results"]["status"] == "partial"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["0", "-1", "5.01", "1e999", "NaN", "Infinity", "{}", "not a score"])
async def test_no_score_or_advice_when_judges_are_unavailable(monkeypatch, admission, bad):
    monkeypatch.setattr(quality, "analyze", lambda *a, **kw: bad)
    response = await _request(_item())
    assert response.status == "unavailable"
    assert response.overall_quality is None and not response.metrics
    assert not response.improvements
    assert len(response.unavailable_metrics) == 4
    json.dumps(response.model_dump(), allow_nan=False)


@pytest.mark.asyncio
async def test_outage_not_a_failed_model_sample(monkeypatch, judge, tmp_path):
    def down(*args, **kw):
        raise SummaryProviderError(code="provider_failure", provider="openai")

    monkeypatch.setattr(quality, "analyze", down)
    runner = EvaluationRunner(db_path=str(tmp_path / "runner.db"))
    row = await runner._eval_response_quality({"input": _item()}, {"metrics": []}, {}, "sample")
    assert row["status"] == "unavailable"
    assert row["error"] == "quality_unavailable"
    assert row.get("passed") is None and row.get("avg_score") is None
    assert not row.get("scores")


@pytest.mark.asyncio
async def test_capacity_shared_across_requests(monkeypatch, judge):
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args, **kw):
        entered.set()
        release.wait(5)
        return "4"

    pool = BoundedDaemonPool(1)
    monkeypatch.setattr(quality, "SYNC_ADAPTER_CALL_POOL", pool)
    monkeypatch.setattr(quality, "analyze", blocked)
    first = asyncio.create_task(quality.ResponseQualityEvaluator().evaluate("one", "response"))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        with pytest.raises(DaemonCapacityError):
            await quality.ResponseQualityEvaluator().evaluate("two", "response")
        assert pool.active_count == 1
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
    assert pool.active_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1, 2])
async def test_unavailable_batch_items_have_no_model_score(monkeypatch, admission, workers):
    monkeypatch.setattr(quality, "analyze", lambda *a, **kw: "NaN")
    report = await _request(_item(), workers)
    assert report.failed == 1 and report.successful == 0
    assert report.results[0]["status"] == "unavailable"
    assert report.results[0]["results"]["overall_quality"] is None
    json.dumps(report.model_dump(), allow_nan=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("overall", [True, False, -0.1, 1.1, float("nan"), float("inf"), "0.7", None])
async def test_invalid_aggregate_is_unavailable_even_with_a_measured_metric(tmp_path, overall, monkeypatch):
    """A supplied but invalid total must never decide the sample outcome."""
    runner = EvaluationRunner(db_path=str(tmp_path / "runner.db"))
    result = {"metrics": {"clarity": 0.8}, "overall_quality": overall}
    if overall is None:
        result["status"] = "unavailable"
    monkeypatch.setattr(runner, "_quality_evaluator", SimpleNamespace(evaluate=AsyncMock(return_value=result)))

    row = await runner._eval_response_quality({"input": _item()}, {"metrics": []}, {}, "sample")

    assert row["status"] == "unavailable"
    assert row["scores"] == {"clarity": 0.8}
    assert "passed" not in row and "avg_score" not in row


@pytest.mark.asyncio
async def test_missing_aggregate_uses_only_valid_standard_metrics(tmp_path, monkeypatch):
    """Legacy results without a total can use zero, but not flags or custom scores."""
    runner = EvaluationRunner(db_path=str(tmp_path / "runner.db"))
    result = {"metrics": {"clarity": 0, "accuracy": True, "custom_extra": 1, "relevance": 1.5}}
    monkeypatch.setattr(runner, "_quality_evaluator", SimpleNamespace(evaluate=AsyncMock(return_value=result)))

    row = await runner._eval_response_quality({"input": _item()}, {"metrics": []}, {}, "sample")

    assert row["scores"] == {"clarity": 0.0, "custom_extra": 1.0}
    assert row["avg_score"] == 0.0
    assert row["passed"] is False
