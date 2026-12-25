"""Immediate completion belongs to the service that stores the evaluation."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Request

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as routes
from tldw_Server_API.app.core import testing
from tldw_Server_API.app.core.Evaluations import ms_g_eval, user_rate_limiter
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent, WebhookManager
from tldw_Server_API.app.core.Provider_Credentials import byok_helpers, provider_credential_runtime

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_token_encodings):
    """Keep both managers and real subscription lookups, replacing the network only."""
    db = str(tmp_path / "eval.db")
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", db)
    service = services.UnifiedEvaluationService(db_path=db)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda user_id: service)
    manager = WebhookManager(db_path=db)
    monkeypatch.setitem(routes._webhook_managers, 27, manager)
    delivered = []

    async def record(self, hook, payload):
        delivered.append((hook["url"], payload))

    monkeypatch.setattr(WebhookManager, "_deliver_webhook", record)
    monkeypatch.setattr(service, "_store_evaluation_result", AsyncMock(return_value="stored-id"))
    monkeypatch.setattr(ms_g_eval, "run_geval", lambda **kwargs: {"metrics": {"coherence": 4}, "average_score": 0.75})
    monkeypatch.setattr(
        services.RAGEvaluator, "evaluate", AsyncMock(return_value={"metrics": {}, "overall_score": 0.75})
    )
    monkeypatch.setattr(
        service.get_quality_evaluator(), "evaluate", AsyncMock(return_value={"metrics": {}, "overall_quality": 0.75})
    )
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = (True, {})
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda user_id: limiter)
    runtime = AsyncMock()
    runtime.resolve.return_value = SimpleNamespace(
        api_key="test", app_config={}, credentials_resolved=True, provider="openai"
    )
    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(byok_helpers, "derive_trusted_credential_scope", lambda *args: (27, [], [], None))
    user = SimpleNamespace(id=27, id_str="27")
    kwargs = {
        "current_user": user,
        "user_id": "27",
        "http_request": Request({"type": "http", "headers": []}),
        "response": None,
    }
    try:
        yield service, manager, delivered, kwargs
    finally:
        await service.shutdown()


async def _subscribe(manager: WebhookManager) -> None:
    for owner, host in [("user_27", "first"), ("user_27", "second"), ("user_28", "other")]:
        await manager.register_webhook(
            owner,
            f"https://{host}.example.com/hook",
            [WebhookEvent.EVALUATION_STARTED, WebhookEvent.EVALUATION_COMPLETED],
            skip_validation=True,
        )


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    "kind,score,fields",
    [
        ("geval", "average_score", {"source_text": "source text long enough", "summary": "summary text long enough"}),
        (
            "rag",
            "overall_score",
            {"query": "query", "retrieved_contexts": ["context"], "generated_response": "response"},
        ),
        ("response_quality", "overall_quality", {"prompt": "prompt", "response": "response"}),
    ],
)
async def test_each_subscription_receives_one_stored_completion(
    evaluation, monkeypatch, background, kind, score, fields
):
    service, manager, delivered, kwargs = evaluation
    await _subscribe(manager)
    monkeypatch.setattr(services, "is_test_mode", lambda: not background)
    monkeypatch.setattr(testing, "is_test_context", lambda: not background)
    request_type = {
        "geval": routes.GEvalRequest,
        "rag": routes.RAGEvaluationRequest,
        "response_quality": routes.ResponseQualityRequest,
    }[kind]
    await getattr(routes, "evaluate_" + kind)(request=request_type(model="test", **fields), **kwargs)
    if background:
        # Drain both layers of scheduled sends, including any duplicate route sends.
        for _ in range(4):
            await asyncio.sleep(0)
    service._store_evaluation_result.assert_awaited_once()
    assert len(delivered) == 4
    for host in ("first", "second"):
        started, completed = [event for url, event in delivered if url == f"https://{host}.example.com/hook"]
        assert started.event == "evaluation.started"
        assert completed.event == "evaluation.completed"
        assert completed.evaluation_id == "stored-id"
        assert completed.data["evaluation_type"] == kind
        assert completed.data[score] == 0.75
        assert completed.data["processing_time"] >= 0


@pytest.mark.parametrize("method", ["service", "sequential", "parallel", "no_subscribers"])
async def test_service_and_batch_keep_completion(evaluation, method):
    service, manager, delivered, kwargs = evaluation
    if method != "no_subscribers":
        await _subscribe(manager)
    item = {"prompt": "prompt", "response": "response", "model": "test"}
    if method in {"service", "no_subscribers"}:
        await service.evaluate_response_quality(user_id="27", **item)
    else:
        result = await routes.batch_evaluate(
            request=routes.BatchEvaluationRequest(
                evaluation_type="response_quality", items=[item], parallel_workers=1 if method == "sequential" else 2
            ),
            **kwargs,
        )
        assert result.successful == 1
    assert [p.evaluation_id for _, p in delivered if p.event == "evaluation.completed"] == (
        [] if method == "no_subscribers" else ["stored-id"] * 2
    )


async def test_failed_storage_has_no_completion(evaluation):
    service, manager, delivered, kwargs = evaluation
    await _subscribe(manager)
    service._store_evaluation_result.side_effect = RuntimeError("storage failure")
    with pytest.raises(HTTPException):
        await routes.evaluate_response_quality(
            request=routes.ResponseQualityRequest(prompt="prompt", response="response", model="test"), **kwargs
        )
    assert [p.event for _, p in delivered] == ["evaluation.started"] * 2
