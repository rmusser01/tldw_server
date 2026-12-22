"""Specialized evaluations send exactly one completion per subscriber after result storage."""

import asyncio
import json
import sys
from collections import Counter
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Evaluations import ms_g_eval
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as service_module
from tldw_Server_API.app.core.Evaluations import webhook_manager as hooks
from tldw_Server_API.app.core.Evaluations.webhook_transport import WebhookResponse, WebhookTarget
from tldw_Server_API.app.core.exceptions import ChatAPIError

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

_GEVAL = {"source_text": "The ferry leaves at noon.", "summary": "Noon departure.", "metrics": ["coherence"]}
_ENDPOINTS = ("https://subscriber.example.com/one", "https://subscriber.example.com/two")


@pytest.fixture
async def deliveries(monkeypatch, override_unified_service):
    """Use the real subscription and delivery database with an in-memory HTTP recipient."""
    monkeypatch.setenv("OPENAI_API_KEY", "test_recording_judge")
    # Exercise the offline token estimate without loading a tokenizer vocabulary.
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    monkeypatch.setattr(service_module, "is_test_mode", lambda: True)

    def judge(*, summary, **kwargs):
        if summary == "unscorable":
            return {"status": "error"}
        return {"metrics": {"coherence": 3}, "average_score": 0.5}

    monkeypatch.setattr(ms_g_eval, "run_geval", judge)
    monkeypatch.setattr(
        service_module.RAGEvaluator,
        "evaluate",
        AsyncMock(
            return_value={"metrics": {}, "overall_score": 0.7, "retrieval_quality": 0.6, "generation_quality": 0.8}
        ),
    )
    monkeypatch.setattr(
        service_module.ResponseQualityEvaluator,
        "evaluate",
        AsyncMock(return_value={"metrics": {}, "overall_quality": 0.9}),
    )
    sent = []

    async def resolve(url):
        assert url in _ENDPOINTS
        return WebhookTarget(url, ("192.0.2.1",))

    async def receive(target, *, method, payload, **kwargs):
        assert method == "POST"
        assert target.addresses == ("192.0.2.1",)
        sent.append((target.url, json.loads(payload)))
        return WebhookResponse(status_code=204, text="")

    monkeypatch.setattr(hooks.webhook_validator, "resolve_safe_delivery_target_async", resolve)
    monkeypatch.setattr(hooks, "send_webhook_request", receive)
    owner = f"user_{DatabasePaths.get_single_user_id()}"
    manager = override_unified_service.webhook_manager
    for url in _ENDPOINTS:
        await manager.register_webhook(
            owner, url, [hooks.WebhookEvent.EVALUATION_COMPLETED], skip_validation=True, retry_count=1
        )
    return owner, sent


async def _assert_single_completion(service, deliveries, eval_id, evaluation_type):
    owner, sent = deliveries
    assert Counter((url, body["evaluation_id"]) for url, body in sent) == Counter((url, eval_id) for url in _ENDPOINTS)
    key, value = {
        "geval": ("average_score", 0.5),
        "rag": ("overall_score", 0.7),
        "response_quality": ("overall_quality", 0.9),
    }[evaluation_type]
    for _, body in sent:
        assert body["event"] == "evaluation.completed"
        assert body["data"]["evaluation_type"] == evaluation_type
        assert body["data"][key] == value
        assert "processing_time" in body["data"]
    subscribers = await service.webhook_manager.get_webhook_status(owner)
    assert len(subscribers) == len(_ENDPOINTS)
    assert all(row["statistics"]["successful_deliveries"] == 1 for row in subscribers)
    adapter = service.webhook_manager.db_adapter
    with adapter.transaction():
        rows = adapter.fetch_all(
            "SELECT webhook_id FROM webhook_deliveries WHERE evaluation_id = ? AND event_type = ?",
            (eval_id, "evaluation.completed"),
        )
    assert sorted(row["webhook_id"] if isinstance(row, dict) else row[0] for row in rows) == sorted(
        row["webhook_id"] for row in subscribers
    )


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("geval", _GEVAL),
        ("rag", {"query": "When?", "retrieved_contexts": ["At noon."], "generated_response": "Noon."}),
        ("response-quality", {"prompt": "When?", "response": "At noon."}),
    ],
)
async def test_mounted_route_delivers_once_per_subscriber(
    async_api_client,
    auth_headers,
    override_unified_service,
    healthy_no_override_tts_credential_snapshot,
    deliveries,
    route,
    payload,
):
    response = await async_api_client.post(
        f"/api/v1/evaluations/{route}", json={**payload, "model": "judge"}, headers=auth_headers
    )
    assert response.status_code == 200, response.text
    [run] = override_unified_service.db.list_runs(status="completed")
    eval_id = run["eval_id"]
    if route != "response-quality":
        assert response.json()["metadata"]["evaluation_id"] == eval_id
    await _assert_single_completion(override_unified_service, deliveries, eval_id, route.replace("-", "_"))


async def test_batch_only_notifies_for_completed_results(
    async_api_client,
    auth_headers,
    override_unified_service,
    healthy_no_override_tts_credential_snapshot,
    deliveries,
):
    item = {**_GEVAL, "model": "judge"}
    response = await async_api_client.post(
        "/api/v1/evaluations/batch",
        json={"evaluation_type": "geval", "items": [item, {**item, "summary": "unscorable"}], "parallel_workers": 1},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    first, second = response.json()["results"]
    assert (first["status"], second["status"]) == ("completed", "failed")
    await _assert_single_completion(override_unified_service, deliveries, first["evaluation_id"], "geval")


@pytest.mark.parametrize("inline", [True, False])
async def test_direct_execution_only_notifies_after_success(monkeypatch, override_unified_service, deliveries, inline):
    service = override_unified_service
    owner, sent = deliveries
    monkeypatch.setattr(service_module, "is_test_mode", lambda: inline)
    finished = asyncio.Event()
    send = service.webhook_manager.send_webhook

    async def observe_delivery(**kwargs):
        await send(**kwargs)
        finished.set()

    monkeypatch.setattr(service.webhook_manager, "send_webhook", observe_delivery)
    with pytest.raises(ChatAPIError):
        await service.evaluate_geval(**{**_GEVAL, "summary": "unscorable"}, user_id=owner)
    assert sent == []
    result = await service.evaluate_geval(**_GEVAL, user_id="single_user" if inline else owner)
    assert finished.is_set() == inline
    await asyncio.wait_for(finished.wait(), timeout=3)
    await _assert_single_completion(service, deliveries, result["evaluation_id"], "geval")


async def test_failed_result_write_does_not_emit_completion(monkeypatch, override_unified_service, deliveries):
    service = override_unified_service
    owner, sent = deliveries
    monkeypatch.setattr(service.db, "store_run_results", lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match="before synchronous results were stored"):
        await service.evaluate_geval(**_GEVAL, user_id=owner)
    assert sent == []
    subscribers = await service.webhook_manager.get_webhook_status(owner)
    assert all(row["statistics"]["total_deliveries"] == 0 for row in subscribers)
