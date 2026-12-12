"""Exercise proposition scoring through the mounted route, service and run evaluator."""

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chunking.utils import proposition_eval as scoring
from tldw_Server_API.app.core.Evaluations import proposition_limits, unified_evaluation_service, user_rate_limiter
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool

pytestmark = pytest.mark.integration
URL = "/api/v1/evaluations/propositions"


@pytest.fixture
def quota_threads(monkeypatch):
    """Use an offline tokenizer for all mounted requests, including the cancellation case."""
    threads = []

    def encode(text):
        threads.append(threading.get_ident())
        return text.split()

    encoder = SimpleNamespace(encode=encode)
    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=lambda _name: encoder))
    return threads


@pytest.fixture
async def client(monkeypatch, unified_service, quota_threads):
    """Keep the production scoring path with an isolated service and a fresh admission decision."""
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")

    @app.get("/ping")
    async def ping():
        return "pong"

    app.dependency_overrides[routes.verify_api_key] = lambda: "17"
    app.dependency_overrides[routes.get_eval_request_user] = lambda: User(id=17, username="user17", is_active=True)
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = (True, {})
    limiter.get_usage_summary.return_value = {}
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda _uid: limiter)
    monkeypatch.setattr(
        unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _uid: unified_service
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session


@pytest.mark.parametrize(
    ("available", "threshold", "count"),
    [(True, 0.0, 1), (True, 0.95, 0), (False, 0.5, 1), (False, 0.95, 0)],
)
async def test_route_reports_effective_policy(client, monkeypatch, available, threshold, count):
    if available:
        pytest.importorskip("sklearn")
    monkeypatch.setattr(scoring, "_SKLEARN_AVAILABLE", available)
    payload = {"extracted": ["red blue"], "reference": ["green" if not threshold else "red"], "threshold": threshold}
    response = await client.post(URL, json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["matched"] == count
    assert body["details"]["requested_method"] == "semantic"
    assert body["details"]["effective_method"] == ("semantic" if available else "jaccard")
    assert body["details"]["threshold"] == threshold


@pytest.mark.parametrize(
    ("extracted", "reference", "reason"),
    [
        (["x"] * 1100, ["y"] * 1100, "comparisons"),
        (["x" * 8193], ["y"], "Each claim"),
        (["x"] * 4096, ["y"], "claims are allowed in total"),
    ],
)
async def test_schema_rejects_over_budget_before_scoring(client, monkeypatch, extracted, reference, reason):
    def reject(*_args, **_kwargs):
        pytest.fail("rejected requests must never reach scoring")

    monkeypatch.setattr(scoring, "evaluate_propositions", reject)
    response = await client.post(URL, json={"extracted": extracted, "reference": reference})
    assert response.status_code == 422, response.text
    assert reason in response.json()["detail"][0]["msg"]


async def test_busy_worker_allows_independent_request_and_drains_on_cancel(client, monkeypatch, unified_service):
    pool = BoundedDaemonPool(1)
    monkeypatch.setattr(scoring, "SYNC_ADAPTER_CALL_POOL", pool)
    before = unified_service.db.list_evaluations(created_by="17")
    entered, release = threading.Event(), threading.Event()
    original = scoring.evaluate_propositions

    def wait_for_release(*args, **kwargs):
        entered.set()
        if not release.wait(3):
            raise RuntimeError("event loop did not advance while scoring")
        return original(*args, **kwargs)

    monkeypatch.setattr(scoring, "evaluate_propositions", wait_for_release)
    payload = {"extracted": ["red"], "reference": ["red"]}
    task = asyncio.create_task(client.post(URL, json=payload))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert not task.done()
        assert (await client.get("/ping")).json() == "pong"
        assert (await client.post(URL, json=payload)).status_code == 503
        task.cancel()
        await asyncio.sleep(0)
        assert pool.active_count == 1
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert pool.active_count == 0
    assert unified_service.db.list_evaluations(created_by="17") == before


async def test_sample_scoring_uses_worker_and_publishes_effective_method(monkeypatch, unified_service):
    monkeypatch.setattr(scoring, "_SKLEARN_AVAILABLE", False)
    calls = []
    original = scoring.evaluate_propositions

    def record_thread(*args, **kwargs):
        calls.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(scoring, "evaluate_propositions", record_thread)
    claims = ["red", "red"]
    result = await unified_service.runner._eval_propositions(
        {"input": {"extracted": claims, "reference": claims}}, {}, {}, "example"
    )
    assert calls and threading.get_ident() not in calls
    assert result["counts"]["matched"] == 2
    assert result["details"]["effective_method"] == "jaccard"


@pytest.mark.parametrize("budget", ["MAX_TOTAL_CHARS", "MAX_COMPARISONS", "MAX_CLAIMS"])
async def test_batch_shares_one_work_budget(client, monkeypatch, budget):
    monkeypatch.setattr(proposition_limits, budget, 4)
    pair = {"extracted": ["a", "b"], "reference": ["c", "d"]}
    request = {"evaluation_type": "propositions", "items": [pair, pair]}
    response = await client.post("/api/v1/evaluations/batch", json=request)
    assert response.status_code == 422, response.text
    assert "At most 4 " in response.json()["detail"][0]["msg"]


@pytest.mark.parametrize("batch", [True, False])
async def test_quota_tokenization_runs_off_loop(client, quota_threads, batch):
    pair = {"extracted": ["red"], "reference": ["red"], "method": "jaccard"}
    if batch:
        request = {"evaluation_type": "propositions", "items": [pair, pair]}
        response = await client.post("/api/v1/evaluations/batch", json=request)
    else:
        response = await client.post(URL, json=pair)
    assert response.status_code == 200, response.text
    assert quota_threads and threading.get_ident() not in quota_threads
