"""Daily query accounting at the HTTP boundary, with no provider or external DB work."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, billing_deps
from tldw_Server_API.app.api.v1.endpoints import rag_unified as rag
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Billing import enforcement
from tldw_Server_API.app.core.Billing.enforcement import EnforcementAction, LimitCategory, LimitCheckResult
from tldw_Server_API.app.core.DB_Management import Resource_Daily_Ledger as daily
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, streaming_executor, transport, unified_pipeline
from tldw_Server_API.app.core.Usage import quota_checks

pytestmark = pytest.mark.integration

ROUTES = [("search", 1), ("search/stream", 1), ("batch", 2), ("simple", 1), ("advanced", 1), ("ablate", 4)]


def _request(client, route):
    url = f"/api/v1/rag/{route}"
    if route in {"simple", "advanced"}:
        return client.get(url, params={"query": "alpha"})
    payload = {
        "batch": {"queries": ["alpha", "beta"]},
        "ablate": {"query": "alpha", "with_answer": True},
    }.get(route, {"query": "alpha", "enable_generation": True})
    return client.post(url, json=payload)


@pytest.fixture()
def meter(monkeypatch):
    app = FastAPI()
    app.include_router(rag.router)
    user = rag.User(id=7, username="caller", is_active=True, is_admin=True)
    principal = AuthPrincipal(kind="user", user_id=7, org_ids=[8, 9], roles=["admin"], is_admin=True)
    app.dependency_overrides[rag.get_request_user] = lambda: user
    app.dependency_overrides[rag.get_auth_principal] = lambda: principal
    for dependency in (
        rag.check_rate_limit,
        rag.get_media_db_for_user,
        rag.get_chacha_db_for_user,
        rag.get_collections_db_for_user,
        rag.get_prompts_db_for_user,
        auth_deps.get_db_pool,
    ):
        app.dependency_overrides[dependency] = lambda: None
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    monkeypatch.setattr(billing_deps, "get_db_pool", AsyncMock())
    monkeypatch.setattr(rag, "_resolve_kanban_db_path", lambda *_: None)
    monkeypatch.setattr(rag, "_trusted_credential_runtime_scope", lambda *_: (7, [], [8, 9], False))
    monkeypatch.setattr(rag, "_build_credential_runtime_for_scope", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(rag, "enforce_llm_quota", AsyncMock())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Monitoring.topic_monitoring_service.get_topic_monitoring_service", Mock()
    )
    monkeypatch.setattr(billing_deps, "billing_checks_active", AsyncMock(return_value=True))
    plan = LimitCheckResult("rag_queries_day", EnforcementAction.ALLOW, 0, 8, 0)
    enforcer = Mock(check_limit=AsyncMock(return_value=plan))
    monkeypatch.setattr(billing_deps, "get_billing_enforcer", lambda: enforcer)
    monkeypatch.setattr(enforcement, "get_billing_enforcer", lambda: enforcer)
    monkeypatch.setattr(quota_checks, "user_quota", AsyncMock(return_value=None))
    monkeypatch.setattr(quota_checks, "ledger_used_today", AsyncMock(return_value=0))
    monkeypatch.setattr(transport, "resolve_org_id_for_rag_context", AsyncMock(return_value=8))
    ledger = AsyncMock()
    monkeypatch.setattr(daily, "ResourceDailyLedger", lambda: ledger)
    result = unified_pipeline.UnifiedSearchResult(documents=[], query="alpha")
    pipeline = AsyncMock(return_value=result)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", pipeline)
    monkeypatch.setattr(agentic_chunker, "agentic_rag_pipeline", pipeline)
    monkeypatch.setattr(rag, "advanced_search", pipeline)
    monkeypatch.setattr(rag, "simple_search", AsyncMock(return_value=[]))
    failed = unified_pipeline.UnifiedSearchResult(documents=[], query="beta", errors=["batch_query_failed"])
    monkeypatch.setattr(unified_pipeline, "unified_batch_pipeline", AsyncMock(return_value=[result, failed]))

    async def stream(**kwargs):
        yield {"type": "delta", "text": "part"}
        raise RuntimeError("stream interrupted")

    monkeypatch.setattr(streaming_executor, "stream_rag_events", stream)
    with TestClient(app, headers={"X-TLDW-Org-Id": "9"}) as client:
        yield SimpleNamespace(client=client, ledger=ledger, plan=plan, enforcer=enforcer, pipeline=pipeline)


@pytest.mark.parametrize(("route", "units"), ROUTES)
@pytest.mark.parametrize("hosted", [False, True])
def test_quantity_refusal_precedes_provider_work(meter, route, units, hosted):
    billing_deps.billing_checks_active.return_value = hosted
    if hosted:
        meter.plan.action = EnforcementAction.HARD_BLOCK
    else:
        quota_checks.user_quota.return_value = units - 1
    response = _request(meter.client, route)
    assert response.status_code == (429 if hosted else 402), response.text
    assert response.json()["detail"]["category"] == "rag_queries_day"
    assert int(response.headers["Retry-After"]) > 0
    if hosted:
        meter.enforcer.check_limit.assert_awaited_once_with(9, LimitCategory.RAG_QUERIES_DAY, requested_units=units)
    else:
        quota_checks.user_quota.assert_awaited_once_with(7, "limits.rag_queries_per_day")
    meter.pipeline.assert_not_awaited()
    rag.simple_search.assert_not_awaited()
    unified_pipeline.unified_batch_pipeline.assert_not_awaited()
    rag.enforce_llm_quota.assert_not_awaited()
    meter.ledger.add.assert_not_awaited()


@pytest.mark.parametrize(("route", "units"), ROUTES)
@pytest.mark.parametrize("hosted", [False, True])
def test_query_units_follow_admission_even_for_partial_batch_and_stream(meter, route, units, hosted):
    billing_deps.billing_checks_active.return_value = hosted
    response = _request(meter.client, route)
    assert response.status_code == 200, response.text
    if route == "batch":
        assert response.json()["failed"] == 1
    if route == "search/stream":
        assert "part" in response.text and "error" in response.text
    if route == "ablate":
        for key in ("runs", "summary"):
            assert [run["label"] for run in response.json()[key]] == [
                "baseline",
                "+rerank",
                "agentic",
                "agentic_strict",
            ]
    if hosted:
        meter.enforcer.check_limit.assert_awaited_once_with(9, LimitCategory.RAG_QUERIES_DAY, requested_units=units)
        transport.resolve_org_id_for_rag_context.assert_not_awaited()
    else:
        meter.enforcer.check_limit.assert_not_awaited()
    meter.enforcer.invalidate_cache.assert_called_once_with(9 if hosted else 8)
    entries = [call.args[0] for call in meter.ledger.add.await_args_list]
    assert [(e.entity_scope, e.entity_value, e.category, e.units) for e in entries] == [
        ("user", "7", "rag_queries", units),
        ("org", "9" if hosted else "8", "rag_queries", units),
    ]


def test_ablation_settles_returned_runs_when_a_later_run_fails(meter):
    meter.pipeline.side_effect = [meter.pipeline.return_value, meter.pipeline.return_value, RuntimeError("stopped")]
    response = _request(meter.client, "ablate")
    assert response.status_code == 500
    assert meter.pipeline.await_count == 3
    assert [call.args[0].units for call in meter.ledger.add.await_args_list] == [2, 2]


def test_orgless_user_and_ambiguous_ledger_retry(meter):
    billing_deps.billing_checks_active.return_value = False
    transport.resolve_org_id_for_rag_context.return_value = None
    meter.ledger.add.side_effect = [TimeoutError("commit acknowledgement lost"), False, True]
    for _ in range(2):
        response = _request(meter.client, "advanced")
        assert response.status_code == 200, response.text
    first, retry, second = [call.args[0] for call in meter.ledger.add.await_args_list]
    assert first == retry
    assert first.entity_scope == second.entity_scope == "user"
    assert first.op_id != second.op_id


@pytest.mark.parametrize("route", ["advanced", "ablate"])
def test_zero_quota_also_refuses_retrieval_without_generation(meter, route):
    quota_checks.user_quota.return_value = 0
    payload = {"query": "alpha", "with_answer": False}
    if route == "ablate":
        response = meter.client.post("/api/v1/rag/ablate", json=payload)
    else:
        response = meter.client.get("/api/v1/rag/advanced", params=payload)
    assert response.status_code == 402
    assert response.json()["detail"]["category"] == "rag_queries_day"
    meter.pipeline.assert_not_awaited()
    meter.ledger.add.assert_not_awaited()


def test_org_retry_reuses_operation_without_replaying_user_write(meter):
    meter.ledger.add.side_effect = [True, TimeoutError("commit acknowledgement lost"), False]
    response = _request(meter.client, "ablate")
    assert response.status_code == 200, response.text
    user, org, retry = [call.args[0] for call in meter.ledger.add.await_args_list]
    assert org == retry
    assert (org.entity_scope, org.entity_value, org.units) == ("org", "9", 4)
    assert (user.entity_scope, user.units, user.op_id) == ("user", 4, org.op_id)
    meter.enforcer.invalidate_cache.assert_called_once_with(9)
