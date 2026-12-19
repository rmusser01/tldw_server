"""Results, summaries and exports must accept either database driver's row types."""

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
    get_eval_request_user,
    verify_api_key,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified import router
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Evaluations import audit_adapter, unified_evaluation_service

pytestmark = pytest.mark.integration

ROOT = "/evaluations/embeddings/abtest/test"
STAMP = datetime(2025, 4, 17, 12, 30, 9, 123456, timezone(timedelta(hours=2)))


@pytest.fixture(params=["postgres", "sqlite"])
def client(request, monkeypatch):
    native = request.param == "postgres"

    def field(value):
        return value if native else json.dumps(value)

    aggregates = {"a": {"ndcg": 0.75, "latency_ms_p50": 4.5}}
    db = Mock()
    db.get_abtest.return_value = {
        "status": "completed",
        "stats_json": field({"score_run": "current", "aggregates": aggregates}),
    }
    db.get_abtest_arms.return_value = [
        {
            "arm_id": "a",
            "provider": "local",
            "model_id": "m",
            "stats_json": field({"doc_count": 2, "chunk_count": 3}),
        }
    ]
    row = {
        "test_id": "test",
        "arm_id": "a",
        "query_id": "q",
        "ranked_ids": field(["doc"]),
        "scores": field([0.5]),
        "ranked_metadatas": field([{"media_id": "doc"}]),
        "ranked_documents": field(["text"]),
        "ranked_distances": field([0.25]),
        "rerank_scores": field([0.625]),
        "latency_ms": Decimal("4.5") if native else 4.5,
        "created_at": STAMP if native else STAMP.isoformat(),
    }
    db.list_abtest_results.return_value = (
        [
            dict(row, result_id="previous-q", metrics_json=field({"ndcg": 0.0})),
            dict(row, result_id="current-q", metrics_json=field({"ndcg": 0.75})),
        ],
        2,
    )
    monkeypatch.setattr(
        unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _: SimpleNamespace(db=db)
    )
    monkeypatch.setattr(audit_adapter, "log_evaluation_exported_async", AsyncMock())
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        is_admin=True,
    )
    app.dependency_overrides[verify_api_key] = lambda: "1"
    app.dependency_overrides[get_eval_request_user] = lambda: SimpleNamespace(id=1)
    with TestClient(app) as http:
        yield http


def test_status_shows_current_run_arm_stats(client):
    response = client.get(ROOT)
    assert response.status_code == 200, response.text
    arm = response.json()["arms"][0]
    assert arm["metrics"]["ndcg"] == 0.75
    assert arm["latency_ms"]["p50"] == 4.5
    assert arm["doc_counts"] == {"docs": 2, "chunks": 3}


@pytest.mark.parametrize("suffix,metric_key", [("results", "metrics"), ("export", "metrics_json")])
def test_public_score_rows_serialize_both_driver_formats(client, suffix, metric_key):
    response = client.get(f"{ROOT}/{suffix}")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["total"] == 2
    assert [r[metric_key]["ndcg"] for r in payload["results"]] == [0.0, 0.75]
    if suffix == "results":
        arm = payload["summary"]["arms"][0]
        assert arm["metrics"]["ndcg"] == 0.75
        assert arm["latency_ms"]["p50"] == 4.5
    for row in payload["results"]:
        assert row["created_at"] == STAMP.isoformat()
        assert row["latency_ms"] == 4.5
        assert row["ranked_ids"] == ["doc"]
        assert row["scores"] == [0.5]
        assert row["ranked_metadatas"] == [{"media_id": "doc"}]
        assert row["ranked_documents"] == ["text"]
        assert row["ranked_distances"] == [0.25]
        assert row["rerank_scores"] == [0.625]
