"""HTTP regressions for ablation admission and bounded RAG search diagnostics."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, usage_quota_deps
from tldw_Server_API.app.api.v1.endpoints import rag_unified as rag
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Monitoring import topic_monitoring_service
from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, unified_pipeline
from tldw_Server_API.app.core.RAG.rag_service import transport as rag_transport

pytestmark = pytest.mark.integration

_QUERY = "synthetic private question"
_USERNAME = "synthetic-private-reader"
_DETAIL = "synthetic-private-provider-detail"
_BASE = "/api/v1/rag"


@pytest.fixture()
def search_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Exercise the router and permission dependency with no external services."""
    app = FastAPI()
    app.include_router(rag.router)
    app.state.principal = AuthPrincipal(kind="user", user_id=42, permissions=[rag.MEDIA_READ])
    app.dependency_overrides[rag.get_auth_principal] = lambda: app.state.principal
    app.dependency_overrides[rag.get_request_user] = lambda: rag.User(id=42, username=_USERNAME)
    app.dependency_overrides[rag.check_rate_limit] = lambda: None
    app.state.storage = Mock(return_value=None)

    def storage() -> None:
        app.state.storage()

    for dep in (
        rag.get_media_db_for_user,
        rag.get_chacha_db_for_user,
        rag.get_prompts_db_for_user,
        rag.get_collections_db_for_user,
    ):
        app.dependency_overrides[dep] = storage
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    monkeypatch.setattr(usage_quota_deps, "enforce_rag_query_quota", AsyncMock())
    monkeypatch.setattr(rag_transport, "log_rag_queries_for_org_context", AsyncMock())
    monkeypatch.setattr(DatabasePaths, "get_kanban_db_path", Mock(side_effect=RuntimeError("unused")))
    app.state.provider = Mock(return_value=SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", app.state.provider)
    app.state.monitor = Mock()
    monkeypatch.setattr(topic_monitoring_service, "get_topic_monitoring_service", lambda: app.state.monitor)
    result = rag.UnifiedSearchResult(query=_QUERY, documents=[])
    app.state.pipeline = AsyncMock(return_value=result)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", app.state.pipeline)
    monkeypatch.setattr(unified_pipeline, "unified_rag_pipeline", app.state.pipeline)
    monkeypatch.setattr(agentic_chunker, "agentic_rag_pipeline", app.state.pipeline)
    return app


def _search_guard():
    search = next(
        route for route in rag.router.routes if isinstance(route, APIRoute) and route.path == f"{_BASE}/search"
    )
    return next(dep.call for dep in search.dependant.dependencies if getattr(dep.call, "_tldw_token_scope", False))


@pytest.fixture()
def messages() -> Iterator[list[str]]:
    records: list[str] = []
    sink = logger.add(records.append, format="{level} {message} {extra}", filter=rag.__name__)
    try:
        yield records
    finally:
        logger.remove(sink)


@pytest.mark.parametrize("denied", ["permission", "scope", "stale_user"])
def test_ablation_rejects_before_storage_or_provider(search_app: FastAPI, denied: str) -> None:
    def refuse_scope() -> None:
        raise HTTPException(403, "Scope not permitted")

    headers = {}
    if denied == "permission":
        search_app.state.principal.permissions = []
    elif denied == "scope":
        search_app.dependency_overrides[_search_guard()] = refuse_scope
    else:
        headers["X-TLDW-Expected-User-ID"] = "71"
    with TestClient(search_app) as client:
        response = client.post(f"{_BASE}/ablate", json={"query": _QUERY}, headers=headers)
    assert response.status_code == (412 if denied == "stale_user" else 403)
    assert response.json().get("detail")
    assert _QUERY not in response.text
    search_app.state.storage.assert_not_called()
    search_app.state.provider.assert_not_called()
    search_app.state.pipeline.assert_not_awaited()


def test_ablation_retains_all_four_runs_for_a_reader(search_app: FastAPI) -> None:
    search_app.dependency_overrides[_search_guard()] = lambda: None
    with TestClient(search_app) as client:
        response = client.post(f"{_BASE}/ablate", json={"query": _QUERY})
    assert response.status_code == 200
    for key in ("runs", "summary"):
        assert [item["label"] for item in response.json()[key]] == [
            "baseline",
            "+rerank",
            "agentic",
            "agentic_strict",
        ]
    assert search_app.state.pipeline.await_count == 4


@pytest.mark.parametrize("route", ["search", "advanced", "simple"])
def test_search_logs_bounded_metrics_and_preserves_topic_input(
    search_app: FastAPI,
    messages: list[str],
    route: str,
) -> None:
    search_app.dependency_overrides[_search_guard()] = lambda: None
    with TestClient(search_app, headers={"X-Request-ID": "rag-check-42"}) as client:
        if route == "search":
            response = client.post(f"{_BASE}/search", json={"query": _QUERY, "enable_generation": False})
        else:
            response = client.get(f"{_BASE}/{route}", params={"query": _QUERY, "with_answer": False})
    assert response.status_code == 200
    assert search_app.state.monitor.schedule_evaluate_and_alert.call_args.kwargs["text"] == _QUERY
    logs = "".join(messages)
    assert _QUERY not in logs and _USERNAME not in logs
    assert any(
        all(
            part in msg
            for part in (
                "INFO",
                f"route={route}",
                "request_id=rag-check-42",
                "elapsed_ms=",
                "count=0",
            )
        )
        for msg in messages
    )


@pytest.mark.parametrize("failure", ["partial", "exception"])
def test_debug_failures_do_not_publish_provider_diagnostics(
    search_app: FastAPI,
    messages: list[str],
    failure: str,
) -> None:
    search_app.dependency_overrides[_search_guard()] = lambda: None
    if failure == "exception":
        search_app.state.pipeline.side_effect = RuntimeError(_DETAIL)
    else:
        search_app.state.pipeline.return_value = rag.UnifiedSearchResult(
            query=_QUERY,
            documents=[],
            errors=[_DETAIL, "document_retrieval_failed"],
            metadata={"provider": {"error": _DETAIL, "internal": _DETAIL}, "retrieval_metrics": {"error": _DETAIL}},
            timings={_DETAIL: 1.2},
        )
    with TestClient(search_app, headers={"X-Request-ID": "rag-failure-42"}) as client:
        response = client.post(
            f"{_BASE}/search",
            json={
                "query": _QUERY,
                "debug_mode": True,
                "enable_monitoring": True,
                "enable_generation": False,
            },
        )
    assert response.status_code == (500 if failure == "exception" else 200)
    assert _DETAIL not in response.text
    assert _DETAIL not in "".join(messages)
    assert "request_id=rag-failure-42" in "".join(messages)
    if failure == "partial":
        result = rag.UnifiedRAGResponse.model_validate(response.json())
        assert "document_retrieval_failed" in result.errors
        assert "knowledge_trust" in result.metadata
    else:
        assert response.json() == {"detail": "Search failed due to an internal error."}


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_query_classification_keeps_search_text_and_failures_out_of_logs(
    monkeypatch: pytest.MonkeyPatch,
    failed: bool,
) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.prepare import init_run, prepare_request
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.query_prep import run_query_classification
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState
    from tldw_Server_API.app.core.RAG.rag_service.query_classifier import QueryClassification

    classify = AsyncMock(return_value=QueryClassification(skip_search=True, standalone_query=_DETAIL))
    if failed:
        classify.side_effect = RuntimeError(_DETAIL)
    monkeypatch.setattr(unified_pipeline, "classify_and_reformulate", classify)
    cfg = RagRunConfig.from_kwargs(query=_QUERY, sources=["media_db"], enable_query_classification=True)
    state = PipelineState(cfg)
    prepare_request(cfg, state)
    init_run(cfg, state)
    records: list[str] = []
    sink = logger.add(records.append, format="{message} {extra}")
    try:
        await run_query_classification(cfg, state)
    finally:
        logger.remove(sink)
    classify.assert_awaited_once()
    assert _QUERY not in "".join(records)
    assert _DETAIL not in "".join(records)
    if failed:
        assert state.result.errors == ["query_classification_failed"]
    else:
        assert state.result.metadata["classification_skip_search"] is True
        assert state.result.metadata["reformulated_query"] == _DETAIL


def test_search_accepts_dictionary_pipeline_results(search_app: FastAPI) -> None:
    search_app.dependency_overrides[_search_guard()] = lambda: None
    search_app.state.pipeline.return_value = {"query": _QUERY, "documents": [{"id": "1", "content": "visible"}]}
    with TestClient(search_app) as client:
        response = client.post(f"{_BASE}/search", json={"query": _QUERY, "enable_generation": False})
    assert response.status_code == 200
    assert response.json()["documents"][0]["content"] == "visible"


@pytest.mark.parametrize("route", ["search", "advanced", "simple", "ablate"])
def test_downstream_http_error_hides_private_detail(
    search_app: FastAPI, route: str
) -> None:
    search_app.dependency_overrides[_search_guard()] = lambda: None
    search_app.state.pipeline.side_effect = HTTPException(502, {"response": _DETAIL})
    with TestClient(search_app) as client:
        if route in {"search", "ablate"}:
            response = client.post(
                f"{_BASE}/{route}", json={"query": _QUERY, "debug_mode": True, "enable_generation": False}
            )
        else:
            response = client.get(f"{_BASE}/{route}", params={"query": _QUERY, "with_answer": False})
    assert response.status_code == 502
    assert _DETAIL not in response.text


def test_public_search_response_sanitizes_metadata_errors_without_top_level_errors(
    search_app: FastAPI,
) -> None:
    """Nested error strings in metadata must be sanitized even when result.errors is empty."""
    search_app.dependency_overrides[_search_guard()] = lambda: None
    search_app.state.pipeline.return_value = rag.UnifiedSearchResult(
        query=_QUERY,
        documents=[],
        errors=[],
        metadata={
            "query_rewrite_loop": {
                "rewrite_attempts": [{"attempt": 1, "error": _DETAIL}],
            },
            "retrieval_metrics": {"error": _DETAIL},
        },
        security_report={"error": _DETAIL},
    )
    with TestClient(search_app) as client:
        response = client.post(
            f"{_BASE}/search",
            json={"query": _QUERY, "enable_generation": False},
        )
    assert response.status_code == 200
    assert _DETAIL not in response.text
    body = response.json()
    assert body["retrieval_metrics"]["error"] != _DETAIL
    assert body["security_report"]["error"] != _DETAIL


@pytest.mark.asyncio
async def test_finalize_run_debug_mode_omits_raw_timings_and_errors() -> None:
    """finalize_run must log only bounded counts when debug_mode=True, never raw timings or errors."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.post_processing import finalize_run
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.prepare import init_run, prepare_request
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState

    cfg = RagRunConfig.from_kwargs(query=_QUERY, sources=["media_db"], debug_mode=True)
    state = PipelineState(cfg)
    prepare_request(cfg, state)
    init_run(cfg, state)
    state.result.timings = {_DETAIL: 0.42}
    state.result.errors = [f"Provider exception: {_DETAIL}"]

    records: list[str] = []
    sink = logger.add(records.append, level="DEBUG", format="{level} {message} {extra}")
    try:
        await finalize_run(cfg, state)
    finally:
        logger.remove(sink)

    joined = "".join(records)
    assert _QUERY not in joined
    assert _DETAIL not in joined
    assert f"Timing entries: {len(state.result.timings)}" in joined
    assert "Error count: 1" in joined
