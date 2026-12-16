"""Reranking clients choose scoring controls and server-approved models."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import llamacpp
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar


@pytest.fixture(params=["single_user", "multi_user"])
def runtime(request, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", request.param)
    monkeypatch.setenv("RAG_LLAMA_RERANKER_BIN", "/approved/embedding")
    monkeypatch.setenv("RAG_LLAMA_RERANKER_MODEL", "/approved/model.gguf")
    monkeypatch.setenv("RAG_TRANSFORMERS_RERANKER_MODEL", "approved/transformers")
    monkeypatch.setenv("RAG_FLASHRANK_MODEL_NAME", "approved-flash")
    reset_settings()
    factory = Mock(return_value=SimpleNamespace(rerank=lambda query, docs: []))
    monkeypatch.setattr(ar, "create_reranker", factory)
    app = FastAPI()
    app.include_router(llamacpp.router, prefix="/api/v1")
    app.include_router(llamacpp.public_router)
    app.dependency_overrides[llamacpp.get_request_user] = lambda: SimpleNamespace(id=7, role="user")
    app.dependency_overrides[llamacpp.check_rate_limit] = lambda: None
    try:
        with TestClient(app) as client:
            yield client, factory
    finally:
        reset_settings()


@pytest.mark.parametrize("alias", ["rerank", "reranking"])
@pytest.mark.parametrize("public", [False, True])
def test_reranking_rejects_unapproved_runtime_before_loading(runtime, public, alias):
    client, factory = runtime
    path = ("/v1/" if public else "/api/v1/llamacpp/") + alias
    docs = {"documents": ["x"]} if public else {"passages": [{"text": "x"}]}
    for field, value in [
        ("binary", "unconfigured"),
        ("model", "unconfigured.gguf"),
        ("model", "other/model"),
        ("model", "other"),
    ]:
        response = client.post(path, json={"query": "rank", **docs, field: value})
        assert response.status_code == 400
        assert value not in response.text
        factory.assert_not_called()


@pytest.mark.parametrize("alias", ["rerank", "reranking"])
def test_operator_models_and_scoring_controls(runtime, alias):
    client, factory = runtime
    res = client.post("/api/v1/llamacpp/" + alias, json={"query": "q", "passages": [{"text": "doc"}], "ngl": 4})
    assert res.status_code == 200
    cfg = factory.call_args.args[1]
    assert (cfg.model_name, cfg.llama_binary, cfg.llama_ngl) == ("/approved/model.gguf", "/approved/embedding", 4)
    for model, strategy, expected in [
        (None, ar.RerankingStrategy.FLASHRANK, "approved-flash"),
        ("llamacpp", ar.RerankingStrategy.LLAMA_CPP, "/approved/model.gguf"),
        ("transformers", ar.RerankingStrategy.CROSS_ENCODER, "approved/transformers"),
        ("approved/transformers", ar.RerankingStrategy.CROSS_ENCODER, "approved/transformers"),
    ]:
        response = client.post(
            "/v1/" + alias, json={"query": "q", "documents": ["first", "second"], "top_n": 1, "model": model}
        )
        assert response.status_code == 200
        actual, cfg = factory.call_args.args
        assert (actual, cfg.model_name, cfg.top_k) == (strategy, expected, 1)


def test_explicit_backend_must_match_the_approved_id(runtime):
    client, factory = runtime
    for backend in ["transformers", "flashrank", "unsupported"]:
        result = client.post(
            "/v1/rerank", json={"backend": backend, "model": "llamacpp", "query": "q", "documents": ["d"]}
        )
        assert result.status_code == 400
        factory.assert_not_called()


def test_rag_configuration_supplies_the_approved_locations(runtime, monkeypatch):
    from tldw_Server_API.app.core import config

    client, factory = runtime
    settings = {"RAG_LLAMA_RERANKER_MODEL": "/config/rank.gguf", "RAG_LLAMA_RERANKER_BIN": "/config/embedding"}
    for name in settings:
        monkeypatch.delenv(name)
    monkeypatch.setattr(config, "load_and_log_configs", lambda: settings)
    response = client.post("/v1/rerank", json={"backend": "llamacpp", "query": "q", "documents": ["doc"]})
    assert response.status_code == 200
    cfg = factory.call_args.args[1]
    assert (cfg.model_name, cfg.llama_binary) == ("/config/rank.gguf", "/config/embedding")


def test_approved_model_fallback_keeps_loader_diagnostics_bounded(monkeypatch):
    import sys

    logs = Mock()
    monkeypatch.setattr(ar, "logger", logs)
    first = Mock(side_effect=RuntimeError("private loader detail"))
    second = Mock()
    fake = SimpleNamespace(AutoTokenizer=Mock(), AutoModelForSequenceClassification=second)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=first))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    name = "/configured/test-model"
    try:
        loaded = ar._load_cross_encoder_model(name, "auto", None, True, False)
        assert loaded.value[2] is second.from_pretrained.return_value
        assert first.call_args.args == second.from_pretrained.call_args.args == (name,)
        assert "RuntimeError" in str(logs.mock_calls)
        assert "private loader detail" not in str(logs.mock_calls)
        assert name not in str(logs.mock_calls)
    finally:
        ar._load_cross_encoder_model.cache_clear()
