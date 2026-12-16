import builtins
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.tests.LLamaCpp.llamacpp_test_app import llamacpp_test_client


@pytest.fixture(autouse=True)
def approved_rerankers(monkeypatch):
    monkeypatch.setenv("RAG_LLAMA_RERANKER_MODEL", "/models/Qwen3-Embedding-0.6B_f16.gguf")
    monkeypatch.setenv("RAG_TRANSFORMERS_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    headers = {"X-API-KEY": settings.SINGLE_USER_API_KEY}
    with llamacpp_test_client(headers=headers) as c:
        yield c


class DummyReranker:
    async def rerank(self, query, documents, original_scores=None):
        # Return decreasing scores to test ordering and top limits
        out = []
        for i, d in enumerate(documents):
            score = 1.0 - (i * 0.1)
            out.append(type("_SD", (), {"document": d, "rerank_score": score}))
        return out


class ExplodingReranker:
    async def rerank(self, query, documents, original_scores=None):
        raise RuntimeError("reranker backend exploded")


@patch("tldw_Server_API.app.core.RAG.rag_service.advanced_reranking.create_reranker", autospec=True)
def test_public_reranking_basic(mock_factory, client: TestClient):
    mock_factory.return_value = DummyReranker()

    payload = {
        "model": "/models/Qwen3-Embedding-0.6B_f16.gguf",
        "query": "What is panda?",
        "top_n": 2,
        "documents": ["hi", "it is a bear", "The giant panda (Ailuropoda melanoleuca) ..."],
    }
    resp = client.post("/v1/reranking", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "results" in data
    assert len(data["results"]) == 2
    assert [(row["id"], row["index"], row["text"]) for row in data["results"]] == [  # nosec B101
        (str(i), i, text) for i, text in enumerate(payload["documents"][:2])
    ]
    # Should be in decreasing order of score
    scores = [r["score"] for r in data["results"]]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


@patch("tldw_Server_API.app.core.RAG.rag_service.advanced_reranking.create_reranker", autospec=True)
def test_llamacpp_reranking_passages(mock_factory, client: TestClient):
    mock_factory.return_value = DummyReranker()

    payload = {
        "query": "What do llamas eat?",
        "top_k": 2,
        "passages": [
            {"id": "a", "text": "Llamas eat bananas"},
            {"id": "b", "text": "Llamas in pyjamas"},
            {"id": "c", "text": "A bowl of fruit salad"},
        ],
        "model": "/models/Qwen3-Embedding-0.6B_f16.gguf",
    }
    resp = client.post("/api/v1/llamacpp/reranking", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "results" in data
    assert len(data["results"]) == 2
    # The first result should be highest score
    assert data["results"][0]["score"] >= data["results"][1]["score"]


@pytest.mark.parametrize("alias", ["rerank", "reranking"])
@pytest.mark.parametrize(
    "display_ids",
    [["shared", "shared", None], ["2", "only", None], ["a", "b", "c"], [None, None, None]],
    ids=["duplicate", "numeric-collision", "unique", "omitted"],
)
def test_reranked_passage_indices_identify_the_original_input(client, monkeypatch, alias, display_ids):
    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

    def rerank(_query, documents):
        return [
            SimpleNamespace(document=replace(documents[i]), rerank_score=score)
            for i, score in [(2, 0.9), (0, 0.6), (1, 0.3)]
        ]

    monkeypatch.setattr(advanced_reranking, "create_reranker", lambda *args: SimpleNamespace(rerank=rerank))
    passages = []
    for index, display_id in enumerate(display_ids):
        passage = {"text": f"passage {index}"}
        if display_id is not None:
            passage["id"] = display_id
        passages.append(passage)
    response = client.post(f"/api/v1/llamacpp/{alias}", json={"query": "rank", "passages": passages, "top_k": 2})
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["results"] == [  # nosec B101
        {"id": display_ids[2] or "2", "index": 2, "text": "passage 2", "score": 0.9},
        {"id": display_ids[0] or "0", "index": 0, "text": "passage 0", "score": 0.6},
    ]


@pytest.mark.parametrize("public", [False, True])
@pytest.mark.parametrize("unknown_id", ["unrelated", "-1", "3"])
def test_rerank_rejects_an_unknown_backend_document(client, monkeypatch, public, unknown_id):
    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

    def rerank(_query, documents):
        return [SimpleNamespace(document=replace(documents[0], id=unknown_id), rerank_score=1.0)]

    monkeypatch.setattr(advanced_reranking, "create_reranker", lambda *args: SimpleNamespace(rerank=rerank))
    if public:
        path, body = "/v1/rerank", {"documents": ["original"]}
    else:
        path, body = "/api/v1/llamacpp/rerank", {"passages": [{"text": "original"}]}
    response = client.post(path, json={"query": "rank", **body})
    assert response.status_code == 500  # nosec B101
    assert response.json()["detail"] == ("Failed to rerank documents" if public else "Failed to rerank passages")  # nosec B101


def test_llamacpp_reranking_sanitizes_module_import_failure(client: TestClient, monkeypatch):
    original_import = builtins.__import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {
            "tldw_Server_API.app.core.RAG.rag_service.advanced_reranking",
            "tldw_Server_API.app.core.RAG.rag_service.types",
        }:
            raise ImportError("reranking modules exploded")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    payload = {
        "query": "What do llamas eat?",
        "top_k": 2,
        "passages": [{"id": "a", "text": "Llamas eat grass"}],
        "model": "/models/Qwen3-Embedding-0.6B_f16.gguf",
    }
    response = client.post("/api/v1/llamacpp/reranking", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to initialize reranking"


@patch("tldw_Server_API.app.core.RAG.rag_service.advanced_reranking.create_reranker", autospec=True)
def test_llamacpp_reranking_sanitizes_backend_failure(mock_factory, client: TestClient):
    mock_factory.return_value = ExplodingReranker()

    payload = {
        "query": "What do llamas eat?",
        "top_k": 2,
        "passages": [{"id": "a", "text": "Llamas eat grass"}],
        "model": "/models/Qwen3-Embedding-0.6B_f16.gguf",
    }
    response = client.post("/api/v1/llamacpp/reranking", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to rerank passages"


def test_public_reranking_sanitizes_backend_failure(client: TestClient, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import llamacpp as mod

    async def _fake_run_public_rerank(**_kwargs):
        raise RuntimeError("public reranker backend exploded")

    monkeypatch.setattr(mod, "_run_public_rerank", _fake_run_public_rerank)

    payload = {
        "model": "/models/Qwen3-Embedding-0.6B_f16.gguf",
        "query": "What is panda?",
        "top_n": 2,
        "documents": ["hi", "it is a bear"],
    }
    response = client.post("/v1/reranking", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to rerank documents"
