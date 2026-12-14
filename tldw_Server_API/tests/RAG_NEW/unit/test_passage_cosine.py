"""Passage scoring and span selection with and without the optional NumPy import."""

import sys

import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.RAG.rag_service import advanced_retrieval as retrieval
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = pytest.mark.unit


@pytest.fixture(params=["installed", "unavailable"])
def numpy_mode(request, monkeypatch):
    if request.param == "unavailable":
        monkeypatch.setitem(sys.modules, "numpy", None)
    else:
        pytest.importorskip("numpy")


@pytest.mark.parametrize(
    ("query", "span", "expected"),
    [
        ([3, 4], [6, 8], 1.0),
        ([3, 4], [-6, -8], -1.0),
        ([3, 4], [1, 0], 0.6),
        ([1, 0], [0, 1], 0.0),
        ([0, 0], [1, 0], 0.0),
        ([1, 0], [0, 0], 0.0),
        ([], [], 0.0),
        ([1e250, 0], [-1e250, 0], -1.0),
        ([1e-250, 0], [1e-250, 0], 1.0),
        ([1.5e308, 1.5e308], [1, 0], 2**-0.5),
        ([0, -1], [5e-324, 5e-324], -(2**-0.5)),
        ([float("nan"), 0], [1, 0], 0.0),
        ([1, 0], [float("inf"), 0], 0.0),
        ([1, 0], [1, 0, 0], 0.0),
        ([1, 0, 0], [1, 0], 0.0),
    ],
)
def test_passage_similarity(numpy_mode, query, span, expected):
    assert retrieval._cosine(query, span) == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("flatten", [False, True])
async def test_passage_order_and_offsets(numpy_mode, monkeypatch, flatten):
    vectors = {"query": [1, 0], "east": [2, 0], "west": [-1, 0], "down": [0, -1], "up!!": [0, 1]}

    async def embed(texts, config, **kwargs):
        return [vectors[text] for text in texts]

    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: {})
    monkeypatch.setattr(retrieval, "_embed_texts_via_runtime", embed)
    docs = [
        Document(id="a", content="westup!!", metadata={"tag": "a"}, score=0.8),
        Document(id="b", content="downeast", metadata={"tag": "b"}, score=0.2),
    ]
    config = retrieval.MultiVectorConfig(span_chars=4, stride=4, batch_size=3, flatten_to_spans=flatten)
    ranked = await retrieval.apply_multi_vector_passages("query", docs, config)
    assert [doc.metadata["tag"] for doc in ranked] == ["b", "a"]
    assert [doc.metadata["mv_best_span"] for doc in ranked] == [
        {"start": 4, "end": 8, "text": "east", "score": 1.0},
        {"start": 4, "end": 8, "text": "up!!", "score": 0.0},
    ]
    if flatten:
        assert [(doc.id, doc.content, doc.metadata["parent_score"]) for doc in ranked] == [
            ("b#span:4:8", "east", 0.2),
            ("a#span:4:8", "up!!", 0.8),
        ]
    else:
        assert [(doc.id, doc.score) for doc in ranked] == [("b", 0.2), ("a", 0.8)]
