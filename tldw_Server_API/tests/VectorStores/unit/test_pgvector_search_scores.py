"""Exercise pgvector score conversion without requiring a database service."""

import json
import math

import pytest

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _adapter(metric: str) -> PGVectorAdapter:
    return PGVectorAdapter(VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR, connection_params={}, embedding_dim=2,
        distance_metric=metric, user_id="scores",
    ))


@pytest.fixture(params=["dot_product", "ip"])
def inner_product(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> PGVectorAdapter:
    """Supply pgvector's ascending negative dot products to search and multi_search."""
    adapter = _adapter(request.param)
    first = {"opposite": [-1.0, 0.0], "strong": [3.0, 1.0]}
    second = {"orthogonal": [0.0, 1.0], "medium": [2.0, 1.0]}
    tables = {
        adapter._sanitize_collection("equal"): {"unit": [1.0, 0.0]},
        adapter._sanitize_collection("part_a"): first,
        adapter._sanitize_collection("part_b"): second,
        adapter._sanitize_collection("combined"): {**first, **second},
    }

    async def query(sql: str, params: tuple) -> list[tuple]:
        if "FROM pg_catalog.pg_tables" in sql:
            assert "schemaname = current_schema()" in sql
            assert params == (f"{adapter._prefix}%",)
            return [(name,) for name in tables]
        assert "embedding <#>" in sql and "ORDER BY distance ASC" in sql
        vectors = tables[sql.split(" FROM ")[1].split()[0]]
        query_vector = json.loads(params[0])
        rows = []
        for key, vector in vectors.items():
            distance = -sum(x * y for x, y in zip(query_vector, vector, strict=True))
            rows.append((key, key, {}, distance))
        return sorted(rows, key=lambda row: row[3])[:params[-1]]

    monkeypatch.setattr(adapter, "_query", query)
    return adapter


async def test_equal_unit_vectors_have_finite_inner_product(inner_product: PGVectorAdapter):
    hit, = await inner_product.search("equal", [1.0, 0.0])
    assert (hit.score, hit.distance) == (1.0, -1.0)


async def test_inner_product_keeps_signed_scores_and_raw_distances(inner_product: PGVectorAdapter):
    hits = await inner_product.search("combined", [1.0, 0.0])
    assert all(math.isfinite(hit.score) and math.isfinite(hit.distance) for hit in hits)
    assert [(hit.id, hit.score, hit.distance) for hit in hits] == [
        ("strong", 3.0, -3.0),
        ("medium", 2.0, -2.0),
        ("orthogonal", 0.0, 0.0),
        ("opposite", -1.0, 1.0),
    ]


async def test_inner_product_multi_search_agrees_with_combined_top_k(inner_product: PGVectorAdapter):
    single = await inner_product.search("combined", [1.0, 0.0], k=2)
    merged = await inner_product.multi_search(["part_*"], [1.0, 0.0], k=2)
    assert [hit.id for hit in single] == ["strong", "medium"]
    assert merged == single


@pytest.mark.parametrize(("metric", "op"), [("cosine", "<=>"), ("euclidean", "<->")])
async def test_nonnegative_distances_keep_reciprocal_scores(monkeypatch: pytest.MonkeyPatch, metric: str, op: str):
    adapter = _adapter(metric)

    async def query(sql: str, params: tuple) -> list[tuple]:
        assert f"embedding {op}" in sql
        return [("near", "", {}, 0.0), ("far", "", {}, 1.5)]

    monkeypatch.setattr(adapter, "_query", query)
    hits = await adapter.search("vectors", [1.0, 0.0])
    assert [(hit.score, hit.distance) for hit in hits] == [(1.0, 0.0), (0.4, 1.5)]
