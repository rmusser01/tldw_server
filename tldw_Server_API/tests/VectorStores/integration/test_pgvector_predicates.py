"""Exercise pgvector metadata SQL against per-test PostgreSQL databases."""

from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

pytestmark = [pytest.mark.pg_integration, pytest.mark.asyncio]

_ROWS = [
    ("z", "film", "closed"), ("b", "film", "open"), ("y", "book", "closed"),
    ("a", "book", "open"), ("c", "music", "open"),
]


@pytest.fixture
def store(pg_temp_db, request):
    """Use real JSONB and index operations even when the vector extension is absent."""
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(
        host=pg_temp_db["host"], port=pg_temp_db["port"], user=pg_temp_db["user"],
        password=pg_temp_db["password"], dbname=pg_temp_db["database"], autocommit=True,
    ) as conn:
        native = getattr(request, "param", None) == "vector"
        if native:
            if not conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
                pytest.skip("pgvector extension unavailable on fixture server")
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute("CREATE TEMP TABLE vs_u42_docs (id text PRIMARY KEY, content text, metadata jsonb, embedding vector(2))")
            conn.execute("CREATE INDEX ON vs_u42_docs USING hnsw (embedding vector_cosine_ops)")
        else:
            conn.execute("CREATE TEMP TABLE vs_u42_docs (id text PRIMARY KEY, content text, metadata jsonb, embedding real[])")
        conn.execute("CREATE INDEX ON vs_u42_docs USING gin (metadata)")
        for key, kind, state in _ROWS:
            data = {"kind": kind, "state": state, "sort-key": "same", "sort_key": "same"}
            vector = "[1.0,2.0]" if native else "{1.0,2.0}"
            conn.execute("INSERT INTO vs_u42_docs VALUES (%s, %s, %s, %s)", (key, key, json.dumps(data), vector))
        adapter = PGVectorAdapter(VectorStoreConfig(VectorStoreType.PGVECTOR, {}, embedding_dim=2, user_id="42"))
        adapter._conn = conn
        yield adapter


def _mixed(reverse):
    pairs = [("state", "open"), ("$or", [{"kind": "film"}, {"kind": "book"}])]
    return dict(reversed(pairs) if reverse else pairs)


async def test_grouping_with_siblings_before_and_after_and_nested_groups(store, monkeypatch):
    query = store._query

    async def query_with_fixed_distances(sql, params=None):
        # Only replace the vector operator. PostgreSQL executes the full search predicate.
        expression = "embedding <=> %s::vector"
        if expression in sql:
            sql = sql.replace(expression, "0.25::float")
            params = params[1:]
        return await query(sql, params)

    monkeypatch.setattr(store, "_query", query_with_fixed_distances)
    expected = {key for key, kind, state in _ROWS if state == "open" and kind in {"film", "book"}}
    for predicate in (_mixed(False), _mixed(True), {"$and": [_mixed(True), {"state": {"$eq": "open"}}]}):
        page = await store.list_vectors_paginated("docs", 10, 0, filter=predicate)
        assert {row["id"] for row in page["items"]} == expected
        assert page["total"] == len(expected)
        hits = await store.search("docs", [1.0, 0.0], filter=predicate)
        assert {hit.id for hit in hits} == expected
    disjunctive = {"$or": [{"state": "closed", "kind": "film"}, {"state": "open", "kind": "music"}]}
    disjunctive_page = await store.list_vectors_paginated("docs", 10, 0, filter=disjunctive)
    assert {row["id"] for row in disjunctive_page["items"]} == {"z", "c"}
    assert await store.delete_by_filter("docs", _mixed(False)) == len(expected)
    remaining = await store.list_vectors_paginated("docs", 10, 0)
    assert {row["id"] for row in remaining["items"]} == {row[0] for row in _ROWS} - expected


async def test_invalid_groups_cannot_turn_into_broader_deletes(store):
    assert await store.delete_by_filter("docs", {}) == 0
    for predicate in (
        {"$or": []}, {"$and": [{}]}, {"kind": {}}, {"$or": [{"kind": "film"}, {}]},
        {"state": "open", "$and": [None]}, {"state": {"$unsupported": "open"}},
        {"score": {"$lte": "NaN"}}, {"score": {"$lt": "Infinity"}},
        {"score": float("nan")}, {"state": None},
    ):
        with pytest.raises(ValueError):
            await store.delete_by_filter("docs", predicate)
    assert await store.delete_by_filter("docs", {"kind": {"$in": []}}) == 0
    assert (await store.list_vectors_paginated("docs", 10, 0))["total"] == len(_ROWS)


async def test_equal_metadata_paginates_stably_with_bound_keys(store, monkeypatch):
    captured = []
    query = store._query

    async def capture(sql, params):
        if "ORDER BY" in sql:
            captured.append((sql, params))
        return await query(sql, params)

    monkeypatch.setattr(store, "_query", capture)
    for listing in (store.list_vectors_paginated, store.list_vectors_with_embeddings_paginated):
        for direction, expected in (("asc", ["a", "b", "c"]), ("desc", ["c", "b", "a"])):
            templates = set()
            for key in ("sort-key", "sort_key"):
                rows = []
                for offset in (0, 2):
                    result = await listing(
                        "docs", 2, offset, filter={"state": "open"},
                        order_by=f"metadata.{key}", order_dir=direction,
                    )
                    sql, params = captured[-1]
                    templates.add(sql)
                    assert key not in sql
                    assert params[-3:] == (key, 2, offset)
                    assert result["total"] == 3
                    rows.extend(item["id"] for item in result["items"])
                assert rows == expected
            assert len(templates) == 1


async def test_compiled_empty_predicate_cannot_issue_delete(store, monkeypatch):
    monkeypatch.setattr(store, "_build_where_from_filter", lambda _: ("", []))
    with pytest.raises(ValueError, match="predicate"):
        await store.delete_by_filter("docs", {"kind": "film"})
    assert (await store.list_vectors_paginated("docs", 10, 0))["total"] == len(_ROWS)


@pytest.mark.parametrize("store", ["vector"], indirect=True)
async def test_indexed_vector_filter_agrees_with_pagination_and_delete(store):
    predicate = _mixed(True)
    hits = await store.search("docs", [1.0, 0.0], filter=predicate)
    page = await store.list_vectors_paginated("docs", 10, 0, filter=predicate)
    assert {hit.id for hit in hits} == {"a", "b"}
    assert {row["id"] for row in page["items"]} == {"a", "b"}
    assert await store.delete_by_filter("docs", predicate) == 2
    assert await store.search("docs", [1.0, 0.0], filter=predicate) == []
