"""Regression tests for ranked, scoped pages from the MCP search_media tool."""

from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _module(
    monkeypatch: pytest.MonkeyPatch, keywords: list[int], vectors: list[int] | None, *, ceiling: int = 4
) -> MediaModule:
    """Supply ordered, paginated source results without a database or embedding service."""
    module = MediaModule(ModuleConfig(name="media", settings={"hybrid_fetch_ceiling": ceiling}))
    module._media_cache = {}
    module._cache_ttl = 300

    def search_media_db(
        *, media_ids_filter: list[int] | None, page: int, results_per_page: int, **kwargs: Any
    ) -> tuple[list[dict[str, Any]], int]:
        ids = [mid for mid in keywords if media_ids_filter is None or mid in media_ids_filter]
        start = (page - 1) * results_per_page
        return [
            {"id": mid, "title": f"media {mid}", "relevance_score": -10}
            for mid in ids[start : start + results_per_page]
        ], len(ids)

    config = SimpleNamespace(max_results=20)

    async def retrieve_vector(
        query: str, *, allowed_media_ids: list[int] | None, allow_fts_fallback: bool = True, **kwargs: Any
    ) -> list[SimpleNamespace]:
        ids = vectors
        if ids is None:
            ids = keywords if allow_fts_fallback else []
        ids = [mid for mid in ids if allowed_media_ids is None or mid in allowed_media_ids]
        size = kwargs.get("query_max_results", config.max_results)
        return [
            SimpleNamespace(id=str(mid), metadata={"title": "chunk"}, content="excerpt", score=0.9 / (rank + 1))
            for rank, mid in enumerate(ids[:size])
        ]

    module.db = SimpleNamespace(search_media_db=search_media_db)
    retriever = SimpleNamespace(config=config, _retrieve_vector=retrieve_vector)
    monkeypatch.setattr(module, "_get_semantic_retriever", lambda db, context: retriever)
    return module


async def test_disjoint_results_interleave_with_keyword_first_on_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [20, 41, 80], [40, 19, 81], ceiling=2)
    args = {"query": "needle", "search_type": "hybrid", "limit": 2}
    first = await module.execute_tool("search_media", args)
    second = await module.execute_tool("search_media", {**args, "offset": 2})
    assert [(row["id"], row["score_type"]) for row in first["results"]] == [(20, "fts"), (40, "semantic")]
    assert [row["id"] for row in second["results"]] == [41, 19]
    assert first["total"] == second["total"] == 4


async def test_late_overlap_is_promoted_before_pagination_with_both_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [10, 6, 4, 7], [4, 12, 4, 10])
    args = {"query": "needle", "search_type": "hybrid"}
    first = await module.execute_tool("search_media", {**args, "limit": 1})
    rest = await module.execute_tool("search_media", {**args, "offset": 1})
    assert first["results"] == [
        {"id": 4, "title": "media 4", "relevance_score": -10, "semantic_score": 0.9, "score_type": "hybrid"}
    ]
    assert [row["id"] for row in rest["results"]] == [10, 6, 12, 7]
    assert first["total"] == rest["total"] == 5


async def test_repeated_vector_chunks_do_not_count_as_multiple_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [9], [8, 8])
    page = await module.execute_tool("search_media", {"query": "needle", "search_type": "hybrid"})
    assert [row["id"] for row in page["results"]] == [9, 8]
    assert page["results"][1]["score_type"] == "semantic"
    assert page["results"][1]["semantic_score"] == 0.9


@pytest.mark.parametrize(
    ("mode", "expected"), [("hybrid", [20, 40, 41, 19]), ("keyword", [20, 41]), ("semantic", [40, 19])]
)
async def test_sources_respect_intersection_of_persona_and_request(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: list[int]
) -> None:
    module = _module(monkeypatch, [91, 20, 41, 92], [92, 40, 19, 91])
    context = SimpleNamespace(
        user_id="7", metadata={"persona_scope": {"explicit_ids": {"media_id": [92, 20, 41, 40, 19]}}}
    )
    args = {"query": "needle", "search_type": mode, "media_ids_filter": [91, 20, 41, 40, 19]}
    page = await module.execute_tool("search_media", args, context=context)
    assert [row["id"] for row in page["results"]] == expected
    assert page["total"] == len(expected)


async def test_unavailable_vectors_do_not_turn_fts_fallback_into_a_second_vote(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [2], None)
    page = await module.execute_tool("search_media", {"query": "needle", "search_type": "hybrid"})
    assert page["results"] == [{"id": 2, "title": "media 2", "relevance_score": -10, "score_type": "fts"}]


async def test_empty_keyword_head_keeps_vector_request_to_page_end(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [], [1, 2, 3, 4, 5, 6], ceiling=6)
    page = await module.execute_tool(
        "search_media", {"query": "needle", "search_type": "hybrid", "offset": 3, "limit": 2}
    )
    assert [row["id"] for row in page["results"]] == [4, 5]
    assert page["total"] == 5


async def test_duplicate_vector_chunks_do_not_leave_a_hole_in_the_next_page(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module(monkeypatch, [], [8, 8, 2])
    page = await module.execute_tool(
        "search_media", {"query": "needle", "search_type": "hybrid", "offset": 1, "limit": 1}
    )
    assert [row["id"] for row in page["results"]] == [2]
    assert page["total"] == 2


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(
    keywords=st.lists(st.integers(1, 12), min_size=1, max_size=8, unique=True),
    vectors=st.lists(st.integers(1, 12), max_size=8),
    page_size=st.integers(1, 5),
)
async def test_pages_partition_the_distinct_candidate_union(
    keywords: list[int], vectors: list[int], page_size: int
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        module = _module(patch, keywords, vectors, ceiling=8)
        args = {"query": "needle", "search_type": "hybrid"}
        full = await module.execute_tool("search_media", {**args, "limit": 16})
        expected = set(keywords) | set(vectors)
        assert full["total"] == len(full["results"]) == len(expected)
        assert {row["id"] for row in full["results"]} == expected
        pages = []
        for offset in range(0, len(expected), page_size):
            page = await module.execute_tool("search_media", {**args, "limit": page_size, "offset": offset})
            pages.extend(page["results"])
        assert pages == full["results"]
