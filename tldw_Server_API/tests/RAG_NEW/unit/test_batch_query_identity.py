"""Batch answer identity, checkpoint index ownership and cancellation."""

import asyncio
from typing import Any

import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGResponse
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _answer(query: str) -> UnifiedRAGResponse:
    """Include optional fields that a reduced result would lose."""
    return UnifiedRAGResponse(
        query=query,
        documents=[{"evidence": [query]}],
        generated_answer=f"Answer for {query}",
        academic_citations=[f"citation for {query}"],
        chunk_citations=[{"chunk": query}],
        claims=[{"text": query}],
        verification_report={"claims": [query]},
        suggestions=[query],
    )


@pytest.fixture
def dispatch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Exercise the real batch and per-query config conversion without external providers."""
    submitted: list[str] = []

    async def run(config: up.RagRunConfig) -> UnifiedRAGResponse:
        query = config.request.query
        submitted.append(query)
        return _answer(query)

    monkeypatch.setattr(up, "run_rag_pipeline", run)
    monkeypatch.setattr(up, "_shared_is_test_mode", lambda: False)
    monkeypatch.delenv("RAG_BATCH_DISABLE_CLUSTERING", raising=False)
    monkeypatch.setenv("RAG_BATCH_NEAR_DUP_THRESHOLD", "0.9")
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: {})
    return submitted


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize(
    "vectors",
    [
        [[1.0], [1.0], [1.0], [1.0]],
        [],
        [[1.0]],
        [[1.0]] * 5,
        [[1.0], [1.0], [-1.0], [float("nan")]],
        [[1.0], [1.0], [-1.0], [0.0]],
        [[1.0], [1.0], [-1.0], [0.0, 1.0]],
    ],
    ids=["similar", "empty", "short", "extra", "nonfinite", "zero", "dimension-mismatch"],
)
async def test_batch_preserves_each_request(
    dispatch: list[str], monkeypatch: pytest.MonkeyPatch, vectors: list[list[float]], checkpoint: bool
) -> None:
    async def embeddings(*args: Any, **kwargs: Any) -> list[list[float]]:
        return vectors

    monkeypatch.setattr(up, "_embed_texts_via_runtime", embeddings)
    queries = ["C", "C++", "C#", "c", "C++"]
    indices = [5, 3, 6, 1, 7]
    events = []

    async def record(index: int, query: str, result: UnifiedRAGResponse, error: Exception | None) -> None:
        events.append((index, query, result, error))

    results = await up.unified_batch_pipeline(
        queries, max_concurrent=1, query_indices=indices, on_query_done=record if checkpoint else None
    )

    assert dispatch == queries[:4]
    assert results == [_answer(query) for query in queries]
    if checkpoint:
        assert sorted(events) == sorted(
            (index, query, _answer(query), None) for index, query in zip(indices, queries, strict=True)
        )
    results[4].documents[0]["evidence"].append("only duplicate")
    assert results[1] == _answer("C++")


async def test_batch_round_robins_topics_without_reusing_answers(
    dispatch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def embeddings(*args: Any, **kwargs: Any) -> list[list[float]]:
        return [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]

    monkeypatch.setattr(up, "_embed_texts_via_runtime", embeddings)
    queries = ["air travel", "air travel ban", "plants"]
    results = await up.unified_batch_pipeline(queries, max_concurrent=1)
    assert dispatch == ["air travel", "plants", "air travel ban"]
    assert results == [_answer(query) for query in queries]


async def test_batch_skips_embedding_when_all_queries_fit(dispatch: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    async def embeddings(*args: Any, **kwargs: Any) -> list[list[float]]:
        pytest.fail("no scheduling decision requires embeddings")

    monkeypatch.setattr(up, "_embed_texts_via_runtime", embeddings)
    results = await up.unified_batch_pipeline(["A", "B", "A"], max_concurrent=2)
    assert dispatch == ["A", "B"]
    assert results == [_answer("A"), _answer("B"), _answer("A")]


@pytest.mark.parametrize("cancel_child", [False, True])
async def test_checkpoint_cancellation_leaves_unfinished_indices_resumable(
    monkeypatch: pytest.MonkeyPatch, cancel_child: bool
) -> None:
    """A child cancellation must abort and drain the batch, like parent cancellation."""
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    entered = asyncio.Event()
    completed = asyncio.Event()
    stopped = []
    recorded = []

    async def run(config: up.RagRunConfig) -> UnifiedRAGResponse:
        query = config.request.query
        if query == "finished":
            return _answer(query)
        try:
            if query == "interrupted" and cancel_child:
                await entered.wait()
                await completed.wait()
                raise asyncio.CancelledError
            if query == "waiting":
                entered.set()
            await asyncio.Future()
        finally:
            stopped.append(query)

    def record(index: int, *_args: Any) -> None:
        recorded.append(index)
        completed.set()

    monkeypatch.setattr(up, "run_rag_pipeline", run)
    task = asyncio.create_task(
        up.unified_batch_pipeline(
            ["finished", "interrupted", "waiting"], query_indices=[2, 8, 11], on_query_done=record
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await asyncio.wait_for(completed.wait(), timeout=2)
        if not cancel_child:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert recorded == [2]
    assert sorted(stopped) == ["interrupted", "waiting"]


async def test_ordinary_error_completes_only_its_matching_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    events = []
    error = ValueError("ordinary lookup failure")

    async def run(config: up.RagRunConfig) -> UnifiedRAGResponse:
        if config.request.query == "invalid":
            raise error
        return _answer(config.request.query)

    monkeypatch.setattr(up, "run_rag_pipeline", run)
    results = await up.unified_batch_pipeline(
        ["invalid", "valid", "invalid"],
        query_indices=[3, 7, 8],
        on_query_done=lambda *event: events.append(event),
    )
    assert sorted(events) == [
        (3, "invalid", None, error),
        (7, "valid", _answer("valid"), None),
        (8, "invalid", None, error),
    ]
    assert [result.errors for result in results] == [[str(error)], [], [str(error)]]


async def test_scheduling_timeout_finishes_embedding_before_fallback(
    dispatch: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = asyncio.Event()

    async def embeddings(*args: Any, **kwargs: Any) -> list[list[float]]:
        try:
            await asyncio.Future()
        finally:
            completed.set()

    monkeypatch.setattr(up, "_embed_texts_via_runtime", embeddings)
    queries = ["A", "B", "C"]
    results = await asyncio.wait_for(
        up.unified_batch_pipeline(queries, max_concurrent=1, timeout_seconds=0.05), timeout=3
    )
    assert completed.is_set()
    assert dispatch == queries
    assert results == [_answer(query) for query in queries]
