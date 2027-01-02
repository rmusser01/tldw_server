"""Reranked results spend their slots on different text when keyword and vector chunks overlap."""

import random
import tracemalloc
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import FlashRankReranker, RerankingConfig
from tldw_Server_API.app.core.RAG.rag_service.media_context_expansion import ranking_view
from tldw_Server_API.app.core.RAG.rag_service.pipeline.rerank import _repeats_last
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.unit


def passage(name: str, start: int, end: int, media_id: int = 1) -> Document:
    return Document(id=name, content=name, metadata={"media_id": media_id}, source=DataSource.MEDIA_DB, score=0.5,
                    start_char=start, end_char=end)


async def reranked_ids(
    monkeypatch, documents: list[Document], keep: int, *, reverse: bool = False, **options
) -> list[str]:
    """Run the pipeline with a reranker that keeps or reverses the given order, within its own limit."""

    async def retrieve(*args, **kwargs):
        return list(documents)

    def create_reranker(strategy, config, **kwargs):
        async def rerank(query, candidates, *args):
            return [SimpleNamespace(document=doc, rerank_score=1.0) for doc in candidates[:: -1 if reverse else 1][: config.top_k]]

        return SimpleNamespace(rerank=rerank)

    monkeypatch.setattr(up, "MultiDatabaseRetriever", lambda *a, **k: SimpleNamespace(retrieve=retrieve, retrievers={}))
    monkeypatch.setattr(up, "create_reranker", create_reranker)
    result = await up.unified_rag_pipeline(
        query="harbor permit fees", sources=["media_db"], top_k=len(documents), rerank_top_k=keep,
        enable_reranking=True, enable_cache=False, enable_generation=False,
        **{"reranking_strategy": "flashrank", **options},
    )
    return [doc.get("id") if isinstance(doc, dict) else doc.id for doc in result.documents]


@pytest.mark.asyncio
async def test_text_already_returned_does_not_take_a_slot_from_new_text(monkeypatch):
    documents = [passage("section", 0, 1000), passage("repeat", 100, 900), passage("shifted", 850, 1850),
                 passage("other-document", 100, 900, media_id=2)]
    assert await reranked_ids(monkeypatch, documents, 3) == ["section", "shifted", "other-document"]


@pytest.mark.asyncio
async def test_repeats_still_fill_slots_that_nothing_else_needs(monkeypatch):
    documents = [passage("section", 0, 1000), passage("repeat", 100, 900), passage("new", 2000, 2500)]
    assert await reranked_ids(monkeypatch, documents, 3) == ["section", "repeat", "new"]


def test_repeats_are_the_passages_mostly_covered_by_earlier_ones():
    """Compare with counting every character, on many random layouts."""
    generator = random.Random(5)  # nosec B311 - repeatable test data
    for _ in range(300):
        documents = [
            passage(str(name), start, start + generator.randint(1, 60), media_id=generator.randint(1, 2))
            for name in range(12) for start in [generator.randint(0, 120)]
        ]
        keep = generator.randint(0, 3)
        seen, fresh, repeats = {1: set(), 2: set()}, [], []
        for position, doc in enumerate(documents):
            text, covered = set(range(doc.start_char, doc.end_char)), seen[doc.metadata["media_id"]]
            (repeats if position >= keep and len(text & covered) >= 0.8 * len(text) else fresh).append(doc.id)
            covered |= text
        assert [doc.id for doc in _repeats_last(documents, keep)] == fresh + repeats


def test_very_long_passages_are_compared_without_listing_every_character():
    size = 10**6
    documents = [passage("long", 0, size), passage("repeat", 0, size), passage("new", size, size + 5)]
    tracemalloc.start()
    try:
        assert _repeats_last(documents)[-1].id == "repeat"
        assert tracemalloc.get_traced_memory()[1] < size
    finally:
        tracemalloc.stop()


@pytest.mark.asyncio
async def test_passages_without_positions_keep_their_rank(monkeypatch):
    documents = [Document(id=name, content=name, metadata={}, source=DataSource.NOTES, score=0.5) for name in "abc"]
    assert await reranked_ids(monkeypatch, documents, 2) == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["flashrank", "hybrid"])
async def test_reranking_fills_extra_slots_without_dropping_the_best_search_hits(monkeypatch, strategy):
    """The weakest candidates by search rank first here, yet the two best search hits must stay."""
    documents = [passage(name, i * 1000, i * 1000 + 900) for i, name in enumerate("abcdef")]
    ids = await reranked_ids(
        monkeypatch, documents, 3, reverse=True, rerank_keep_top=2, reranking_strategy=strategy
    )
    assert sorted(ids) == ["a", "b", "f"]
    assert ids[0] == "f"


@pytest.mark.asyncio
async def test_kept_search_hits_stay_even_when_they_repeat_each_other(monkeypatch):
    documents = [passage("section", 0, 1000), passage("repeat", 100, 900), passage("new", 2000, 2500),
                 passage("another", 3000, 3500)]
    assert await reranked_ids(monkeypatch, documents, 3, rerank_keep_top=2) == ["section", "repeat", "new"]


def test_local_reranker_reads_a_whole_chunk():
    """The deciding sentence of a 1,500-character chunk may come last."""
    seen = []
    reranker = FlashRankReranker.__new__(FlashRankReranker)
    reranker.config = RerankingConfig(top_k=1)
    reranker._ranker = SimpleNamespace(
        rerank=lambda request: seen.extend(request.passages) or [{"id": 0, "score": 0.9}]
    )
    chunk = "Harbor history. " * 90 + "The late renewal fee is $40."
    reranker._score("late renewal fee", [Document(id="chunk", content=chunk, metadata={}, source=DataSource.MEDIA_DB)])
    assert seen[0]["text"].endswith("The late renewal fee is $40.")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ranked", "failed", "redacted"])
async def test_ranking_scores_the_original_hit_and_returns_the_finished_passage(monkeypatch, outcome):
    """Text added to finish a cut sentence must not change which passages win a slot."""
    full = "Permits last a year unless the board extends them."
    cut = "Permits last a year "
    content = "Permits last a year unless [REDACTED] extends them." if outcome == "redacted" else full
    finished = Document(
        id="finished", content=content, source=DataSource.MEDIA_DB, score=0.5, start_char=100, end_char=150,
        metadata={"media_id": 1, "ranked_start_char": 100, "ranked_end_char": 120},
    )
    seen = []

    async def retrieve(*args, **kwargs):
        return [passage("other", 2000, 2500), finished]

    async def rerank(query, candidates, *args):
        seen.extend((doc.id, doc.content, doc.end_char) for doc in candidates)
        if outcome == "failed":
            raise RuntimeError("no reranker")
        return [SimpleNamespace(document=doc, rerank_score=1.0) for doc in reversed(candidates)]

    monkeypatch.setattr(up, "MultiDatabaseRetriever", lambda *a, **k: SimpleNamespace(retrieve=retrieve, retrievers={}))
    monkeypatch.setattr(up, "create_reranker", lambda *a, **k: SimpleNamespace(rerank=rerank))
    result = await up.unified_rag_pipeline(
        query="harbor permit length", sources=["media_db"], top_k=2, rerank_top_k=2, enable_reranking=True,
        enable_cache=False, enable_generation=False, reranking_strategy="flashrank", debug_mode=True,
        include_rerank_debug_documents=True,
    )
    if outcome != "failed":
        snapshot = {row["id"]: row for row in result.metadata["reranked_documents"]}
        assert snapshot["finished"]["content"] == content
    expected = (content, 150) if outcome == "redacted" else (cut, 120)
    assert ("finished", *expected) in seen
    returned = {doc["id"]: doc["content"] for doc in (d if isinstance(d, dict) else vars(d) for d in result.documents)}
    assert returned["finished"] == content


def test_a_finished_passage_without_its_own_offsets_is_ranked_as_it_stands():
    doc = Document(
        id="finished", content="Permits last a year.", source=DataSource.MEDIA_DB, score=0.5,
        metadata={"ranked_start_char": 100, "ranked_end_char": 110},
    )
    assert ranking_view([doc]) == [doc]
