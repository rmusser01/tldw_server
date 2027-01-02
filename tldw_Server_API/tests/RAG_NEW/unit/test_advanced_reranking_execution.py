"""Reranking work bounds, fallback contracts and cancellation on local model workers."""

import asyncio
import sys
import threading
from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar
from tldw_Server_API.app.core.RAG.rag_service.types import Document

pytestmark = pytest.mark.unit


def _documents(*texts: str) -> list[Document]:
    return [Document(id=str(i), content=text, metadata={}, score=i / 10) for i, text in enumerate(texts)]


@settings(max_examples=60, deadline=None)
@example(rows=[("", 1), ("", 1), ("a", 1), ("A", 1)], weight=0.5, k=4)
@given(
    rows=st.lists(st.tuples(st.sampled_from(["", "a", "A b", "b a b", "b c", "c"]), st.integers(0, 3)), max_size=10),
    weight=st.sampled_from([0.0, 0.3, 0.5, 1.0]),
    k=st.integers(1, 12),
)
async def test_mmr_matches_exhaustive_selection(rows: list[tuple[str, int]], weight: float, k: int) -> None:
    docs = _documents(*(text for text, _ in rows))
    scores = [float(score) for _, score in rows]
    engine = ar.DiversityReranker(ar.RerankingConfig(top_k=k, diversity_weight=weight))
    result = await engine.rerank("query", docs, scores)

    def similarity(a: str, b: str) -> float:
        left, right = set(a.lower().split()), set(b.lower().split())
        return len(left & right) / len(left | right) if left or right else 0.0

    remaining = list(range(len(docs)))
    chosen = []
    expected = []
    while remaining and len(chosen) < k:
        candidates = []
        for i in remaining:
            low, high = min(scores), max(scores)
            relevance = (scores[i] - low) / (high - low) if high > low else 0.5
            if chosen:
                maximum = max(similarity(docs[i].content, docs[j].content) for j in chosen)
                candidates.append((i, weight * relevance - (1 - weight) * maximum, relevance, 1 - maximum))
            else:
                candidates.append((i, relevance, relevance, 0.0))
        best, score, rel, diversity = max(candidates, key=lambda row: row[1])
        expected.append((docs[best].id, scores[best], score, rel, diversity))
        remaining.remove(best)
        chosen.append(best)

    assert [  # nosec B101
        (r.document.id, r.original_score, r.rerank_score, r.relevance_score, r.diversity_score) for r in result
    ] == expected


@pytest.mark.parametrize("k", [3, 8])
async def test_mmr_each_pair_is_compared_once(monkeypatch: pytest.MonkeyPatch, k: int) -> None:
    tokenizations = comparisons = 0

    class Text(str):
        def lower(self) -> str:
            nonlocal tokenizations
            tokenizations += 1
            return super().lower()

    class Words(set):
        def __and__(self, other: set[str]) -> set[str]:
            nonlocal comparisons
            comparisons += 1
            return super().__and__(other)

    monkeypatch.setattr(ar, "set", Words, raising=False)
    docs = _documents(*(Text(f"common {i}") for i in range(8)))
    engine = ar.DiversityReranker(ar.RerankingConfig(top_k=k))
    await engine.rerank("query", docs)
    assert tokenizations == len(docs)  # nosec B101
    assert comparisons == sum(len(docs) - i for i in range(1, k))  # nosec B101


@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize("override", [None, [0.6, 0.2, 0.9]])
async def test_flashrank_fallback_preserves_first_k_scores_and_votes(
    monkeypatch: pytest.MonkeyPatch, missing: bool, override: list[float] | None
) -> None:
    def fail(_request: object) -> None:
        raise RuntimeError("inference failed")

    def load(**_kwargs: str) -> SimpleNamespace:
        if missing:
            raise ImportError("optional ranker unavailable")
        return SimpleNamespace(rerank=fail)

    monkeypatch.setitem(sys.modules, "flashrank", SimpleNamespace(Ranker=load, RerankRequest=SimpleNamespace))
    docs = _documents("one", "two", "three")
    engine = ar.FlashRankReranker(ar.RerankingConfig(top_k=2))
    expected = (override or [0.0, 0.1])[:2]
    assert await engine.rerank("query", []) == []  # nosec B101
    result = await engine.rerank("query", docs, override)
    assert [  # nosec B101
        (r.document is docs[i], r.original_score, r.rerank_score, r.relevance_score) for i, r in enumerate(result)
    ] == [(True, s, s, s) for s in expected]
    # A larger hybrid output budget exposes any extra strategy votes.
    hybrid = ar.HybridReranker(ar.RerankingConfig(top_k=3), strategies=[engine])
    combined = await hybrid.rerank("query", docs, override)
    assert [r.document.id for r in combined] == ["0", "1"]  # nosec B101


def _delayed_engine(
    monkeypatch: pytest.MonkeyPatch, runtime: str, record: Callable[[str, int], None]
) -> ar.BaseReranker:
    """Substitute native calls while retaining real model ownership and batching."""
    config = ar.RerankingConfig(model_name="fake", batch_size=2, top_k=2, transformers_local_files_only=True)

    def scores(size: int) -> list[float]:
        record("score", size)
        return [0.2, 0.9, 0.6][:size]

    def encode(batch: list[str]) -> dict[str, int]:
        record("tokenize", len(batch))
        return {"size": len(batch)}

    if runtime == "flashrank":

        def rank(request: SimpleNamespace) -> list[dict]:
            values = scores(len(request.passages))
            return [{"id": i, "score": values[i]} for i in (1, 2, 0)]

        fake = SimpleNamespace(Ranker=lambda **_: SimpleNamespace(rerank=rank), RerankRequest=SimpleNamespace)
        monkeypatch.setitem(sys.modules, "flashrank", fake)
        return ar.FlashRankReranker(config)
    if runtime == "predict":

        def predict(pairs: list, batch_size: int) -> list[float]:
            return scores(len(pairs))

        fake = SimpleNamespace(CrossEncoder=lambda *_args, **_kwargs: SimpleNamespace(predict=predict))
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        return ar.TransformersCrossEncoderReranker(config)
    if runtime == "transformers":

        class Logits:
            def __init__(self, size: int) -> None:
                self.shape = (size, 1)
                self.values = scores(size)

            def tolist(self) -> list[float]:
                return self.values

            def squeeze(self, _dim: int) -> "Logits":
                return self

            def detach(self) -> "Logits":
                return self

            def cpu(self) -> "Logits":
                return self

        def model(size: int) -> SimpleNamespace:
            return SimpleNamespace(logits=Logits(size))

        def tokenize(_queries: list, batch: list, **_kwargs: object) -> dict[str, int]:
            return encode(batch)

        torch = SimpleNamespace(no_grad=nullcontext, sigmoid=lambda logits: logits)
        monkeypatch.setattr(ar._load_cross_encoder_model, "_loader", lambda *_: (None, tokenize, model, torch))
        return ar.TransformersCrossEncoderReranker(config)

    monkeypatch.setattr(ar._load_qwen3_reranker_model, "_loader", lambda *_: (None, None, None))
    monkeypatch.setattr(ar.Qwen3CausalLMReranker, "_initialize_prompt_tokens", lambda _: None)
    monkeypatch.setattr(ar, "load_prompt", lambda *_: None)
    engine = ar.Qwen3CausalLMReranker(config)
    monkeypatch.setattr(engine, "_process_inputs", encode)
    monkeypatch.setattr(engine, "_compute_logits", lambda inputs: scores(**inputs))
    return engine


@pytest.mark.parametrize(
    ("runtime", "pause"),
    [
        ("flashrank", "score"),
        ("predict", "score"),
        ("transformers", "tokenize"),
        ("transformers", "score"),
        ("qwen", "tokenize"),
        ("qwen", "score"),
    ],
)
async def test_cancelled_inference_retains_slot_and_stops_at_next_boundary(
    monkeypatch: pytest.MonkeyPatch, runtime: str, pause: str
) -> None:
    """A timed-out waiter cannot steal the worker or launch inference after release."""
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    calls = []

    def record(stage: str, size: int) -> None:
        calls.append((stage, size))
        if stage == pause and not release.is_set():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("the event loop did not release the model")

    engine = _delayed_engine(monkeypatch, runtime, record)
    docs = _documents("a", "b", "c")
    batched = runtime in {"transformers", "qwen"}
    active = asyncio.create_task(engine.rerank("cancel me", docs))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(engine.rerank("expire in queue", docs), timeout=0.05)
    finally:
        release.set()

    result = await engine.rerank("complete", docs)
    if batched:
        one_batch = [("tokenize", 2), ("score", 2)]
        interrupted = one_batch[:1] if pause == "tokenize" else one_batch
        assert calls == interrupted + one_batch + [("tokenize", 1), ("score", 1)]  # nosec B101
    else:
        assert calls == [("score", 3), ("score", 3)]  # nosec B101
    assert [r.document.id for r in result] == (["1", "0"] if batched else ["1", "2"])  # nosec B101
    expected_scores = {
        "flashrank": [0.9, 0.6],
        "predict": [1.0, 4 / 7],
        "transformers": [1.0, 0.0],
        "qwen": [0.9, 0.2],
    }
    assert [r.rerank_score for r in result] == pytest.approx(expected_scores[runtime])  # nosec B101
