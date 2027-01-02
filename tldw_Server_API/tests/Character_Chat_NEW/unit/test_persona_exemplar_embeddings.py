"""Unit tests for persona exemplar embedding scorer."""

import asyncio

import pytest
from anyio.to_thread import current_default_thread_limiter

from tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings import (
    build_character_exemplar_collection_name,
    delete_character_exemplar_embeddings,
    run_exemplar_worker,
    score_exemplars_with_embeddings,
    score_exemplars_with_vector_index,
    upsert_character_exemplar_embeddings,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    chacha_operation,
    current_operation_is_open,
    outside_chacha_operation,
)


@pytest.mark.unit
async def test_exemplar_worker_owns_an_operation_without_middleware() -> None:
    def capture_operation():
        with chacha_operation() as operation:
            assert current_operation_is_open()
            return operation

    with outside_chacha_operation():
        owned_operation = await run_exemplar_worker(capture_operation)
        assert owned_operation._closed is True
        assert not current_operation_is_open()


@pytest.mark.unit
async def test_exemplar_worker_queued_cancellation_aborts_without_running() -> None:
    limiter = current_default_thread_limiter()
    acquired: list[object] = []
    ran = False

    def queued_work() -> str:
        nonlocal ran
        ran = True
        return "done"

    try:
        for _ in range(int(limiter.total_tokens)):
            token = object()
            await limiter.acquire_on_behalf_of(token)
            acquired.append(token)
        task = asyncio.create_task(run_exemplar_worker(queued_work))
        await asyncio.sleep(0)
        assert not task.done()

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert ran is False
    finally:
        for token in acquired:
            limiter.release_on_behalf_of(token)
    await asyncio.sleep(0.05)
    assert ran is False


@pytest.mark.unit
async def test_exemplar_worker_joins_request_operation_and_propagates_errors() -> None:
    def fail() -> None:
        with chacha_operation() as operation:
            assert operation is owner
            raise ValueError("invalid selection")

    with chacha_operation(independent=True) as owner:
        with pytest.raises(ValueError, match="invalid selection"):
            await run_exemplar_worker(fail)
        assert current_operation_is_open()


@pytest.mark.unit
def test_score_exemplars_with_embeddings_normalizes_cosine_similarity():
    candidates = [
        {"id": "same", "text": "same direction"},
        {"id": "orthogonal", "text": "orthogonal direction"},
        {"id": "opposite", "text": "opposite direction"},
    ]

    def _fake_embeddings_batch(texts, config, model_id_override):  # noqa: ARG001
        assert len(texts) == 4
        return [
            [1.0, 0.0],   # query
            [1.0, 0.0],   # cosine 1.0 => normalized 1.0
            [0.0, 1.0],   # cosine 0.0 => normalized 0.5
            [-1.0, 0.0],  # cosine -1.0 => normalized 0.0
        ]

    scores = score_exemplars_with_embeddings(
        user_turn="query text",
        candidates=candidates,
        create_embeddings_fn=_fake_embeddings_batch,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores["same"] == 1.0
    assert scores["orthogonal"] == 0.5
    assert scores["opposite"] == 0.0


@pytest.mark.unit
def test_score_exemplars_with_embeddings_skips_invalid_candidate_records():
    candidates = [
        {"id": "", "text": "missing id"},
        {"id": "missing-text", "text": "   "},
        {"id": "valid", "text": "valid text"},
    ]

    def _fake_embeddings_batch(texts, config, model_id_override):  # noqa: ARG001
        assert len(texts) == 2
        return [[1.0, 0.0], [1.0, 0.0]]

    scores = score_exemplars_with_embeddings(
        user_turn="query text",
        candidates=candidates,
        create_embeddings_fn=_fake_embeddings_batch,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores == {"valid": 1.0}


@pytest.mark.unit
def test_score_exemplars_with_embeddings_returns_empty_on_embedding_error():
    def _raise_error(texts, config, model_id_override):  # noqa: ARG001
        raise RuntimeError("backend error")

    scores = score_exemplars_with_embeddings(
        user_turn="query text",
        candidates=[{"id": "e1", "text": "example"}],
        create_embeddings_fn=_raise_error,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores == {}


@pytest.mark.unit
def test_score_exemplars_with_embeddings_uses_vector_scores_when_complete():
    candidates = [
        {"id": "e1", "text": "first"},
        {"id": "e2", "text": "second"},
    ]

    def _vector_scores(**kwargs):  # noqa: ARG001
        return {"e1": 0.95, "e2": 0.25}

    fallback_requests = []

    def _unexpected_embeddings(texts, *args, **kwargs):
        fallback_requests.append(texts)
        return []

    scores = score_exemplars_with_embeddings(
        user_turn="query text",
        candidates=candidates,
        user_id="1",
        character_id=7,
        vector_score_fn=_vector_scores,
        create_embeddings_fn=_unexpected_embeddings,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores == {"e1": 0.95, "e2": 0.25}
    assert fallback_requests == []  # nosec B101


@pytest.mark.unit
def test_score_exemplars_with_embeddings_merges_vector_and_embedding_scores():
    candidates = [
        {"id": "e1", "text": "first"},
        {"id": "e2", "text": "second"},
    ]

    def _vector_scores(**kwargs):  # noqa: ARG001
        return {"e1": 0.8}

    def _fake_embeddings_batch(texts, config, model_id_override):  # noqa: ARG001
        assert texts == ["query text", "second"]
        return [
            [1.0, 0.0],  # query
            [1.0, 0.0],  # e2 -> normalized cosine 1.0
        ]

    scores = score_exemplars_with_embeddings(
        user_turn="query text",
        candidates=candidates,
        user_id="1",
        character_id=7,
        vector_score_fn=_vector_scores,
        create_embeddings_fn=_fake_embeddings_batch,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores["e1"] == 0.8
    assert scores["e2"] == 1.0


@pytest.mark.unit
def test_score_exemplars_with_vector_index_filters_to_candidates_and_normalizes_distance():
    class _FakeManager:
        def vector_search(self, **kwargs):  # noqa: ANN003
            assert kwargs["collection_name"] == build_character_exemplar_collection_name("user-1", 42)
            return [
                {"id": "e1", "distance": 0.2},
                {"id": "e3", "distance": 0.5},  # not in candidates; should be dropped
            ]

    scores = score_exemplars_with_vector_index(
        user_turn="query text",
        candidates=[{"id": "e1", "text": "first"}, {"id": "e2", "text": "second"}],
        user_id="user-1",
        character_id=42,
        chroma_manager=_FakeManager(),
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert scores == {"e1": 0.9}


@pytest.mark.unit
def test_upsert_character_exemplar_embeddings_stores_vectors_in_collection():
    class _FakeManager:
        def __init__(self):
            self.calls: list[dict] = []

        def store_in_chroma(self, **kwargs):  # noqa: ANN003
            self.calls.append(kwargs)

    def _fake_embeddings_batch(texts, config, model_id_override):  # noqa: ARG001
        return [[0.1, 0.2] for _ in texts]

    manager = _FakeManager()
    count = upsert_character_exemplar_embeddings(
        user_id="1",
        character_id=10,
        exemplars=[
            {"id": "e1", "text": "first exemplar", "emotion": "neutral", "scenario": "press_challenge"},
            {"id": "e2", "text": "second exemplar", "emotion": "happy", "scenario": "fan_banter"},
        ],
        chroma_manager=manager,
        create_embeddings_fn=_fake_embeddings_batch,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert count == 2
    assert len(manager.calls) == 1
    call = manager.calls[0]
    assert call["collection_name"] == build_character_exemplar_collection_name("1", 10)
    assert call["ids"] == ["e1", "e2"]
    assert len(call["embeddings"]) == 2


@pytest.mark.unit
def test_delete_character_exemplar_embeddings_deletes_ids_from_collection():
    class _FakeManager:
        def __init__(self):
            self.calls: list[dict] = []

        def delete_from_collection(self, **kwargs):  # noqa: ANN003
            self.calls.append(kwargs)

    manager = _FakeManager()
    count = delete_character_exemplar_embeddings(
        user_id="1",
        character_id=10,
        exemplar_ids=["e1", "", "e2"],
        chroma_manager=manager,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert count == 2
    assert len(manager.calls) == 1
    call = manager.calls[0]
    assert call["collection_name"] == build_character_exemplar_collection_name("1", 10)
    assert call["ids"] == ["e1", "e2"]


@pytest.mark.unit
def test_upsert_character_exemplar_embeddings_handles_nonfatal_base_exception(monkeypatch):
    class _NonFatalPanic(BaseException):
        pass

    class _PanicManager:
        def __init__(self, **kwargs):  # noqa: ANN003, ARG002
            raise _NonFatalPanic("panic during manager init")

    def _fake_embeddings_batch(texts, config, model_id_override):  # noqa: ARG001
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings._load_chroma_manager_class",
        lambda: _PanicManager,
    )

    count = upsert_character_exemplar_embeddings(
        user_id="1",
        character_id=10,
        exemplars=[
            {"id": "e1", "text": "first exemplar", "emotion": "neutral", "scenario": "press_challenge"},
        ],
        create_embeddings_fn=_fake_embeddings_batch,
        embedding_config={"embedding_config": {"default_model_id": "stub:model"}},
    )

    assert count == 0


@pytest.mark.unit
def test_fallback_aligns_only_missing_distinct_ids_in_candidate_order() -> None:
    requests = []

    def embed(texts: list[str], config: dict, model_id: str | None) -> list[list[float]]:
        requests.append(texts)
        return [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]

    scores = score_exemplars_with_embeddings(
        "query",
        [
            {"id": "a", "text": "first"},
            {"id": "b", "text": "hit"},
            {"id": "c", "text": "third"},
            {"id": " d ", "text": "other hit"},
            {"id": "a", "text": "duplicate"},
            {"id": "e", "text": "last"},
            {"id": "bad", "text": " "},
        ],
        user_id="1",
        character_id=7,
        vector_score_fn=lambda **kwargs: {"unknown": 1.0, "c": "invalid", " b ": 0.0, "d": 0.91, "e": float("nan")},
        create_embeddings_fn=embed,
        embedding_config={},
    )
    assert requests == [["query", "first", "third", "last"]]  # nosec B101
    assert scores == {"a": 0.0, "b": 0.0, "c": 0.5, "d": 0.91, "e": 1.0}  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("fallback", ["exception", "empty", "query_only", "invalid_query"])
def test_fallback_failure_retains_index_hits(fallback: str) -> None:
    def embed(texts: list[str], config: dict, model_id: str | None) -> list[list[float]]:
        if fallback == "exception":
            raise RuntimeError("provider unavailable")
        if fallback == "empty":
            return []
        if fallback == "query_only":
            return [[1.0]]
        return [[], [1.0]]

    scores = score_exemplars_with_embeddings(
        "query",
        [{"id": "a", "text": "hit"}, {"id": "b", "text": "missing"}],
        user_id="1",
        character_id=7,
        vector_score_fn=lambda **kwargs: {"a": 0.86},
        create_embeddings_fn=embed,
        embedding_config={},
    )
    assert scores == {"a": 0.86}  # nosec B101
