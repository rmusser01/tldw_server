"""Cross-check the actual embedding space at the media and job storage boundaries."""

from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.Embeddings import media_embeddings, provider_runtime
from tldw_Server_API.app.core.Embeddings.services import jobs_worker

PRIMARY = ("openai", "text-embedding-3-small")
FALLBACK = ("huggingface", media_embeddings.FALLBACK_EMBEDDING_MODEL)


@pytest.fixture(params=["plain", "custom", "staged"])
def embedding_job(request, monkeypatch, tmp_path):
    """Run real job adapters with isolated checkpoints and fake provider and vector I/O."""
    kind = request.param
    provider = AsyncMock()
    manager = MagicMock()
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", provider)
    for module in (jobs_worker, media_embeddings):
        monkeypatch.setattr(module, "ChromaDBManager", lambda **kwargs: manager)
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", dict)
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", dict)
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", MagicMock())
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *_: tmp_path)
    monkeypatch.setattr(jobs_worker, "_load_media_content", lambda *_: {"media_item": {}})
    chunks = [
        {"text": "one", "index": 0, "start": 0, "end": 3},
        {"text": "two", "index": 1, "start": 4, "end": 7},
    ]
    monkeypatch.setattr(media_embeddings, "chunk_media_content", lambda *_: chunks)
    payload = {"content": "one two"}
    if kind == "custom":
        payload.update(collection_name="custom", document_id="doc")
    elif kind == "staged":
        payload["media_generation"] = 5
        jobs_worker._write_json(tmp_path / "chunks.json", chunks)

    async def run():
        common = {
            "media_id": 7,
            "user_id": "1",
            "embedding_provider": PRIMARY[0],
            "embedding_model": PRIMARY[1],
            "root_uuid": None,
        }
        if kind != "staged":
            return await jobs_worker._handle_content_job({}, payload, chunk_size=10, chunk_overlap=0, **common)
        stage = await jobs_worker._handle_embedding_job({}, payload, chunk_size=10, chunk_overlap=0, **common)
        stored = await jobs_worker._handle_storage_job({}, payload, **common)
        assert (stage["embedding_provider"], stage["embedding_model"]) == (
            stored["embedding_provider"],
            stored["embedding_model"],
        )
        return stored

    return kind, provider, manager, run


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_job_reports_the_stored_embedding_space(embedding_job, fallback):
    kind, provider, manager, run = embedding_job
    texts = ["one two"] if kind == "custom" else ["one", "two"]
    vectors = [[float(i), 0.5] for i in range(len(texts))]
    provider.side_effect = [RuntimeError("backend"), vectors] if fallback else [vectors]
    result = await run()
    expected = FALLBACK if fallback else PRIMARY
    assert (result["embedding_provider"], result["embedding_model"]) == expected
    assert result["embedding_count"] == len(texts)

    if kind == "staged":
        # Replay both completed checkpoints without submitting either batch again.
        assert await run() == result
        saved = manager.publish_media_vectors.call_args.kwargs
        metadata, model, stored = saved["metadatas"], saved["model"], saved["embeddings"]
    elif kind == "custom":
        saved = manager.store_in_chroma.call_args.kwargs
        metadata, model, stored = saved["metadatas"], saved["embedding_model_id_for_dim_check"], saved["embeddings"]
    else:
        _, _, stored, _, metadata, model = manager.store_in_chroma.call_args.args
    assert model == expected[1]
    assert stored == vectors
    assert [(row["embedding_provider"], row["embedding_model"]) for row in metadata] == [expected] * len(texts)
    assert provider.await_args_list == [
        call(texts=texts, provider=name, model_id=model_id, metadata={"user_id": "1"})
        for name, model_id in ([PRIMARY, FALLBACK] if fallback else [PRIMARY])
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["shape", "fallback_shape", "backend"])
async def test_generation_failures_keep_each_adapters_retry_policy(embedding_job, failure):
    kind, provider, manager, run = embedding_job
    malformed = [[]] if kind == "custom" else [[0.2]]
    if failure == "shape":
        provider.side_effect = [malformed]
    else:
        last = RuntimeError("unavailable") if failure == "backend" else malformed
        provider.side_effect = [RuntimeError("primary"), last]
    with pytest.raises(jobs_worker.EmbeddingsJobError) as error:
        await run()
    assert error.value.retryable is (failure == "backend" and kind != "plain")
    assert provider.await_count == (1 if failure == "shape" else 2)
    manager.store_in_chroma.assert_not_called()
    manager.publish_media_vectors.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_runtime_rejected_vectors_are_terminal(embedding_job, monkeypatch, fallback):
    _, provider, manager, run = embedding_job
    # The runtime raises a 502 for invalid vectors before returning a batch.
    adapter = AsyncMock(side_effect=[HTTPException(502, "backend"), []] if fallback else [[]])
    monkeypatch.setattr(provider_runtime, "_embed_with_adapter", adapter)

    async def generate(**kwargs):
        return await provider_runtime.create_embeddings_with_circuit_breaker(
            config={"_runtime_credentials_private": True}, **kwargs
        )

    provider.side_effect = generate
    with pytest.raises(jobs_worker.EmbeddingsJobError) as error:
        await run()
    assert provider.await_count == (2 if fallback else 1)
    assert error.value.retryable is False
    manager.store_in_chroma.assert_not_called()
    manager.publish_media_vectors.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_storage_failure_does_not_reembed(embedding_job, fallback):
    kind, provider, manager, run = embedding_job
    vectors = [[0.1]] * (1 if kind == "custom" else 2)
    provider.side_effect = [RuntimeError("backend"), vectors] if fallback else [vectors]
    manager.store_in_chroma.side_effect = RuntimeError("store offline")
    manager.publish_media_vectors.side_effect = RuntimeError("store offline")
    with pytest.raises(RuntimeError, match="store offline"):
        await run()
    assert provider.await_count == (2 if fallback else 1)
