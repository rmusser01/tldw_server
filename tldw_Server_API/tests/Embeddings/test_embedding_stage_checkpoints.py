"""Interrupted checkpoint publication and replay in Jobs and Redis embedding stages."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime, redis_pipeline
from tldw_Server_API.app.core.Embeddings.services import jobs_worker as worker
from tldw_Server_API.app.core.Embeddings.services import redis_worker
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

_CHUNKS = [{"text": "fixture text", "index": 0}]
_VECTORS = [[0.25, 0.5]]
_MODEL = {"embedding_provider": "openai", "embedding_model": "fixture"}
_ARGS = {"media_id": 9, "user_id": "43", "root_uuid": None}
_CHUNKING = {"chunk_size": 50, "chunk_overlap": 0}
_FILES = ("chunks.json", "embeddings.json", "storage.json")


@pytest.fixture
def stages(tmp_path, monkeypatch):
    """Use local input and deterministic provider output, recording every external effect."""
    calls = []

    def load(*_):
        return {"content": "fixture text", "media_item": {"title": "fixture"}}

    def chunks(*_):
        calls.append("chunk")
        return _CHUNKS

    async def embed(*, texts, **_):
        assert texts == ["fixture text"]
        calls.append("embed")
        return _VECTORS

    def publish(user_id, media_id, generation, texts, embeddings, *_):
        assert (user_id, media_id, texts, embeddings) == ("43", 9, ["fixture text"], _VECTORS)
        calls.append(("publish", generation))

    monkeypatch.setattr(worker, "_artifact_dir", lambda *_: tmp_path)
    monkeypatch.setattr(worker, "_load_media_content", load)
    monkeypatch.setattr(worker, "chunk_media_content", chunks)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    monkeypatch.setattr(worker, "_publish_media", publish)
    return calls


async def _run(stage, payload):
    if stage == "chunks.json":
        result, skipped = await worker._handle_chunking_job({}, payload, **_ARGS, **_CHUNKING)
        assert not skipped
        return result
    if stage == "embeddings.json":
        return await worker._handle_embedding_job({}, payload, **_ARGS, **_MODEL, **_CHUNKING)
    return await worker._handle_storage_job({}, payload, **_ARGS, **_MODEL)


def _inputs(root: Path, stage: str) -> None:
    if stage != "chunks.json":
        (root / "chunks.json").write_text(json.dumps(_CHUNKS))
    if stage == "storage.json":
        (root / "embeddings.json").write_text(json.dumps(_VECTORS))


def _interrupt(data, stream, **kwargs):
    stream.write("[")
    stream.flush()
    raise OSError("simulated checkpoint write interruption")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", _FILES)
@pytest.mark.parametrize("existing", [False, True])
async def test_interrupted_stage_publication_preserves_prior_state_then_retries(
    tmp_path, stages, monkeypatch, stage, existing
):
    _inputs(tmp_path, stage)
    path = tmp_path / stage
    payload = {"media_generation": 33, "force_regenerate": existing}
    if existing:
        await _run(stage, payload)
    before = {item.name: item.read_bytes() for item in tmp_path.iterdir()}
    with monkeypatch.context() as fault:
        fault.setattr(worker.json, "dump", _interrupt)
        with pytest.raises(worker.EmbeddingsJobError) as raised:
            await _run(stage, payload)
    assert raised.value.retryable
    assert {item.name: item.read_bytes() for item in tmp_path.iterdir()} == before
    await _run(stage, payload)
    assert json.loads(path.read_text())
    completed = list(stages)
    await _run(stage, {"media_generation": 33})
    assert stages == completed


@pytest.mark.unit
def test_concurrent_reader_sees_previous_complete_file_until_replacement(tmp_path, monkeypatch):
    target = tmp_path / "embeddings.json"
    target.write_text(json.dumps(_VECTORS))
    started, release = Event(), Event()
    replacement = [[1.25, 2.5]]

    def pause(data, stream, **_):
        encoded = json.dumps(data)
        stream.write(encoded[:3])
        stream.flush()
        started.set()
        assert release.wait(5)
        stream.write(encoded[3:])

    monkeypatch.setattr(worker.json, "dump", pause)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(worker._write_json, target, replacement)
        try:
            assert started.wait(5)
            assert worker._read_json(target) == _VECTORS
        finally:
            release.set()
        pending.result(timeout=5)
    assert worker._read_json(target) == replacement
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", _FILES)
@pytest.mark.parametrize("partial", [b'[{"text":', b'["\xe2\x82'])
async def test_stage_rebuilds_partial_checkpoint_then_reuses_it(tmp_path, stages, stage, partial):
    _inputs(tmp_path, stage)
    path = tmp_path / stage
    path.write_bytes(partial)
    for _ in range(2):
        result = await _run(stage, {"media_generation": 33})
        assert result["total_chunks"] == 1
    assert json.loads(path.read_text())
    assert stages == [{"chunks.json": "chunk", "embeddings.json": "embed", "storage.json": ("publish", 33)}[stage]]


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_legacy_vectors_and_storage_receipt_avoid_repeating_work(tmp_path, stages, wrapped):
    (tmp_path / "chunks.json").write_text(json.dumps(_CHUNKS))
    vectors = {"embeddings": _VECTORS, "embedding_model": "legacy"} if wrapped else _VECTORS
    (tmp_path / "embeddings.json").write_text(json.dumps(vectors))
    assert (await _run("chunks.json", {"media_generation": 33}))["idempotent"]
    result = await _run("embeddings.json", {"media_generation": 33})
    assert result["idempotent"] and result["embedding_count"] == 1
    assert result["embedding_model"] == ("legacy" if wrapped else "fixture")
    receipt = {"embedding_count": 1, "chunks_processed": 1}
    (tmp_path / "storage.json").write_text(json.dumps(receipt))
    assert await _run("storage.json", {}) == receipt
    assert not stages


@pytest.mark.asyncio
async def test_legacy_repair_pins_earliest_generation_before_replacing_file(tmp_path, stages):
    _inputs(tmp_path, "embeddings.json")
    damaged = tmp_path / "embeddings.json"
    damaged.write_text("[[")
    os.utime(damaged, (1000, 1000))
    os.utime(tmp_path / "chunks.json", (2000, 2000))
    expected = worker._LEGACY_MIN_GENERATION + damaged.stat().st_mtime_ns
    await _run("embeddings.json", {})
    await _run("storage.json", {})
    assert stages == ["embed", ("publish", expected)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "damaged", "upstream"),
    [
        ("embeddings.json", "chunks.json", "chunking"),
        ("storage.json", "chunks.json", "chunking"),
        ("storage.json", "embeddings.json", "embedding"),
    ],
)
async def test_incomplete_inputs_require_upstream_replay_before_dispatch(tmp_path, stages, stage, damaged, upstream):
    _inputs(tmp_path, stage)
    (tmp_path / damaged).write_text("[")
    payload = {"media_generation": 33}
    with pytest.raises(worker.EmbeddingsJobError, match=f"rerun the {upstream} stage"):
        await _run(stage, payload)
    assert not (tmp_path / stage).exists()
    assert not stages
    await _run(damaged, payload)
    if stage == "storage.json" and damaged == "chunks.json":
        with pytest.raises(worker.EmbeddingsJobError, match="rerun the embedding stage"):
            await _run(stage, payload)
        assert stages == ["chunk"]
        await _run("embeddings.json", payload)
    assert (await _run(stage, payload))["total_chunks"] == 1


@pytest.mark.asyncio
async def test_repaired_chunks_do_not_publish_vectors_for_previous_text(tmp_path, stages):
    """Rebuilding one chunk can change its text without changing the vector count."""
    (tmp_path / "chunks.json").write_text("[")
    (tmp_path / "embeddings.json").write_text(json.dumps([[0.75, 0.0]]))
    payload = {"media_generation": 33}
    await _run("chunks.json", payload)
    await _run("embeddings.json", payload)
    assert stages == ["chunk", "embed"]
    assert (await _run("embeddings.json", payload))["idempotent"]
    await _run("storage.json", payload)
    assert stages[-1] == ("publish", 33)


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint,coverage,reuse", [
    ("new", 1, True), ("old", 1, False), ("new", None, False),
])
async def test_local_vector_reuse_needs_current_chunks_and_coverage(tmp_path, stages, monkeypatch, checkpoint, coverage, reuse):
    async def prepare(chunks, *_):
        return chunks

    monkeypatch.setattr(provider_runtime, "prepare_media_chunks_for_embedding", prepare)
    (tmp_path / "chunks.json").write_text(json.dumps([dict(_CHUNKS[0], _chunk_checkpoint="new")]))
    (tmp_path / "embeddings.json").write_text(json.dumps({
        "_chunk_checkpoint": checkpoint, "input_coverage_version": coverage,
        "embeddings": _VECTORS, "embedding_provider": "huggingface",
    }))
    result = await worker._handle_embedding_job(
        {}, {"media_generation": 33}, embedding_provider="huggingface",
        embedding_model="fixture", **_ARGS, **_CHUNKING,
    )
    assert bool(result.get("idempotent")) is reuse
    assert stages == ([] if reuse else ["embed"])
    saved = json.loads((tmp_path / "embeddings.json").read_text())
    assert saved["_chunk_checkpoint"] == "new"
    assert saved["input_coverage_version"] == 1


@pytest.mark.asyncio
async def test_checkpoint_read_io_error_does_not_repeat_provider_work(tmp_path, stages):
    _inputs(tmp_path, "embeddings.json")
    path = tmp_path / "embeddings.json"
    path.mkdir()
    with pytest.raises(worker.EmbeddingsJobError) as raised:
        await _run("embeddings.json", {"media_generation": 33})
    assert raised.value.retryable
    assert not stages
    assert path.is_dir()


@pytest.mark.asyncio
async def test_redis_interruption_requeues_same_stage_without_advancing_root(tmp_path, stages, monkeypatch):
    client = InMemoryAsyncRedis(decode_responses=True)
    streams = redis_pipeline.load_queues()
    fields = {"root_job_uuid": "root", "media_id": "9", "user_id": "43", "media_generation": "33", **_MODEL}
    monkeypatch.setenv("EMBEDDINGS_REDIS_RETRY_BACKOFF_BASE", "0")
    updates = []
    monkeypatch.setattr(worker, "_update_root_progress", lambda _, **kw: updates.append(kw["progress_percent"]))
    monkeypatch.setattr(worker, "_update_root_result", lambda *_, **kw: None)

    async def handle(payload):
        await redis_worker._handle_stage_message(
            stage="chunking", message_id="1-0", fields=payload, client=client, streams=streams
        )

    with monkeypatch.context() as fault:
        fault.setattr(worker.json, "dump", _interrupt)
        await handle(fields)
    assert updates == [1.0]
    assert await client.xlen(streams.streams["embedding"]) == 0
    [(_, retry)] = await client.xrange(streams.streams["chunking"], "-", "+")
    assert int(retry["retry_count"]) == 1
    await handle(retry)
    assert updates == [1.0, 1.0, 33.0]
    assert await client.xlen(streams.streams["embedding"]) == 1
    chunks = json.loads((tmp_path / "chunks.json").read_text())
    checkpoint = chunks[0].pop("_chunk_checkpoint")
    assert len(checkpoint) == 32
    assert chunks == _CHUNKS
