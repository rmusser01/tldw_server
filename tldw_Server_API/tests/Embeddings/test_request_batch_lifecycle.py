"""Exercise request ownership through the public embedding batcher."""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings import request_batching
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.Embeddings.simplified_config import (
    BatchingConfig,
    EmbeddingsConfig,
    ProviderConfig,
    SecurityConfig,
)
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError


@pytest.fixture
def batcher():
    config = EmbeddingsConfig(
        providers=[ProviderConfig(name="huggingface", models=["test-model"])],
        batching=BatchingConfig(enabled=True, max_batch_size=2, batch_timeout_ms=5, adaptive_batching=False),
        security=SecurityConfig(enable_rate_limiting=False),
        default_provider="huggingface",
        default_model="test-model",
    )
    return request_batching.RequestBatcher(config=config)


def submit(batcher, text, **kwargs):
    return asyncio.create_task(batcher.submit_request(text, "test-model", "huggingface", **kwargs))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_response",
    [NetworkError("offline"), RetryExhaustedError("attempts exhausted"), [[1.0]], [[0.0], None], {"0": [1.0]}],
    ids=["network", "retries", "short", "invalid-vector", "wrong-container"],
)
async def test_each_submitter_receives_provider_failure_and_next_batch_recovers(batcher, monkeypatch, bad_response):
    responses = iter([bad_response, [[0.5]]])

    async def provider(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    try:
        batch = asyncio.gather(submit(batcher, "one"), submit(batcher, "two"), return_exceptions=True)
        results = await asyncio.wait_for(batch, timeout=1)
        if isinstance(bad_response, Exception):
            assert all(result is bad_response for result in results)
        else:
            assert all(isinstance(result, ValueError) for result in results)
        assert await asyncio.wait_for(submit(batcher, "next"), timeout=1) == [0.5]
    finally:
        await batcher.shutdown()


@pytest.mark.asyncio
async def test_shutdown_drains_active_and_queued_requests_in_bounded_batches(batcher, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    payloads = []

    async def provider(texts, *args, **kwargs):
        payloads.append(list(texts))
        started.set()
        await release.wait()
        return [[float(text)] for text in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    callers = [submit(batcher, str(i)) for i in range(2)]
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        callers.extend(submit(batcher, str(i)) for i in range(2, 7))
        closing = asyncio.create_task(batcher.shutdown())
        await asyncio.sleep(0)
        late = submit(batcher, "7")
        try:
            with pytest.raises(request_batching.BatcherClosedError, match="shut down"):
                await asyncio.wait_for(late, timeout=1)
        finally:
            release.set()
            await asyncio.wait_for(closing, timeout=2)
        assert await asyncio.wait_for(asyncio.gather(*callers), timeout=1) == [[float(i)] for i in range(7)]
        assert [text for batch in payloads for text in batch] == [str(i) for i in range(7)]
        assert max(map(len, payloads)) == batcher.max_batch_size
        assert not batcher.processing_tasks
        assert not batcher.queues
    finally:
        release.set()
        for caller in callers:
            caller.cancel()
        await asyncio.gather(*callers, return_exceptions=True)
        await batcher.shutdown()


@pytest.mark.asyncio
async def test_admission_closes_while_a_request_waits_for_its_rate_limit(batcher, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    batcher.config.security.enable_rate_limiting = True

    async def limiter(*args, **kwargs):
        started.set()
        await release.wait()
        return True, None

    monkeypatch.setattr(batcher.rate_limiter, "check_rate_limit_async", limiter)
    caller = submit(batcher, "waiting", metadata={"user_id": "reader"})
    await asyncio.wait_for(started.wait(), timeout=1)
    await batcher.shutdown()
    release.set()
    with pytest.raises(request_batching.BatcherClosedError, match="shut down"):
        await asyncio.wait_for(caller, timeout=1)
    assert not batcher.queues


@pytest.mark.asyncio
async def test_cancelled_provider_settles_its_batch_and_drain_processes_the_rest(batcher, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def provider(texts, *args, **kwargs):
        if not started.is_set():
            started.set()
            await release.wait()
            raise asyncio.CancelledError
        return [[0.5] for _ in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    first = [submit(batcher, text) for text in ("one", "two")]
    await asyncio.wait_for(started.wait(), timeout=1)
    next_request = submit(batcher, "next")
    closing = asyncio.create_task(batcher.shutdown())
    await asyncio.sleep(0)
    release.set()
    outcomes = await asyncio.wait_for(asyncio.gather(*first, next_request, return_exceptions=True), timeout=1)
    await asyncio.wait_for(closing, timeout=1)
    assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes[:2])
    assert outcomes[2] == [0.5]
    assert not batcher.processing_tasks


@pytest.mark.asyncio
async def test_shutdown_hands_off_when_worker_exits_just_before_the_drain(batcher, monkeypatch):
    """Close between the worker's exit and its normal done callback."""
    first_started = asyncio.Event()
    abort_first = asyncio.Event()
    successor_started = asyncio.Event()
    release_successor = asyncio.Event()
    calls = []

    async def provider(texts, *args, **kwargs):
        calls.append(list(texts))
        if texts == ["first"]:
            first_started.set()
            await abort_first.wait()
            raise asyncio.CancelledError
        successor_started.set()
        await release_successor.wait()
        return [[0.5] for _ in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    first = submit(batcher, "first")
    await asyncio.wait_for(first_started.wait(), timeout=1)
    waiting = submit(batcher, "waiting")
    await asyncio.sleep(0)

    # The worker wakes before shutdown, then schedules its done callback behind it.
    abort_first.set()
    closing = asyncio.create_task(batcher.shutdown())
    try:
        await asyncio.wait_for(successor_started.wait(), timeout=1)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        release_successor.set()
        await asyncio.wait_for(batcher.shutdown(), timeout=1)
        assert first.cancelled()
        assert await asyncio.wait_for(waiting, timeout=1) == [0.5]
        assert calls == [["first"], ["waiting"]]
        assert not batcher.processing_tasks
        assert not batcher.queues
    finally:
        release_successor.set()
        closing.cancel()
        waiting.cancel()
        await asyncio.gather(closing, first, waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_shutdown_from_another_event_loop_drains_the_owner(batcher, monkeypatch):
    async def provider(texts, *args, **kwargs):
        return [[0.5] for _ in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    pending = submit(batcher, "accepted")
    await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.to_thread(lambda: asyncio.run(batcher.shutdown())), timeout=2)
    assert pending.result() == [0.5]
    assert not batcher.processing_tasks


@pytest.mark.asyncio
async def test_explicit_flush_processes_partial_batches_before_collection_timeout(batcher, monkeypatch):
    batcher.batch_timeout_ms = 60_000
    payloads = []

    async def provider(texts, *args, **kwargs):
        payloads.append(list(texts))
        return [[float(text)] for text in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    callers = [submit(batcher, str(i)) for i in range(5)]
    await asyncio.sleep(0)
    try:
        await asyncio.wait_for(batcher.flush_all_queues(), timeout=1)
        assert await asyncio.gather(*callers) == [[float(i)] for i in range(5)]
        assert payloads == [["0", "1"], ["2", "3"], ["4"]]
    finally:
        await batcher.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_caller", [False, True], ids=["provider-completes", "caller-cancels"])
async def test_shutdown_waits_for_accepted_requests_with_batching_disabled(batcher, monkeypatch, cancel_caller):
    from tldw_Server_API.app.core.Embeddings import async_embeddings

    batcher.enabled = False
    started = asyncio.Event()
    release = asyncio.Event()

    async def provider(**kwargs):
        started.set()
        await release.wait()
        return [0.5]

    monkeypatch.setattr(
        async_embeddings, "get_async_embedding_service", lambda: SimpleNamespace(create_embedding=provider)
    )
    caller = submit(batcher, "accepted")
    await asyncio.wait_for(started.wait(), timeout=1)
    closing = asyncio.create_task(batcher.shutdown())
    try:
        with pytest.raises(request_batching.BatcherClosedError):
            await asyncio.wait_for(submit(batcher, "late"), timeout=1)
        assert not closing.done()
        if cancel_caller:
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        else:
            release.set()
            assert await caller == [0.5]
        await asyncio.wait_for(closing, timeout=1)
    finally:
        release.set()
        await asyncio.gather(caller, closing, return_exceptions=True)


@pytest.mark.parametrize(
    ("setting", "value"),
    [("max_batch_size", 0), ("max_batch_size", -1), ("batch_timeout_ms", float("inf"))],
)
def test_injected_invalid_batch_limits_rejected_before_admission(setting, value):
    config = EmbeddingsConfig()
    setattr(config.batching, setting, value)
    with pytest.raises(ValueError, match=setting):
        request_batching.RequestBatcher(config=config)
    assert any(setting in issue for issue in config.validate())


@pytest.mark.asyncio
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("timeout_ms", [0, 0.5, 10])
async def test_one_request_batch_limit_serves_repeated_submissions(monkeypatch, adaptive, timeout_ms):
    config = EmbeddingsConfig(
        providers=[ProviderConfig(name="huggingface", models=["test-model"])],
        batching=BatchingConfig(max_batch_size=1, batch_timeout_ms=timeout_ms, adaptive_batching=adaptive),
        security=SecurityConfig(enable_rate_limiting=False),
    )
    batcher = request_batching.RequestBatcher(config=config)
    payloads = []

    async def provider(texts, *args, **kwargs):
        payloads.append(list(texts))
        return [[float(text)] for text in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)
    try:
        for start in (0, 5):
            calls = [submit(batcher, str(i)) for i in range(start, start + 5)]
            assert await asyncio.wait_for(asyncio.gather(*calls), timeout=2) == [
                [float(i)] for i in range(start, start + 5)
            ]
        assert payloads == [[str(i)] for i in range(10)]
    finally:
        await batcher.shutdown()


@pytest.mark.asyncio
async def test_shutdown_evicts_callbackless_stale_finished_worker_empty_queue(batcher):
    """AC #1 (#4656): callback-less stale finished worker on an empty queue must not spin shutdown()."""
    async def _noop() -> None:
        return None

    stale = asyncio.create_task(_noop())
    await stale
    queue_key = ("huggingface", "test-model", "")
    batcher._loop = asyncio.get_running_loop()
    batcher.queues[queue_key] = request_batching.deque()
    batcher.processing_tasks[queue_key] = stale

    await asyncio.wait_for(batcher.shutdown(), timeout=1)
    assert not batcher.processing_tasks
    assert not batcher.queues


@pytest.mark.asyncio
async def test_shutdown_evicts_callbackless_stale_finished_worker_and_drains_queued_request(batcher, monkeypatch):
    """AC #1 (#4656): callback-less stale finished worker with queued BatchRequest must drain and resolve it."""
    async def provider(texts, *args, **kwargs):
        return [[0.25] for _ in texts]

    monkeypatch.setattr(Embeddings_Create, "run_embeddings_batch", provider)

    async def _noop() -> None:
        return None

    stale = asyncio.create_task(_noop())
    await stale
    loop = asyncio.get_running_loop()
    queue_key = ("huggingface", "test-model", "")
    future = loop.create_future()
    queued = request_batching.BatchRequest(
        request_id="stale-drain-1",
        text="queued-before-shutdown",
        model="test-model",
        provider="huggingface",
        metadata={},
        config_override=None,
        future=future,
        timestamp=0.0,
    )
    batcher._loop = loop
    batcher.queues[queue_key] = request_batching.deque([queued])
    batcher.processing_tasks[queue_key] = stale

    await asyncio.wait_for(batcher.shutdown(), timeout=1)
    assert await asyncio.wait_for(future, timeout=1) == [0.25]
    assert not batcher.processing_tasks
    assert not batcher.queues
