"""Local encoding must reserve model capacity for the entire worker lifetime."""

import asyncio
import sys
import threading
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Embeddings import async_embeddings
from tldw_Server_API.app.core.Embeddings.async_embeddings import AsyncLocalProvider
from tldw_Server_API.app.core.Embeddings.request_batching import RequestBatcher
from tldw_Server_API.app.core.Embeddings.simplified_config import EmbeddingsConfig

pytestmark = pytest.mark.asyncio


class LocalModel:
    """Use deterministic vectors and worker barriers instead of downloading weights."""

    def __init__(self, name: str, calls: list, blocked: str, started: asyncio.Event, resume: threading.Event, loop):
        self.name = name
        self.calls = calls
        self.blocked = blocked
        self.started = started
        self.resume = resume
        self.loop = loop
        self.record("load")
        if name == "bad-load":
            raise ValueError("load failed")

    def record(self, action: str, data=None) -> None:
        self.calls.append((self.name, action, data))
        if action == self.blocked and self.name == "first":
            self.loop.call_soon_threadsafe(self.started.set)
            if not self.resume.wait(timeout=10):
                raise TimeoutError("model barrier was not released")

    def encode(self, texts, *, convert_to_tensor: bool):
        if convert_to_tensor:
            raise AssertionError("expected NumPy output")
        self.record("encode", texts)
        if self.name == "bad-encode":
            raise ValueError("encode failed")
        values = [texts] if isinstance(texts, str) else texts
        matrix = np.array([[float(text), 2.0] for text in values], dtype=np.float32)
        return matrix[0] if isinstance(texts, str) else matrix

    def cpu(self) -> None:
        self.record("cpu")


@pytest.fixture
def provider() -> Iterator[AsyncLocalProvider]:
    local = AsyncLocalProvider(max_models_in_memory=1)
    try:
        yield local
    finally:
        local.executor.shutdown()


def install_model(monkeypatch: pytest.MonkeyPatch, blocked: str = "") -> tuple[list, asyncio.Event, threading.Event]:
    calls = []
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = threading.Event()

    def load(name: str):
        return LocalModel(name, calls, blocked, started, resume, loop)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load))
    return calls, started, resume


async def test_local_queue_encodes_32_ordered_texts_once(provider, monkeypatch):
    calls, _, _ = install_model(monkeypatch)
    service = SimpleNamespace(providers={"local": provider})
    monkeypatch.setattr(async_embeddings, "get_async_embedding_service", lambda: service)
    batcher = RequestBatcher(config=EmbeddingsConfig())
    texts = [str(i) for i in reversed(range(32))]
    try:
        results = await asyncio.gather(*(batcher.submit_request(text, "mini", "local") for text in texts))
    finally:
        await batcher.shutdown()
    assert calls == [("mini", "load", None), ("mini", "encode", texts)]
    assert results == [await provider.create_embedding(text, "mini") for text in texts]
    assert provider.model_in_use == {}


async def test_empty_singleton_and_failed_encode_leave_capacity_available(provider, monkeypatch):
    calls, _, _ = install_model(monkeypatch)
    assert await provider.create_embeddings_batch([], "empty") == []
    assert not calls
    with pytest.raises(ValueError, match="encode failed"):
        await provider.create_embeddings_batch(["1", "2"], "bad-encode")
    assert provider.model_in_use == {}
    assert await provider.create_embeddings_batch(["3"], "good") == [[3.0, 2.0]]
    assert calls[-1] == ("good", "encode", ["3"])


async def test_load_failure_does_not_leak_the_only_slot(provider, monkeypatch):
    install_model(monkeypatch)
    with pytest.raises(ValueError, match="load failed"):
        await provider.create_embedding("0", "bad-load")
    assert await asyncio.wait_for(provider.create_embedding("1", "good"), timeout=5) == [1.0, 2.0]
    assert list(provider.models) == ["good"]


@pytest.mark.parametrize("blocked", ["load", "encode"])
@pytest.mark.parametrize("cancel_owner", [False, True])
async def test_single_slot_covers_worker_and_cancellation(provider, monkeypatch, blocked, cancel_owner):
    calls, started, resume = install_model(monkeypatch, blocked)
    owner = asyncio.create_task(provider.create_embedding("1", "first"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        cancelled = asyncio.create_task(provider.create_embedding("2", "cancelled-waiter"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        if cancel_owner:
            owner.cancel()
            await asyncio.sleep(0)
        waiting = asyncio.create_task(provider.create_embeddings_batch(["3", "4"], "next"))
        await asyncio.sleep(0)
        # A probe behind any new load in the same two-worker pool makes the
        # observation independent of scheduling between the loop and threads.
        await asyncio.get_running_loop().run_in_executor(provider.executor, lambda: None)
        before_release = list(calls)
    finally:
        resume.set()
    if cancel_owner:
        with pytest.raises(asyncio.CancelledError):
            await owner
    else:
        assert await owner == [1.0, 2.0]
    assert await asyncio.wait_for(waiting, timeout=5) == [[3.0, 2.0], [4.0, 2.0]]
    assert all(name == "first" and action != "cpu" for name, action, _ in before_release)
    assert [name for name, action, _ in calls if action == "load"] == ["first", "next"]
    assert calls.index(("first", "cpu", None)) < calls.index(("next", "load", None))
    assert list(provider.models) == ["next"]
    assert provider.model_in_use == {}


async def test_two_slots_can_load_independently_and_waiters_share_the_first(provider, monkeypatch):
    """A slow first load should leave other slots available to unrelated models."""
    provider.max_models_in_memory = 2
    calls, started, resume = install_model(monkeypatch, "load")
    first = asyncio.create_task(provider.create_embedding("1", "first"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        duplicate = asyncio.create_task(provider.create_embedding("2", "first"))
        assert await asyncio.wait_for(provider.create_embedding("3", "other"), timeout=5) == [3.0, 2.0]
    finally:
        resume.set()
    assert await asyncio.gather(first, duplicate) == [[1.0, 2.0], [2.0, 2.0]]
    assert [name for name, action, _ in calls if action == "load"] == ["first", "other"]
    assert provider.model_in_use == {}


async def test_expiration_frees_only_idle_models(provider, monkeypatch):
    calls, _, _ = install_model(monkeypatch)
    provider.max_models_in_memory = 3
    await provider.create_embedding("1", "expired")
    await provider.create_embedding("2", "fresh")
    provider.model_last_used["expired"] = 0.0
    await provider.create_embedding("3", "new")
    assert list(provider.models) == ["fresh", "new"]
    assert ("expired", "cpu", None) in calls


async def test_local_batch_rejects_remote_credentials_before_loading(provider, monkeypatch):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError

    calls, _, _ = install_model(monkeypatch)
    with pytest.raises(ChatConfigurationError):
        await provider.create_embeddings_batch(["1"], "local", _provider_call_credentials=object())
    assert not calls


async def test_incomplete_batch_is_rejected_and_releases_model(provider, monkeypatch):
    install_model(monkeypatch)
    monkeypatch.setattr(LocalModel, "encode", lambda *args, **kwargs: np.array([[1.0]]))
    with pytest.raises(async_embeddings.EmbeddingProviderError, match="malformed_response"):
        await provider.create_embeddings_batch(["1", "2"], "local")
    assert provider.model_in_use == {}
