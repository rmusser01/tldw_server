"""Google transport capacity, ordered responses and Notes request admission."""

import asyncio
import threading
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.byok_config import runtime_base_url_override_provenance
from tldw_Server_API.app.core.exceptions import ChatProviderError
from tldw_Server_API.app.core.LLM_Calls.providers.base import EmbeddingsUpstreamError
from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import GoogleEmbeddingsAdapter
from tldw_Server_API.app.core.Notes_Graph import semantic_embeddings as notes
from tldw_Server_API.app.core.Notes_Graph.semantic_content import build_semantic_chunks
from tldw_Server_API.app.core.Notes_Graph.semantic_indexing import _RunBudget
from tldw_Server_API.app.core.Notes_Graph.semantic_settings import SemanticIndexSettings
from tldw_Server_API.tests.Embeddings_isolated.test_notes_semantic_policy import _credentials

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("mode", ["sync", "resolved", "async"])
@pytest.mark.parametrize(
    ("count", "limit", "sizes"),
    [(3, None, [3]), (203, None, [100, 100, 3]), (5, 2, [2, 2, 1]), (3, 1, [1, 1, 1]), (101, 500, [100, 1])],
)
async def test_google_request_boundaries_and_global_order(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    count: int,
    limit: int | None,
    sizes: list[int],
) -> None:
    calls = []

    def send(**kwargs: Any) -> httpx.Response:
        payload = kwargs["json"]
        multi = "requests" in payload
        items = payload["requests"] if multi else [payload]
        calls.append((kwargs["url"], items))
        rows = [{"values": [float(item["content"]["parts"][0]["text"]), 1.0]} for item in items]
        return httpx.Response(
            200,
            request=httpx.Request("POST", kwargs["url"]),
            json={"embeddings": rows} if multi else {"embedding": rows[0]},
        )

    monkeypatch.setattr(http_client, "fetch", send)
    monkeypatch.setattr(http_client, "afetch", AsyncMock(side_effect=send))
    request = {
        "input": list(map(str, range(count))),
        "model": "models/text-embedding-004",
        "api_key": "fixture",
        "_require_native_http": True,
    }
    if limit is not None:
        request["max_batch_size"] = limit
    if mode == "resolved":
        request.update(
            credentials_resolved=True,
            base_url="https://pinned.example/v1",
            _runtime_base_url_override=runtime_base_url_override_provenance(),
        )
    adapter = GoogleEmbeddingsAdapter()
    result = await adapter.aembed(request) if mode == "async" else adapter.embed(request)
    assert [len(items) for _, items in calls] == sizes  # nosec B101
    suffix = ":embedContent" if limit == 1 else ":batchEmbedContents"
    assert all(url.endswith("/models/text-embedding-004" + suffix) for url, _ in calls)  # nosec B101
    assert result["data"] == [{"index": i, "embedding": [float(i), 1.0]} for i in range(count)]  # nosec B101
    assert adapter.capabilities()["max_batch_size"] == 100  # nosec B101


@pytest.mark.parametrize("asynchronous", [True, False])
@pytest.mark.parametrize("case", ["short", "extra", "not-a-list", "single-overflow"])
async def test_malformed_or_over_capacity_never_replays_as_scalar(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    case: str,
) -> None:
    sent = []

    def send(**kwargs: Any) -> httpx.Response:
        sent.append(kwargs["url"])
        values = "invalid" if case == "not-a-list" else [1.0, 2.0]
        n = {"short": 1, "extra": 3}.get(case, 2)
        return httpx.Response(
            200, request=httpx.Request("POST", kwargs["url"]), json={"embeddings": [{"values": values}] * n}
        )

    monkeypatch.setattr(http_client, "fetch", send)
    monkeypatch.setattr(http_client, "afetch", AsyncMock(side_effect=send))
    overflow = case == "single-overflow"
    request = {
        "input": ["hello"] * (101 if overflow else 5),
        "model": "m",
        "api_key": "fixture",
        "_require_native_http": True,
        "max_batch_size": 1 if overflow else 2,
    }
    adapter = GoogleEmbeddingsAdapter()
    if asynchronous:
        with pytest.raises(EmbeddingsUpstreamError) as exc:
            await adapter.aembed(request)
        assert exc.value.status_code == (400 if overflow else 502)  # nosec B101
    else:
        with pytest.raises(ValueError if overflow else ChatProviderError):
            adapter.embed(request)
    assert len(sent) == (0 if overflow else 1)  # nosec B101


@pytest.mark.parametrize("cancel", [False, True])
async def test_notes_admits_each_google_chunk_and_charges_only_started_posts(
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    settings = SemanticIndexSettings(max_chunk_code_points=4)
    chunks = build_semantic_chunks(
        generation_id="gen",
        note_id="note",
        title="",
        content="".join(f"{i:04d}" for i in range(101)),
        content_version=1,
        settings=settings,
    )
    assert len(chunks) == 101  # nosec B101
    assert _RunBudget(settings).admit(chunks, provider="openai").request_count == 1  # nosec B101
    assert _RunBudget(settings).admit(chunks, provider="google").request_count == 2  # nosec B101
    with pytest.raises(notes.SemanticEmbeddingSystemError, match="provider_request_cap_exceeded"):
        _RunBudget(replace(settings, max_provider_requests_per_run=1)).admit(chunks, provider="google")
    config = notes.ResolvedSemanticConfig(
        provider="google",
        model="text-embedding-004",
        model_revision=None,
        endpoint_origin="https://embeddings.example",
        credential_source="server_default",
        dimensions=2,
    )
    resolver = AsyncMock(return_value=_credentials(provider="google", base_url="https://embeddings.example/v1"))
    runtime = notes.build_notes_semantic_orchestrator(
        config, user_id="7", settings=settings, credential_resolver=resolver
    )
    usage = AsyncMock()
    embedder = notes.NotesSemanticEmbedder(
        orchestrator_factory=lambda *_: runtime, usage_logger=usage, settings=settings
    )
    sizes = []
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def send(**kwargs: Any) -> httpx.Response:
        sizes.append(len(kwargs["json"]["requests"]))
        entered.set()
        if cancel and not release.wait(10):
            raise TimeoutError
        done.set()
        return httpx.Response(
            200, request=httpx.Request("POST", kwargs["url"]), json={"embeddings": [{"values": [0.6, 0.8]}] * sizes[-1]}
        )

    monkeypatch.setattr(http_client, "fetch", send)
    task = asyncio.create_task(embedder.embed_chunks(chunks, config, user_id="7"))
    if cancel:
        try:
            assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        assert await asyncio.to_thread(done.wait, 5)  # nosec B101
        assert sizes == [100]  # nosec B101
    else:
        result = await task
        assert result.provider_request_count == 2  # nosec B101
        assert sizes == [100, 1]  # nosec B101
    metadata = [call.kwargs["usage_metadata"] for call in usage.await_args_list]
    assert [entry["provider_input_count"] for entry in metadata] == sizes  # nosec B101
    for entry in metadata:
        assert entry["provider_request_count"] == 1  # nosec B101
        assert entry["attempt_status"] == ("failed" if cancel else "success")  # nosec B101


async def test_oversized_direct_notes_attempt_fails_before_request_or_accounting() -> None:
    config = notes.ResolvedSemanticConfig(
        provider="google",
        model="text-embedding-004",
        model_revision=None,
        endpoint_origin="https://embeddings.example",
        credential_source="server_default",
        dimensions=2,
    )
    resolver = AsyncMock()
    executor = notes.NotesEmbeddingExecutor(config=config, user_id="7", credential_resolver=resolver)
    with pytest.raises(notes.SemanticEmbeddingSystemError, match="provider_batch_inputs_exceeded"):
        await executor.create(["text"] * 101, provider="google", model=config.model, dimensions=2)
    resolver.assert_not_awaited()
    assert executor.execution_identity().provider_request_count == 0  # nosec B101


@pytest.mark.parametrize("asynchronous", [True, False])
async def test_rejects_short_second_chunk_without_replaying_or_posting_tail(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
) -> None:
    calls = []

    def send(**kwargs: Any) -> httpx.Response:
        calls.append(kwargs["url"])
        n = 2 if len(calls) == 1 else 1
        return httpx.Response(
            200, request=httpx.Request("POST", kwargs["url"]), json={"embeddings": [{"values": [1.0]}] * n}
        )

    monkeypatch.setattr(http_client, "fetch", send)
    monkeypatch.setattr(http_client, "afetch", AsyncMock(side_effect=send))
    req = {"input": ["item"] * 6, "model": "m", "api_key": "fixture", "max_batch_size": 2, "_require_native_http": True}
    adapter = GoogleEmbeddingsAdapter()
    if asynchronous:
        with pytest.raises(EmbeddingsUpstreamError):
            await adapter.aembed(req)
    else:
        with pytest.raises(ChatProviderError):
            adapter.embed(req)
    assert len(calls) == 2 and all(url.endswith(":batchEmbedContents") for url in calls)  # nosec B101


@pytest.mark.parametrize("asynchronous", [True, False])
async def test_scalar_google_text_is_one_request_not_one_input_per_character(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
) -> None:
    sent = []

    def send(**kwargs: Any) -> httpx.Response:
        sent.append((kwargs["url"], kwargs["json"]))
        return httpx.Response(200, request=httpx.Request("POST", kwargs["url"]), json={"embedding": {"values": [0.5]}})

    monkeypatch.setattr(http_client, "fetch", send)
    monkeypatch.setattr(http_client, "afetch", AsyncMock(side_effect=send))
    request = {"input": "sample text", "model": "models/sample", "api_key": "fixture", "_require_native_http": True}
    adapter = GoogleEmbeddingsAdapter()
    result = await adapter.aembed(request) if asynchronous else adapter.embed(request)
    assert result["data"] == [{"index": 0, "embedding": [0.5]}]  # nosec B101
    assert len(sent) == 1  # nosec B101
    assert sent[0][0].endswith("/models/sample:embedContent")  # nosec B101
    assert sent[0][1] == {"content": {"parts": [{"text": "sample text"}]}}  # nosec B101
