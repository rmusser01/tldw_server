"""Regression coverage for bounded work on the writing tokenizer routes."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints import writing
from tldw_Server_API.app.core.LLM_Calls.tokenizer_resolver import (
    CohereTokenizerHTTPAdapter,
    ProviderNativeTokenizerHTTPAdapter,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def deps():
    """Let requests reach the provider boundary without touching shared state."""
    return {
        "current_user": SimpleNamespace(id=1),
        "rate_limiter": SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {}))),
    }


@pytest.mark.parametrize("use_map", [True, False])
@pytest.mark.parametrize("requested", ["model-1", "model-90"])
async def test_inventory_results_include_skipped_models_without_reprobing(monkeypatch, deps, use_map, requested):
    models = [f"model-{i}" for i in range(100)]
    skip = "Tokenizer probe skipped: catalog model is not explicitly configured"
    entries = [
        {
            "name": name,
            "tokenizer_available": i < 10,
            "tokenizer": "native" if i < 10 else None,
            "tokenizer_kind": "provider-native" if i < 10 else None,
            "detokenize_available": i < 10,
            "count_accuracy": "exact" if i < 10 else "unavailable",
            "strict_mode_effective": True,
            "tokenization_error": None if i < 10 else skip,
        }
        for i, name in enumerate(models)
    ]
    provider: dict[str, object] = {"name": "llama", "models": models}
    if use_map:
        provider["tokenizers"] = {
            item["name"]: {
                "available": item["tokenizer_available"],
                "tokenizer": item["tokenizer"],
                "kind": item["tokenizer_kind"],
                "detokenize": item["detokenize_available"],
                "count_accuracy": item["count_accuracy"],
                "strict_mode_effective": True,
                "error": item["tokenization_error"],
            }
            for item in entries
        }
    else:
        provider["models_info"] = entries
    monkeypatch.setattr(writing, "get_configured_providers_async", AsyncMock(return_value={"providers": [provider]}))
    monkeypatch.setattr(writing, "_resolve_tokenizer_details", lambda *_: pytest.fail("unexpected provider probe"))
    response = await writing.get_writing_capabilities(
        provider="llama.cpp", model=requested, include_providers=True, **deps
    )
    support = response.providers[0].tokenizers
    assert len(support) == 100
    assert sum(item.error == skip for item in support.values()) == 90
    assert response.requested.tokenizer_available == support[requested].available
    assert response.requested.tokenization_error == support[requested].error
    assert response.requested.detokenize_available == support[requested].detokenize
    assert response.requested.strict_mode_effective


async def test_missing_requested_probe_leaves_loop_responsive(monkeypatch, deps):
    heartbeat = threading.Event()
    loop = asyncio.get_running_loop()

    def resolve(*_):
        loop.call_soon_threadsafe(heartbeat.set)
        assert heartbeat.wait(1), "blocked event loop"
        return object(), "native", "provider-native", "remote", True, "exact", False

    monkeypatch.setattr(writing, "_resolve_tokenizer_details", resolve)
    response = await writing.get_writing_capabilities(provider="llama", model="new", include_providers=False, **deps)
    assert response.requested.tokenizer_available


async def test_missing_requested_probe_obeys_deadline(monkeypatch, deps):
    monkeypatch.setattr(writing, "_SUPPORT_TIMEOUT_SECONDS", 0.01, raising=False)
    release = threading.Event()

    def wait_for_provider(*_):
        release.wait(1)
        return object(), "native", "provider-native", "remote", True, "exact", False

    monkeypatch.setattr(writing, "_resolve_tokenizer_details", wait_for_provider)
    try:
        response = await writing.get_writing_capabilities(
            provider="llama", model="new", include_providers=False, **deps
        )
        assert not response.requested.tokenizer_available
        assert response.requested.tokenization_error == writing.TOKENIZER_UNAVAILABLE_DETAIL
    finally:
        release.set()


@pytest.fixture
def remote(monkeypatch):
    """Simulate an HTTP adapter without performing actual network requests."""

    def install(handler, cls=ProviderNativeTokenizerHTTPAdapter):
        adapter = cls(base_url="http://fixture.invalid", model="test", api_key="")
        monkeypatch.setattr(adapter, "_request_json", lambda paths, payload: handler(payload))
        monkeypatch.setattr(
            writing,
            "_resolve_tokenizer_details",
            lambda *_: (adapter, "remote", "provider-native", "test.http.tokenize", True, "exact", False),
        )

    return install


async def test_repeated_ids_use_one_piece_and_one_sequence_decode(remote, deps):
    calls = []

    def handle(payload):
        calls.append(payload["tokens"])
        return {"content": "x" * len(payload["tokens"])}

    remote(handle)
    ids = [7] * 100
    response = await writing.detokenize_writing_tokens(
        writing.WritingDetokenizeRequest(provider="llama", model="test", ids=ids), **deps
    )
    assert response.strings == ["x"] * 100
    assert response.text == "x" * 100
    assert sorted(calls, key=len) == [[7], ids]


@pytest.mark.parametrize("provider", ["llama", "cohere"])
async def test_native_tokenization_uses_returned_pieces(remote, deps, provider):
    calls = []

    def handle(payload):
        calls.append(payload)
        if "tokens" in payload:
            return {"text": "extra lookup"}
        if provider == "cohere":
            return {"tokens": [9, 3, 9], "token_strings": ["A", " B", "A"]}
        return (
            {"tokens": [{"id": 9, "piece": "A"}, {"id": 3, "piece": " B"}, {"id": 9, "piece": "A"}]}
            if payload.get("with_pieces")
            else {"tokens": [9, 3, 9]}
        )

    remote(handle, CohereTokenizerHTTPAdapter if provider == "cohere" else ProviderNativeTokenizerHTTPAdapter)
    response = await writing.tokenize_writing_text(
        writing.WritingTokenizeRequest(provider=provider, model="test", text="A BA"), **deps
    )
    assert response.ids == [9, 3, 9]
    assert response.strings == ["A", " B", "A"]
    assert len(calls) == 1


async def test_tokenize_ids_only_disables_pieces(remote, deps):
    def handle(payload):
        assert not payload["with_pieces"]
        return {"tokens": [7] * 100}

    remote(handle)
    response = await writing.tokenize_writing_text(
        writing.WritingTokenizeRequest(
            provider="llama", model="test", text="x" * 100, options={"include_strings": False}
        ),
        **deps,
    )
    assert response.strings is None


async def test_detokenize_uses_batch_pieces_and_preserves_full_text(remote, deps):
    calls = []

    def handle(payload):
        calls.append(payload)
        return {"content": "é", "pieces": ["�", "�"]}

    remote(handle)
    response = await writing.detokenize_writing_tokens(
        writing.WritingDetokenizeRequest(provider="llama", model="test", ids=[3, 4]), **deps
    )
    assert response.strings == ["�", "�"]
    assert response.text == "é"
    assert len(calls) == 1


async def test_unbatched_remote_work_is_bounded_without_losing_text(remote, deps):
    calls = []

    def handle(payload):
        calls.append(payload)
        return {"content": "full text"}

    remote(handle)
    response = await writing.detokenize_writing_tokens(
        writing.WritingDetokenizeRequest(provider="llama", model="test", ids=list(range(1000))), **deps
    )
    assert response.text == "full text"
    assert response.strings is None
    assert response.meta.warnings
    assert len(calls) == 1


async def test_batch_decode_uses_singletons_in_first_seen_order(monkeypatch, deps):
    batches = []

    class BatchTokenizer:
        def decode(self, ids):
            assert ids == [3, 4, 3]
            return "é!"

        def decode_batch(self, sequences):
            batches.append(sequences)
            return ["first", "second"]

    monkeypatch.setattr(
        writing,
        "_resolve_tokenizer_details",
        lambda *_: (BatchTokenizer(), "fixture", "provider-native", "custom", True, "exact", False),
    )
    response = await writing.detokenize_writing_tokens(
        writing.WritingDetokenizeRequest(provider="custom", model="test", ids=[3, 4, 3]), **deps
    )
    assert batches == [[[3], [4]]]
    assert response.strings == ["first", "second", "first"]
    assert response.text == "é!"


async def test_inventory_errors_remain_sanitized(monkeypatch, deps):
    provider = {
        "name": "llama",
        "models": ["model"],
        "tokenizers": {"model": {"available": False, "error": "failed at /private/tokenizer.json"}},
    }
    monkeypatch.setattr(writing, "get_configured_providers_async", AsyncMock(return_value={"providers": [provider]}))
    response = await writing.get_writing_capabilities(provider="llama", model="model", include_providers=True, **deps)
    assert response.requested.tokenization_error == writing.TOKENIZER_UNAVAILABLE_DETAIL
    assert response.providers[0].tokenizers["model"].error == writing.TOKENIZER_UNAVAILABLE_DETAIL


async def test_remote_fallback_handles_incomplete_pieces_and_repeated_ids(remote, deps):
    calls = []

    def handle(payload):
        if "tokens" not in payload:
            return {"tokens": [{"id": 2, "piece": [195]}, {"id": 3, "piece": [169]}, {"id": 2, "piece": [195]}]}
        calls.append(payload["tokens"])
        return {"content": str(payload["tokens"][0])}

    remote(handle)
    response = await writing.tokenize_writing_text(
        writing.WritingTokenizeRequest(provider="llama", model="test", text="é"), **deps
    )
    assert response.strings == ["2", "3", "2"]
    assert calls == [[2], [3]]


async def test_fallback_stops_scheduling_pieces_after_timeout(remote, deps, monkeypatch):
    release = threading.Event()
    calls = []
    monkeypatch.setattr(writing, "_PIECE_TIMEOUT_SECONDS", 0.05)

    def handle(payload):
        if "tokens" not in payload:
            return {"tokens": [2, 3, 4]}
        calls.append(payload["tokens"])
        release.wait(1)
        return {"content": "late"}

    remote(handle)
    try:
        response = await writing.tokenize_writing_text(
            writing.WritingTokenizeRequest(provider="llama", model="test", text="é"), **deps
        )
        assert response.ids == [2, 3, 4]
        assert response.strings is None
        assert response.meta.warnings
        assert len(calls) <= 1
    finally:
        release.set()


async def test_missing_requested_probe_budget_starts_after_provider_inventory(monkeypatch, deps):
    monkeypatch.setattr(writing, "_SUPPORT_TIMEOUT_SECONDS", 0.05, raising=False)
    probed: list[tuple[str, str]] = []

    async def slow_inventory(**_kwargs):
        await asyncio.sleep(0.08)
        return {"providers": [{"name": "llama", "models": ["listed"], "tokenizers": {}}]}

    def resolve(provider, model):
        probed.append((provider, model))
        return object(), "native", "provider-native", "remote", True, "exact", False

    monkeypatch.setattr(writing, "get_configured_providers_async", slow_inventory)
    monkeypatch.setattr(writing, "_resolve_tokenizer_details", resolve)
    response = await writing.get_writing_capabilities(
        provider="llama", model="missing-model", include_providers=True, **deps
    )
    assert probed == [("llama", "missing-model")]
    assert response.requested.tokenizer_available is True
