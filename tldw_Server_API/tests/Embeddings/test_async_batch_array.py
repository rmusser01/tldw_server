"""Tests for array-input embedding batching (TASK-13518, Batch 6 Stage 6)."""

from __future__ import annotations

from typing import Any

import pytest

from tldw_Server_API.app.core.Embeddings.async_embeddings import (
    AsyncOpenAIProvider,
    EmbeddingProviderError,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


class _RecordingPool:
    def __init__(self, vectors_per_text: int = 3):
        self.requests: list[dict[str, Any]] = []

    async def request(self, method: str, url: str, headers: dict, json_data: dict = None, **kw):
        import json as _json

        payload = json_data if json_data is not None else kw.get("json", {})
        self.requests.append({"method": method, "url": url, "json": payload})

        class _Resp:
            status = 200
            text = _json.dumps(
                {
                    "data": [
                        {"index": i, "embedding": [float(i), 1.0, 2.0]}
                        for i in range(len(payload["input"]))
                    ]
                }
            )

        return _Resp()


class _Provider(AsyncOpenAIProvider):
    provider_name = "openai"

    def __init__(self):
        self.api_key = "test-key"
        self.base_url = "https://api.test/v1"
        from types import SimpleNamespace

        self._pool = _RecordingPool()
        self.pool_manager = SimpleNamespace(get_pool=lambda name: self._pool)
        self.metrics = SimpleNamespace(
            log_request=lambda *a, **k: None, log_error=lambda *a, **k: None
        )


@pytest.mark.asyncio
async def test_250_texts_three_array_requests_in_order():
    provider = _Provider()
    texts = [f"text-{i}" for i in range(250)]
    result = await provider.create_embeddings_batch(texts, "text-embed-test")
    assert len(result) == 250
    pool = provider._pool
    assert len(pool.requests) == 3
    sizes = [len(r["json"]["input"]) for r in pool.requests]
    assert sizes == [100, 100, 50]
    assert all(isinstance(r["json"]["input"], list) for r in pool.requests)
    assert result[0] == [0.0, 1.0, 2.0]
    assert result[249] == [49.0, 1.0, 2.0]


@pytest.mark.asyncio
async def test_array_failure_falls_back_to_per_text():
    provider = _Provider()

    class _FailingArrayPool:
        calls = 0

        async def request(self, method: str, url: str, headers: dict, json_data: dict = None, **kw):
            json = json_data if json_data is not None else kw.get("json", {})
            _FailingArrayPool.calls += 1
            if isinstance(json.get("input"), list):
                class _Bad:
                    status = 400
                    text = "bad"

                return _Bad()
            class _Ok:
                status = 200
                text = __import__("json").dumps({"data": [{"index": 0, "embedding": [9.0]}]})

            return _Ok()

    provider.pool_manager = type("P", (), {"get_pool": lambda self, name: _FailingArrayPool()})()

    async def fake_single(text, model, user_id, **kwargs):
        return [9.0]

    provider.create_embedding = fake_single
    result = await provider.create_embeddings_batch(["a", "b"], "m")
    assert result == [[9.0], [9.0]]
    # 1 array attempt recorded on the pool; per-text fallback ran via the
    # patched create_embedding (verified by the [9.0] results).
    assert _FailingArrayPool.calls == 1
