"""Tests for sync OpenAI embeddings sub-batching (TASK-13518, Batch 6 S6-sync)."""

from __future__ import annotations
from typing import Any

import pytest

pytestmark = [pytest.mark.unit]


class _Resp:
    def __init__(self, count: int, status: int = 200):
        import json as _json

        self.status_code = status
        self.text = "err"
        self._json = {"data": [{"index": i, "embedding": [float(i)]} for i in range(count)]}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_sync_splits_at_2048(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.LLM_Calls import chat_calls

    posts: list[list[str]] = []

    def fake_post(self_session, url, headers=None, json=None, timeout=None):
        posts.append(list(json["input"]))
        return _Resp(len(json["input"]))

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.chat_calls.create_session_with_retries",
        lambda total=1: type("S", (), {"post": fake_post, "close": lambda self: None})(),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.chat_calls._resolve_openai_embeddings_api_key",
        lambda model, cfg, loaded: "test-key",
    )
    texts = [f"t{i}" for i in range(5000)]
    result = chat_calls.get_openai_embeddings_batch(
        texts, "text-embed-test", app_config={"openai_api": {"key": "k"}}
    )
    assert [len(p) for p in posts] == [2048, 2048, 904]
    assert len(result) == 5000
    assert result[0] == [0.0] and result[4999] == [903.0]
