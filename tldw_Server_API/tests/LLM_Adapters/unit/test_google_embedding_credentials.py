"""Check credentials at the native Google HTTP boundary, including failed calls."""

from __future__ import annotations

import logging
from io import StringIO
from typing import Any

import httpx
import pytest
from loguru import logger

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.exceptions import ChatProviderError
from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import (
    GoogleEmbeddingsAdapter,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("inputs", "resolved", "method", "extra_payload", "expected_calls"),
    [
        ("one", False, "embedContent", {}, 1),
        (["one", "two"], False, "batchEmbedContents", {}, 1),
        (["one", "two"], False, "embedContent", {"max_batch_size": 1}, 2),
        (["one", "two"], True, "batchEmbedContents", {}, 1),
    ],
    ids=["scalar", "list", "single_only_list", "batch"],
)
@pytest.mark.parametrize("status", [200, 403])
def test_native_google_auth_stays_in_headers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    inputs: str | list[str],
    resolved: bool,
    method: str,
    extra_payload: dict[str, Any],
    expected_calls: int,
    status: int,
) -> None:
    """Even an upstream error that echoes the key must remain private."""
    monkeypatch.setenv("LLM_EMBEDDINGS_NATIVE_HTTP_GOOGLE", "1")
    monkeypatch.setenv("GOOGLE_EMBEDDINGS_QUERY_KEY_FALLBACK", "1")
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    sentinel = "fixture-google-credential"
    sent: list[httpx.Request] = []

    def fetch(**kwargs: Any) -> httpx.Response:
        request = httpx.Request(kwargs["method"], kwargs["url"], params=kwargs.get("params"), headers=kwargs["headers"])
        sent.append(request)
        if status == 403:
            return httpx.Response(
                status, request=request, text=sentinel, extensions={"reason_phrase": sentinel.encode()}
            )
        if method == "batchEmbedContents":
            return httpx.Response(status, request=request, json={"embeddings": [{"values": [0.1]}, {"values": [0.2]}]})
        return httpx.Response(status, request=request, json={"embedding": {"values": [0.1]}})

    monkeypatch.setattr(http_client, "fetch", fetch)
    payload: dict[str, Any] = {
        "model": "text-embedding-004",
        "input": inputs,
        "api_key": sentinel,
        "credentials_resolved": resolved,
        **extra_payload,
    }
    if resolved:
        from tldw_Server_API.app.core.Provider_Credentials.byok_config import (
            runtime_base_url_override_provenance,
        )

        payload.update(
            base_url="https://generativelanguage.googleapis.com/v1",
            _runtime_base_url_override=runtime_base_url_override_provenance(),
        )
    output = StringIO()
    sink = logger.add(output, level="TRACE")
    try:
        with caplog.at_level(logging.DEBUG):
            if status == 403:
                with pytest.raises(ChatProviderError) as caught:
                    GoogleEmbeddingsAdapter().embed(payload)
                assert sentinel not in str(caught.value)
                assert caught.value.__cause__ is None
                assert caught.value.__context__ is None
            else:
                rows = GoogleEmbeddingsAdapter().embed(payload)["data"]
                expected = (
                    [[0.1], [0.2]]
                    if method == "batchEmbedContents"
                    else [[0.1]] * (1 if isinstance(inputs, str) else 2)
                )
                assert rows == [{"index": i, "embedding": vector} for i, vector in enumerate(expected)]
    finally:
        logger.remove(sink)

    assert len(sent) == (expected_calls if status == 200 else 1)
    for request in sent:
        assert request.url.path.endswith(f":{method}")
        assert not request.url.query
        assert sentinel not in str(request.url)
        assert request.headers["x-goog-api-key"] == sentinel
    assert sentinel not in caplog.text
    assert sentinel not in output.getvalue()
