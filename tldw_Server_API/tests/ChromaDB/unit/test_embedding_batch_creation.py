"""Verify ordered batching at the current provider dispatch boundary."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Embeddings import request_execution as execution
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ResolvedByokCredentials


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embedding_batch_creation_with_patched_provider(monkeypatch):
    """Split a request without reordering rows or marking the same usage twice."""
    touch = AsyncMock()
    credentials = ResolvedByokCredentials(
        provider="openai",
        api_key=None,
        app_config=None,
        credential_fields={},
        source="server",
        allowlisted=True,
        _touch_cb=touch,
    )
    texts = [str(i) for i in range(5)]
    provider = AsyncMock(side_effect=lambda **kw: [[float(t), 1.0] for t in kw["texts"]])
    monkeypatch.setattr(execution._runtime, "MAX_BATCH_SIZE", 2)
    monkeypatch.setattr(execution._runtime, "create_embeddings_batch_async", provider)

    vectors = await execution._create_owned_provider_batches(
        texts,
        provider="openai",
        model="text-embedding-ada-002",
        dimensions=2,
        credentials=credentials,
        metadata=None,
    )

    assert [c.kwargs["texts"] for c in provider.await_args_list] == [texts[:2], texts[2:4], texts[4:]]
    assert vectors == [[float(i), 1.0] for i in range(5)]
    touch.assert_awaited_once()
