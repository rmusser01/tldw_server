"""Trusted accounting and per-batch retry behavior for transcript segmentation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Embeddings import engine_execution, provider_runtime
from tldw_Server_API.app.core.Embeddings.request_batching import EmbeddingsRateLimitError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Transcript_TreeSegmentation as tree
from tldw_Server_API.tests.Audio.test_audio_transcriptions_hotwords import (
    TEST_API_KEY,
    _make_wav_bytes,
    _setup_stubbed_audio_app,
)

_CONFIG = {"EMBEDDING_BATCH_SIZE": 2, "UTTERANCE_EXPANSION_WIDTH": 0}
_ENTRIES = [{"composite": str(i)} for i in range(5)]


def _embed(mode: str, embedder: tree.EmbedderCallable) -> tree.TreeSegmenter:
    if mode == "async":
        return asyncio.run(tree.TreeSegmenter.create_async(_CONFIG, _ENTRIES, embedder))
    return tree.TreeSegmenter(_CONFIG, _ENTRIES, embedder)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["sync", "async", "blocking"])
def test_only_last_batch_retries_in_order(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider bridge and both entry points retain earlier successes."""
    calls = []

    def respond(chunks: list[str]) -> list[list[float]]:
        calls.append(chunks)
        if len(calls) == 3:
            raise ConnectionError("unavailable")
        return [[float(chunk)] for chunk in chunks]

    async def custom(chunks: list[str]) -> list[list[float]]:
        return respond(chunks)

    if mode == "blocking":
        monkeypatch.setattr(tree, "create_embeddings_batch_blocking", lambda chunks, *_: respond(chunks))
        segmenter = tree.TreeSegmenter(_CONFIG, _ENTRIES)
    else:
        segmenter = _embed(mode, custom)
    assert calls == [["0", "1"], ["2", "3"], ["4"], ["4"]]
    assert [block["embedding"] for block in segmenter.blocks] == [[float(i)] for i in range(5)]


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_short_and_surplus_batches_cannot_cancel_out(mode: str) -> None:
    """Totals are insufficient to prove each utterance kept its own vector."""

    async def wrong_count(chunks: list[str]) -> list[list[float]]:
        count = {"0": 1, "2": 3, "4": 1}[chunks[0]]
        return [[1.0]] * count

    with pytest.raises(ValueError, match="Embedding count mismatch"):
        _embed(mode, wrong_count)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_failed_batch_preserves_last_provider_error(mode: str) -> None:
    calls = []
    failure = ConnectionError("provider unavailable")

    async def custom(chunks: list[str]) -> list[list[float]]:
        calls.append(chunks)
        if "2" in chunks:
            raise failure
        return [[1.0] for _ in chunks]

    with pytest.raises(ConnectionError) as caught:
        _embed(mode, custom)
    assert caught.value is failure
    assert calls == [["0", "1"], ["2", "3"], ["2", "3"]]


@pytest.mark.integration
@pytest.mark.parametrize("optional", [True, False], ids=["transcribe", "standalone"])
@pytest.mark.parametrize("denied", [False, True], ids=["retry", "quota"])
def test_audio_charges_only_authenticated_user(
    monkeypatch: pytest.MonkeyPatch, bypass_api_limits: Callable, optional: bool, denied: bool
) -> None:
    """Both mounted routes attribute retries and stop dispatching on a 429."""
    app, _ = _setup_stubbed_audio_app(monkeypatch)
    calls = []
    principal = app.dependency_overrides[get_auth_principal]

    async def submit(*, texts: list[str], metadata: dict | None, **_: Any) -> list[list[float]]:
        calls.append((metadata or {}).get("user_id"))
        if denied:
            raise EmbeddingsRateLimitError("quota", retry_after=9)
        if len(calls) == 1:
            raise HTTPException(status_code=503, detail="temporary")
        return [[1.0] for _ in texts]

    # Exercise runtime validation, quota conversion and retries through the same engine boundary.
    monkeypatch.setattr(engine_execution, "submit_texts", submit)
    monkeypatch.setattr(provider_runtime, "get_or_create_circuit_breaker", lambda provider: None)

    def authenticate(owner: int) -> None:
        user = User(id=owner, username=f"user-{owner}")

        async def auth() -> Any:
            return (await principal()).model_copy(update={"user_id": user.id})

        app.dependency_overrides[get_auth_principal] = auth
        app.dependency_overrides[get_request_user] = lambda: user

    with bypass_api_limits(app), TestClient(app, headers={"X-API-KEY": TEST_API_KEY}) as client:
        for owner in (72, 81):
            calls.clear()
            monkeypatch.setattr(provider_runtime, "embedding_cache", provider_runtime.TTLCache())
            authenticate(owner)
            if optional:
                response = client.post(
                    "/api/v1/audio/transcriptions",
                    data={
                        "model": "vibevoice-asr",
                        "response_format": "json",
                        "segment": "true",
                        "user_id": "999",
                        "seg_embeddings_provider": "huggingface",
                        "seg_embeddings_model": "sentence-transformers/all-MiniLM-L6-v2",
                    },
                    files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
                )
            else:
                response = client.post(
                    "/api/v1/audio/segment/transcript",
                    json={
                        "entries": _ENTRIES,
                        "user_id": "999",
                        "K": 1,
                        "embeddings_provider": "huggingface",
                        "embeddings_model": "sentence-transformers/all-MiniLM-L6-v2",
                    },
                )
            assert response.status_code == (429 if denied and not optional else 200), response.text
            if optional:
                assert ("segmentation" in response.json()) is not denied
            elif denied:
                assert response.headers["Retry-After"] == "9"
            assert calls == [str(owner)] * (1 if denied else 2)
