"""Exercise the synchronous provider boundary from the mounted generation routes."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core.AuthNZ import llm_provider_overrides as policy
from tldw_Server_API.app.core.LLM_Calls import adapter_utils, gateway
from tldw_Server_API.app.core.LLM_Calls.providers import anthropic_adapter as anthropic
from tldw_Server_API.app.core.Slides import slides_generator
from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase
from tldw_Server_API.tests.Slides.test_slides_api import slides_client_with_sources as slides_client_with_sources

MODEL = "claude-sonnet-4-6"
GENERATE = "/api/v1/slides/generate"


@pytest.fixture
def provider(monkeypatch):
    """Exercise the real chat gateway and adapter with offline credentials and HTTP."""
    monkeypatch.setattr(policy, "_get_healthy_override_snapshot", lambda _provider=None: {})
    monkeypatch.setattr(slides_generator, "is_test_mode", lambda: False)
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setattr(
        gateway, "discover_provider_models", lambda *a, **kw: SimpleNamespace(status="ready", models=(MODEL,))
    )
    monkeypatch.setattr(
        adapter_utils, "ensure_app_config", lambda *a, **kw: {"anthropic_api": {"api_key": "fixture", "model": MODEL}}
    )
    monkeypatch.setattr(adapter_utils, "resolve_provider_api_key_from_config", lambda *a, **kw: "fixture")
    stub = SimpleNamespace(payloads=[], entered=threading.Event(), release=threading.Event(), status=200)
    stub.release.set()

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        stub.payloads.append(payload)
        stub.thread = threading.get_ident()
        stub.entered.set()
        if not stub.release.wait(5):
            raise RuntimeError("Provider was never released")
        if stub.status != 200:
            return httpx.Response(stub.status, json={"error": "private provider detail"})
        if payload.get("stream"):
            return httpx.Response(
                200,
                text='data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}\n\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
            )
        deck = {
            "title": "Blueprint Deck",
            "slides": [{"order": 0, "layout": "title", "title": "Deck", "content": "Ready"}],
        }
        return httpx.Response(
            200,
            json={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": json.dumps(deck)}],
                "stop_reason": "end_turn",
            },
        )

    monkeypatch.setattr(
        anthropic, "http_client_factory", lambda **kw: httpx.Client(transport=httpx.MockTransport(respond), **kw)
    )
    return stub


def test_generation_delivers_style_and_schema_separately_from_source(slides_client_with_sources, provider):
    client, _, _ = slides_client_with_sources
    result = client.post(
        GENERATE,
        json={
            "prompt": "SOURCE-MARKER",
            "provider": "anthropic",
            "model": MODEL,
            "visual_style_id": "notebooklm-blueprint",
            "visual_style_scope": "builtin",
        },
    )
    assert result.status_code == 200, result.text  # nosec B101
    (payload,) = provider.payloads
    assert "Output valid JSON:" in payload["system"]  # nosec B101
    assert "Visual style preset: Blueprint." in payload["system"]  # nosec B101
    assert "Cyan grid blueprint" in payload["system"]  # nosec B101
    assert "SOURCE-MARKER" not in payload["system"]  # nosec B101
    assert payload["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Source material:\nSOURCE-MARKER"}]}
    ]  # nosec B101


@pytest.mark.parametrize("stream", [False, True])
def test_system_argument_precedes_distinct_role_text(provider, stream):
    request = {
        "model": MODEL,
        "system_message": "Explicit",
        "messages": [
            {"role": "system", "content": "Explicit"},
            {"role": "system", "content": "Other"},
            {"role": "user", "content": "First"},
            {"role": "system", "content": "Other"},
            {"role": "assistant", "content": "Reply"},
            {"role": "system", "content": "Last"},
            {"role": "user", "content": "Next"},
        ],
    }
    original = deepcopy(request)
    adapter = anthropic.AnthropicAdapter()
    if stream:
        list(adapter.stream(request))
    else:
        adapter.chat(request)
    (payload,) = provider.payloads
    assert payload["system"] == "Explicit\n\nOther\n\nLast"  # nosec B101
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]  # nosec B101
    assert request == original  # nosec B101


def test_duplicate_system_text_keeps_role_block_metadata(provider):
    """Deduplication must keep a typed block when explicit text came first."""
    block = {"type": "text", "text": "Base", "cache_control": {"type": "ephemeral"}}
    request = {
        "model": MODEL,
        "system_message": "Base",
        "messages": [{"role": "system", "content": [block]}, {"role": "user", "content": "Ask"}],
    }
    anthropic.AnthropicAdapter().chat(request)
    (payload,) = provider.payloads
    assert payload["system"] == [block]


def test_system_blocks_preserve_metadata_and_support_cache_intent(provider):
    base = {"type": "text", "text": "Base", "cache_control": {"type": "ephemeral"}}
    added = {"type": "text", "text": "Added"}
    request = {
        "model": MODEL,
        "system_message": [base],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Base"}, added]},
            {"role": "user", "content": "Ask"},
        ],
        "billing_prompt_cache_intent": {
            "enabled": True,
            "scope": ["system"],
            "ttl_seconds": 3600,
            "provider_hint": {"anthropic": {"max_cache_breakpoints": 1}},
        },
    }
    original = deepcopy(request)
    anthropic.AnthropicAdapter().chat(request)
    (payload,) = provider.payloads
    assert payload["system"] == [base, {**added, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]  # nosec B101
    assert request == original  # nosec B101


@pytest.mark.parametrize(
    ("source", "fields", "marker"),
    [
        ("prompt", {"prompt": "Topic"}, "Topic"),
        ("chat", {"conversation_id": "conv_1"}, "Summary points"),
        ("media", {"media_id": 1}, "Transcript marker"),
        ("notes", {"note_ids": ["note_1"]}, "Content 1"),
        ("rag", {"query": "Risks"}, "Doc content"),
    ],
)
def test_generation_releases_loop_and_persists_on_owner_only_after_success(
    source, fields, marker, slides_client_with_sources, provider, monkeypatch
):
    client, _, media = slides_client_with_sources
    created = []
    create = SlidesDatabase.create_presentation

    def track_create(db, **kwargs):
        created.append((db.client_id, threading.get_ident()))
        return create(db, **kwargs)

    def transcript(db_instance, media_id):
        assert db_instance is media and media_id == 1  # nosec B101
        return "Transcript marker"

    async def rag(config):
        assert config.scope.user_id == "1"  # nosec B101
        return SimpleNamespace(documents=[SimpleNamespace(content="Doc content", metadata={})])

    monkeypatch.setattr(SlidesDatabase, "create_presentation", track_create)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.media_db.legacy_reads.get_latest_transcription", transcript
    )
    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.run_rag_pipeline", rag)

    @client.app.get("/loop-thread")
    async def probe() -> int:
        return threading.get_ident()

    url = GENERATE if source == "prompt" else f"{GENERATE}/from-{source}"
    body = {**fields, "provider": "anthropic", "model": MODEL}
    provider.release.clear()
    # The context-managed TestClient shares one event loop between requests.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.post, url, json=body)
        try:
            if not provider.entered.wait(5):
                pytest.fail(f"Provider was never reached: {future.result(timeout=1).text}")
            owner = client.get("/loop-thread").json()
            assert owner != provider.thread  # nosec B101
            assert not future.done() and not created  # nosec B101
        finally:
            provider.release.set()
        response = future.result(timeout=5)
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["title"] == "Blueprint Deck"  # nosec B101
    assert response.json()["source_type"] == source  # nosec B101
    assert marker in provider.payloads[0]["messages"][0]["content"][0]["text"]  # nosec B101
    assert created == [("1", owner)]  # nosec B101

    provider.status = 503
    error = client.post(url, json=body)
    assert error.status_code == 500  # nosec B101
    assert error.json() == {"detail": "Failed to generate presentation"}  # nosec B101
    assert created == [("1", owner)]  # nosec B101
