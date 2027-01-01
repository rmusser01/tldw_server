"""Two requests in one clock tick are two requests; Windows' clock advances only every 15.6 ms."""

from __future__ import annotations

import time
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor

pytestmark = [pytest.mark.asyncio, pytest.mark.rate_limit]

_CORE = "tldw_Server_API.app.core."
_AUTH_REQUEST = SimpleNamespace(state=SimpleNamespace(), app=SimpleNamespace(state=SimpleNamespace()), url=None)


@pytest.mark.parametrize(
    ("module", "getter", "limiter", "kwargs"),
    [
        (
            _CORE + "Chat.rate_limiter", "_get_chat_rg_governor", "_maybe_enforce_with_rg_chat",
            {"user_id": "42", "conversation_id": None, "estimated_tokens": 1},
        ),
        (
            _CORE + "Character_Chat.character_rate_limiter", "_get_character_rg_governor",
            "_maybe_enforce_with_rg_character", {"user_id": 42, "operation": "send", "policy_id": "p"},
        ),
        (
            _CORE + "Embeddings.rate_limiter", "_get_embeddings_rg_governor", "_maybe_enforce_with_rg",
            {"user_id": "42", "cost": 1, "tokens_units": 1},
        ),
        (
            _CORE + "Embeddings.Embeddings_Server.Embeddings_Create", "_get_embeddings_server_rg_governor",
            "_maybe_enforce_with_rg_embeddings_server_async", {},
        ),
        (
            _CORE + "Evaluations.user_rate_limiter", "_get_evaluations_rg_governor", "_maybe_enforce_with_rg_evaluations",
            {"user_id": "42", "endpoint": "e", "is_batch": False, "tokens_requested": 1, "policy_id": "p"},
        ),
        (
            _CORE + "MCP_unified.auth.rate_limiter", "_get_mcp_rg_governor", "_maybe_enforce_with_rg_mcp",
            {"key": "user:42", "category": "read"},
        ),
        (
            _CORE + "Web_Scraping.enhanced_web_scraping", "_get_web_scraping_rg_governor",
            "_maybe_enforce_with_rg_web_scraping", {},
        ),
        (
            "tldw_Server_API.app.api.v1.endpoints.auth", "_get_auth_endpoint_rg_governor", "_reserve_auth_rg_requests",
            {"request": _AUTH_REQUEST, "policy_id": "p", "entity": "ip:192.0.2.1"},
        ),
    ],
    ids=["chat", "character", "embeddings", "embeddings-server", "evaluations", "mcp", "web-scraping", "auth"],
)
async def test_second_request_in_one_clock_tick_is_charged(
    monkeypatch: pytest.MonkeyPatch, module: str, getter: str, limiter: str, kwargs: dict
) -> None:
    owner = import_module(module)
    one_per_minute = {"requests": {"rpm": 1}, "tokens": {"per_min": 1}}
    names = (
        "p", "chat.default", "embeddings.default", "embeddings_server.default", "mcp.read", "mcp.default",
        "web_scraping.default",
    )
    governor = MemoryResourceGovernor(policies=dict.fromkeys(names, one_per_minute))
    monkeypatch.setattr(owner, getter, AsyncMock(return_value=governor))
    monkeypatch.setattr(time, "time_ns", lambda: 1_700_000_000_000_000_000)

    decisions = [await getattr(owner, limiter)(**kwargs) for _ in range(2)]

    allowed = [decision["allowed"] if isinstance(decision, dict) else decision[0] for decision in decisions]
    assert allowed == [True, False]  # nosec B101
