"""Slow provider discovery must not block either auto-routing event loop, and both
endpoints hand the decision to the shared selector."""

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, chat
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select

pytestmark = pytest.mark.unit


class _Reached(Exception):
    """Raised by a spy so no routing work runs."""


def _stop(**kwargs: Any) -> None:
    raise _Reached


def _stub_discovery(monkeypatch: pytest.MonkeyPatch, module: Any, listing: Any) -> None:
    monkeypatch.setattr(module, "get_llm_provider_overrides_snapshot", lambda: {})
    monkeypatch.setattr(module, "get_configured_providers", listing)
    # Stop the shared selector at its first step; the caller's glue has already run.
    monkeypatch.setattr(auto_select, "resolve_routing_policy", _stop)


async def _call_chat() -> Any:
    resolve_chat: Any = chat._resolve_auto_chat_routing_decision
    return await resolve_chat(
        SimpleNamespace(model="auto", routing=None),
        request=None, sticky_store=None, current_user=None,
        request_id=None, credential_runtime=None,
    )


async def _call_character() -> Any:
    resolve_character: Any = character_chat_sessions._resolve_auto_character_chat_routing_decision
    body = SimpleNamespace(
        model="auto", routing=None, tools=None, stream=False,
        include_character_context=False, directed_character_id=None,
        append_user_message=None,
    )
    return await resolve_character(
        chat_id="synthetic", body=body, raw_provider=None,
        formatted_messages=[], sticky_store=None, current_user=None,
        credential_runtime=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "character"])
async def test_auto_routing_discovery_runs_off_event_loop(
    monkeypatch: pytest.MonkeyPatch, surface: str,
) -> None:
    module = chat if surface == "chat" else character_chat_sessions
    event_loop_thread = threading.get_ident()
    discovered = []

    def listing() -> dict[str, Any]:
        discovered.append(threading.get_ident())
        assert discovered[-1] != event_loop_thread
        return {"providers": [], "default_provider": "openai"}

    _stub_discovery(monkeypatch, module, listing)
    with pytest.raises(_Reached):
        await (_call_chat() if surface == "chat" else _call_character())
    await asyncio.sleep(0)
    assert len(discovered) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "context_keys", "scope"),
    [
        ("chat", {"stream", "response_format"}, None),
        ("character_chat", {"stream", "include_character_context", "directed_character_id"}, "synthetic"),
    ],
)
async def test_auto_routing_calls_select_auto_route(
    monkeypatch: pytest.MonkeyPatch, surface: str, context_keys: set[str], scope: str | None,
) -> None:
    module = chat if surface == "chat" else character_chat_sessions
    seen: dict[str, Any] = {}

    async def spy(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Reached

    _stub_discovery(monkeypatch, module, lambda: {"providers": [], "default_provider": "openai"})
    monkeypatch.setattr(auto_select, "select_auto_route", spy)
    with pytest.raises(_Reached):
        await (_call_chat() if surface == "chat" else _call_character())
    assert seen["surface"] == surface
    assert seen["route_model_fn"] is module.route_model
    assert set(seen["routing_context"]) == context_keys
    assert seen["scope"] == scope  # conversation_id (chat) / chat_id (character)
    assert seen["server_default_provider"] == "openai"  # the listing's default, per surface formula
