"""Provider hint contracts and copy cost at the prompt-cache boundary."""

from copy import deepcopy
from typing import Any

import pytest

from tldw_Server_API.app.core.LLM_Calls.cache_intents import apply_billing_prompt_cache_intent as translate


@pytest.mark.parametrize("value", ["unsupported", [], {"type": "unsupported"}, None, 1])
@pytest.mark.parametrize(
    "provider,key",
    [
        ("openai", "prompt_cache_retention"),
        ("anthropic", "ttl"),
        ("openrouter", "cache_control"),
        ("openrouter", "ttl"),
    ],
)
def test_invalid_hint_is_equivalent_to_omitting_it(provider: str, key: str, value: Any) -> None:
    """A malformed optional hint cannot suppress a valid completion."""
    payload = {"messages": [{"content": "ok"}], "system": "cache this"}

    def apply(hint: dict[str, Any]) -> dict[str, Any]:
        if provider == "openrouter" and key == "ttl":
            hint = {"openrouter": {"cache_control": "automatic", **hint}}
        return translate(
            provider,
            payload,
            {"billing_prompt_cache_intent": {"enabled": True, "fail_open": True, "provider_hint": hint}},
        )[0]

    assert apply({key: value}) == apply({})


@pytest.mark.parametrize(
    "provider,hint,field,expected",
    [
        ("openai", {"prompt_cache_retention": "24h"}, "prompt_cache_retention", "24h"),
        ("openrouter", {"cache_control": True}, "cache_control", {"type": "ephemeral"}),
        (
            "openrouter",
            {"openrouter": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}},
            "cache_control",
            {"type": "ephemeral", "ttl": "1h"},
        ),
        ("google", {"cachedContent": "cachedContents/123"}, "cachedContent", "cachedContents/123"),
        (
            "anthropic",
            {"ttl": "1h"},
            "system",
            [{"type": "text", "text": "prefix", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        ),
    ],
)
def test_only_translated_fields_change(provider: str, hint: dict[str, Any], field: str, expected: Any) -> None:
    """Translation leaves shared messages and the original system blocks untouched."""
    payload = {
        "system": [{"type": "text", "text": "prefix"}],
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
    }
    request = {"billing_prompt_cache_intent": {"enabled": True, "provider_hint": hint}}
    original = deepcopy((payload, request))
    output, diagnostic = translate(provider, payload, request)
    assert (payload, request) == original
    assert diagnostic.cache_intent_applied
    assert output[field] == expected
    assert output["messages"] is payload["messages"]


@pytest.mark.parametrize("count", [1, 1000])
@pytest.mark.parametrize("provider,enabled", [("openai", False), ("local-llm", True)])
def test_inactive_translation_skips_recursive_message_copies(count: int, provider: str, enabled: bool) -> None:
    copies = 0

    class Message(dict):
        def __deepcopy__(self, memo: dict) -> dict:
            nonlocal copies
            copies += 1
            return dict(self)

    original = {"messages": [Message(content="hello") for _ in range(count)]}
    result, _ = translate(provider, original, {"billing_prompt_cache_intent": {"enabled": enabled}})
    assert copies == 0
    assert result == original and result is not original
    assert result["messages"] is original["messages"]


@pytest.mark.parametrize("value", [[], {"nested": "do not forward"}, True, 123])
def test_non_text_cache_key_is_not_stringified(value: Any) -> None:
    request = {"billing_prompt_cache_intent": {"enabled": True, "provider_hint": {"prompt_cache_key": value}}}
    output, diagnostic = translate("openai", {"messages": []}, request)
    assert "prompt_cache_key" not in output
    assert not diagnostic.cache_intent_applied


def test_anthropic_clones_only_marked_system_blocks() -> None:
    system = [{"type": "text", "text": "first"}, {"type": "text", "text": "last"}]
    request = {"billing_prompt_cache_intent": {"enabled": True, "provider_hint": {"max_cache_breakpoints": 1}}}
    output, _ = translate("anthropic", {"system": system}, request)
    assert output["system"][0] is system[0]
    assert output["system"][1] is not system[1]
    assert output["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in system[1]
