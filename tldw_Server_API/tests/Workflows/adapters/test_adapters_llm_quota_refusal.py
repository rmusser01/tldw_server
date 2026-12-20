"""A workflow step that calls an LLM fails with the user's quota refusal; it does not return an error output (TASK-13638).

The same holds for a provider configuration failure, such as a missing or rejected key (TASK-16535.29).
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tldw_Server_API.app.core.exceptions import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
    LLMPolicyRefusal,
    LLMQuotaExceededError,
)
from tldw_Server_API.app.core.Workflows.adapters.content import generation, image, summarize
from tldw_Server_API.app.core.Workflows.adapters.control import flow, state
from tldw_Server_API.app.core.Workflows.adapters.evaluation import eval as evaluation_step
from tldw_Server_API.app.core.Workflows.adapters.llm import translate
from tldw_Server_API.app.core.Workflows.adapters.research import bibliography
from tldw_Server_API.app.core.Workflows.adapters.text import nlp

pytestmark = pytest.mark.unit

CHAT_CALL = "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call_async"
ANALYZE = "tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib.analyze"
TEXT = "Plants turn light, water and air into sugar."
GENERATION_CONFIG = {
    "text": TEXT,
    "content": TEXT,
    "excerpt_text": TEXT,
    "topic": "plants",
    "provider": "openai",
    "model": "gpt-4o-mini",
}


GENERATION_ADAPTERS = [
    "run_flashcard_generate_adapter",
    "run_quiz_generate_adapter",
    "run_outline_generate_adapter",
    "run_glossary_extract_adapter",
    "run_mindmap_generate_adapter",
    "run_slides_generate_adapter",
    "run_report_generate_adapter",
    "run_newsletter_generate_adapter",
    "run_notes_studio_generate_adapter",
    "run_diagram_generate_adapter",
]
TEXT_AND_RESEARCH_CASES = [
    (nlp.run_keyword_extract_adapter, {"text": TEXT, "method": "llm"}),
    (nlp.run_sentiment_analyze_adapter, {"text": TEXT}),
    (nlp.run_topic_model_adapter, {"text": TEXT}),
    (nlp.run_entity_extract_adapter, {"text": TEXT}),
    (bibliography.run_reference_parse_adapter, {"citation": "Smith J. 2020. Plants. J Bot 1:1."}),
    (bibliography.run_literature_review_adapter, {"papers": [{"title": "Plants", "abstract": TEXT}]}),
]


def _config_errors() -> list[Exception]:
    return [
        ChatAuthenticationError(provider="openai", message="The provider rejected the credential while listing its models."),
        ChatConfigurationError(provider="openai", message="OpenAI API Key required."),
        ChatConfigurationError(message="Model is denied by the administrator.", error_code="model_denied"),
    ]


CONFIG_ERRORS = pytest.mark.parametrize("error", _config_errors(), ids=["rejected-key", "missing-key", "denied-model"])


def _refusal() -> LLMQuotaExceededError:
    return LLMQuotaExceededError(
        category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_name", GENERATION_ADAPTERS)
async def test_content_generation_lets_the_refusal_through(adapter_name: str) -> None:
    with patch.object(generation, "perform_chat_api_call_async", AsyncMock(side_effect=_refusal())):
        with pytest.raises(LLMQuotaExceededError):
            await getattr(generation, adapter_name)(dict(GENERATION_CONFIG), {})


@pytest.mark.asyncio
@pytest.mark.parametrize(("adapter", "config"), TEXT_AND_RESEARCH_CASES)
async def test_text_and_research_steps_let_the_refusal_through(adapter, config: dict) -> None:
    with patch(CHAT_CALL, AsyncMock(side_effect=_refusal())):
        with pytest.raises(LLMQuotaExceededError):
            await adapter(dict(config), {})


@pytest.mark.asyncio
async def test_image_describe_lets_the_refusal_through() -> None:
    with patch.object(image, "perform_chat_api_call_async", AsyncMock(side_effect=_refusal())):
        with pytest.raises(LLMQuotaExceededError):
            await image.run_image_describe_adapter({"image_url": "https://example.com/plant.png"}, {})


@pytest.mark.asyncio
async def test_summarize_lets_the_refusal_through() -> None:
    with patch.object(summarize, "is_test_mode", return_value=False), patch(ANALYZE, side_effect=_refusal()):
        with pytest.raises(LLMQuotaExceededError):
            await summarize.run_summarize_adapter({"text": TEXT, "api_name": "openai"}, {})


@pytest.mark.asyncio
async def test_translate_does_not_return_the_input_as_a_translation() -> None:
    with patch.object(translate, "is_test_mode", return_value=False), patch(
        CHAT_CALL, AsyncMock(side_effect=_refusal())
    ):
        with pytest.raises(LLMQuotaExceededError):
            await translate.run_translate_adapter({"input": "Bonjour", "target_lang": "en"}, {})


@pytest.mark.asyncio
async def test_parallel_does_not_drop_a_refused_step() -> None:
    async def refused_step(_config, _context):
        raise _refusal()

    with patch.object(flow, "get_adapter", return_value=refused_step):
        with pytest.raises(LLMQuotaExceededError):
            await flow.run_parallel_adapter({"steps": [{"type": "summarize", "config": {}}]}, {})


@pytest.mark.asyncio
async def test_retry_does_not_retry_a_refused_step() -> None:
    analyze = MagicMock(side_effect=_refusal())
    with patch.object(summarize, "is_test_mode", return_value=False), patch(ANALYZE, analyze), patch.object(
        state.asyncio, "sleep", AsyncMock()
    ):
        with pytest.raises(LLMQuotaExceededError):
            await state.run_retry_adapter(
                {"step_type": "summarize", "step_config": {"text": TEXT, "api_name": "openai"}, "max_retries": 3}, {}
            )
    assert analyze.call_count == 1


@pytest.mark.asyncio
async def test_evaluations_step_lets_the_refusal_through() -> None:
    service = MagicMock()
    service.initialize = AsyncMock()
    service.evaluate_geval = AsyncMock(side_effect=_refusal())
    with patch.object(evaluation_step, "is_test_mode", return_value=False), patch(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.UnifiedEvaluationService",
        MagicMock(return_value=service),
    ):
        with pytest.raises(LLMQuotaExceededError):
            await evaluation_step.run_evaluations_adapter({"action": "geval", "response": TEXT, "context": TEXT}, {"user_id": "1"})


@pytest.mark.asyncio
@CONFIG_ERRORS
@pytest.mark.parametrize("adapter_name", [name for name in GENERATION_ADAPTERS if name != "run_notes_studio_generate_adapter"])
async def test_content_generation_fails_on_a_provider_config_error(adapter_name: str, error: Exception) -> None:
    with patch.object(generation, "perform_chat_api_call_async", AsyncMock(side_effect=error)):
        with pytest.raises(type(error)):
            await getattr(generation, adapter_name)(dict(GENERATION_CONFIG), {})


@pytest.mark.asyncio
@CONFIG_ERRORS
async def test_notes_studio_generate_keeps_its_fallback_on_a_provider_config_error(error: Exception) -> None:
    with patch.object(generation, "perform_chat_api_call_async", AsyncMock(side_effect=error)):
        out = await generation.run_notes_studio_generate_adapter(dict(GENERATION_CONFIG), {})
    assert out["source"] == "deterministic_fallback"
    assert out["warning"] == "notes_studio_generate_warning"


@pytest.mark.asyncio
@CONFIG_ERRORS
@pytest.mark.parametrize(("adapter", "config"), TEXT_AND_RESEARCH_CASES)
async def test_text_and_research_steps_fail_on_a_provider_config_error(adapter, config: dict, error: Exception) -> None:
    with patch(CHAT_CALL, AsyncMock(side_effect=error)):
        with pytest.raises(type(error)):
            await adapter(dict(config), {})


@pytest.mark.asyncio
@CONFIG_ERRORS
async def test_image_describe_fails_on_a_provider_config_error(error: Exception) -> None:
    with patch.object(image, "perform_chat_api_call_async", AsyncMock(side_effect=error)):
        with pytest.raises(type(error)):
            await image.run_image_describe_adapter({"image_url": "https://example.com/plant.png"}, {})


@pytest.mark.asyncio
@CONFIG_ERRORS
async def test_translate_fails_on_a_provider_config_error(error: Exception) -> None:
    with patch.object(translate, "is_test_mode", return_value=False), patch(CHAT_CALL, AsyncMock(side_effect=error)):
        with pytest.raises(type(error)):
            await translate.run_translate_adapter({"input": "Bonjour", "target_lang": "en"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ChatProviderError(provider="openai", message="upstream 502"),
        ChatRateLimitError(provider="openai", message="Rate limit exceeded with the chat provider."),
        ChatBadRequestError(provider="openai", message="Invalid request sent to the chat provider."),
    ],
    ids=["provider-error", "rate-limit", "bad-request"],
)
async def test_a_transient_provider_failure_keeps_the_fallback(error: Exception) -> None:
    chat_call = AsyncMock(side_effect=error)
    with patch.object(translate, "is_test_mode", return_value=False), patch(CHAT_CALL, chat_call):
        out = await translate.run_translate_adapter(
            {"input": "Bonjour", "target_lang": "en", "provider": "openai", "model": "gpt-4o-mini"}, {}
        )
    assert out["fallback"] is True
    assert chat_call.await_count == 1


@pytest.mark.asyncio
@CONFIG_ERRORS
async def test_character_chat_fails_on_a_provider_config_error(monkeypatch, error: Exception) -> None:
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    messaging = "tldw_Server_API.app.core.Workflows.adapters.integration.messaging"
    monkeypatch.setattr(f"{messaging}.is_test_mode", lambda: False)

    async def fake_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    monkeypatch.setattr(f"{messaging}.asyncio.to_thread", fake_to_thread)
    fake_db = MagicMock()
    fake_db.count_messages_for_conversation.return_value = 2
    posts: list[str] = []
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.chacha_db_provider.get_chacha_db_for_user_id",
        AsyncMock(return_value=fake_db),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_chat.load_chat_and_character",
        lambda db, conversation_id_str, user_name: ({"name": "Luna"}, [], None),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_chat.post_message_to_conversation",
        lambda **kwargs: posts.append(kwargs["message_content"]) or "msg",
    )
    monkeypatch.setattr(CHAT_CALL, AsyncMock(side_effect=error))

    from tldw_Server_API.app.core.Workflows.adapters.integration import run_character_chat_adapter

    with pytest.raises(type(error)) as raised:
        await run_character_chat_adapter(
            {"action": "message", "conversation_id": "conv-123", "message": "Hello!", "api_name": "openai"},
            {"user_id": "1"},
        )
    assert raised.value is error
    assert posts == []


@pytest.mark.asyncio
@CONFIG_ERRORS
async def test_parallel_fails_on_a_provider_config_error_without_fail_fast(error: Exception) -> None:
    async def misconfigured_step(_config, _context):
        raise error

    with patch.object(flow, "get_adapter", return_value=misconfigured_step):
        with pytest.raises(type(error)):
            await flow.run_parallel_adapter({"steps": [{"type": "translate", "config": {}}]}, {})


@pytest.mark.asyncio
async def test_parallel_fails_on_a_moderation_refusal_without_fail_fast() -> None:
    async def refused_step(_config, _context):
        raise LLMPolicyRefusal("Input violates moderation policy")

    with patch.object(flow, "get_adapter", return_value=refused_step):
        with pytest.raises(LLMPolicyRefusal):
            await flow.run_parallel_adapter({"steps": [{"type": "translate", "config": {}}]}, {})


@pytest.mark.asyncio
async def test_a_step_with_no_provider_fails() -> None:
    """No provider is a configuration error from the real chat gateway, so the step fails (TASK-16535.29)."""
    with pytest.raises(ChatConfigurationError, match="LLM provider is required"):
        await nlp.run_sentiment_analyze_adapter({"text": TEXT}, {})
