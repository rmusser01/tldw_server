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


# TASK-16535.30: the summarize step through the real summarization library, with a stub chat adapter.
_LONG_TEXT = " ".join(f"Sentence {i} says plants turn light, water and air into sugar." for i in range(40))


_REPLY = {"choices": [{"message": {"content": "Plants make sugar from light."}, "finish_reason": "stop"}]}


class _ChatAdapter:
    """Answers with ``replies`` in turn, then raises ``error``; records each request."""

    def __init__(self, error: Exception | None, replies=()) -> None:
        self.error = error
        self.replies = list(replies)
        self.requests: list[dict] = []

    def _use_native_http(self) -> bool:
        return True

    def chat(self, request, timeout=None):
        self.requests.append(request)
        if self.replies:
            return self.replies.pop(0)
        raise self.error


@pytest.fixture
def summarize_with(monkeypatch):
    """Run the summarize step against a chat adapter that raises ``error``."""
    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl

    monkeypatch.setenv("DEFAULT_MODEL_OPENAI", "m")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(summarize, "is_test_mode", lambda: False)

    async def run(error: Exception | None, replies=(), **config):
        adapter = run.adapter = _ChatAdapter(error, replies)
        run.providers = []

        def get_adapter(_registry, provider):
            run.providers.append(provider)
            return adapter

        monkeypatch.setattr(sgl, "get_registry", lambda: type("R", (), {"get_adapter": get_adapter})())
        return await summarize.run_summarize_adapter({"text": _LONG_TEXT, "api_name": "openai", **config}, {})

    return run


_MODES = pytest.mark.parametrize(
    "mode",
    [{}, {"chunked_summarization": True, "chunk_options": {"method": "words", "max_size": 60, "overlap": 0}}, {"recursive_summarization": True, "chunk_options": {"method": "words", "max_size": 60, "overlap": 0}}],
    ids=["plain", "chunked", "recursive"],
)


@pytest.mark.asyncio
@_MODES
async def test_summarize_fails_on_a_rejected_key(summarize_with, mode) -> None:
    with pytest.raises(ChatAuthenticationError):
        await summarize_with(ChatAuthenticationError(provider="openai"), **mode)


@pytest.mark.asyncio
async def test_summarize_fails_on_a_missing_openai_key(summarize_with) -> None:
    error = ChatAuthenticationError(provider="openai", message="The provider rejected the credential while listing its models.")
    with pytest.raises(ChatAuthenticationError) as raised:
        await summarize_with(error)
    assert raised.value.message == "The provider did not accept the API key, or none is configured."


@pytest.mark.asyncio
async def test_summarize_fails_on_a_missing_key_without_a_model_listing(summarize_with) -> None:
    with pytest.raises(ChatConfigurationError) as raised:
        await summarize_with(ChatConfigurationError(provider="zai", message="Z.AI API Key is required but not found."))
    assert raised.value.error_code == "missing_provider_credentials"


@pytest.mark.asyncio
async def test_summarize_fails_on_a_denied_model(summarize_with) -> None:
    from tldw_Server_API.app.core.Workflows.failures import normalize_reason_code

    with pytest.raises(ChatConfigurationError) as raised:
        await summarize_with(ChatConfigurationError(message="Model is denied by the administrator.", error_code="model_denied"))
    assert normalize_reason_code(raised.value) == "runtime_error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ChatProviderError(provider="openai", message="upstream down", status_code=502), "provider_failure"),
        (ChatRateLimitError(provider="openai", message="slow down"), "rate_limit"),
        (ChatBadRequestError(provider="openai", message="prompt too long"), "request_rejected"),
    ],
    ids=["provider_failure", "rate_limit", "request_rejected"],
)
async def test_summarize_keeps_its_error_output_on_a_transient_failure(summarize_with, error, code) -> None:
    assert await summarize_with(error) == {"error": f"summarize_{code}", "summary": "", "text": ""}


@pytest.mark.asyncio
async def test_a_failed_chunk_gives_an_error_output(summarize_with) -> None:
    error = ChatProviderError(provider="openai", message="upstream down", status_code=502)
    result = await summarize_with(error, chunked_summarization=True, chunk_options={"method": "words", "max_size": 60, "overlap": 0})
    assert result == {"error": "summarize_provider_failure", "summary": "", "text": ""}


@pytest.mark.asyncio
async def test_a_chunk_failing_after_a_good_one_gives_an_error_output_not_a_half_summary(summarize_with) -> None:
    error = ChatProviderError(provider="openai", message="upstream down", status_code=502)
    result = await summarize_with(
        error, replies=[_REPLY], chunked_summarization=True, chunk_options={"method": "words", "max_size": 60, "overlap": 0}
    )
    assert result == {"error": "summarize_provider_failure", "summary": "", "text": ""}
    assert len(summarize_with.adapter.requests) == 2  # stops at the failed chunk


@pytest.mark.asyncio
async def test_summarize_uses_the_step_provider_and_model(summarize_with, monkeypatch) -> None:
    """The editor sets ``provider`` and ``model`` (SummarizeConfig); ``api_name`` still wins when a stored step has it."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    result = await summarize_with(None, replies=[_REPLY], api_name=None, provider="anthropic", model="claude-test")
    assert result["summary"] == "Plants make sugar from light."
    assert result["api_name"] == "anthropic"
    assert summarize_with.providers == ["anthropic"]
    assert summarize_with.adapter.requests[0]["model"] == "claude-test"


@pytest.mark.asyncio
async def test_summarize_keeps_the_library_text_for_a_non_provider_error() -> None:
    text = "Error: Cannot perform both recursive and chunked summarization simultaneously."
    with patch.object(summarize, "is_test_mode", return_value=False), patch(ANALYZE, return_value=text):
        result = await summarize.run_summarize_adapter({"text": TEXT, "api_name": "openai"}, {})
    assert result == {"error": text, "summary": "", "text": ""}


@pytest.mark.parametrize(
    ("code", "error_type", "error_code"),
    [
        ("authentication", ChatAuthenticationError, None),
        ("missing_credentials", ChatConfigurationError, "missing_provider_credentials"),
        ("configuration", ChatConfigurationError, "provider_configuration_invalid"),
        ("missing_model", ChatConfigurationError, "provider_configuration_invalid"),
        ("adapter_unavailable", ChatConfigurationError, "provider_configuration_invalid"),
        ("invalid_provider", ChatConfigurationError, "provider_configuration_invalid"),
    ],
)
def test_a_summary_failure_maps_to_the_error_the_engine_reads(code, error_type, error_code) -> None:
    from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError
    from tldw_Server_API.app.core.Workflows.adapters._common import llm_error_for_summary_failure
    from tldw_Server_API.app.core.Workflows.failures import normalize_reason_code

    error = llm_error_for_summary_failure(SummaryProviderError(code=code, provider="openai"))

    assert type(error) is error_type
    assert error.provider == "openai"
    if error_code:
        assert error.error_code == error_code
    expected = "provider_credential_error" if code in {"authentication", "missing_credentials"} else "runtime_error"
    assert normalize_reason_code(error) == expected


@pytest.mark.parametrize("code", ["provider_failure", "rate_limit", "provider_quota_exhausted", "request_rejected"])
def test_a_transient_summary_failure_maps_to_nothing(code) -> None:
    from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError
    from tldw_Server_API.app.core.Workflows.adapters._common import llm_error_for_summary_failure

    assert llm_error_for_summary_failure(SummaryProviderError(code=code, provider="openai")) is None


async def _run_evaluations(action: str, error: Exception) -> dict:
    """Run the evaluations step with the service's ``action`` call raising ``error``."""
    service = MagicMock()
    service.initialize = AsyncMock()
    method = {"geval": "evaluate_geval", "rag": "evaluate_rag", "response_quality": "evaluate_response_quality"}[action]
    setattr(service, method, AsyncMock(side_effect=error))
    config = {"action": action, "response": TEXT, "context": TEXT, "question": "What do plants make?"}
    with patch.object(evaluation_step, "is_test_mode", return_value=False), patch(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.UnifiedEvaluationService",
        MagicMock(return_value=service),
    ):
        return await evaluation_step.run_evaluations_adapter(config, {"user_id": "1"})


@pytest.mark.asyncio
async def test_evaluations_step_fails_on_a_rejected_key() -> None:
    with pytest.raises(ChatAuthenticationError):
        await _run_evaluations("geval", ChatAuthenticationError(provider="openai"))


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["rag", "response_quality"])
async def test_evaluations_step_fails_on_a_summary_credential_failure(action: str) -> None:
    from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError

    with pytest.raises(ChatAuthenticationError):
        await _run_evaluations(action, SummaryProviderError(code="authentication", provider="openai"))


@pytest.mark.asyncio
async def test_evaluations_step_keeps_its_error_output_on_a_provider_outage() -> None:
    from tldw_Server_API.app.core.exceptions import ChatAPIError
    from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError

    outage = ChatAPIError("G-Eval could not score this input.", status_code=502)
    assert await _run_evaluations("geval", outage) == {"error": "evaluations_error"}
    rag_outage = SummaryProviderError(code="provider_failure", provider="openai")
    assert await _run_evaluations("rag", rag_outage) == {"error": "evaluations_error"}


@pytest.mark.asyncio
async def test_evaluations_step_fails_on_a_denied_model() -> None:
    denied = ChatConfigurationError(message="Model is denied by the administrator.", error_code="model_denied")
    with pytest.raises(ChatConfigurationError):
        await _run_evaluations("geval", denied)
