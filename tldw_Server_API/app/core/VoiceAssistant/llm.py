"""Shared provider and conversation handling for voice classification and replies."""

from typing import Any

from tldw_Server_API.app.core.exceptions import ChatAPIError, LLMPolicyRefusal, LLMQuotaExceededError


class VoiceProviderError(Exception):
    """A provider failure with a bounded code and a message suitable for speech."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def chat_messages(
    history: list[dict[str, Any]], message: str, *, persona_id: str | None, exchanges: int
) -> list[dict[str, str]]:
    """Include only complete, successful chat pairs in this persona, then the current message once."""
    messages: list[dict[str, str]] = []
    for user, assistant in zip(history, history[1:]):
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            continue
        if (user.get("metadata") or {}).get("persona_id") != persona_id:
            continue
        metadata = assistant.get("metadata") or {}
        if not metadata.get("conversation") or metadata.get("persona_id") != persona_id:
            continue
        messages.extend({"role": turn["role"], "content": turn["content"]} for turn in (user, assistant))
    return [*messages[-2 * exchanges :], {"role": "user", "content": message}]


async def request_reply(
    messages: list[dict[str, str]],
    system_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    user_id: int | None = None,
) -> str | None:
    """Use ordinary chat's provider selection and keep provider diagnostics out of voice responses."""
    from tldw_Server_API.app.core.config_llm_providers import get_default_provider
    from tldw_Server_API.app.core.LLM_Calls import gateway as llm_gateway
    from tldw_Server_API.app.core.LLM_Calls.provider_results import (
        PROVIDER_STREAM_ERROR_MESSAGES,
        extract_response_content,
        normalize_provider_stream_error,
        raise_if_content_filtered,
    )
    from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context

    context_overrides: dict[str, Any] = {"endpoint": "voice.assistant"}
    if user_id is not None:
        context_overrides["user_id"] = user_id

    try:
        with llm_call_context(**context_overrides):
            response = await llm_gateway.perform_chat_api_call_async(
                messages_payload=messages,
                system_message=system_prompt,
                api_endpoint=get_default_provider(),
                api_key=None,
                temp=temperature,
                max_tokens=max_tokens,
                streaming=False,
                llm_surface="voice.assistant",
            )
        raise_if_content_filtered(response)
    except LLMPolicyRefusal as exc:
        raise VoiceProviderError(exc.failure_code, "I can't respond to that request.") from None
    except LLMQuotaExceededError as exc:
        raise VoiceProviderError(exc.failure_code, "Your language model quota has been reached.") from None
    except (ChatAPIError, OSError) as exc:
        error = normalize_provider_stream_error(exc)
    else:
        error = normalize_provider_stream_error(response)
        if error is None:
            return extract_response_content(response)

    code = error.code if error else "provider_unavailable"
    raise VoiceProviderError(code, PROVIDER_STREAM_ERROR_MESSAGES[code])
