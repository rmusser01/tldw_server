"""Shared synchronous chat adapter for claims extraction and verification."""

from __future__ import annotations

from typing import Any

from .output_parser import coerce_llm_response_text


def claims_chat_call(
    *,
    provider: str,
    model: str | None,
    content: str,
    system_message: str | None,
    api_key: str | None,
    temp: float | None,
    streaming: bool,
    response_format: dict | None,
    max_tokens: int,
    topp: float | None,
    handle: Any = None,
    surface: str,
) -> str:
    """Dispatch a native claims prompt through the gateway and normalize its reply."""
    from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call
    from tldw_Server_API.app.core.LLM_Calls.provider_results import (
        normalize_provider_stream_error,
        raise_if_content_filtered,
    )

    call: dict[str, Any] = {
        "api_endpoint": provider,
        "api_key": api_key,
        "messages_payload": [{"role": "user", "content": content}],
        "system_message": system_message,
        "model": model,
        "temp": temp,
        "streaming": streaming,
        "max_tokens": int(max_tokens or 2000),
        "llm_surface": surface,
    }
    if response_format is not None:
        call["response_format"] = response_format
    if topp is not None:
        call["topp"] = float(topp)
    if handle is not None:
        from tldw_Server_API.app.core.RAG.rag_service.runtime_provider_call import attach_runtime_provider_credentials

        call.update(api_key=handle.api_key, app_config=handle.app_config, credentials_resolved=True)
        attach_runtime_provider_credentials(call, handle)
    response = perform_chat_api_call(**call)
    raise_if_content_filtered(response)
    if normalize_provider_stream_error(response) is not None:
        raise RuntimeError("Claims provider unavailable")
    return coerce_llm_response_text(response) if response is not None else ""
