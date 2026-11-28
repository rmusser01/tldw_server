"""Execution-side helpers of the chat completion use cases (TASK-13950.26)."""

from __future__ import annotations

from datetime import date
from typing import Any

from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import extract_latest_user_turn_text as _extract_latest_user_turn_text


_PERSONA_ID_ALIAS_REMOVAL_DATE = date(2026, 7, 1)


def _extract_text_from_message_content(content: Any) -> str:
    """Extract text content from OpenAI-style message payload content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text_val = part.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        text_parts.append(text_val.strip())
                continue
            part_type = getattr(part, "type", None)
            if part_type == "text":
                text_val = getattr(part, "text", None)
                if isinstance(text_val, str) and text_val.strip():
                    text_parts.append(text_val.strip())
        return "\n".join(text_parts).strip()
    return ""


def _build_test_mode_mermaid_response() -> str:
    """Return deterministic Mermaid content for workspace-style mind map prompts."""
    return (
        "mindmap\n"
        "  root((Research Workspace))\n"
        "    Governance\n"
        "      Review Board\n"
        "      Escalation Paths\n"
        "    Evidence Review\n"
        "      Citations\n"
        "      Freshness Checks\n"
        "    Delivery\n"
        "      Milestones\n"
        "      Rollout Plan\n"
    )


def _build_test_mode_markdown_table_response(user_text: str) -> str:
    """Return deterministic markdown table content for workspace table prompts."""
    source_hint = "Program Alpha"
    if "beta" in user_text.lower():
        source_hint = "Program Alpha and Program Beta"
    return (
        "| Topic | Detail | Source |\n"
        "| --- | --- | --- |\n"
        f"| Governance | Review board, named owners, and escalation paths | {source_hint} |\n"
        f"| Evidence | Citations, contradiction checks, and freshness reviews | {source_hint} |\n"
        f"| Delivery | Milestones, staged rollout checkpoints, and operator training | {source_hint} |\n"
    )


def _get_message_role(message: Any) -> Any:
    """Return message role for dict and object payloads."""
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "role", None)


def _get_message_content(message: Any) -> Any:
    """Return message content for dict and object payloads."""
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _build_test_mode_chat_response(
    messages_payload: list[Any],
    *,
    system_message: str | None = None,
) -> str:
    """Return deterministic content for test-mode mock provider calls."""
    system_parts: list[str] = []
    if isinstance(system_message, str) and system_message.strip():
        system_parts.append(system_message.strip())
    system_parts.extend(
        _extract_text_from_message_content(_get_message_content(msg))
        for msg in messages_payload
        if _get_message_role(msg) == "system"
    )
    system_text = "\n".join(part for part in system_parts if part).lower()
    user_text = _extract_latest_user_turn_text(messages_payload)

    if "mermaid mindmap syntax" in system_text or "mind map generator" in system_text:
        return _build_test_mode_mermaid_response()

    if "markdown table" in system_text and "pipe delimiters" in system_text:
        return _build_test_mode_markdown_table_response(user_text)

    if user_text:
        return f"Mock response: {user_text}"
    return "Mock response from test mode"


def _build_persona_alias_deprecation_headers(alias_used: bool) -> dict[str, str]:
    """Build response headers for deprecated `persona_id` alias usage."""
    if not alias_used:
        return {}
    return {
        "X-TLDW-Persona-ID-Alias-Deprecated": "true",
        "X-TLDW-Persona-ID-Alias-Sunset-Date": _PERSONA_ID_ALIAS_REMOVAL_DATE.isoformat(),
        "X-TLDW-Persona-ID-Alias-Replacement": "character_id",
    }


def _extract_assistant_text_from_completion_payload(payload: dict[str, Any]) -> str:
    """Extract first assistant message text from a non-stream completion payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return ""
    message_block = first_choice.get("message")
    if not isinstance(message_block, dict):
        return ""
    return _extract_text_from_message_content(message_block.get("content"))


def _client_asked_for_stream_usage(request_data: Any) -> bool:
    """Whether the client asked for a stream's usage chunk (OpenAI's ``stream_options.include_usage``).

    The OpenAI SDKs send ``stream_options`` at the top level of the body; other clients may put it in ``extra_body``.
    """
    extra_body = getattr(request_data, "extra_body", None)
    for options in (
        (getattr(request_data, "model_extra", None) or {}).get("stream_options"),
        extra_body.get("stream_options") if isinstance(extra_body, dict) else None,
    ):
        if isinstance(options, dict) and options.get("include_usage") is True:
            return True
    return False
