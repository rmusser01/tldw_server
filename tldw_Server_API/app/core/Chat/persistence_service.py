"""Persistence helpers for chat completion responses."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException

import tldw_Server_API.app.core.exceptions as _exceptions
import tldw_Server_API.app.core.LLM_Calls.structured_generation as _structured_generation
from tldw_Server_API.app.core.Buddy.publication import current_buddy_publication
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import validate_chat_settings_storage
from tldw_Server_API.app.core.Character_Chat.modules.character_utils import sanitize_sender_name
from tldw_Server_API.app.core.Chat.generation_metadata import (
    sanitize_generation_metadata,
)
from tldw_Server_API.app.core.Chat.knowledge_save import strip_reasoning_blocks
from tldw_Server_API.app.core.Chat.retained_thinking import (
    PROVIDER_CONTINUATION_KEY,
    RETAINED_THINKING_KEY,
    sanitize_provider_continuation,
    sanitize_retained_thinking,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, NotFoundError
from tldw_Server_API.app.core.LLM_Calls.provider_results import MOONSHOT_REASONING_KEY, bounded_moonshot_reasoning

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.call_state import NonStreamCall

SaveMessageFn = Callable[..., Awaitable[str | None]]
NativeStreamPersistence = Literal["acknowledge", "retain_reasoning"]


def call_display_placeholder(kind: Literal["tool_calls", "function_call"], calls: Any) -> str:
    """Format the stored display text for an assistant call without content."""
    if kind == "function_call":
        name = calls.get("name") if isinstance(calls, dict) else None
        return f"[function_call: {name}]" if name else "[function_call]"

    names: list[str] = []
    for call in calls if isinstance(calls, list) else [calls]:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        name = name or call.get("name")
        if name:
            names.append(str(name))
    if not names:
        return "[tool_call]"
    suffix = "…" if len(names) > 5 else ""
    return f"[tool_call: {', '.join(names[:5])}{suffix}]"


def is_saved_call_placeholder(text: str | None, reason: Any, tool_calls: Any, function_call: Any) -> bool:
    """Recognize the native or ordinary writer's marker even after a metadata-only update."""
    if reason == "tool_calls" and tool_calls:
        return not text or text in ("[tool_calls]", call_display_placeholder("tool_calls", tool_calls))
    if reason == "function_call" and function_call:
        return not text or text in ("[function_call]", call_display_placeholder("function_call", function_call))
    return False


def native_stream_persistence(request_data: Any, acknowledge: bool) -> NativeStreamPersistence | None:
    """Choose how to settle a stream after native history admission."""
    if not acknowledge:
        return None
    metadata = getattr(request_data, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("tldw_retain_reasoning_history_v1") is True:
        return "retain_reasoning"
    return "acknowledge"


def save_workspace_chat_model_selection(
    *,
    chat_db: CharactersRAGDB,
    conversation_id: str | None,
    owner_client_id: str,
    provider: str,
    model: str,
    save_to_db: bool | None,
    explicit_provider_requested: bool,
    explicit_model_requested: bool,
) -> None:
    """Atomically retain an eligible workspace Chat's explicit model selection.

    Only an owned neutral workspace conversation can receive these defaults.
    Global conversations, tracked character/Persona behavior, implicit model
    selection, ephemeral requests and temporary Buddy overrides leave settings
    unchanged. Existing unrelated settings are preserved.

    Args:
        chat_db: Authenticated principal's conversation database.
        conversation_id: Existing target ID, or None before a target is created.
        owner_client_id: Authenticated owner checked inside the transaction.
        provider: Resolved provider identifier selected for this completion.
        model: Resolved model identifier selected for this completion.
        save_to_db: Original request's persistence preference; only True opts in.
        explicit_provider_requested: Whether the request supplied a provider.
        explicit_model_requested: Whether the request supplied a non-auto model.

    Returns:
        None after merging the selection or leaving an ineligible target unchanged.

    Raises:
        HTTPException: With 404 if the locked workspace target is missing or
            foreign, or 409 if its settings version conflicts during the merge.
        InputError: If the merged settings violate the existing storage contract.
        CharactersRAGDBError: If a database operation fails.
    """
    if save_to_db is not True or not conversation_id or not explicit_provider_requested or not explicit_model_requested:
        return
    # A Buddy override belongs to that reply, not the conversation's Chat defaults.
    if current_buddy_publication.get() is not None:
        return
    conversation = chat_db.get_conversation_by_id(conversation_id)
    if not conversation or conversation.get("scope_type") != "workspace":
        return
    try:
        with chat_db.transaction() as conn:
            state = chat_db.conversation_resume_store.get_roleplay_resume_state(
                conversation_id,
                conn=conn,
                lock_for_update=True,
                owner_client_id=owner_client_id,
            )
            conversation = state["conversation"]
            if (
                conversation.get("scope_type") != "workspace"
                or conversation.get("character_id") is not None
                or conversation.get("assistant_kind") is not None
                or conversation.get("assistant_id") is not None
                or (state.get("behavior_snapshot") or {}).get("status", "missing") != "missing"
            ):
                return
            settings = dict(state.get("settings") or {})
            if settings.get("provider") == provider and settings.get("model") == model:
                return
            settings.update(provider=provider, model=model)
            settings = validate_chat_settings_storage(settings, allow_internal=True)
            if not chat_db.upsert_conversation_settings(
                conversation_id,
                settings,
                conn=conn,
                expected_settings_version=state["settings_version"] or 0,
            ):
                raise HTTPException(status_code=409, detail="Conversation changed while saving Chat model settings.")
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc


def build_assistant_message_payload(
    *,
    character_card_for_context: dict[str, Any] | None,
    assistant_parent_message_id: str | None,
    content: Any | None,
    tool_calls: Any | None,
    function_call: Any | None,
    generation_metadata: Mapping[str, Any] | None = None,
    moonshot_reasoning: str | None = None,
) -> dict[str, Any]:
    """Build the persisted assistant message payload for a chat completion.

    ``generation_metadata`` (see ``core.Chat.generation_metadata``) is stored by
    the save function in ``message_metadata.extra_json`` after allow-listing.
    """

    asst_name = sanitize_sender_name(character_card_for_context.get("name") if character_card_for_context else None)
    message_payload: dict[str, Any] = {"role": "assistant", "name": asst_name}
    if assistant_parent_message_id:
        message_payload["parent_message_id"] = assistant_parent_message_id
    if content is not None:
        message_payload["content"] = content
    if tool_calls is not None:
        message_payload["tool_calls"] = tool_calls
    if function_call is not None:
        message_payload["function_call"] = function_call
    if generation_metadata:
        message_payload["generation_metadata"] = dict(generation_metadata)
    if moonshot_reasoning is not None:
        message_payload[MOONSHOT_REASONING_KEY] = moonshot_reasoning
    return message_payload


def assistant_generation_extra(message: Mapping[str, Any]) -> dict[str, Any]:
    """Return the allow-listed generation metadata to store for ``message``.

    Only assistant messages carry it; anything outside the allow-list is dropped.
    """
    if message.get("role") != "assistant":
        return {}
    raw_gen = message.get("generation_metadata")
    extra = sanitize_generation_metadata(raw_gen)
    if extra.get("provider") == "moonshot":
        reasoning = bounded_moonshot_reasoning(message.get(MOONSHOT_REASONING_KEY))
        if reasoning is not None:
            extra[MOONSHOT_REASONING_KEY] = reasoning
    raw_thinking = (
        raw_gen.get(RETAINED_THINKING_KEY)
        if isinstance(raw_gen, Mapping) and RETAINED_THINKING_KEY in raw_gen
        else message.get(RETAINED_THINKING_KEY)
    )
    cleaned_thinking = sanitize_retained_thinking(raw_thinking)
    if cleaned_thinking is not None:
        extra[RETAINED_THINKING_KEY] = cleaned_thinking
    raw_continuation = (
        raw_gen.get(PROVIDER_CONTINUATION_KEY)
        if isinstance(raw_gen, Mapping) and PROVIDER_CONTINUATION_KEY in raw_gen
        else message.get(PROVIDER_CONTINUATION_KEY)
    )
    cleaned_continuation = sanitize_provider_continuation(raw_continuation)
    if cleaned_continuation is not None:
        extra[PROVIDER_CONTINUATION_KEY] = cleaned_continuation
    return extra


async def save_assistant_message(
    *,
    chat_db: Any,
    conversation_id: str,
    save_message_fn: SaveMessageFn,
    payload: dict[str, Any],
) -> str | None:
    """Persist one assistant message payload."""

    return await save_message_fn(chat_db, conversation_id, payload, use_transaction=True)


async def save_tool_messages(
    *,
    chat_db: Any,
    conversation_id: str,
    save_message_fn: SaveMessageFn,
    tool_messages: list[dict[str, Any]],
) -> None:
    """Persist tool result messages in order."""

    for tool_message in tool_messages:
        await save_message_fn(chat_db, conversation_id, tool_message, use_transaction=True)


def native_history_owner_key(request: Any, user_id: Any) -> str:
    """Bind transport namespace to the authenticated account, separately from workspace.

    ASGI root_path preserves trusted reverse-proxy base paths. No forwarded
    header is independently trusted here; the deployment owns ASGI normalization.
    """
    import hashlib
    import json
    from urllib.parse import urlsplit

    parsed = urlsplit(str(request.base_url))
    scheme, host = parsed.scheme.lower(), (parsed.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port
    authority = host + (f":{port}" if port and (scheme, port) not in {("http", 80), ("https", 443)} else "")
    base = f"{scheme}://{authority}{parsed.path.rstrip('/')}"
    payload = json.dumps(["tldw-native-history-owner", 1, base, str(user_id)], ensure_ascii=False, separators=(",", ":"))
    return "native-history-v1:sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def prepare_native_history_message(
    message: dict[str, Any],
    conversation_id: str,
    process_content: Any,
    *,
    max_assistant_text_length: int | None = None,
) -> dict[str, Any]:
    """Prepare validated content and retain the answer when thinking exceeds the reply limit."""
    role = message.get("role")
    content = message.get("content")
    if (
        role == "assistant"
        and isinstance(content, str)
        and max_assistant_text_length is not None
        and len(content) > max_assistant_text_length
    ):
        answer = strip_reasoning_blocks(content)
        if answer.strip():
            content = answer
    parts = content if isinstance(content, list) else []
    if any(not isinstance(part, dict) or part.get("type") not in {"text", "image_url"} for part in parts):
        raise HTTPException(422, detail="Versioned input contains unsupported content parts")
    for part in parts:
        if part.get("type") == "image_url":
            options = part.get("image_url")
            if (not isinstance(options, dict) or set(options) - {"url", "detail"}
                    or options.get("detail", "auto") not in ("auto", "high", "low")):
                raise HTTPException(422, detail="Versioned input contains unsupported image options")
    image_details: list[str] = []
    text, images = await process_content(content, conversation_id, image_details=image_details)
    expected_images = sum(part.get("type") == "image_url" for part in parts)
    if len(images) != expected_images or len(image_details) != expected_images:
        raise HTTPException(422, detail="Versioned input requires every ordered image to be available")
    extra = {"sender_role": role}
    if images:
        extra["image_details"] = image_details
    for key in ("function_call", "tool_call_id"):
        if message.get(key) is not None:
            extra[key] = message[key]
    if message.get("name"):
        extra["tool_name" if role == "tool" else "sender_name"] = message["name"]
    if not "\n".join(text) and not images:
        if message.get("tool_calls"):
            text = ["[tool_calls]"]
            extra["content_placeholder_reason"] = "tool_calls"
        elif role == "tool" and content == "" and message.get("tool_call_id") is not None:
            text = ["[empty tool result]"]
            extra["content_placeholder_reason"] = "empty_tool_result"
        elif message.get("function_call"):
            text = ["[function_call]"]
            extra["content_placeholder_reason"] = "function_call"
        else:
            raise HTTPException(422, detail="Versioned input requires supported content")
    return {"sender": role, "content": "\n".join(text),
            "images": [{"data": data, "mime": mime} for data, mime in images],
            "tool_calls": message.get("tool_calls"), "extra_metadata": extra}


async def save_first_non_stream_reply(cst: "NonStreamCall") -> None:
    """Validate a structured reply, then save the first reply or defer it."""
    from tldw_Server_API.app.core.Chat.chat_service import (
        _build_assistant_message_payload,
        _emit_chat_run_first_completion_metric,
        _nonstream_generation_metadata,
        build_structured_http_exception,
        should_auto_continue_tools_once,
        should_run_legacy_tool_autoexec,
        validate_structured_response,
    )

    cst.assistant_message_id: str | None = None
    cst.tool_execution_payload: list[dict[str, Any]] | None = None
    cst.tool_auto_continue_meta: dict[str, bool] | None = None
    cst.defer_structured_persistence = bool(
        cst.structured_request_context is not None
        and should_run_legacy_tool_autoexec(cst.cleaned_args)
        and isinstance(cst.tool_calls_to_save, list)
        and cst.tool_calls_to_save
        and should_auto_continue_tools_once()
    )
    if cst.structured_request_context is not None and not cst.defer_structured_persistence:
        try:
            cst.structured_metadata = _response_processor.validate_structured_choices(
                choices=cst.processed_choices,
                structured_request_context=cst.structured_request_context,
                validate_structured_response=validate_structured_response,
                fallback_content=cst.content_to_save,
            )
        except (
            _structured_generation.StructuredGenerationCapabilityError,
            _structured_generation.StructuredGenerationParseError,
            _structured_generation.StructuredGenerationSchemaError,
        ) as structured_exc:
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            _exceptions.raise_detached_error(build_structured_http_exception(structured_exc))

    if not (
        cst.should_persist
        and cst.final_conversation_id
        and (cst.content_to_save or cst.tool_calls_to_save or cst.function_call_to_save)
    ):
        return
    message_payload = _build_assistant_message_payload(
        character_card_for_context=cst.character_card_for_context,
        assistant_parent_message_id=cst.assistant_parent_message_id,
        content=cst.content_to_save,
        tool_calls=cst.tool_calls_to_save,
        function_call=cst.function_call_to_save,
        moonshot_reasoning=await _response_processor.approve_non_stream_moonshot_reasoning(cst),
        generation_metadata=_nonstream_generation_metadata(
            llm_response=cst.llm_response,
            choice=cst.first_choice,
            model=cst.model,
            provider=cst.selected_provider,
        ),
    )
    if cst.defer_structured_persistence:
        cst.pending_assistant_payload = message_payload
    else:
        cst.assistant_message_id = await save_assistant_message(
            chat_db=cst.chat_db,
            conversation_id=cst.final_conversation_id,
            save_message_fn=cst.save_message_fn,
            payload=message_payload,
        )


async def flush_deferred_non_stream_persistence(cst: "NonStreamCall") -> None:
    """Validate the tail reply and flush the deferred persistence."""
    from tldw_Server_API.app.core.Chat.chat_service import (
        _emit_chat_run_first_completion_metric,
        build_structured_http_exception,
        validate_structured_response,
    )

    if cst.structured_request_context is not None and cst.structured_metadata is None:
        try:
            cst.structured_metadata = _response_processor.validate_structured_choices(
                choices=cst.processed_choices,
                structured_request_context=cst.structured_request_context,
                validate_structured_response=validate_structured_response,
                fallback_content=cst.content_to_save,
            )
        except (
            _structured_generation.StructuredGenerationCapabilityError,
            _structured_generation.StructuredGenerationParseError,
            _structured_generation.StructuredGenerationSchemaError,
        ) as structured_exc:
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            _exceptions.raise_detached_error(build_structured_http_exception(structured_exc))

    if cst.pending_assistant_payload is not None and cst.should_persist and cst.final_conversation_id:
        cst.assistant_message_id = await save_assistant_message(
            chat_db=cst.chat_db,
            conversation_id=cst.final_conversation_id,
            save_message_fn=cst.save_message_fn,
            payload=cst.pending_assistant_payload,
        )
        cst.pending_assistant_payload = None
    if cst.pending_tool_messages and cst.should_persist and cst.final_conversation_id:
        await save_tool_messages(
            chat_db=cst.chat_db,
            conversation_id=cst.final_conversation_id,
            save_message_fn=cst.save_message_fn,
            tool_messages=cst.pending_tool_messages,
        )
        cst.pending_tool_messages = []


# late imports: moved code reads these at call time (TASK-13950.25 R5)
from tldw_Server_API.app.core.Chat import response_processor as _response_processor
