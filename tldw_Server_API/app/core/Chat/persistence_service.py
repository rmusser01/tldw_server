"""Persistence helpers for chat completion responses."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from loguru import logger

import tldw_Server_API.app.core.Chat.chat_metrics as _chat_metrics
import tldw_Server_API.app.core.exceptions as _exceptions
import tldw_Server_API.app.core.LLM_Calls.structured_generation as _structured_generation
import tldw_Server_API.app.core.Utils.chunked_image_processor as _chunked_image_processor
import tldw_Server_API.app.core.Utils.image_validation as _image_validation
from tldw_Server_API.app.core.Buddy.publication import current_buddy_publication
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import validate_chat_settings_storage
from tldw_Server_API.app.core.Character_Chat.emote_directives import resolve_character_emote_completion
from tldw_Server_API.app.core.Character_Chat.modules.character_utils import sanitize_sender_name
from tldw_Server_API.app.core.Chat.chat_exceptions import ChatDatabaseError, ChatErrorCode, ChatModuleException
from tldw_Server_API.app.core.Chat.completion_errors import _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS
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
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    NotFoundError,
)
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.LLM_Calls.provider_results import MOONSHOT_REASONING_KEY, bounded_moonshot_reasoning
from tldw_Server_API.app.core.Utils.image_validation import get_max_base64_bytes

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.call_state import NonStreamCall

SaveMessageFn = Callable[..., Awaitable[str | None]]
NativeStreamPersistence = Literal["acknowledge", "retain_reasoning", "selected_durable_text"]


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
            resume_state = chat_db.conversation_resume_store.get_roleplay_resume_state(
                conversation_id,
                conn=conn,
                lock_for_update=True,
                owner_client_id=owner_client_id,
            )
            conversation = resume_state["conversation"]
            if (
                conversation.get("scope_type") != "workspace"
                or conversation.get("character_id") is not None
                or conversation.get("assistant_kind") is not None
                or conversation.get("assistant_id") is not None
                or (resume_state.get("behavior_snapshot") or {}).get("status", "missing") != "missing"
            ):
                return
            settings = dict(resume_state.get("settings") or {})
            if settings.get("provider") == provider and settings.get("model") == model:
                return
            settings.update(provider=provider, model=model)
            settings = validate_chat_settings_storage(settings, allow_internal=True)
            if not chat_db.upsert_conversation_settings(
                conversation_id,
                settings,
                conn=conn,
                expected_settings_version=resume_state["settings_version"] or 0,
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


async def _process_content_for_db_sync(
    content_iterable: Any, # Can be list of dicts or string
    conversation_id: str, # For logging
    *,
    image_details: list[str] | None = None,
) -> tuple[list[str], list[tuple[bytes, str | None]]]:
    """
    Async helper to process message content, including base64 decoding.
    Runs within the event loop (uses async image processor when available).
    When supplied, image_details receives one option per successfully decoded image.
    """
    from tldw_Server_API.app.core.Chat import completion_settings as _completion_settings

    text_parts_sync: list[str] = []
    images_sync: list[tuple[bytes, str | None]] = []   # (bytes, mime)

    processed_content_iterable: Any # Define type more specifically if possible
    if content_iterable is None:
        processed_content_iterable = []
    elif isinstance(content_iterable, str):
        processed_content_iterable = [{"type": "text", "text": content_iterable}]
    elif isinstance(content_iterable, list):
        processed_content_iterable = content_iterable
    else:
        logger.warning(
            '[DB SYNC] Unsupported content type={} for conv={}, treating as unsupported text.',
            type(content_iterable),
            conversation_id
        )
        processed_content_iterable = [{"type": "text", "text": f"<unsupported content type: {type(content_iterable).__name__}>"}]

    for part in processed_content_iterable:
        if isinstance(part, str):
            text_parts_sync.append(part)
            continue
        if not isinstance(part, dict):
            if hasattr(part, "model_dump"):
                try:
                    part = part.model_dump(exclude_none=True)
                except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(
                        'model_dump failed for part type={}, falling back to string (error_type={})',
                        type(part).__name__,
                        type(e).__name__,
                    )
                    part = {"type": "text", "text": str(part)}
            else:
                p_type_attr = getattr(part, "type", None)
                if p_type_attr == "text":
                    text_parts_sync.append(str(getattr(part, "text", "")))
                    continue
                if p_type_attr == "image_url":
                    image_url_obj = getattr(part, "image_url", None)
                    if image_url_obj is not None and hasattr(image_url_obj, "model_dump"):
                        try:
                            image_url_obj = image_url_obj.model_dump(exclude_none=True)
                        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug("model_dump failed for image_url_obj (error_type={})", type(e).__name__)
                            image_url_obj = None
                    if not isinstance(image_url_obj, dict):
                        image_url_obj = {"url": getattr(image_url_obj, "url", "") if image_url_obj is not None else ""}
                    part = {"type": "image_url", "image_url": image_url_obj}
                else:
                    text_parts_sync.append(str(part))
                    continue
        p_type = part.get("type")
        if p_type == "text":
            max_text_length = _completion_settings.MAX_TEXT_LENGTH
            snippet = str(part.get("text", ""))[:max_text_length + 1]
            if len(snippet) > max_text_length:
                logger.info(
                    '[DB SYNC] Trimmed over-long text part (>{} chars) for conv={}',
                    max_text_length,
                    conversation_id
                )
                snippet = snippet[:max_text_length]
            text_parts_sync.append(snippet)
        elif p_type == "image_url":
            url_dict = part.get("image_url", {})
            if not isinstance(url_dict, dict):
                if hasattr(url_dict, "model_dump"):
                    try:
                        url_dict = url_dict.model_dump(exclude_none=True)
                    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                        url_dict = {}
                if not isinstance(url_dict, dict):
                    url_dict = {"url": getattr(url_dict, "url", "")}
            url_str = url_dict.get("url", "")
            detail = url_dict.get("detail")
            if not isinstance(detail, str) or detail not in {"auto", "high", "low"}:
                detail = "auto"

            if url_str.startswith("data:"):
                # Use chunked image processor for large images
                image_processor = _chunked_image_processor.get_image_processor()
                if image_processor and len(url_str) > 100000:  # Large image, use chunked processing
                    is_valid, decoded_bytes, mime_type, error_msg = await image_processor.process_image_url(
                        url_str, get_max_base64_bytes()
                    )
                    if is_valid and decoded_bytes:
                        images_sync.append((decoded_bytes, mime_type))
                        if image_details is not None:
                            image_details.append(detail)
                        logger.debug("[DB SYNC] Successfully processed large image for conv={}", conversation_id)
                    else:
                        logger.warning(
                            '[DB SYNC] Large image processing failed for conv={}',
                            conversation_id,
                        )
                        text_parts_sync.append(f"<Image failed: {error_msg}>")
                else:
                    # Small image or processor not available - use standard validation
                    is_valid, mime_type, decoded_bytes = _image_validation.validate_image_url(url_str)
                    if is_valid and decoded_bytes:
                        images_sync.append((decoded_bytes, mime_type))
                        if image_details is not None:
                            image_details.append(detail)
                        logger.debug("[DB SYNC] Successfully validated and decoded image for conv={}", conversation_id)
                    else:
                        logger.warning(
                            '[DB SYNC] Image validation failed for conv={}, storing as text placeholder',
                            conversation_id
                        )
                        # Provide more context about the failed image
                        text_parts_sync.append(f"<Image failed validation: {mime_type if mime_type else 'unknown type'}>")
            else:
                logger.warning(
                    "[DB SYNC] Unsupported image_url source, storing text placeholder. conv={}",
                    conversation_id,
                )
                text_parts_sync.append(f"<Image URL (not processed): {url_str[:200]}>")
    return text_parts_sync, images_sync


def _jsonify_metadata_payload(value: Any) -> Any:
    """Best-effort conversion of metadata objects to JSON-safe structures."""
    if value is None:
        return None
    try:
        encoded = jsonable_encoder(value)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        encoded = value
    try:
        return json.loads(json.dumps(encoded, default=str))
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            'Failed to normalize metadata payload of type {}: {}',
            type(value).__name__,
            exc,
        )
        if isinstance(encoded, (dict, list, str, int, float, bool)) or encoded is None:
            return encoded
        return str(encoded)


def _normalize_message_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    elif isinstance(value, (int, float)):
        try:
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (ValueError, OSError, OverflowError):
            return None
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        s_norm = s[:-1] + "+00:00" if s.endswith("Z") else s
        try:
            dt = datetime.fromisoformat(s_norm)
        except ValueError:
            try:
                dt = datetime.fromtimestamp(float(s), tz=timezone.utc)
            except (ValueError, OSError, OverflowError):
                return None
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (
        dt.astimezone(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _persist_message_sync(
    db: CharactersRAGDB,
    payload: dict[str, Any],
    tool_calls: Any | None,
    extra_metadata: dict[str, Any] | None,
) -> str | None:
    """Persist a message and optional metadata synchronously."""
    message_id = db.add_message(payload)
    if tool_calls is not None or extra_metadata is not None:
        success = message_id is not None and db.add_message_metadata(message_id, tool_calls=tool_calls, extra=extra_metadata)
        if not success:
            raise CharactersRAGDBError(
                f"Failed to persist metadata for message {message_id}"
            )
    return message_id


async def _save_message_turn_to_db(
    db: CharactersRAGDB,
    conversation_id: str,
    message_obj: dict[str, Any],
    use_transaction: bool = False,
    *,
    initial_system: bool = False,
) -> str | None:
    """
    Persist a single user/assistant message.
    - Validates size/format.
    - CPU-bound content processing (image decoding) is run in an executor.
    - DB write is run in an executor.
    - Logs only metadata, never raw content.
    - Generated initial system messages are conditional. Explicit system turns remain ordinary writes.
    """
    from tldw_Server_API.app.core.Buddy.publication import current_buddy_publication
    from tldw_Server_API.app.core.Chat.sync_outbox_arming import current_sync_outbox_arming
    from tldw_Server_API.app.core.exceptions import BuddyPublicationRevokedError

    # Capture before run_in_executor: executor threads do not inherit ContextVars.
    publication = current_buddy_publication.get()
    # An armed save records each row in the Sync v2 outbox in the row's own transaction (#3182).
    sync_outbox = current_sync_outbox_arming.get()
    metrics = _chat_metrics.get_chat_metrics()
    current_loop = asyncio.get_running_loop()
    use_transaction = use_transaction or initial_system
    role = message_obj.get("role")
    if role not in ("user", "assistant", "tool", "system"):
        logger.warning("Skip DB save: invalid role='{}' for conv={}", role, conversation_id)
        return None

    content = message_obj.get("content")

    try:
        # Track image processing if content contains images
        image_start_time = time.time()
        # Call async function directly instead of using run_in_executor
        image_details: list[str] = []
        text_parts, images = await _process_content_for_db_sync(
            content, conversation_id, image_details=image_details,
        )

        # Track image processing metrics if images were processed
        if images:
            image_processing_time = time.time() - image_start_time
            for img_bytes, _ in images:
                try:
                    size = len(img_bytes) if img_bytes is not None else 0
                except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                    size = 0
                metrics.track_image_processing(
                    size_bytes=size,
                    validation_time=image_processing_time
                )
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e_proc:
        error = ChatDatabaseError(
            message="Failed to process message content for saving",
            operation="message_content_processing",
            details={"conversation_id": conversation_id, "role": role},
            cause=e_proc
        )
        error.log()
        return None

    tool_calls_raw = message_obj.get("tool_calls")
    function_call_raw = message_obj.get("function_call")
    serialized_tool_calls = _jsonify_metadata_payload(tool_calls_raw) if tool_calls_raw else None
    serialized_extra: dict[str, Any] | None = None
    if function_call_raw is not None:
        serialized_extra = {"function_call": _jsonify_metadata_payload(function_call_raw)}
    tool_call_id_raw = message_obj.get("tool_call_id")
    if tool_call_id_raw is not None:
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["tool_call_id"] = _jsonify_metadata_payload(tool_call_id_raw)
    if role == "tool":
        tool_name = message_obj.get("name")
        if tool_name:
            if serialized_extra is None:
                serialized_extra = {}
            serialized_extra["tool_name"] = _jsonify_metadata_payload(tool_name)
    # Preserve sender role/name separately to avoid role misclassification when sender is custom.
    sender_meta: dict[str, Any] = {}
    if role in ("user", "assistant", "system", "tool"):
        sender_meta["sender_role"] = _jsonify_metadata_payload(role)
    sender_name_raw = message_obj.get("name")
    if role in ("user", "assistant", "system") and sender_name_raw:
        sender_meta["sender_name"] = _jsonify_metadata_payload(sender_name_raw)
    placeholder_reason: str | None = None

    if not "\n".join(text_parts) and not images:
        if serialized_tool_calls is not None:
            text_parts = [call_display_placeholder("tool_calls", serialized_tool_calls)]
            placeholder_reason = "tool_calls"
        elif role == "tool" and content == "" and tool_call_id_raw is not None:
            text_parts = ["[empty tool result]"]
            placeholder_reason = "empty_tool_result"
        elif function_call_raw is not None and serialized_extra is not None:
            placeholder_reason = "function_call"
            text_parts = [call_display_placeholder("function_call", serialized_extra["function_call"])]
        else:
            logger.warning(
                'Message with no valid content after processing for conv={}, saving placeholder',
                conversation_id,
            )
            text_parts = ["<Message processing failed - no valid content>"]
            placeholder_reason = "invalid_content"

    if placeholder_reason:
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["content_placeholder_reason"] = placeholder_reason

    # This application-only correlation is written with the user, even if the provider fails.
    client_message_id = message_obj.get("client_message_id")
    if role == "user" and isinstance(client_message_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", client_message_id):
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["client_message_id"] = client_message_id

    system_block_id = message_obj.get("system_instruction_block_id")
    if role == "system" and isinstance(system_block_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", system_block_id):
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["system_instruction_block_id"] = system_block_id

    if sender_meta:
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra.update(sender_meta)

    generation_extra = assistant_generation_extra(message_obj)
    if generation_extra:
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra.update(generation_extra)

    if serialized_extra is not None and not serialized_extra:
        serialized_extra = None

    # Persist the primary image via the schema-supported columns.
    primary_image_data: bytes | None = None
    primary_image_mime: str | None = None
    normalized_images: list[dict[str, Any]] = []
    if images:
        for img_bytes, img_mime in images:
            if img_bytes is None or img_mime is None:
                continue
            normalized_images.append({"data": img_bytes, "mime": img_mime})
        if normalized_images:
            primary_image_data = normalized_images[0]["data"]
            primary_image_mime = normalized_images[0]["mime"]

    if normalized_images:
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["image_details"] = image_details

    if not text_parts and normalized_images:
        text_parts = [f"<Image attachment x{len(normalized_images)}>"]
        if serialized_extra is None:
            serialized_extra = {}
        serialized_extra["content_placeholder_reason"] = "image_attachment"

    # Store sender role in DB; preserve display name in metadata.
    sender = role or "assistant"
    if role == "tool":
        sender = "tool"
    parent_message_id_raw = message_obj.get("parent_message_id")
    parent_message_id = (
        parent_message_id_raw.strip()
        if isinstance(parent_message_id_raw, str)
        else None
    )
    db_payload: dict[str, Any] = {
        "conversation_id": conversation_id,
        "sender": sender,
        "content": "\n".join(text_parts) if text_parts else "",
        "image_data": primary_image_data,
        "image_mime_type": primary_image_mime,
        "client_id": db.client_id,
    }
    if parent_message_id:
        db_payload["parent_message_id"] = parent_message_id
    timestamp = _normalize_message_timestamp(message_obj.get("timestamp"))
    if timestamp:
        db_payload["timestamp"] = timestamp
    if normalized_images:
        # Remove helper position key before persisting
        db_payload["images"] = [{"data": item["data"], "mime": item["mime"]} for item in normalized_images]

    try:
        async with metrics.track_database_operation("save_message"):
            # Keep the caller's conversation lock and DB scope until a running
            # write settles. A cancelled request must not start a queued write or retry.
            cancelled = threading.Event()
            if use_transaction or publication is not None or sync_outbox is not None:

                def _persist_with_transaction() -> tuple[str | None, int]:
                    retries = 0
                    max_retries = 3
                    while not cancelled.is_set():
                        try:
                            with db.transaction() as conn:
                                if publication is not None:
                                    publication.repository.assert_publication(conn, publication.turn, conversation_id)
                                payload = db_payload
                                if initial_system:
                                    created_at = db.message_store.initial_system_timestamp(conversation_id, conn=conn)
                                    if created_at is None:
                                        return None, retries
                                    payload = {**db_payload, "timestamp": created_at}
                                message_id = _persist_message_sync(
                                    db,
                                    payload,
                                    serialized_tool_calls,
                                    serialized_extra,
                                )
                                if publication is not None:
                                    publication.repository.record_message(
                                        conn, publication.turn["id"], role, message_id
                                    )
                                if sync_outbox is not None and message_id:
                                    sync_outbox.enqueue_messages(db, conn, conversation_id, [message_id])
                                return message_id, retries
                        except ConflictError:
                            retries += 1
                            if retries >= max_retries:
                                raise
                            cancelled.wait(0.1 * (2**retries))
                    return None, retries

                try:
                    result, retries = await await_owned_worker(
                        current_loop.run_in_executor(None, _persist_with_transaction), cancel_event=cancelled
                    )
                    metrics.track_transaction(success=True, retries=retries)
                    if result:
                        metrics.track_message_saved(conversation_id, role)
                    return result
                except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                    metrics.track_transaction(success=False, retries=0)
                    raise
            else:
                saver = partial(
                    _persist_message_sync,
                    db,
                    db_payload,
                    serialized_tool_calls,
                    serialized_extra,
                )
                result = await current_loop.run_in_executor(None, saver)
                metrics.track_message_saved(conversation_id, role)
                return result
    except BuddyPublicationRevokedError:
        # Fail closed. Ordinary best-effort persistence must not swallow Stop.
        raise
    except (InputError, ConflictError, CharactersRAGDBError) as e_db:
        error = ChatDatabaseError(
            message="Database error saving message",
            operation="save_message",
            details={
                "conversation_id": conversation_id,
                "error_type": type(e_db).__name__,
                "sender": db_payload.get("sender")
            },
            cause=e_db
        )
        error.log()
        return None
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e_unexpected_db:
        unexpected_error = ChatModuleException(
            code=ChatErrorCode.INT_UNEXPECTED_ERROR,
            message="Unexpected error saving message to database",
            details={"conversation_id": conversation_id},
            cause=e_unexpected_db
        )
        unexpected_error.log(level="critical")
        return None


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


# Typed thinking escapes "<" before streaming_utils wraps it in these delimiters.
_RETAINED_THOUGHT = re.compile(r"<think>[^<]*</think>")


def _clean_character_answer(content: str, extra: dict[str, Any]) -> str:
    """Resolve only the visible answer, keeping retained thinking and UTF-16 answer offsets."""
    answer = _RETAINED_THOUGHT.sub("", content)
    resolved = resolve_character_emote_completion(answer)
    if resolved.emote_events:
        extra["mood_label"] = resolved.mood_label
        extra["emote_events"] = [event.model_dump() for event in resolved.emote_events]
    if content == answer:
        return resolved.clean_text
    if answer == resolved.clean_text:
        return content

    # The parser removes entire visible lines. Preserve each retained block in
    # place, including blocks immediately preceding or inside a removed line.
    output = []
    start = offset = 0
    for boundary in re.finditer(_RETAINED_THOUGHT.pattern + r"|\n|\Z", content):
        if boundary[0].startswith("<"):
            continue
        line = content[start:boundary.end()]
        start = boundary.end()
        visible = _RETAINED_THOUGHT.sub("", line)
        if resolved.clean_text.startswith(visible, offset):
            output.append(line)
            offset += len(visible)
        else:
            output.extend(_RETAINED_THOUGHT.findall(line))
    return "".join(output)


async def prepare_native_history_message(
    message: dict[str, Any],
    conversation_id: str,
    process_content: Any,
    *,
    max_assistant_text_length: int | None = None,
    character_emotes: bool = False,
    continue_prefix: str | None = None,
) -> dict[str, Any]:
    """Prepare validated native content, resolving emotes only on newly generated character text."""
    role = message.get("role")
    content = message.get("content")
    extra: dict[str, Any] = {"sender_role": role}
    if continue_prefix is not None and role == "assistant":
        from tldw_Server_API.app.core.Chat.history_continuation import merge_continued_reply

        # The first line of a continuation may be a directive even when the saved
        # reply lacks a final newline. Never reparse the saved reply as new output.
        if character_emotes and isinstance(content, str):
            content = _clean_character_answer(content, extra)
            character_emotes = False
        merged = merge_continued_reply({**message, "content": content}, continue_prefix)["content"]
        if extra.get("emote_events") and isinstance(content, str):
            prefix = merged[:len(merged) - len(content)]
            offset = len(strip_reasoning_blocks(prefix).encode("utf-16-le", errors="surrogatepass")) // 2
            for event in extra["emote_events"]:
                event["at_char"] += offset
        content = merged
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
    if images:
        extra["image_details"] = image_details
    for key in ("function_call", "tool_call_id"):
        if message.get(key) is not None:
            extra[key] = message[key]
    if message.get("name"):
        extra["tool_name" if role == "tool" else "sender_name"] = message["name"]
    if character_emotes and role == "assistant":
        text = [_clean_character_answer("\n".join(text), extra)]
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


async def save_first_non_stream_reply(cst: NonStreamCall) -> None:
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

    cst.assistant_message_id = None
    cst.tool_execution_payload = None
    cst.tool_auto_continue_meta = None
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
        moonshot_reasoning=(
            None if cst.selected_durable_text_only else await _response_processor.approve_non_stream_moonshot_reasoning(cst)
        ),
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


async def flush_deferred_non_stream_persistence(cst: NonStreamCall) -> None:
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
