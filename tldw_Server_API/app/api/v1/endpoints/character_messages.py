# character_messages.py
"""
API endpoints for message management within character chat sessions.
Provides CRUD operations for messages in conversations.
"""

import base64
import binascii
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, TypedDict, TypeVar, cast
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response, status
from loguru import logger
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

import tldw_Server_API.app.api.v1.utils.chat_message_images as _chat_message_images
import tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade as _Character_Chat_Lib_facade
import tldw_Server_API.app.core.Character_Chat.character_conversation_factory as _character_conversation_factory
import tldw_Server_API.app.core.Character_Chat.chat_settings_validation as _chat_settings_validation
import tldw_Server_API.app.core.DB_Management.chacha.message_store as _message_store
import tldw_Server_API.app.core.Sync.v2.server_origin as _server_origin
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    get_request_user,
    require_expected_user,
)

# Database and authentication dependencies
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.document_chat_scope import (
    DocumentChatRequest,
    document_chat_unavailable,
    get_document_chat_request,
    require_linked_document_chat,
)

# Schemas
from tldw_Server_API.app.api.v1.schemas.chat_conversation_schemas import (
    ConversationScopeParams,
)
from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import (
    MessageCreate,
    MessageListResponse,
    MessageResponse,
    MessageUpdate,
    RoleplayResumeUserAppendRequest,
    RoleplayResumeUserAppendResponse,
)
from tldw_Server_API.app.api.v1.schemas.document_chat_schemas import validate_document_chat_citations
from tldw_Server_API.app.api.v1.schemas.history_selection_schemas import HistoryAdmissionV1
from tldw_Server_API.app.api.v1.utils.chat_message_images import (
    _detect_image_mime_type,
    expand_message_images,
    format_message_content,
)
from tldw_Server_API.app.api.v1.utils.chat_message_images import (
    read_messages_with_images as read_messages_with_images,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta

# Character chat helpers
from tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade import (
    find_messages_in_conversation,
    map_sender_to_role,
    replace_placeholders,
    retrieve_message_details,
)

# Rate limiting
from tldw_Server_API.app.core.Character_Chat.character_rate_limiter import (
    CharacterRateLimiter,
    get_character_rate_limiter,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_chat import get_message_publication_lock
from tldw_Server_API.app.core.Character_Chat.modules.character_prompt_presets import (
    build_character_system_prompt,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_resume_contract import RoleplayResumeConflictError
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.chacha.chat_files import (
    live_message_exists,
    owns_live_message,
    public_metadata,
    read_files,
)
from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import chacha_in_transaction
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.Sync.v2 import chat_files as sync_files
from tldw_Server_API.app.core.Sync.v2.chat_first_link import message_payload
from tldw_Server_API.app.core.Sync.v2.chat_payloads import message_tombstone_payload
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    AppliedServerOriginObject,
    SyncServerOriginIdempotencyConflictError,
    SyncServerOriginMaterializationError,
    SyncServerOriginMutationNotSupportedError,
    capture_applied_server_origin_write,
    server_origin_object_id,
    server_origin_stable_key,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    get_active_chat_server_origin_sync_service_for_user as get_active_server_origin_sync_service_for_user,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync_Contracts.chat_files import MAX_TOTAL_BYTES, descriptors, validate_file_info

_CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


router = APIRouter(dependencies=[Depends(require_expected_user)])


class _PostMessageOptions(TypedDict, total=False):
    """Optional metadata forwarded only when supplied."""

    metadata_extra: dict[str, Any]


class _CharacterCardReader(Protocol):
    """CharacterStore lookup dynamically delegated by CharactersRAGDB."""

    def get_character_card_by_id(self, character_id: int) -> dict[str, Any] | None: ...


_HistoryWrite = TypeVar("_HistoryWrite")

# ========================================================================
# Helper Functions
# ========================================================================

def _convert_db_message_to_response(msg_data: dict[str, Any]) -> MessageResponse:
    """Convert database message to response model."""
    return MessageResponse(
        id=msg_data.get('id', ''),
        conversation_id=msg_data.get('conversation_id', ''),
        parent_message_id=msg_data.get('parent_message_id'),
        sender=msg_data.get('sender', ''),
        content=msg_data.get('content') or '',
        timestamp=msg_data.get('timestamp', datetime.now(timezone.utc)),
        ranking=msg_data.get('ranking'),
        has_image=bool(msg_data.get('image_data')),
        version=msg_data.get('version', 1),
        tldw_history_recovery_v1=msg_data.get("tldw_history_recovery_v1"),
    )


def _message_sync_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SyncServerOriginIdempotencyConflictError):
        envelope = exc.envelope
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "sync_server_origin_idempotency_conflict",
                "message": "The idempotency key was already used for a different chat message change.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
            },
        )
    if isinstance(exc, SyncServerOriginMaterializationError):
        envelope = exc.envelope
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_materialization_failed",
                "message": "Sync accepted the server-origin message change but projection apply failed.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
                "apply_error_code": envelope.apply_error_code,
                "apply_error_message": envelope.apply_error_message,
            },
        )
    if isinstance(exc, SyncServerOriginMutationNotSupportedError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": str(exc),
                "dataset_id": exc.dataset.dataset_id,
                "domain": exc.domain,
            },
        )
    if isinstance(exc, SyncStoreError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_append_failed",
                "message": "Sync could not record the server-origin message change.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "error_code": "sync_server_origin_failed",
            "message": "Sync failed while recording the server-origin message change.",
        },
    )


def _active_message_sync_service(
    current_user: User,
    scope: ConversationScopeParams,
) -> SyncV2Service | None:
    if scope.scope_type == "workspace":
        return None
    return get_active_server_origin_sync_service_for_user(str(current_user.id))


def _applied_message_object(db: CharactersRAGDB, message_id: str, owner_id: str, dataset_id: str) -> AppliedServerOriginObject:
    """Describe a stored message as the ``chat.message`` append other devices receive.

    The payload has the same fields as a Sync-routed append and is read back from
    the row, so the parent and timestamp are the ones the owner transaction
    stored. Owner-only history provenance is not part of it.
    """
    row = db.get_message_by_id(message_id)
    if row is None:
        raise CharactersRAGDBError(f"Message {message_id} is unavailable for Sync capture.")
    payload = message_payload(row, owner_id)
    with db.transaction() as conn:
        originals = read_files(conn, message_id)
    if originals:
        payload["attachments"] = descriptors(dataset_id, message_id, originals)
    return AppliedServerOriginObject(
        domain="chat.message",
        operation="append",
        object_id=message_id,
        parent_id=str(row["conversation_id"]),
        payload=payload,
    )


def _publish_history_messages(
    sync_service: SyncV2Service,
    db: CharactersRAGDB,
    *,
    owner_id: str,
    chat_id: str,
    message_ids: list[str],
    write: Callable[[], _HistoryWrite],
) -> _HistoryWrite:
    """Run a versioned history write inside the Sync projection fence and publish its messages.

    Admission and settlement validate and append under the conversation owner's
    transaction, which a Sync materializer cannot replay. So the owner write
    commits first, inside the fence, and each message in ``message_ids`` that
    Sync has not seen is then recorded as an applied ``chat.message`` append, in
    that order. Both writes are idempotent by message id, so a request repeated
    after a lost capture publishes the message it already stored.
    """
    dataset = _server_origin._active_default_personal_dataset(sync_service, owner_id, chat_only=True)
    dataset_id = dataset.dataset_id
    # A settlement can adopt an input that was saved before this device linked.
    # Stage that input's originals before taking the journal projection fence.
    for message_id in message_ids:
        if sync_service.store.get_current_head(dataset_id, "chat.message", message_id) is not None:
            continue
        with db.transaction() as conn:
            files = read_files(conn, message_id) if live_message_exists(conn, message_id, chat_id) else []
        if files:
            if not sync_files.available(sync_service, dataset):
                raise SyncStoreError("Chat attachment capture is unavailable")
            sync_files.publish_files(sync_service, dataset_id, owner_id, message_id, files)
    return capture_applied_server_origin_write(
        sync_service,
        user_id=owner_id,
        source="server_api",
        claims=[("chat.message", message_id) for message_id in message_ids],
        write=write,
        describe=lambda _result: [_applied_message_object(db, message_id, owner_id, dataset_id) for message_id in message_ids],
    )


def _verify_conversation_access(
    db: CharactersRAGDB,
    conversation_id: str,
    user_id: int,
    scope: ConversationScopeParams | None = None,
) -> dict[str, Any]:
    """
    Verify user has access to a conversation.

    Args:
        db: Database instance
        conversation_id: Conversation ID to check
        user_id: User ID to verify

    Returns:
        Conversation data if access allowed

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized
    """
    conversation = db.conversation_store.get_conversation_by_id(conversation_id)

    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {conversation_id} not found"
        )

    stored_client_id = str(conversation.get('client_id', '')).strip()
    request_user_id = str(user_id).strip()
    if stored_client_id != request_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this chat session"
        )
    expected_scope = scope or ConversationScopeParams()
    conversation_scope = conversation.get("scope_type") or "global"
    conversation_workspace_id = conversation.get("workspace_id")
    if conversation_scope != expected_scope.scope_type:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {conversation_id} not found",
        )
    if (
        expected_scope.scope_type == "workspace"
        and conversation_workspace_id != expected_scope.workspace_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {conversation_id} not found",
        )

    return conversation

def _verify_message_access(
    db: CharactersRAGDB,
    message_id: str,
    user_id: int,
    scope: ConversationScopeParams | None = None,
    *,
    include_deleted: bool = False,
) -> dict[str, Any]:
    """
    Verify user has access to a message using DB abstractions.
    """
    message = db.get_message_by_id(message_id, include_deleted=include_deleted)
    if not message:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Message {message_id} not found"
        )
    conv = _verify_conversation_access(
        db,
        str(message.get('conversation_id')),
        user_id,
        scope,
    )
    message['client_id'] = conv.get('client_id')
    return message


def _resolve_message_scope(
    scope_type: Literal["global", "workspace"] | None,
    workspace_id: str | None,
) -> ConversationScopeParams:
    try:
        return ConversationScopeParams(
            scope_type=scope_type or "global",
            workspace_id=workspace_id,
        )
    except ValidationError as exc:
        detail = exc.errors()[0].get("msg") if exc.errors() else str(exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        ) from exc

# ========================================================================
# Message Endpoints
# ========================================================================


@router.post(
    "/chats/{chat_id}/roleplay/messages",
    response_model=RoleplayResumeUserAppendResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Messages"],
)
async def append_roleplay_resume_input(
    body: RoleplayResumeUserAppendRequest,
    chat_id: str = Path(..., description="Chat session ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None),
    workspace_id: str | None = Query(None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Append exactly one owned global Resume input or replay its original receipt."""
    from tldw_Server_API.app.core.Character_Chat.roleplay_resume_prompt import format_roleplay_resume_messages

    scope = _resolve_message_scope(scope_type, workspace_id)
    if scope.scope_type != "global" or scope.workspace_id is not None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if _active_message_sync_service(current_user, scope) is not None:
        raise HTTPException(status_code=409, detail=RoleplayResumeConflictError("resume_sync_unsupported").to_detail())
    limiter = get_character_rate_limiter()
    await limiter.check_message_send_rate(current_user.id)
    try:
        return await run_in_threadpool(
            db.conversation_resume_store.append_idempotent_user_message,
            chat_id,
            body.model_dump(mode="json"),
            owner_client_id=str(current_user.id),
            build_messages=format_roleplay_resume_messages,
            validate_message_count=lambda count: limiter.validate_message_limit(chat_id, count),
        )
    except RoleplayResumeConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
    except (NotFoundError, InputError, ConflictError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Unable to append the Resume input.") from exc


async def _verify_message_send_access(
    db: CharactersRAGDB, chat_id: str, user: User, scope: ConversationScopeParams, message: MessageCreate,
    rate_limiter: CharacterRateLimiter,
) -> dict[str, Any]:
    """Check message quotas, conversation ownership, and an explicit parent."""
    await rate_limiter.check_message_send_rate(user.id)
    conversation = _verify_conversation_access(db, chat_id, user.id, scope)
    try:
        msg_count = db.count_messages_for_conversation(chat_id)
        await rate_limiter.check_message_limit(chat_id, msg_count + 1)
    except HTTPException:
        raise
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "count_messages_for_conversation failed for chat_id={} include_deleted={} error={}",
            chat_id, False, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to validate chat message limit right now.",
        ) from exc

    if message.parent_message_id and message.tldw_history_selection_v1 is None:
        parent = _verify_message_access(db, message.parent_message_id, user.id, scope)
        if parent.get("conversation_id") != chat_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Parent message must be from the same conversation",
            )
    return conversation


def _decode_message_images(message_data: MessageCreate) -> list[tuple[bytes, str]]:
    """Decode and validate single or multiple base64 images attached to a chat message."""
    raw_image_inputs: list[str] = []
    if message_data.images_base64:
        raw_image_inputs.extend(
            item for item in message_data.images_base64 if isinstance(item, str) and item.strip()
        )
    if message_data.image_base64 and message_data.image_base64.strip():
        if not raw_image_inputs or raw_image_inputs[0] != message_data.image_base64:
            raw_image_inputs.insert(0, message_data.image_base64)
    if len(raw_image_inputs) > 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At most 8 images may be attached to a single message.",
        )
    if not raw_image_inputs:
        return []

    import base64

    try:
        _max_img_bytes = int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS:
        _max_img_bytes = 5 * 1024 * 1024
    max_b64_len = ((_max_img_bytes + 2) // 3) * 4

    decoded_images: list[tuple[bytes, str]] = []
    for raw_b64 in raw_image_inputs:
        try:
            cleaned_b64 = raw_b64
            if cleaned_b64.startswith("data:") and "base64," in cleaned_b64:
                cleaned_b64 = cleaned_b64.split("base64,", 1)[1]
            cleaned_b64 = "".join(cleaned_b64.split())
            if not cleaned_b64:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid image data. Empty base64 payload.",
                )
            cleaned_b64 = cleaned_b64 + ("=" * (-len(cleaned_b64) % 4))
            if len(cleaned_b64) > max_b64_len:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Image too large. Max {_max_img_bytes} bytes allowed.",
                )
            img_data = base64.b64decode(cleaned_b64, validate=True)
            if isinstance(img_data, (bytes, bytearray)) and len(img_data) > _max_img_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Image too large. Max {_max_img_bytes} bytes allowed.",
                )
            detected_mime = _detect_image_mime_type(img_data)
            if detected_mime is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid image data. Supported formats: PNG, JPEG, GIF, WebP, BMP, ICO.",
                )
            decoded_images.append((bytes(img_data), detected_mime))
        except HTTPException:
            raise
        except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to decode image data: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to decode image data. Please provide valid base64-encoded image.",
            ) from e
    return decoded_images


def _decode_files(items) -> list[dict]:
    """Bound the complete request before allocating any decoded originals."""
    if sum(len(item.data_base64) for item in items) > (MAX_TOTAL_BYTES + 2) // 3 * 4 + 4 * len(items):
        raise HTTPException(413, detail="Chat attachments exceed the message byte limit")
    files = []
    try:
        for item in items:
            data = base64.b64decode(item.data_base64, validate=True)
            validate_file_info(item.mime_type, item.display_name, len(data))
            file = {"data": data, "mime_type": item.mime_type, "display_name": item.display_name}
            sync_files.validate_image(file)
            files.append(file)
        if sum(len(file["data"]) for file in files) > MAX_TOTAL_BYTES:
            raise HTTPException(413, detail="Chat attachments exceed the message byte limit")
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, detail="Invalid Chat attachment") from exc
    return files


def _message_sender(role: str) -> str:
    """Map a request role to the sender stored with the message."""
    return role if role in {"user", "assistant", "system"} else "user"


def _send_workspace_message(
    db: CharactersRAGDB,
    chat_id: str,
    message_data: MessageCreate,
    current_user: User,
    scope: Any,
    rate_limiter: Any,
    *,
    decoded_images: list[tuple[bytes, str]],
    originals: list[dict],
) -> MessageResponse | None:
    """Publish one workspace message under its locks, then schedule optional tagging."""
    image_data, image_mime_type = decoded_images[0] if decoded_images else (None, None)
    extra_decoded_images = decoded_images[1:]
    # This endpoint owns commit. Borrowed callers use the strict helper
    # directly and keep their own rollback and postcommit responsibilities.
    with get_message_publication_lock(chat_id):
        response = None
        try:
            with db._keyword_publication() as conn:
                if scope.workspace_id is None:
                    raise HTTPException(status_code=400, detail="Workspace ID is required")
                db.workspace_store.lock_workspace_for_content_write(conn, scope.workspace_id)
                # Match the history writer order so a blocked reply never holds the editor's message.
                resume = db.conversation_resume_store.get_roleplay_resume_state(
                    chat_id, conn=conn, lock_for_update=True, owner_client_id=str(current_user.id),
                )
                locked = resume.get("conversation")
                if not isinstance(locked, Mapping):
                    raise CharactersRAGDBError("Message publication has incomplete conversation state")
                if (
                    str(locked.get("client_id", "")).strip() != str(current_user.id).strip()
                    or locked.get("scope_type") != "workspace"
                    or locked.get("workspace_id") != scope.workspace_id
                ):
                    raise HTTPException(status_code=404, detail=f"Chat session {chat_id} not found")
                if message_data.parent_message_id:
                    db.message_store.lock_message_for_edit(message_data.parent_message_id, conn=conn)
                    parent = db.message_store.get_message_by_id(
                        message_data.parent_message_id, include_deleted=True, strict_images=True
                    )
                    if not parent or parent.get("deleted") or parent.get("conversation_id") != chat_id:
                        raise HTTPException(status_code=404, detail="Parent message no longer belongs to this conversation")
                rate_limiter.validate_message_limit(chat_id, resume["message_count"] + 1)
                locked_conversation = db.conversation_store.get_conversation_by_id(chat_id)
                if not locked_conversation:
                    raise NotFoundError("Conversation not found.")
                character_id = locked_conversation.get("character_id")
                character = (
                    cast(_CharacterCardReader, db).get_character_card_by_id(character_id)
                    if character_id else None
                )
                character_name = character.get("name", "Assistant") if character else "Assistant"
                user_name = locked_conversation.get("user_name", "User")
                published_id = _Character_Chat_Lib_facade.post_message_to_conversation(
                    db=db, conversation_id=chat_id, character_name=character_name,
                    message_content=message_data.content or "", is_user_message=message_data.role == "user",
                    parent_message_id=message_data.parent_message_id, image_data=image_data,
                    image_mime_type=image_mime_type, sender_override=_message_sender(message_data.role),
                    owner_user_id=current_user.id, conn=conn,
                    metadata_extra=message_data.metadata_extra, original_files=originals,
                )
                if not published_id:
                    raise CharactersRAGDBError("Message publication returned no message ID")
                created_id = published_id
                if extra_decoded_images:
                    images = extra_decoded_images if db.get_message_images(created_id, strict=True) else decoded_images
                    for extra_bytes, extra_mime in images:
                        db.message_store.append_message_image(
                            created_id, extra_bytes, extra_mime, conn=conn, commit=False
                        )
                published_msg = db.message_store.get_message_by_id(created_id, strict_images=True)
                if not published_msg:
                    raise CharactersRAGDBError("Message publication could not read the created message")
                published_msg["content"] = replace_placeholders(
                    published_msg.get("content") or "", character_name, user_name,
                )
                response = _convert_db_message_to_response(published_msg)
        except KeywordPublicationCommittedCleanupError:
            if response is None:
                raise
            logger.warning("Workspace message committed but publication cleanup failed for chat {}", chat_id)
    # Publication is durable and locks are released. Enrichment failure
    # must not encourage clients to retry a message that was committed.
    try:
        from tldw_Server_API.app.core.Chat.conversation_enrichment import schedule_auto_tagging

        schedule_auto_tagging(db, chat_id, owner_user_id=current_user.id)
    except Exception as exc:  # noqa: BLE001 - Never fail an already committed send for an optional trigger.
        logger.warning("Postcommit auto-tagging scheduling failed for chat {}: {}", chat_id, type(exc).__name__)
    return response


@router.post("/chats/{chat_id}/messages", response_model=MessageResponse,
             status_code=status.HTTP_201_CREATED,
             summary="Send a message in a chat", tags=["Messages"])
async def send_message(
    message_data: MessageCreate,
    request: Request,
    chat_id: str = Path(..., description="Chat session ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    chat_request: DocumentChatRequest = Depends(get_document_chat_request),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """
    Add a new message to a chat session.

    Args:
        chat_id: Chat session ID
        message_data: Message content and metadata
        db: Database instance
        chat_request: Authenticated user and optional document target

    Returns:
        Created message details

    Raises:
        HTTPException: 404 if chat not found, 403 if unauthorized, 429 if rate limited.
            409 `{status, code}` when a versioned admission or settlement is stale. With
            `tldw_history_branch: false`, a selection whose last message already has a
            live child is refused with code `history_branch_changed` plus
            `conversation_id`, `parent_message_id`, `leaf_ids` and `history_version`.
    """
    current_user, document = chat_request.user, chat_request.document
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        # Check before preflight reads start our own implicit PostgreSQL transaction.
        if scope.scope_type == "workspace" and chacha_in_transaction(db):
            raise ConflictError("Message send cannot borrow an outer transaction.", entity="conversations", entity_id=chat_id)
        citations = message_data.document_chat_sources_v1
        if citations is not None and (document is None or message_data.tldw_history_admission_v1 is None):
            raise HTTPException(422, detail="Document chat sources require a linked assistant reply")
        document_metadata = None
        if document:
            if scope.scope_type != "global":
                raise document_chat_unavailable()
            require_linked_document_chat(db, target=document, chat_id=chat_id, owner_id=str(current_user.id))
            if message_data.tldw_history_admission_v1 is None and (
                message_data.tldw_history_selection_v1 is None or message_data.tldw_history_branch is not False
            ):
                raise HTTPException(422, detail="Document chat inputs require a current history selection")
            if citations is not None:
                try:
                    document_metadata = {"document_chat_sources_v1": validate_document_chat_citations(
                        citations, document.media_uuid,
                    )}
                except ValueError as exc:
                    raise HTTPException(422, detail=str(exc)) from None
        document_write = {"document_media_uuid": str(document.media_uuid)} if document else {}
        rate_limiter = get_character_rate_limiter()
        conversation = await _verify_message_send_access(db, chat_id, current_user, scope, message_data, rate_limiter)

        sender_override = _message_sender(message_data.role)
        is_user_message = message_data.role == "user"

        # Resolve character/user names for placeholder handling and message sender defaults
        character_id = conversation.get('character_id')
        character = db.get_character_card_by_id(character_id) if character_id else None
        character_name = character.get('name', 'Assistant') if character else 'Assistant'
        user_name = conversation.get('user_name', 'User')

        # Handle single or multiple base64 images if provided
        decoded_images = _decode_message_images(message_data)
        image_data = decoded_images[0][0] if decoded_images else None
        image_mime_type = decoded_images[0][1] if decoded_images else None
        extra_decoded_images = decoded_images[1:] if len(decoded_images) > 1 else []

        history_admission = None
        versioned = any(value is not None for value in (
            message_data.tldw_history_selection_v1,
            message_data.tldw_history_admission_v1,
            message_data.tldw_history_existing_input_v1,
        ))
        sync_service = _active_message_sync_service(current_user, scope)
        if document and sync_service is not None:
            raise HTTPException(409, detail={"status": "unsupported_history_capability", "code": "sync_owner_unsupported"})
        if message_data.metadata_extra is not None and (scope.scope_type != "workspace" or sync_service is not None):
            raise HTTPException(400, detail="Recorded RAG references require an unsynced workspace assistant message.")

        originals = await run_in_threadpool(_decode_files, message_data.attachments) if message_data.attachments else []
        if sync_service is not None and (image_data is not None or originals):
            dataset = _server_origin._active_default_personal_dataset(sync_service, str(current_user.id), chat_only=True)
        if sync_service is not None and (image_data is not None or originals) and not sync_files.available(sync_service, dataset):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "sync_v2_binary_message_unsupported",
                    "message": "Sync v2 M1 does not support binary chat message attachments.",
                },
            )
        file_manifest = None
        if sync_service is not None and (image_data is not None or originals):
            if not originals:
                originals = [{"data": data, "mime_type": mime, "display_name": None} for data, mime in decoded_images]
            created_id = ((message_data.id if versioned else server_origin_object_id("chat.message", idempotency_key))
                          or str(uuid.uuid4()))
            try:
                file_manifest = await run_in_threadpool(sync_files.publish_files, sync_service, dataset.dataset_id,
                                                        str(current_user.id), created_id, originals)
            except ValueError as exc:
                raise HTTPException(422, detail="Invalid Chat attachment") from exc
            except SyncStoreError as exc:
                raise _message_sync_http_error(exc) from exc
        if versioned:
            from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
            from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key
            data: dict[str, Any] = {"id": message_data.id, "sender": sender_override, "content": message_data.content,
                    "image_data": image_data, "image_mime_type": image_mime_type}
            if originals:
                data["original_files"] = originals
            if message_data.metadata_extra is not None:
                data["extra_metadata"] = message_data.metadata_extra
            if document_metadata:
                data["extra_metadata"] = document_metadata
            if "parent_message_id" in message_data.model_fields_set:
                data["parent_message_id"] = message_data.parent_message_id
            owner = native_history_owner_key(request, current_user.id)
            owner_id = str(current_user.id)
            if message_data.tldw_history_selection_v1 is not None:
                selection = message_data.tldw_history_selection_v1.model_dump(mode="json")
                # The admitted message is the only row this write creates.
                published_ids = [message_data.id]

                def history_write() -> tuple[str, dict[str, Any] | None]:
                    admission = db.append_selected_history_input(
                        chat_id,
                        selection,
                        data,
                        owner_client_id=owner_id,
                        owner_key=owner,
                        history_branch=message_data.tldw_history_branch,
                        history_edit=(
                            message_data.tldw_history_edit_v1.model_dump(mode="json")
                            if message_data.tldw_history_edit_v1 is not None
                            else None
                        ),
                        **document_write,
                    )
                    return admission["input_message_id"], admission
            elif message_data.tldw_history_admission_v1 is not None:
                reference = message_data.tldw_history_admission_v1.model_dump(mode="json")
                # The accepted input goes first, so a reply is never published ahead of
                # an input whose own capture was lost.
                published_ids = [reference["input_message_id"], message_data.id]

                def history_write() -> tuple[str, dict[str, Any] | None]:
                    return db.settle_history_admission(
                        chat_id, reference, data, owner_client_id=owner_id, owner_key=owner, **document_write), None
            else:
                selection = message_data.tldw_history_existing_input_v1.model_dump(mode="json")
                published_ids = [message_data.id]

                def history_write() -> tuple[str, dict[str, Any] | None]:
                    return db.settle_selected_existing_input(
                        chat_id, selection, data, owner_client_id=owner_id, owner_key=owner), None
            try:
                if sync_service is None:
                    created_id, history_admission = await run_in_threadpool(history_write)
                else:
                    created_id, history_admission = await run_in_threadpool(
                        _publish_history_messages, sync_service, db, chat_id=chat_id,
                        owner_id=owner_id, message_ids=published_ids, write=history_write)
            except HistorySelectionError as exc:
                raise HTTPException(409, detail={"status": "stale_selection", "code": exc.code, **exc.details}) from exc
            except NotFoundError:
                raise document_chat_unavailable() from None
            except SyncStoreError as sync_exc:
                raise _message_sync_http_error(sync_exc) from sync_exc
        elif sync_service is not None:
            if file_manifest is None:
                created_id = server_origin_object_id("chat.message", idempotency_key) or str(uuid.uuid4())
            stable_key = server_origin_stable_key(
                source="server_api",
                domain="chat.message",
                operation="append",
                idempotency_key=idempotency_key,
            )
            timestamp = sync_service.clock() or datetime.now(timezone.utc).isoformat()
            try:
                _server_origin.capture_server_origin_mutation(
                    sync_service,
                    user_id=str(current_user.id),
                    domain="chat.message",
                    operation="append",
                    object_id=created_id,
                    parent_id=chat_id,
                    payload={
                        "conversation_id": chat_id,
                        "parent_message_id": message_data.parent_message_id,
                        "sender": sender_override,
                        "content": message_data.content or "",
                        **({"attachments": file_manifest} if file_manifest is not None else {}),
                        "timestamp": timestamp,
                        "client_id": str(current_user.id),
                    },
                    source="server_api",
                    stable_key=stable_key,
                )
            except Exception as sync_exc:
                raise _message_sync_http_error(sync_exc) from sync_exc
        elif scope.scope_type == "workspace":
            return _send_workspace_message(
                db, chat_id, message_data, current_user, scope, rate_limiter,
                decoded_images=decoded_images, originals=originals,
            )
        elif originals:
            def save_originals() -> str:
                """Persist workspace references together with all ordered files or neither."""
                with db.transaction() as conn:
                    mid = db.add_message({
                        "conversation_id": chat_id, "sender": sender_override, "content": message_data.content or "",
                        "parent_message_id": message_data.parent_message_id, "client_id": str(current_user.id),
                        "original_files": originals,
                    }, conn=conn)
                    if mid is None:
                        raise InputError("Could not preserve workspace message references.")
                    if message_data.metadata_extra is not None and not db.set_message_metadata_extra(
                        mid, message_data.metadata_extra, conn=conn
                    ):
                        raise InputError("Could not preserve workspace message references.")
                    return mid

            created_id = await run_in_threadpool(save_originals)
        else:
            # Add to database via Character_Chat guardrails
            options: _PostMessageOptions = {}
            if message_data.metadata_extra is not None:
                options["metadata_extra"] = message_data.metadata_extra
            posted_id = _Character_Chat_Lib_facade.post_message_to_conversation(
                db=db,
                conversation_id=chat_id,
                character_name=character_name,
                message_content=message_data.content,
                is_user_message=is_user_message,
                parent_message_id=message_data.parent_message_id,
                image_data=image_data,
                image_mime_type=image_mime_type,
                sender_override=sender_override,
                owner_user_id=current_user.id,
                **options,
            )

            if not posted_id:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to create message"
                )
            created_id = posted_id

        if extra_decoded_images and created_id and file_manifest is None:
            existing_imgs = db.get_message_images(created_id)
            images_to_append = decoded_images if not existing_imgs else extra_decoded_images
            for extra_bytes, extra_mime in images_to_append:
                db.append_message_image(created_id, extra_bytes, extra_mime)

        # Retrieve created message with placeholder parameters
        created_msg = retrieve_message_details(db, created_id, character_name, user_name)

        logger.info(f"Created message {created_id} in chat {chat_id} by user {current_user.id}")

        response = _convert_db_message_to_response(created_msg)
        response.tldw_history_admission_v1 = (
            HistoryAdmissionV1.model_validate(history_admission) if history_admission is not None else None
        )
        return response

    except HTTPException:
        raise
    except ConflictError as e:
        # Optimistic lock or state conflict during creation
        logger.warning(f"Conflict sending message to chat {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except InputError as exc:
        logger.warning(f"Input error sending message to chat {chat_id}: {exc}")
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to send message",
            payload_too_large_substrings=("exceeds maximum size",),
        ) from exc
    except (CharactersRAGDBError, NotFoundError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to send message") from exc
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error sending message to chat {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while sending message"
        ) from e


def _format_chat_completion_page(
    db: CharactersRAGDB,
    chat_id: str,
    paginated: list[dict[str, Any]],
    attachment_urls: Mapping[str, list[str]],
    *,
    character: dict[str, Any] | None,
    character_name: str,
    user_name: str,
    include_character_context: bool,
    include_deleted: bool,
    include_message_ids: bool,
    include_metadata: bool,
    offset: int,
    _replace_text: Callable[[Any], str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build completion messages and their optional metadata sidecar."""
    # Return format ready for chat completions endpoint
    formatted_messages = []
    metadata_extra_map: dict[str, Any] = {}

    # Add system prompt only on the first page and only if no system message exists in DB
    if character and include_character_context and offset == 0:
        has_system_in_db = db.has_system_message_for_conversation(
            chat_id,
            include_deleted=include_deleted,
        )
        if not has_system_in_db:
            system_prompt = build_character_system_prompt(
                character,
                character_name,
                user_name,
            )
            formatted_messages.append({
                "role": "system",
                "content": system_prompt.strip()
            })

    # Add conversation messages with optional tool role messages
    import re as _re
    _suffix_re = _re.compile(r"\[tool_calls\]\s*:\s*(\{.*|\[.*)$", _re.DOTALL)
    for msg in paginated:
        role = map_sender_to_role(
            msg.get('sender'),
            character_name if character else None,
            default_role="user",
        )
        content = _replace_text(msg.get('content'))
        msg_id = msg.get('id')

        base_message: dict[str, Any] = {
            "role": role,
            "content": format_message_content(content, attachment_urls.get(msg_id, []) if msg_id else [], msg.get("image_details")),
        }
        if include_message_ids and msg_id:
            base_message["message_id"] = msg_id

        # If assistant message has tool_calls in metadata, include tool role messages (OpenAI-compatible)
        md = None
        try:
            md = db.get_message_metadata(msg_id) if msg_id else None
        except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS:
            md = None

        if include_metadata and md and md.get('extra') is not None and msg_id:
            metadata_extra_map[msg_id] = md.get('extra')

        # Add the original message first
        tool_calls_list = None
        if role == 'assistant':
            if md and isinstance(md.get('tool_calls'), list) and md.get('tool_calls'):
                tool_calls_list = md.get('tool_calls')
            else:
                # Fallback: parse inline suffix if present
                try:
                    match = _suffix_re.search(content or '')
                    if match:
                        import json as _json
                        parsed = _json.loads(match.group(1).strip())
                        if isinstance(parsed, dict) and 'tool_calls' in parsed:
                            tool_calls_list = parsed.get('tool_calls')
                        else:
                            tool_calls_list = parsed
                        if not isinstance(tool_calls_list, list):
                            tool_calls_list = None
                except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"character_messages: failed to parse tool_calls from suffix: {e}")
                    tool_calls_list = None

        if role == 'assistant' and tool_calls_list:
            # Optionally include tool_calls array on assistant message for completeness
            base_message_with_tools = dict(base_message)
            base_message_with_tools["tool_calls"] = tool_calls_list
            formatted_messages.append(base_message_with_tools)

            # Emit tool role messages after the assistant message
            tool_results_by_id: dict[str, Any] = {}
            try:
                extra = md.get('extra') or {}
                # Common pattern: extra.tool_results: { tool_call_id: { ... } }
                tr = extra.get('tool_results') if isinstance(extra, dict) else None
                if isinstance(tr, dict):
                    tool_results_by_id = tr
            except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"character_messages: failed to extract tool_results: {e}")
                tool_results_by_id = {}

            for tc in tool_calls_list:
                tc_id = None
                tc_name = None
                try:
                    tc_id = tc.get('id')
                    func = tc.get('function') or {}
                    tc_name = func.get('name')
                except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"character_messages: tool_call parse error: {e}")
                tool_content = ""
                # If we have stored results keyed by tool_call_id, include them
                try:
                    if tc_id and tool_results_by_id.get(tc_id) is not None:
                        # Convert result to string; JSON-encode if needed
                        res = tool_results_by_id.get(tc_id)
                        if isinstance(res, (dict, list)):
                            import json as _json
                            tool_content = _json.dumps(res)
                        else:
                            tool_content = str(res)
                except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"character_messages: failed to stringify tool result: {e}")
                tool_msg: dict[str, Any] = {"role": "tool", "content": tool_content}
                if tc_id:
                    tool_msg["tool_call_id"] = tc_id
                if tc_name:
                    tool_msg["name"] = tc_name
                formatted_messages.append(tool_msg)
        else:
            # No tools: append base message as-is
            formatted_messages.append(base_message)

    return formatted_messages, metadata_extra_map


@router.get("/chats/{chat_id}/messages",
            summary="Get messages in a chat", tags=["Messages"],
            responses={200: {
                "model": MessageListResponse,
                "description": "Standard message list. Protected recovery requires this nondeleted, unformatted projection; completion formatting remains opt-in.",
            }},
            openapi_extra={"x-tldw-history-recovery-read": {"version": 1, "projection": "protected_live_v1"}})
async def get_chat_messages(
    request: Request = None,
    chat_id: str = Path(..., description="Chat session ID"),
    limit: int = Query(50, ge=1, le=200, description="Number of messages to return"),
    offset: int = Query(0, ge=0, description="Number of messages to skip"),
    include_deleted: bool = Query(False, description="Include deleted messages"),
    include_character_context: bool = Query(False, description="Include character context for chat completions"),
    format_for_completions: bool = Query(False, description="Format messages for use with chat/completions endpoint"),
    include_images: bool = Query(False, description="Include complete ordered image data URLs in standard responses"),
    include_tool_calls: bool = Query(False, description="Include tool_calls metadata per message when available (standard format only)"),
    include_metadata: bool = Query(False, description="Include stored message metadata.extra JSON where available"),
    include_history_recovery_v1: bool = Query(False, description="Include protected live history recovery proof"),
    render_placeholders: bool = Query(
        True,
        description=(
            "Expand character/user placeholders in standard message content. "
            "Set false to read exact stored text; completion-formatted output remains rendered."
        ),
    ),
    include_message_ids: bool = Query(
        False,
        description="Include message_id fields when formatting for completions (no effect on standard format)",
    ),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Get messages from a chat session.

    Args:
        chat_id: Chat session ID
        limit: Maximum number of messages to return
        offset: Number of messages to skip
        include_deleted: Whether to include soft-deleted messages
        include_character_context: Include character personality as system message
        format_for_completions: Return in format ready for /api/v1/chat/completions
        include_message_ids: Include message_id fields only in completions-formatted output
        render_placeholders: Expand placeholders in standard message bodies (default true)
        db: Database instance
        current_user: Authenticated user

    Returns:
        List of messages with pagination info, or formatted for completions if requested

    Raises:
        HTTPException: 404 if chat not found, 403 if unauthorized
    """
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        if include_history_recovery_v1 is True and (
            include_deleted is True or include_character_context is True
            or format_for_completions is True or render_placeholders is not False
        ):
            raise HTTPException(422, detail="History recovery requires exact nondeleted, unformatted stored messages.")
        # Verify conversation access
        conversation = _verify_conversation_access(db, chat_id, current_user.id, scope)

        # Get messages (honor include_deleted and DB pagination)
        expand_images = include_images is True or format_for_completions is True
        if include_history_recovery_v1 is True:
            from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key

            try:
                messages, recovery_total = await run_in_threadpool(
                    db.read_history_recovery_messages,
                    chat_id, limit=limit, offset=offset, scope=scope.model_dump(),
                    owner_client_id=str(current_user.id), owner_key=native_history_owner_key(request, current_user.id),
                )
            except InputError as exc:
                if not expand_images:
                    raise
                raise HTTPException(status_code=413, detail="Chat attachments exceed the image read limit.") from exc
            except CharactersRAGDBError as exc:
                if not expand_images:
                    raise
                raise HTTPException(
                    status_code=503,
                    detail="Saved chat attachments could not be read completely. Retry loading the conversation.",
                ) from exc
            attachment_urls = await run_in_threadpool(
                expand_message_images, db, messages, image_byte_limit=_message_store.MAX_CHAT_ATTACHMENT_READ_BYTES,
            ) if expand_images else {}
        elif expand_images:
            messages, attachment_urls = await run_in_threadpool(
                _chat_message_images.read_messages_with_images, db, chat_id, limit=limit, offset=offset, include_deleted=include_deleted,
                image_byte_limit=_message_store.MAX_CHAT_ATTACHMENT_READ_BYTES,
                for_completions=format_for_completions is True,
            )
        else:
            messages = db.get_messages_for_conversation(
                chat_id, limit=limit, offset=offset, include_deleted=include_deleted,
            )
            attachment_urls = {}

        if not messages:
            messages = []
        paginated = messages
        file_metadata = {}
        if not format_for_completions:
            with db.transaction() as conn:
                file_metadata = public_metadata(conn, [m["id"] for m in paginated])

        # Compute total message count for pagination metadata
        try:
            total_count = recovery_total if include_history_recovery_v1 is True else db.count_messages_for_conversation(chat_id, include_deleted=include_deleted)
        except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(
                "count_messages_for_conversation failed for chat_id={} include_deleted={} error={}",
                chat_id,
                include_deleted,
                e,
                exc_info=True,
            )
            total_count = len(messages)

        # If character context or completions format requested
        if include_character_context or format_for_completions:
            # Get character info
            character_id = conversation.get('character_id')
            character = db.get_character_card_by_id(character_id) if character_id else None
            character_name = character.get('name', 'Assistant') if character else 'Assistant'
            user_name = conversation.get('user_name', 'User')

            def _replace_text(value: Any) -> str:
                if value is None:
                    return ""
                text = value if isinstance(value, str) else str(value)
                if not text:
                    return ""
                try:
                    return replace_placeholders(text, character_name, user_name)
                except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug(
                        "Placeholder replacement failed for chat_id={} value_type={}: {}",
                        chat_id,
                        type(value).__name__,
                        exc,
                    )
                    return text

            if format_for_completions:
                formatted_messages, metadata_extra_map = _format_chat_completion_page(
                    db, chat_id, paginated, attachment_urls,
                    character=character, character_name=character_name, user_name=user_name,
                    include_character_context=include_character_context, include_deleted=include_deleted,
                    include_message_ids=include_message_ids, include_metadata=include_metadata,
                    offset=offset, _replace_text=_replace_text,
                )

                pagination = build_offset_pagination_meta(
                    total=total_count,
                    limit=limit,
                    offset=offset,
                    count=len(paginated),
                )
                resp_obj: dict[str, Any] = {
                    "character_name": character.get('name') if character else None,
                    "character_id": character_id,
                    "chat_id": chat_id,
                    "messages": formatted_messages,
                    "total": total_count,
                    "limit": limit,
                    "offset": offset,
                    "pagination": pagination.model_dump(mode="json"),
                    "has_more": pagination.has_more,
                    "next_offset": pagination.next_offset,
                    "usage_instructions": "Use these messages with POST /api/v1/chat/completions"
                }
                if include_metadata and metadata_extra_map:
                    # Provide sidecar of metadata.extra without polluting message objects
                    resp_obj["metadata_extra"] = metadata_extra_map
                return resp_obj

            # Otherwise return standard format with character info
            # Build standard response messages, optionally including tool_calls
            built_messages = []
            for m in paginated:
                msg_copy = dict(m)
                if render_placeholders:
                    msg_copy["content"] = _replace_text(msg_copy.get("content"))
                resp = _convert_db_message_to_response(msg_copy).model_copy(update={"attachments": file_metadata.get(msg_copy["id"]) or None})
                if expand_images:
                    resp = resp.model_copy(update={"images": attachment_urls[resp.id]})
                # Fetch metadata once if either flag is set (avoid duplicate queries)
                if include_tool_calls or include_metadata:
                    try:
                        md = db.get_message_metadata(resp.id)
                        if md:
                            updates = {}
                            if include_tool_calls and md.get('tool_calls') is not None:
                                updates["tool_calls"] = md.get('tool_calls')
                            if include_metadata and md.get('extra') is not None:
                                updates["metadata_extra"] = md.get('extra')
                            if updates:
                                resp = resp.model_copy(update=updates)
                    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                        logger.debug(f"character_messages: failed to include metadata in response: {e}")
                built_messages.append(resp)
            response = MessageListResponse(
                messages=built_messages,
                total=total_count,
                limit=limit,
                offset=offset,
                pagination=build_offset_pagination_meta(
                    total=total_count,
                    limit=limit,
                    offset=offset,
                    count=len(built_messages),
                ),
            )

            # Add character context as additional field
            if character:
                response_dict = response.model_dump()
                response_dict['character_context'] = {
                    "name": character_name,
                    "description": _replace_text(character.get('description')),
                    "personality": _replace_text(character.get('personality')),
                    "system_prompt": _replace_text(character.get('system_prompt')),
                }
                return response_dict

            return response

        # Standard response (no character context)
        built_messages = []
        character_id = conversation.get('character_id')
        character = db.get_character_card_by_id(character_id) if character_id else None
        character_name = character.get('name', 'Assistant') if character else 'Assistant'
        user_name = conversation.get('user_name', 'User')

        def _replace_text_std(value: Any) -> str:
            if value is None:
                return ""
            text = value if isinstance(value, str) else str(value)
            if not text:
                return ""
            try:
                return replace_placeholders(text, character_name, user_name)
            except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(
                    "Placeholder replacement failed for chat_id={} value_type={}: {}",
                    chat_id,
                    type(value).__name__,
                    exc,
                )
                return text

        for m in paginated:
            msg_copy = dict(m)
            if render_placeholders:
                msg_copy["content"] = _replace_text_std(msg_copy.get("content"))
            resp = _convert_db_message_to_response(msg_copy).model_copy(update={"attachments": file_metadata.get(msg_copy["id"]) or None})
            if expand_images:
                resp = resp.model_copy(update={"images": attachment_urls[resp.id]})
            # Fetch metadata once if either flag is set (avoid duplicate queries)
            if include_tool_calls or include_metadata:
                try:
                    md = db.get_message_metadata(resp.id)
                    if md:
                        updates = {}
                        if include_tool_calls and md.get('tool_calls') is not None:
                            updates["tool_calls"] = md.get('tool_calls')
                        if include_metadata and md.get('extra') is not None:
                            updates["metadata_extra"] = md.get('extra')
                        if updates:
                            resp = resp.model_copy(update=updates)
                except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"character_messages: failed to include metadata (std): {e}")
            built_messages.append(resp)
        return MessageListResponse(
            messages=built_messages,
            total=total_count,
            limit=limit,
            offset=offset,
            pagination=build_offset_pagination_meta(
                total=total_count,
                limit=limit,
                offset=offset,
                count=len(built_messages),
            ),
        )

    except HTTPException:
        raise
    except NotFoundError as exc:
        raise HTTPException(404, detail="Chat session not found.") from exc
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error getting messages for chat {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving messages"
        ) from e


@router.get("/chats/{chat_id}/messages/{message_id}/attachments/{position}", response_class=Response, tags=["Messages"])
def download_message_attachment(
    chat_id: str, message_id: str, position: int = Path(ge=0, lt=16),
    scope_type: Literal["global", "workspace"] | None = Query(None), workspace_id: str | None = Query(None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user), current_user: User = Depends(get_request_user),
):
    """Download one original from an owned and live saved message."""
    _verify_conversation_access(db, chat_id, current_user.id, _resolve_message_scope(scope_type, workspace_id))
    with db.transaction() as conn:
        if not owns_live_message(conn, message_id, chat_id, str(current_user.id)):
            raise HTTPException(404, detail="Attachment unavailable")
        try:
            file = read_files(conn, message_id)[position]
        except IndexError as exc:
            raise HTTPException(404, detail="Attachment unavailable") from exc
        except ValueError as exc:
            raise HTTPException(409, detail="Saved attachment is incomplete") from exc
    name = file["display_name"] or f"attachment-{position + 1}"
    return Response(file["data"], media_type=file["mime_type"], headers={
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name, safe=""),
        "X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store",
    })


@router.get("/messages/{message_id}", response_model=MessageResponse,
            summary="Get a specific message", tags=["Messages"],
            openapi_extra={"x-tldw-history-recovery-read": {"version": 1, "projection": "protected_live_v1"}})
async def get_message(
    request: Request = None,
    message_id: str = Path(..., description="Message ID"),
    include_tool_calls: bool = Query(False, description="Include tool_calls metadata when available"),
    include_metadata: bool = Query(False, description="Include stored message metadata.extra JSON where available"),
    include_history_recovery_v1: bool = Query(False, description="Include protected live history recovery proof"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Get details of a specific message.

    Args:
        message_id: Message ID
        db: Database instance
        current_user: Authenticated user

    Returns:
        Message details

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized
    """
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        message = _verify_message_access(db, message_id, current_user.id, scope)
        if include_history_recovery_v1 is True:
            from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key

            messages, _ = await run_in_threadpool(db.read_history_recovery_messages,
                message["conversation_id"], message_id=message_id, scope=scope.model_dump(),
                owner_client_id=str(current_user.id), owner_key=native_history_owner_key(request, current_user.id))
            message = messages[0]
        resp = _convert_db_message_to_response(message)
        if include_tool_calls or include_metadata:
            try:
                md = db.get_message_metadata(resp.id)
                if include_tool_calls and md and md.get('tool_calls') is not None:
                    resp = resp.model_copy(update={"tool_calls": md.get('tool_calls')})
                if include_metadata and md and md.get('extra') is not None:
                    resp = resp.model_copy(update={"metadata_extra": md.get('extra')})
            except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(
                    "Non-fatal: failed to load metadata for message {}: {}",
                    message_id,
                    exc,
                )
        return resp

    except HTTPException:
        raise
    except NotFoundError as exc:
        raise HTTPException(404, detail="Message not found.") from exc
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error getting message {message_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving message"
        ) from e


@router.put("/messages/{message_id}", response_model=MessageResponse,
            summary="Edit a message", tags=["Messages"])
async def edit_message(
    update_data: MessageUpdate,
    message_id: str = Path(..., description="Message ID"),
    expected_version: int = Query(..., description="Expected version for optimistic locking"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Edit message content and or metadata.

    Args:
        message_id: Message ID to edit
        update_data: New message content
        expected_version: Expected version for optimistic locking
        db: Database instance
        current_user: Authenticated user

    Returns:
        Updated message details

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized, 409 if version conflict
    """
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        # Check rate limits for message edits
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_rate_limit(current_user.id, "message_edit")

        # Verify message access
        message = _verify_message_access(
            db,
            message_id,
            current_user.id,
            scope,
            include_deleted=True,
        )
        if _active_message_sync_service(current_user, scope) is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "sync_v2_message_edit_not_supported",
                    "message": "Sync v2 M1 does not support editing chat messages.",
                },
            )

        content_updated = bool(
            update_data.content is not None and str(update_data.content).strip()
        )
        metadata_updated = update_data.pinned is not None
        conversation = db.conversation_store.get_conversation_by_id(message["conversation_id"])
        if not isinstance(conversation, Mapping):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat session {message['conversation_id']} not found",
            )
        with db.transaction() as conn:
            # Admit the parent before taking any child locks to match deletion ordering.
            if scope.scope_type == "workspace":
                if scope.workspace_id is None:
                    raise HTTPException(status_code=400, detail="Workspace ID is required")
                db.workspace_store.lock_workspace_for_content_write(conn, scope.workspace_id)
            resume_state = db.conversation_resume_store.get_roleplay_resume_state(
                message["conversation_id"],
                conn=conn,
                lock_for_update=True,
                owner_client_id=str(current_user.id),
            )
            conversation = resume_state.get("conversation")
            if not isinstance(conversation, Mapping):
                raise InputError("Conversation resume state is incomplete")
            if (
                str(conversation.get("client_id", "")).strip() != str(current_user.id).strip()
                or (conversation.get("scope_type") or "global") != scope.scope_type
                or (
                    scope.scope_type == "workspace"
                    and conversation.get("workspace_id") != scope.workspace_id
                )
            ):
                raise HTTPException(status_code=404, detail=f"Chat session {message['conversation_id']} not found")
            db.message_store.lock_message_for_edit(message_id, conn=conn)
            locked_message = db.message_store.get_message_by_id(message_id, include_deleted=True, strict_images=True)
            if not locked_message or locked_message["conversation_id"] != message["conversation_id"]:
                raise HTTPException(status_code=404, detail=f"Message {message_id} not found")
            if locked_message.get("deleted"):
                raise ConflictError("Cannot edit a deleted message.", entity="messages", entity_id=message_id)
            message = locked_message
            if metadata_updated:
                db.message_store.lock_message_metadata_for_edit(message_id, conn=conn)
            update_payload = {
                "content": (
                    update_data.content
                    if content_updated
                    else str(message.get("content") or "")
                )
            }
            if not db.update_message(
                message_id,
                update_payload,
                expected_version,
                conn=conn,
            ):
                raise InputError("Failed to update message")

            if metadata_updated:
                metadata_updated = db.set_message_metadata_extra(
                    message_id,
                    {"pinned": bool(update_data.pinned)},
                    merge=True,
                    conn=conn,
                    _advance_history=False,
                )
                if not metadata_updated:
                    raise InputError("Failed to update message metadata")
                chat_settings = dict(resume_state.get("settings") or {})
                pinned_ids = [
                    str(item)
                    for item in chat_settings.get("pinnedMessageIds") or []
                    if item is not None
                ]
                if update_data.pinned and message_id not in pinned_ids:
                    pinned_ids.append(message_id)
                elif not update_data.pinned:
                    pinned_ids = [item for item in pinned_ids if item != message_id]
                chat_settings["pinnedMessageIds"] = pinned_ids
                snapshot = resume_state.get("behavior_snapshot")
                if isinstance(snapshot, Mapping) and snapshot.get("status") == "valid":
                    materialized = _character_conversation_factory.materialize_roleplay_behavior_settings(
                        conn,
                        conversation=conversation,
                        resume_state=resume_state,
                        merged_settings=chat_settings,
                        owner_user_id=str(current_user.id),
                        changed_keys={"pinnedMessageIds"},
                    )
                    if materialized is not None:
                        chat_settings["roleplayBehaviorV1"] = materialized
                        chat_settings["roleplayResumeV1"] = {
                            "resumeEligible": True,
                            "resumeIneligibleReason": None,
                            "effectiveCompletion": materialized["values"][
                                "effective_completion"
                            ],
                        }
                chat_settings = _chat_settings_validation.validate_chat_settings_storage(
                    chat_settings,
                    reject_credentials=(
                        isinstance(resume_state.get("behavior_snapshot"), Mapping)
                        and resume_state["behavior_snapshot"].get("status") == "valid"
                    ),
                    allow_internal=True,
                    behavior_snapshot=resume_state.get("behavior_snapshot"),
                    conversation=conversation,
                )
                if not db.upsert_conversation_settings(
                    message["conversation_id"],
                    chat_settings,
                    conn=conn,
                    expected_settings_version=resume_state["settings_version"] or 0,
                ):
                    raise InputError("Failed to update resumable chat settings")

            if content_updated:
                # Pin settings can advance the conversation version within this transaction.
                conversation = db.conversation_store.get_conversation_by_id(message["conversation_id"])
                if not conversation:
                    raise NotFoundError("Conversation not found.")
                if not db.update_conversation(
                    message["conversation_id"],
                    {},
                    conversation["version"],
                    conn=conn,
                ):
                    raise InputError("Failed to update conversation metadata")

            # Build the response before releasing the admitted parent and child locks.
            conversation = db.conversation_store.get_conversation_by_id(message['conversation_id'])
            character_id = conversation.get('character_id') if conversation else None
            character = db.get_character_card_by_id(character_id) if character_id else None
            character_name = character.get('name', 'Assistant') if character else 'Assistant'
            user_name = conversation.get('user_name', 'User') if conversation else 'User'

            updated_msg = db.message_store.get_message_by_id(message_id, strict_images=True)
            if not updated_msg:
                raise NotFoundError("Message not found.")
            if isinstance(updated_msg.get("content"), str):
                updated_msg["content"] = replace_placeholders(updated_msg["content"], character_name, user_name)
            response_payload = _convert_db_message_to_response(updated_msg)

            if metadata_updated:
                metadata = db.message_store.get_message_metadata(message_id, conn=conn) or {}
                extra = metadata.get("extra")
                if isinstance(extra, dict):
                    response_payload = response_payload.model_copy(
                        update={"metadata_extra": extra}
                    )
        logger.info(f"Updated message {message_id} by user {current_user.id}")
        return response_payload

    except HTTPException:
        raise
    except ConflictError as e:
        logger.warning(f"Conflict editing message {message_id}: {e}")
        raise map_db_error_to_http(e) from e
    except InputError as exc:
        raise map_db_error_to_http(exc) from exc
    except (CharactersRAGDBError, NotFoundError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to edit message") from exc
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error editing message {message_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while editing message"
        ) from e


@router.delete(
    "/messages/{message_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a message",
    tags=["Messages"],
)
async def delete_message(
    message_id: str = Path(..., description="Message ID"),
    expected_version: int = Query(..., description="Expected version for optimistic locking"),
    require_leaf: bool = Query(False, description="Refuse deletion of a message with live replies"),
    expected_revision: str | None = Query(
        None, min_length=1, max_length=128, description="Expected opaque saved-history message revision"
    ),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """
    Soft delete a message from a conversation.

    Args:
        message_id: Message ID to delete
        expected_version: Expected version for optimistic locking
        db: Database instance
        current_user: Authenticated user

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized, 409 if version conflict
    """
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        # Check rate limits for message deletions
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_rate_limit(current_user.id, "message_delete")

        # Verify message access
        message = _verify_message_access(db, message_id, current_user.id, scope)

        # Check version
        if message.get('version', 1) != expected_version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version mismatch. Expected {expected_version}, found {message.get('version', 1)}"
            )

        def delete_directly() -> None:
            # Soft delete the message
            success = (
                _Character_Chat_Lib_facade.remove_message_from_conversation(
                    db, message_id, expected_version, require_leaf=require_leaf, expected_revision=expected_revision
                )
                if require_leaf or expected_revision is not None
                else _Character_Chat_Lib_facade.remove_message_from_conversation(db, message_id, expected_version)
            )

            if not success:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to delete message"
                )

        sync_service = _active_message_sync_service(current_user, scope)
        if (require_leaf or expected_revision is not None) and sync_service is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="unsupported_native_sync_delete",
            )
        if sync_service is not None:
            try:
                owner = str(current_user.id)
                conversation_id = str(message.get("conversation_id") or "")
                tombstone_payload = message_tombstone_payload(message_id, conversation_id, owner)

                def delete_directly_with_outbox_record(_unpublished: Sequence[tuple[str, str]]) -> None:
                    # The id-only tombstone is recorded in the delete's own transaction (owner
                    # decision 35). Whether Sync takes it can only be known after this commits:
                    # if the dataset is blocked or Sync fails, the outbox drain publishes it
                    # later; if it is published at once, the drain finds it and drops the record.
                    with db.transaction() as conn:
                        delete_directly()
                        db.sync_outbox.enqueue(
                            conn,
                            owner_id=owner,
                            domain="chat.message",
                            object_id=message_id,
                            conversation_id=conversation_id,
                            tombstone_payload=tombstone_payload,
                        )

                # A message Sync never saw (it predates the profile, or was saved by a path
                # that publishes nothing) is deleted directly, as without a profile (#3181),
                # and then published by id, so a device that kept a copy outside Sync
                # deletes it too (Q8).
                published = await run_in_threadpool(
                    _server_origin.delete_unenrolled_server_origin_objects,
                    sync_service,
                    user_id=owner,
                    objects=[("chat.message", message_id)],
                    delete=delete_directly_with_outbox_record,
                    tombstones=[
                        AppliedServerOriginObject(
                            domain="chat.message",
                            operation="tombstone",
                            object_id=message_id,
                            parent_id=conversation_id,
                            payload=tombstone_payload,
                        )
                    ],
                    source="server_api",
                )
                if published:
                    _server_origin.capture_server_origin_mutation(
                        sync_service,
                        user_id=owner,
                        domain="chat.message",
                        operation="tombstone",
                        object_id=message_id,
                        parent_id=conversation_id,
                        payload=tombstone_payload,
                        source="server_api",
                    )
            except HTTPException:
                raise
            except (ConflictError, CharactersRAGDBError, InputError):
                # The owner database refused the delete or its outbox record (one ChaChaNotes
                # transaction): its own answer below, not a Sync failure (as the chat delete does).
                # ChaChaNotes' InputError is a ValueError, not a CharactersRAGDBError.
                raise
            except Exception as sync_exc:
                raise _message_sync_http_error(sync_exc) from sync_exc
        else:
            delete_directly()

        # Update conversation metadata (last_modified/version) via DB abstraction
        conv = db.conversation_store.get_conversation_by_id(message['conversation_id'])
        if conv and sync_service is None:
            try:
                db.update_conversation(message['conversation_id'], {}, conv.get('version', 1))
            except (ConflictError, CharactersRAGDBError) as e:
                logger.warning(
                    "Non-fatal: failed to bump conversation metadata for {}: {}",
                    message["conversation_id"],
                    e,
                    exc_info=True,
                )

        logger.info(f"Soft deleted message {message_id} by user {current_user.id}")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    except HTTPException:
        raise
    except ConflictError as e:
        logger.warning(f"Conflict deleting message {message_id}: {e}")
        raise map_db_error_to_http(e) from e
    except (CharactersRAGDBError, InputError) as exc:
        # An InputError here comes from the server's own outbox write, not from the request.
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to delete message",
            input_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            input_detail="Failed to delete message",
        ) from exc
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error deleting message {message_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while deleting message"
        ) from e


# Maximum search query length to prevent abuse
MAX_SEARCH_QUERY_LENGTH = 500


@router.get("/chats/{chat_id}/messages/search", response_model=MessageListResponse,
            summary="Search messages in a chat", tags=["Messages"])
async def search_messages(
    chat_id: str = Path(..., description="Chat session ID"),
    query: str = Query(..., description="Search query", min_length=1, max_length=MAX_SEARCH_QUERY_LENGTH),
    limit: int = Query(50, ge=1, le=200, description="Maximum results"),
    offset: int = Query(0, ge=0, description="Offset for search pagination"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Search for messages in a chat session.

    Args:
        chat_id: Chat session ID
        query: Search query string
        limit: Maximum number of results
        offset: Offset for search pagination
        db: Database instance
        current_user: Authenticated user

    Returns:
        List of matching messages

    Raises:
        HTTPException: 404 if chat not found, 403 if unauthorized
    """
    try:
        scope = _resolve_message_scope(scope_type, workspace_id)
        # Check rate limits for message search
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_rate_limit(current_user.id, "message_search")

        # Verify conversation access
        conversation = _verify_conversation_access(db, chat_id, current_user.id, scope)

        # Resolve character/user names for placeholder-aware search
        character_id = conversation.get('character_id')
        character = db.get_character_card_by_id(character_id) if character_id else None
        character_name = character.get('name', 'Assistant') if character else 'Assistant'
        user_name = conversation.get('user_name', 'User')
        # Search messages with placeholder replacement
        results = find_messages_in_conversation(
            db,
            chat_id,
            query,
            character_name_for_placeholders=character_name,
            user_name_for_placeholders=user_name,
            limit=limit + 1,
            offset=offset,
        )

        try:
            total = db.message_store.count_messages_by_content(query, chat_id)
        except CharactersRAGDBError as exc:
            logger.warning("Could not count message search results for chat {}", chat_id)
            raise HTTPException(status_code=500, detail="Could not count message search results") from exc
        if not results:
            results = []
        has_more = len(results) > limit
        page_results = results[:limit]

        return MessageListResponse(
            messages=[_convert_db_message_to_response(msg) for msg in page_results],
            total=total,
            limit=limit,
            offset=offset,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(page_results),
                has_more=has_more,
            ),
        )

    except HTTPException:
        raise
    except _CHARACTER_MESSAGES_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error searching messages in chat {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while searching messages"
        ) from e


#
# End of character_messages.py
######################################################################################################################
