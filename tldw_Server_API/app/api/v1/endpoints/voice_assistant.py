# voice_assistant.py
# Voice Assistant API endpoints (WebSocket + REST)
#
# Provides:
# - WebSocket endpoint for real-time voice assistant sessions
# - REST endpoints for text-based commands and configuration
#
#######################################################################################################################
import asyncio
import base64
import contextlib
import json
import time
import uuid
import weakref
from functools import partial
from typing import Any, Literal, Optional

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from loguru import logger
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketState

import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as _ChaCha_Notes_DB_Deps
import tldw_Server_API.app.core.AuthNZ.websocket_principal as _websocket_principal
import tldw_Server_API.app.core.VoiceAssistant as _VoiceAssistant
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.schemas.voice_assistant_schemas import (
    VoiceActionType,
    VoiceAnalytics,
    VoiceAnalyticsSummary,
    VoiceAssistantState,
    VoiceCommandDefinition,
    VoiceCommandInfo,
    VoiceCommandListResponse,
    VoiceCommandRequest,
    VoiceCommandResponse,
    VoiceCommandToggleRequest,
    VoiceCommandUsage,
    VoiceCommandValidationResponse,
    VoiceCommandValidationStep,
    VoiceSessionInfo,
    VoiceSessionListResponse,
    VoiceWorkflowTemplateInfo,
    VoiceWorkflowTemplateListResponse,
    WorkflowCancelResponse,
    WorkflowStatusResponse,
    WSActionResultMessage,
    WSActionStartMessage,
    WSAuthErrorMessage,
    WSAuthOKMessage,
    WSConfigAckMessage,
    WSErrorMessage,
    WSIntentMessage,
    WSMessageType,
    WSStateChangeMessage,
    WSTranscriptionMessage,
    WSTTSChunkMessage,
    WSTTSEndMessage,
    WSWorkflowCompleteMessage,
    WSWorkflowProgressMessage,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.Audio.Realtime.constants import REALTIME_MAX_BUFFERED_AUDIO_SECONDS
from tldw_Server_API.app.core.AuthNZ.websocket_principal import resolve_ws_principal_or_deprecated_query
from tldw_Server_API.app.core.config_sections.audio import voice_assistant_max_audio_bytes
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.exceptions import AudioProtocolError
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSError
from tldw_Server_API.app.core.TTS.tts_request_resolution import (
    resolve_tts_request_defaults,
)
from tldw_Server_API.app.core.VoiceAssistant import (
    ActionType,
    VoiceCommand,
    VoiceCommandRouter,
    VoiceSessionManager,
    count_user_voice_sessions,
    get_active_voice_session_count,
    get_user_voice_sessions,
    get_voice_analytics_summary_stats,
    get_voice_command_counts,
    get_voice_command_usage_stats,
    get_voice_top_commands,
    get_voice_usage_by_day,
    save_voice_command,
)
from tldw_Server_API.app.core.VoiceAssistant import (
    delete_voice_session as delete_voice_session_db,
)
from tldw_Server_API.app.core.VoiceAssistant import (
    get_voice_command as get_voice_command_db,
)
from tldw_Server_API.app.core.VoiceAssistant import (
    get_voice_session as get_voice_session_db,
)
from tldw_Server_API.app.core.VoiceAssistant import (
    get_voice_session_manager as get_voice_session_manager,
)

# REST router
router = APIRouter(
    tags=["voice-assistant"],
    responses={
        401: {"description": "Unauthorized"},
        403: {"description": "Forbidden"},
        429: {"description": "Rate limit exceeded"},
    },
)

# WebSocket router (separate to avoid auth middleware conflicts)
ws_router = APIRouter()

# Helper functions

def _action_type_to_voice(action_type: ActionType) -> VoiceActionType:
    """Convert internal ActionType to API VoiceActionType."""
    return VoiceActionType(action_type.value)


def _voice_to_action_type(voice_type: VoiceActionType) -> ActionType:
    """Convert API VoiceActionType to internal ActionType."""
    return ActionType(voice_type.value)


def _voice_command_to_info(command: VoiceCommand) -> VoiceCommandInfo:
    """Serialize an internal voice command into the API response model."""
    return VoiceCommandInfo(
        id=command.id,
        user_id=command.user_id,
        persona_id=command.persona_id,
        connection_id=command.connection_id,
        name=command.name,
        phrases=command.phrases,
        action_type=_action_type_to_voice(command.action_type),
        action_config=command.action_config,
        priority=command.priority,
        enabled=command.enabled,
        requires_confirmation=command.requires_confirmation,
        description=command.description,
        created_at=command.created_at,
    )


# The AUTH_ERROR text the voice SDKs show, by refusal reason; anything else is "Invalid credentials".
_AUTH_ERRORS = {"authentication_timeout": "Authentication timeout", "expected_auth_frame": "Expected AUTH message"}


async def _authenticate_websocket(websocket: WebSocket) -> int:
    """Return the user id of the caller's AUTH frame, ``{"type": "auth", "token": <JWT or API key>}``.

    The core first-frame resolver accepts the socket, reads only that frame and verifies its token
    on HTTP's path, so revocation, the API key's ``read`` scope and the single-user key and IP
    allowlist follow HTTP (TASK-13950.7). It waits ``FIRST_FRAME_TIMEOUT_S`` (10 s) for the frame. A
    frame without a token falls back to the cookie, then to a handshake credential, then to the
    DEPRECATED ``?token=`` the voice SDKs also send (TASK-13950.61 moves them); ``?api_key=`` is not
    read. Raises ``WebSocketException`` as the resolver does, and 4401 for a service token, which owns
    no voice session.
    """
    principal = await _websocket_principal.resolve_ws_principal_first_frame(
        websocket,
        required_scope="read",
        # ``?token=`` only, the one query channel voice ever read; never the shim's ``?api_key=``.
        tokenless_frame=partial(resolve_ws_principal_or_deprecated_query, query_params=("token",)),
    )
    if principal.user_id is None:
        raise WebSocketException(code=4401, reason="user_principal_required")
    return principal.user_id


async def _generate_tts_audio(
    text: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    voice: Optional[str] = None,
    response_format: Literal["mp3", "opus", "wav", "pcm"] = "mp3",
    *,
    user_id: Optional[int] = None,
) -> tuple[bytes, str]:
    """
    Generate TTS audio for response text.

    Returns:
        Tuple of (audio_bytes, mime_type)
    """
    try:
        from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
        from tldw_Server_API.app.core.TTS.tts_service_v2 import get_tts_service_v2

        tts_service = await get_tts_service_v2()
        resolved = resolve_tts_request_defaults(
            provider=provider,
            model=model,
            voice=voice,
        )

        request = OpenAISpeechRequest(
            model=resolved.model,
            input=text,
            voice=resolved.voice,
            response_format=response_format,
            stream=False,
        )

        # Collect all audio chunks
        audio_chunks = []
        async for chunk in tts_service.generate_speech(
            request=request,
            provider=resolved.provider,
            fallback=True,
            user_id=user_id,
        ):
            if chunk:
                audio_chunks.append(chunk)

        audio_bytes = b"".join(audio_chunks)

        # Determine MIME type
        mime_types = {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "wav": "audio/wav",
            "pcm": "audio/pcm",
        }
        mime_type = mime_types.get(response_format, "audio/mpeg")

        return audio_bytes, mime_type

    except (AttributeError, ImportError, ModuleNotFoundError, OSError, RuntimeError, TypeError, ValueError):
        logger.error("TTS generation failed")
        return b"", "audio/mpeg"


# REST Endpoints

@router.post(
    "/command",
    response_model=VoiceCommandResponse,
    summary="Process voice command",
    description="Process a text command as if spoken (bypasses STT).",
)
async def process_voice_command(
    request: VoiceCommandRequest,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandResponse:
    """Process a voice command from text input."""
    start_time = time.time()

    router_instance = _VoiceAssistant.get_voice_command_router()

    # Process command
    result, session_id = await router_instance.process_command(
        text=request.text,
        user_id=current_user.id,
        session_id=request.session_id,
        db=db,
        persona_id=request.persona_id,
    )

    # Build intent message
    intent_msg = WSIntentMessage(
        type=WSMessageType.INTENT,
        action_type=_action_type_to_voice(result.action_type),
        command_name=None,  # TODO: Get from parsed intent
        entities={},
        confidence=1.0,
        requires_confirmation=False,
    )

    # Build action result message
    action_result_msg = WSActionResultMessage(
        type=WSMessageType.ACTION_RESULT,
        success=result.success,
        action_type=_action_type_to_voice(result.action_type),
        result_data=result.result_data,
        response_text=result.response_text,
        execution_time_ms=result.execution_time_ms,
    )

    # Generate TTS if requested
    output_audio = None
    output_format = None
    if request.include_tts and result.response_text:
        audio_bytes, mime_type = await _generate_tts_audio(
            text=result.response_text,
            provider=request.tts_provider,
            model=request.tts_model,
            voice=request.tts_voice,
            response_format=request.tts_format,
            user_id=current_user.id,
        )
        if audio_bytes:
            output_audio = base64.b64encode(audio_bytes).decode("ascii")
            output_format = request.tts_format

    return VoiceCommandResponse(
        session_id=session_id,
        success=result.success,
        transcription=request.text,
        intent=intent_msg,
        action_result=action_result_msg,
        output_audio=output_audio,
        output_audio_format=output_format,
        processing_time_ms=(time.time() - start_time) * 1000,
    )


@router.get(
    "/commands",
    response_model=VoiceCommandListResponse,
    summary="List voice commands",
    description="List all available voice commands for the current user.",
)
async def list_voice_commands(
    include_system: bool = Query(True, description="Include system commands"),
    include_disabled: bool = Query(False, description="Include disabled commands"),
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandListResponse:
    """List available voice commands."""
    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()
    # Refresh user commands from DB to ensure persistence
    registry.refresh_user_commands(
        db,
        user_id=current_user.id,
        include_disabled=include_disabled,
        persona_id=persona_id,
    )

    commands = registry.get_all_commands(
        current_user.id,
        include_system=include_system,
        include_disabled=include_disabled,
        persona_id=persona_id,
    )

    command_infos = [_voice_command_to_info(cmd) for cmd in commands]

    return VoiceCommandListResponse(
        commands=command_infos,
        total=len(command_infos),
    )


@router.post(
    "/commands",
    response_model=VoiceCommandInfo,
    status_code=status.HTTP_201_CREATED,
    summary="Create voice command",
    description="Create a new user-specific voice command.",
)
async def create_voice_command(
    definition: VoiceCommandDefinition,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandInfo:
    """Create a new voice command."""
    command = VoiceCommand(
        id=str(uuid.uuid4()),
        user_id=current_user.id,
        persona_id=definition.persona_id,
        connection_id=definition.connection_id,
        name=definition.name,
        phrases=definition.phrases,
        action_type=_voice_to_action_type(definition.action_type),
        action_config=definition.action_config,
        priority=definition.priority,
        enabled=definition.enabled,
        requires_confirmation=definition.requires_confirmation,
        description=definition.description,
    )

    save_voice_command(db, command)

    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()
    registry.register_command(command)

    saved = get_voice_command_db(
        db,
        command.id,
        current_user.id,
        persona_id=definition.persona_id,
    )
    if not saved:
        saved = command

    return _voice_command_to_info(saved)


@router.get(
    "/commands/{command_id}",
    response_model=VoiceCommandInfo,
    summary="Get voice command",
    description="Get a specific voice command by ID.",
)
async def get_voice_command_endpoint(
    command_id: str,
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandInfo:
    """Get a specific voice command."""
    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()

    command = get_voice_command_db(db, command_id, current_user.id, persona_id=persona_id)
    if not command:
        # Fallback to system registry commands
        command = registry.get_command(command_id, current_user.id, persona_id=persona_id)

    if not command:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Command not found",
        )

    if command.user_id not in (0, current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this command",
        )

    return _voice_command_to_info(command)


@router.put(
    "/commands/{command_id}",
    response_model=VoiceCommandInfo,
    summary="Update voice command",
    description="Update a user-specific voice command.",
)
async def update_voice_command(
    command_id: str,
    definition: VoiceCommandDefinition,
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandInfo:
    """Update a voice command."""
    effective_persona_id = definition.persona_id if definition.persona_id is not None else persona_id
    existing = get_voice_command_db(db, command_id, current_user.id, persona_id=effective_persona_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Command not found",
        )

    if existing.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot modify system commands",
        )

    # Preserve enabled if the field wasn't provided
    enabled_value = (
        definition.enabled
        if "enabled" in definition.model_fields_set
        else existing.enabled
    )

    updated = VoiceCommand(
        id=command_id,
        user_id=current_user.id,
        persona_id=effective_persona_id if effective_persona_id is not None else existing.persona_id,
        connection_id=definition.connection_id if definition.connection_id is not None else existing.connection_id,
        name=definition.name,
        phrases=definition.phrases,
        action_type=_voice_to_action_type(definition.action_type),
        action_config=definition.action_config,
        priority=definition.priority,
        enabled=enabled_value,
        requires_confirmation=definition.requires_confirmation,
        description=definition.description,
        created_at=existing.created_at,
    )

    save_voice_command(db, updated)

    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()
    registry.register_command(updated)

    saved = get_voice_command_db(
        db,
        command_id,
        current_user.id,
        persona_id=updated.persona_id,
    ) or updated

    return _voice_command_to_info(saved)


@router.post(
    "/commands/{command_id}/toggle",
    response_model=VoiceCommandInfo,
    summary="Toggle voice command",
    description="Enable or disable a voice command.",
)
async def toggle_voice_command(
    command_id: str,
    payload: VoiceCommandToggleRequest,
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandInfo:
    """Toggle a voice command enabled state."""
    existing = get_voice_command_db(db, command_id, current_user.id, persona_id=persona_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Command not found",
        )

    if existing.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot modify system commands",
        )

    updated = VoiceCommand(
        id=command_id,
        user_id=existing.user_id,
        persona_id=existing.persona_id,
        connection_id=existing.connection_id,
        name=existing.name,
        phrases=existing.phrases,
        action_type=existing.action_type,
        action_config=existing.action_config,
        priority=existing.priority,
        enabled=payload.enabled,
        requires_confirmation=existing.requires_confirmation,
        description=existing.description,
        created_at=existing.created_at,
    )

    save_voice_command(db, updated)

    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()
    registry.register_command(updated)

    saved = get_voice_command_db(
        db,
        command_id,
        current_user.id,
        persona_id=existing.persona_id,
    ) or updated

    return _voice_command_to_info(saved)


@router.post(
    "/commands/{command_id}/validate",
    response_model=VoiceCommandValidationResponse,
    summary="Validate voice command (dry run)",
    description=(
        "Validate a voice command's action configuration without executing it. "
        "Checks config schema, target existence (MCP tool, workflow template, "
        "custom handler), and trigger phrases."
    ),
)
async def validate_voice_command(
    command_id: str,
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandValidationResponse:
    """Dry-run validation: check config without executing the command."""
    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()

    command = get_voice_command_db(db, command_id, current_user.id, persona_id=persona_id)
    if not command:
        command = registry.get_command(command_id, current_user.id, persona_id=persona_id)

    if not command:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Command not found",
        )

    if command.user_id not in (0, current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to validate this command",
        )

    router_instance = _VoiceAssistant.get_voice_command_router()
    raw_steps = await router_instance.validate_command_config(
        command,
        db=db,
        persona_id=persona_id,
    )

    steps = [VoiceCommandValidationStep(**s) for s in raw_steps]
    all_passed = all(s.passed for s in steps)

    return VoiceCommandValidationResponse(
        command_id=command.id,
        command_name=command.name,
        action_type=_action_type_to_voice(command.action_type),
        valid=all_passed,
        steps=steps,
    )


@router.get(
    "/commands/{command_id}/usage",
    response_model=VoiceCommandUsage,
    summary="Get voice command usage",
    description="Get usage statistics for a voice command.",
)
async def get_voice_command_usage(
    command_id: str,
    days: int = Query(30, ge=1, le=365, description="Lookback window in days"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandUsage:
    """Get usage stats for a voice command."""
    stats = get_voice_command_usage_stats(
        db,
        command_id=command_id,
        user_id=current_user.id,
        days=days,
    )
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No usage data found for this command",
        )

    return VoiceCommandUsage(**stats)


@router.delete(
    "/commands/{command_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete voice command",
    description="Delete a user voice command.",
)
async def delete_voice_command(
    command_id: str,
    persona_id: Optional[str] = Query(None, description="Optional persona scope"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> None:
    """Delete a voice command."""
    deleted = await asyncio.to_thread(
        chacha_operation()(db.voice_store.delete_owned_voice_command), command_id, current_user.id, persona_id=persona_id
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Command not found or not authorized",
        )

    registry = _VoiceAssistant.get_voice_command_registry()
    registry.unregister_command(command_id, current_user.id, persona_id=deleted["persona_id"])


@router.get(
    "/sessions",
    response_model=VoiceSessionListResponse,
    summary="List voice sessions",
    description="List active voice sessions for the current user.",
)
async def list_voice_sessions(
    active_only: bool = Query(True, description="Only return active sessions"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum sessions to return"),
    offset: int = Query(0, ge=0, description="Zero-based pagination offset"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceSessionListResponse:
    """List active voice sessions."""
    active_after = None
    if active_only:
        from datetime import datetime, timedelta

        active_after = datetime.utcnow() - timedelta(seconds=VoiceSessionManager.SESSION_TIMEOUT)

    sessions = get_user_voice_sessions(
        db,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        active_after=active_after,
    )
    total = count_user_voice_sessions(
        db,
        user_id=current_user.id,
        active_after=active_after,
    )

    session_infos = [
        VoiceSessionInfo(
            session_id=session.session_id,
            user_id=session.user_id,
            state=VoiceAssistantState(session.state.value),
            created_at=session.created_at,
            last_activity=session.last_activity,
            turn_count=len(session.conversation_history),
        )
        for session in sessions
    ]
    pagination = build_offset_pagination_meta(
        limit=limit,
        offset=offset,
        total=total,
        count=len(session_infos),
    )

    return VoiceSessionListResponse(
        sessions=session_infos,
        total=total,
        pagination=pagination,
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="End voice session",
    description="End an active voice session.",
)
async def end_voice_session(
    session_id: str,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> None:
    """End a voice session."""
    session = get_voice_session_db(db, session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to end this session",
        )

    delete_voice_session_db(db, session_id)

    # Best-effort cleanup in memory
    session_manager = _VoiceAssistant.get_voice_session_manager()
    await session_manager.end_session(session_id)


@router.get(
    "/sessions/{session_id}",
    response_model=VoiceSessionInfo,
    summary="Get voice session",
    description="Get details for a voice session.",
)
async def get_voice_session_endpoint(
    session_id: str,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceSessionInfo:
    """Get a voice session by ID."""
    session = get_voice_session_db(db, session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    if session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this session",
        )

    return VoiceSessionInfo(
        session_id=session.session_id,
        user_id=session.user_id,
        state=VoiceAssistantState(session.state.value),
        created_at=session.created_at,
        last_activity=session.last_activity,
        turn_count=len(session.conversation_history),
    )


@router.get(
    "/analytics",
    response_model=VoiceAnalyticsSummary,
    summary="Get voice analytics summary",
    description="Get aggregated voice assistant usage analytics.",
)
async def get_voice_analytics(
    days: int = Query(7, ge=1, le=365, description="Lookback window in days"),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceAnalyticsSummary:
    """Get voice analytics summary for the current user."""
    summary_stats = get_voice_analytics_summary_stats(
        db,
        user_id=current_user.id,
        days=days,
    )
    top_commands_raw = get_voice_top_commands(
        db,
        user_id=current_user.id,
        days=days,
        limit=10,
    )
    usage_by_day_raw = get_voice_usage_by_day(
        db,
        user_id=current_user.id,
        days=days,
    )

    registry = _VoiceAssistant.get_voice_command_registry()
    registry.load_defaults()
    system_commands = registry.get_all_commands(
        user_id=0,
        include_system=True,
        include_disabled=True,
    )
    system_total = len(system_commands)
    system_enabled = len([c for c in system_commands if c.enabled])

    user_counts = get_voice_command_counts(db, user_id=current_user.id)

    active_sessions = get_active_voice_session_count(
        db,
        user_id=current_user.id,
        activity_window_seconds=VoiceSessionManager.SESSION_TIMEOUT,
    )

    usage_by_day = [
        VoiceAnalytics(
            date=row["date"],
            total_commands=row["total_commands"],
            unique_users=row["unique_users"],
            success_rate=row["success_rate"],
            avg_response_time_ms=row["avg_response_time_ms"],
            top_commands=[],
        )
        for row in usage_by_day_raw
    ]

    top_commands = [
        VoiceCommandUsage(
            command_id=cmd["command_id"],
            command_name=cmd.get("command_name"),
            total_invocations=cmd["total_invocations"],
            success_count=cmd["success_count"],
            error_count=cmd["error_count"],
            avg_response_time_ms=cmd["avg_response_time_ms"],
            last_used=cmd.get("last_used"),
        )
        for cmd in top_commands_raw
    ]

    return VoiceAnalyticsSummary(
        total_commands_processed=summary_stats["total_commands"],
        active_sessions=active_sessions,
        total_voice_commands=user_counts["total"] + system_total,
        enabled_commands=user_counts["enabled"] + system_enabled,
        success_rate=summary_stats["success_rate"],
        avg_response_time_ms=summary_stats["avg_response_time_ms"],
        top_commands=top_commands,
        usage_by_day=usage_by_day,
    )


# Workflow REST Endpoints

@router.get(
    "/workflows/templates",
    response_model=VoiceWorkflowTemplateListResponse,
    summary="List workflow templates",
    description="List available voice workflow templates.",
)
async def list_workflow_templates(
    current_user: User = Depends(get_request_user),
) -> VoiceWorkflowTemplateListResponse:
    """List available voice workflow templates."""
    workflow_handler = _VoiceAssistant.get_voice_workflow_handler()
    templates = workflow_handler.get_voice_workflow_templates()

    template_infos = []
    for template_id, definition in templates.items():
        template_infos.append(VoiceWorkflowTemplateInfo(
            template_id=template_id,
            name=definition.get("name", template_id),
            description=definition.get("metadata", {}).get("description"),
            voice_trigger=definition.get("metadata", {}).get("voice_trigger", True),
            steps_count=len(definition.get("steps", [])),
        ))

    return VoiceWorkflowTemplateListResponse(
        templates=template_infos,
        total=len(template_infos),
    )


@router.get(
    "/workflows/{run_id}/status",
    response_model=WorkflowStatusResponse,
    summary="Get workflow status",
    description="Get the status of a workflow run.",
)
async def get_workflow_status(
    run_id: str,
    current_user: User = Depends(get_request_user),
) -> WorkflowStatusResponse:
    """Get workflow run status."""
    router_instance = _VoiceAssistant.get_voice_command_router()
    status_data = await router_instance.get_workflow_status(run_id, current_user.id)

    if not status_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workflow run not found or not authorized",
        )

    return WorkflowStatusResponse(
        run_id=status_data["run_id"],
        status=status_data["status"],
        status_reason=status_data.get("status_reason"),
        started_at=status_data.get("started_at"),
        ended_at=status_data.get("ended_at"),
        duration_ms=status_data.get("duration_ms"),
        outputs=status_data.get("outputs"),
        error=status_data.get("error"),
    )


@router.post(
    "/workflows/{run_id}/cancel",
    response_model=WorkflowCancelResponse,
    summary="Cancel workflow",
    description="Cancel a running workflow.",
)
async def cancel_workflow(
    run_id: str,
    current_user: User = Depends(get_request_user),
) -> WorkflowCancelResponse:
    """Cancel a running workflow."""
    router_instance = _VoiceAssistant.get_voice_command_router()
    cancelled = await router_instance.cancel_workflow(run_id, current_user.id)

    if cancelled:
        return WorkflowCancelResponse(
            run_id=run_id,
            cancelled=True,
            message="Workflow cancellation requested",
        )
    else:
        return WorkflowCancelResponse(
            run_id=run_id,
            cancelled=False,
            message="Could not cancel workflow (not found, not authorized, or already completed)",
        )


# WebSocket Endpoint


class _VoiceSocket:
    """Own one reader, one voice turn and one workflow subscription for a connection."""

    def __init__(self, websocket: WebSocket) -> None:
        self.transport = websocket
        self._write_lock = asyncio.Lock()
        self._reader: asyncio.Task[dict[str, Any]] | None = None
        self.command: asyncio.Task[None] | None = None
        self.subscription: asyncio.Task[None] | None = None
        self.run_id: str | None = None
        self.completed_run: str | None = None
        self.session_id: str | None = None
        self.pending_config: dict[str, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        """Forward connection state and transport controls to Starlette."""
        return getattr(self.transport, name)

    async def send_json(self, frame: dict[str, Any]) -> None:
        """Serialize frames and fence output if a provider swallowed cancellation."""
        async with self._write_lock:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            await self.transport.send_json(frame)
            if (
                frame["type"] == WSMessageType.WORKFLOW_COMPLETE
                and frame["run_id"] == self.run_id
                and frame.get("status") not in {"timeout", "error"}
            ):
                self.completed_run = frame["run_id"]

    async def receive_json(self) -> dict[str, Any]:
        """Surface producer errors promptly, keeping exactly one outstanding read."""
        while True:
            if self.command and self.command.done():
                command, self.command = self.command, None
                command.result()
            if self.subscription and self.subscription.done():
                subscription, self.subscription = self.subscription, None
                self.run_id = None
                self.completed_run = None
                subscription.result()
            if self.command is None and self.pending_config is not None:
                config, self.pending_config = self.pending_config, None
                return config
            if self._reader is None:
                if self.command is None and self.subscription is None:
                    frame: dict[str, Any] = await self.transport.receive_json()
                    return frame
                self._reader = asyncio.create_task(self.transport.receive_json())
            if self._reader.done():
                reader, self._reader = self._reader, None
                return reader.result()
            await asyncio.wait(
                [task for task in (self._reader, self.command, self.subscription) if task],
                return_when=asyncio.FIRST_COMPLETED,
            )

    async def stop(self, task: asyncio.Task[None] | None) -> None:
        """Let an in-flight frame finish before cancelling and joining its producer."""
        if task is None:
            return
        async with self._write_lock:
            task.cancel()
        await asyncio.wait([task])
        if not task.cancelled():
            task.result()

    async def cancel_tasks(self) -> None:
        """Cancel and reap every socket-owned task on all exit paths."""
        tasks = [task for task in (self._reader, self.command, self.subscription) if task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@ws_router.websocket("/assistant")
async def websocket_voice_assistant(websocket: WebSocket):
    """
    WebSocket endpoint for real-time voice assistant sessions.

    Protocol:
    1. Client sends AUTH message with token (or, deprecated, ``?token=`` when the frame has none)
    2. Server responds with AUTH_OK or AUTH_ERROR
    3. Client sends CONFIG message with preferences
    4. Server responds with CONFIG_ACK
    5. Client streams AUDIO messages
    6. Client sends COMMIT when utterance ends
    7. Server sends TRANSCRIPTION, INTENT, ACTION_START, ACTION_RESULT, TTS_CHUNK*, TTS_END
    8. Repeat from step 5
    """
    socket = _VoiceSocket(websocket)
    try:
        await _serve_voice_socket(socket)
    finally:
        await socket.cancel_tasks()


async def _serve_voice_socket(websocket: _VoiceSocket) -> None:
    """Process control messages while producers share the same serialized writer."""
    user_id: Optional[int] = None
    session_id: Optional[str] = None
    db: Optional[CharactersRAGDB] = None
    config: dict[str, Any] = {}
    transcriber = None

    try:
        try:
            user_id = await _authenticate_websocket(websocket.transport)
        except WebSocketException as refused:
            if websocket.application_state != WebSocketState.CONNECTED:  # the cookie's Origin check
                await websocket.close(code=refused.code)
                return
            error = _AUTH_ERRORS.get(refused.reason, "Invalid credentials")
            await websocket.send_json(WSAuthErrorMessage(error=error).model_dump())
            # As shipped: 4400 for another first frame, 4401 for any refused credential.
            await websocket.close(code=4400 if refused.reason == "expected_auth_frame" else 4401)
            return

        from tldw_Server_API.app.core.Usage.llm_call_context import bind_llm_call_user

        bind_llm_call_user(user_id)

        # Create session
        session_manager = _VoiceAssistant.get_voice_session_manager()
        await session_manager.start()
        # Announce a server-generated ID without taking a slot before CONFIG.
        reserved_id = str(uuid.uuid4())
        session_persisted = None
        try:
            db = await _ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id(user_id, client_id="voice_assistant")
        except Exception:  # noqa: BLE001 - a DB error degrades the session, not the socket
            logger.warning("Voice assistant DB init failed")
            session_persisted = False

        async def ensure_session(requested: str | None = None) -> str:
            """Resolve CONFIG or lazily start a session for a command without CONFIG."""
            nonlocal session_id, db, session_persisted
            if websocket.session_id:
                session_id = websocket.session_id
            if session_id and (not requested or db is None):
                return session_id
            session, created = await session_manager.get_or_create_session(
                session_id=requested if db is not None else None, user_id=user_id, db=db,
                reserved_id=reserved_id if session_id is None else None,
            )
            session_id = session.session_id
            websocket.session_id = session_id
            if created and db is not None:
                try:
                    await asyncio.to_thread(
                        chacha_operation(independent=True)(_VoiceAssistant.save_voice_session),
                        db, session.model_copy(deep=True),
                    )
                except Exception:  # noqa: BLE001 - keep the socket usable when storage is unavailable
                    logger.warning("Voice assistant session save failed")
                    session_persisted = False
                    db = None
                else:
                    try:
                        registry = _VoiceAssistant.get_voice_command_registry()
                        registry.load_defaults()
                        commands = await asyncio.to_thread(
                            chacha_operation(independent=True)(registry.load_user_commands),
                            db, user_id, include_disabled=True,
                        )
                        registry.apply_user_commands(user_id, commands)
                    except Exception:  # noqa: BLE001 - optional command refresh after durable save
                        logger.warning("Failed to refresh voice commands from DB")
            return session_id

        await websocket.send_json(
            WSAuthOKMessage(
                user_id=user_id,
                session_id=reserved_id,
                session_persisted=session_persisted,
            ).model_dump(exclude_none=True)
        )

        logger.info(f"Voice assistant WebSocket authenticated: user={user_id}")

        # Main message loop
        router_instance = _VoiceAssistant.get_voice_command_router()
        audio_buffer = bytearray()
        audio_limit = _voice_audio_byte_limit()
        discard_until_boundary = False

        while True:
            try:
                message = await websocket.receive_json()
                msg_type = message.get("type")

                if websocket.command and msg_type in (
                    WSMessageType.CONFIG,
                    WSMessageType.AUDIO,
                    WSMessageType.COMMIT,
                    WSMessageType.TEXT,
                ):
                    # Keep a config acknowledgement ordered after the turn without blocking controls.
                    if msg_type == WSMessageType.CONFIG and websocket.pending_config is None:
                        websocket.pending_config = message
                    else:
                        await websocket.send_json(
                            WSErrorMessage(error="Voice command in progress", recoverable=True).model_dump()
                        )
                    continue

                if msg_type == WSMessageType.CONFIG.value:
                    model = message.get("stt_model")
                    if model is None:
                        model = "parakeet"
                    if not isinstance(model, str) or not model.strip():
                        await websocket.send_json(
                            WSErrorMessage(error="Unsupported STT model", recoverable=True).model_dump()
                        )
                        continue
                    sample_rate = message.get("sample_rate", 16000)
                    if audio_buffer and sample_rate != config.get("sample_rate", 16000):
                        await websocket.send_json(
                            WSErrorMessage(
                                error="Commit or cancel this recording before changing its sample rate",
                                recoverable=True,
                            ).model_dump()
                        )
                        continue
                    # Store configuration
                    config = {
                        "stt_model": model,
                        "stt_language": message.get("stt_language"),
                        "tts_provider": None,
                        "tts_model": None,
                        "tts_voice": None,
                        "tts_format": message.get("tts_format", "mp3"),
                        "sample_rate": sample_rate,
                    }
                    resolved_tts = resolve_tts_request_defaults(
                        provider=message.get("tts_provider"),
                        model=message.get("tts_model"),
                        voice=message.get("tts_voice"),
                    )
                    config["tts_provider"] = resolved_tts.provider
                    config["tts_model"] = resolved_tts.model
                    config["tts_voice"] = resolved_tts.voice

                    try:
                        await ensure_session(message.get("session_id"))
                    except Exception as exc:  # noqa: BLE001 - never fall back to a stale cached confirmation
                        logger.warning("Voice session lookup failed ({})", type(exc).__name__)
                        await websocket.send_json(
                            WSErrorMessage(error="Could not load voice session", recoverable=True).model_dump()
                        )
                        continue

                    await websocket.send_json(
                        WSConfigAckMessage(
                            session_id=session_id,
                            session_persisted=session_persisted,
                            stt_model=config["stt_model"],
                            tts_provider=config["tts_provider"],
                            tts_model=config["tts_model"],
                        ).model_dump(exclude_none=True)
                    )

                elif msg_type == WSMessageType.AUDIO.value:
                    if discard_until_boundary:
                        message.pop("data", None)
                        continue
                    error_message = None
                    try:
                        _append_voice_audio(audio_buffer, message.pop("data", ""), audio_limit)
                    except AudioProtocolError as exc:
                        error_message = str(exc)
                    if error_message:
                        audio_buffer.clear()
                        discard_until_boundary = True
                        await websocket.send_json(WSErrorMessage(error=error_message, recoverable=True).model_dump())
                        await websocket.send_json(WSStateChangeMessage(state=VoiceAssistantState.IDLE).model_dump())
                        continue

                    # Update state
                    await websocket.send_json(
                        WSStateChangeMessage(
                            state=VoiceAssistantState.LISTENING,
                        ).model_dump()
                    )

                elif msg_type == WSMessageType.TEXT.value:
                    # Text input (skip STT)
                    text = message.get("text", "").strip()
                    if text:
                        process = _process_text_command(
                            websocket=websocket,
                            text=text,
                            user_id=user_id,
                            session_id=await ensure_session(),
                            config=config,
                            router_instance=router_instance,
                            db=db,
                        )
                        websocket.command = asyncio.create_task(process)

                elif msg_type == WSMessageType.COMMIT.value:
                    if discard_until_boundary:
                        discard_until_boundary = False
                    elif audio_buffer:
                        # Transfer the completed utterance before any transcription or TTS await.
                        process = _process_audio_command(
                            websocket=websocket,
                            audio_bytes=audio_buffer,
                            user_id=user_id,
                            session_id=await ensure_session(),
                            config=config,
                            router_instance=router_instance,
                            db=db,
                        )
                        audio_buffer = bytearray()
                        websocket.command = asyncio.create_task(process)
                    else:
                        await websocket.send_json(
                            WSErrorMessage(
                                error="No audio data to process",
                                recoverable=True,
                            ).model_dump()
                        )

                elif msg_type == WSMessageType.CANCEL.value:
                    await websocket.stop(websocket.command)
                    websocket.command = None
                    audio_buffer.clear()
                    discard_until_boundary = False
                    active_session_id = websocket.session_id or session_id
                    if active_session_id:
                        session_id = active_session_id
                        try:
                            cancelled = await session_manager.cancel_pending(active_session_id, user_id, db)
                        except Exception as exc:  # noqa: BLE001 - keep WebSocket session responsive on storage errors
                            logger.warning("Voice cancellation failed ({})", type(exc).__name__)
                            await websocket.send_json(
                                WSErrorMessage(error="Could not cancel voice operation", recoverable=True).model_dump()
                            )
                            continue
                        if not cancelled:
                            await websocket.send_json(
                                WSErrorMessage(error="Voice session changed during cancellation", recoverable=True).model_dump()
                            )
                            continue
                    await websocket.send_json(
                        WSStateChangeMessage(
                            state=VoiceAssistantState.IDLE,
                        ).model_dump()
                    )

                elif msg_type == WSMessageType.WORKFLOW_SUBSCRIBE.value:
                    # Subscribe to workflow progress updates
                    workflow_run_id = message.get("run_id")
                    if websocket.subscription:
                        await websocket.send_json(
                            WSErrorMessage(error="Workflow subscription in progress", recoverable=True).model_dump()
                        )
                    elif workflow_run_id:
                        websocket.run_id = workflow_run_id
                        websocket.completed_run = None
                        stream = _stream_workflow_progress(
                            websocket=websocket,
                            run_id=workflow_run_id,
                            user_id=user_id,
                            router_instance=router_instance,
                        )
                        websocket.subscription = asyncio.create_task(stream)

                elif msg_type == WSMessageType.WORKFLOW_CANCEL.value:
                    # Cancel a running workflow
                    workflow_run_id = message.get("run_id")
                    if workflow_run_id:
                        cancelled = await router_instance.cancel_workflow(
                            workflow_run_id, user_id
                        )
                        if cancelled:
                            if websocket.run_id == workflow_run_id:
                                try:
                                    await websocket.stop(websocket.subscription)
                                except Exception as exc:  # noqa: BLE001 -- preserve cancelled ack when racing stream error
                                    logger.warning("Workflow subscription ended during cancel ({})", type(exc).__name__)
                                websocket.subscription = None
                                already_completed = websocket.completed_run == workflow_run_id
                                websocket.run_id = None
                                websocket.completed_run = None
                                if already_completed:
                                    continue
                            await websocket.send_json(
                                WSWorkflowCompleteMessage(
                                    run_id=workflow_run_id,
                                    status="cancelled",
                                    response_text="Workflow cancelled.",
                                ).model_dump()
                            )
                        else:
                            await websocket.send_json(
                                WSErrorMessage(
                                    error="Could not cancel workflow",
                                    recoverable=True,
                                ).model_dump()
                            )

                else:
                    await websocket.send_json(
                        WSErrorMessage(
                            error=f"Unknown message type: {msg_type}",
                            recoverable=True,
                        ).model_dump()
                    )

            except json.JSONDecodeError:
                await websocket.send_json(
                    WSErrorMessage(
                        error="Invalid JSON message",
                        recoverable=True,
                    ).model_dump()
                )

    except WebSocketDisconnect:
        logger.info(f"Voice assistant WebSocket disconnected: session={session_id}")

    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, asyncio.TimeoutError) as e:
        await websocket.cancel_tasks()
        logger.error("Voice assistant WebSocket error")
        try:
            await websocket.send_json(
                WSErrorMessage(
                    error=str(e),
                    recoverable=False,
                ).model_dump()
            )
            await websocket.close(code=1011)
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    finally:
        # Cleanup
        if transcriber:
            with contextlib.suppress(AttributeError, OSError, RuntimeError, TypeError, ValueError):
                await transcriber.finalize()


def _voice_audio_byte_limit() -> int:
    """Return the per-utterance limit for mono float32 PCM."""
    default = REALTIME_MAX_BUFFERED_AUDIO_SECONDS * 16000 * 4
    return voice_assistant_max_audio_bytes(default)


def _append_voice_audio(buffer: bytearray, encoded: str, limit: int) -> None:
    """Accumulate one frame without decoding a payload larger than the remaining allowance."""
    remaining = limit - len(buffer)
    if not isinstance(encoded, str):
        raise AudioProtocolError("invalid_audio", "Audio data must be a base64 string")
    if len(encoded) > 4 * ((remaining + 2) // 3):
        raise AudioProtocolError("audio_too_large", "Audio utterance exceeds the configured byte limit")
    try:
        frame = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise AudioProtocolError("invalid_audio", "Invalid base64 audio data") from exc
    if len(frame) > remaining:
        raise AudioProtocolError("audio_too_large", "Audio utterance exceeds the configured byte limit")
    buffer.extend(frame)


async def _process_audio_command(
    websocket: _VoiceSocket,
    audio_bytes: bytearray,
    user_id: int,
    session_id: str,
    config: dict[str, Any],
    router_instance: VoiceCommandRouter,
    db: Optional[CharactersRAGDB] = None,
) -> None:
    """Process audio buffer through STT -> Intent -> Action -> TTS pipeline."""
    await websocket.send_json(
        WSStateChangeMessage(state=VoiceAssistantState.PROCESSING).model_dump()
    )

    # Transcribe audio
    try:
        text = await _transcribe_audio(audio_bytes, config)
        del audio_bytes

        if not text:
            await websocket.send_json(
                WSTranscriptionMessage(
                    text="",
                    is_final=True,
                    confidence=0.0,
                ).model_dump()
            )
            await websocket.send_json(
                WSErrorMessage(
                    error="Could not transcribe audio",
                    recoverable=True,
                ).model_dump()
            )
            await websocket.send_json(
                WSStateChangeMessage(state=VoiceAssistantState.IDLE).model_dump()
            )
            return

        await websocket.send_json(
            WSTranscriptionMessage(
                text=text,
                is_final=True,
            ).model_dump()
        )

    except (AudioProtocolError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
        logger.error("Transcription failed")
        await websocket.send_json(
            WSErrorMessage(
                error=str(e) if isinstance(e, AudioProtocolError) else "Transcription failed",
                recoverable=True,
            ).model_dump()
        )
        await websocket.send_json(
            WSStateChangeMessage(state=VoiceAssistantState.IDLE).model_dump()
        )
        return

    # Process the transcribed text
    await _process_text_command(
        websocket=websocket,
        text=text,
        user_id=user_id,
        session_id=session_id,
        config=config,
        router_instance=router_instance,
        db=db,
    )


_STT_CONCURRENCY_LIMIT = 4
_STT_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _get_stt_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _STT_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_STT_CONCURRENCY_LIMIT)
        _STT_SEMAPHORES[loop] = sem
    return sem


async def _transcribe_audio(audio_bytes: bytes | bytearray, config: dict[str, Any]) -> str:
    """Transcribe a complete float32 utterance on a bounded worker slot."""
    loop = asyncio.get_running_loop()
    sem = _get_stt_semaphore()
    await sem.acquire()
    released_by_worker = False

    def _run_and_release() -> str:
        try:
            return _transcribe_voice_pcm(audio_bytes, config)
        finally:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(sem.release)

    try:
        task = asyncio.to_thread(_run_and_release)
        released_by_worker = True
        return await task
    except Exception:
        if not released_by_worker:
            sem.release()
        logger.error("Audio transcription failed")
        raise


def _transcribe_voice_pcm(audio_bytes: bytes | bytearray, config: dict[str, Any]) -> str:
    """Resolve Voice Assistant STT selectors against the waveform adapter's supported providers."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import transcribe_audio
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_execution_contract import (
        is_planned_stt_sentinel,
    )

    if len(audio_bytes) % 4:
        raise AudioProtocolError("invalid_audio", "Audio must contain complete mono float32 PCM samples")
    rate = config.get("sample_rate", 16000)
    if not isinstance(rate, int) or not 8000 <= rate <= 192000:
        raise AudioProtocolError("invalid_sample_rate", "STT sample_rate must be an integer between 8000 and 192000 Hz")
    language = config.get("stt_language")
    if language is not None and not isinstance(language, str):
        raise AudioProtocolError("invalid_language", "STT language must be a language code")
    requested = config.get("stt_model", "parakeet").strip()
    selector = requested.lower()
    family_name, _, external_name = requested.partition(":")
    options = {}
    if selector in {"parakeet", "canary", "qwen2audio", "external"}:
        provider = selector
    elif family_name.lower() == "external" and external_name.strip():
        provider = "external:" + external_name.strip()
    elif selector in {"whisper", "faster-whisper"}:
        provider = "faster-whisper"
    else:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
            WhisperModel,
            parse_transcription_model,
        )
        family, model, _ = parse_transcription_model(requested)
        if family != "whisper" or model not in WhisperModel.valid_model_sizes:
            raise AudioProtocolError("unsupported_model", "Unsupported STT model")
        provider = "faster-whisper"
        options["whisper_model"] = model
    result = transcribe_audio(
        np.frombuffer(audio_bytes, dtype="<f4"),
        transcription_provider=provider,
        sample_rate=rate,
        speaker_lang=language,
        **options,
    )
    return "" if is_planned_stt_sentinel(result) else result.strip()


async def _process_text_command(
    websocket: _VoiceSocket,
    text: str,
    user_id: int,
    session_id: str,
    config: dict[str, Any],
    router_instance: VoiceCommandRouter,
    db: Optional[CharactersRAGDB] = None,
) -> None:
    """Process text through Intent -> Action -> TTS pipeline."""
    # No operation around the command: the router runs each of its ChaCha call groups off
    # the event loop in its own, so no checkout spans the LLM call, MCP action or workflow.
    result, active_session_id = await router_instance.process_command(
        text=text,
        user_id=user_id,
        session_id=session_id,
        db=db,
    )
    if active_session_id:
        websocket.session_id = active_session_id

    # Send intent
    await websocket.send_json(
        WSIntentMessage(
            action_type=_action_type_to_voice(result.action_type),
            entities={},
            confidence=1.0,
            requires_confirmation=False,
        ).model_dump()
    )

    # Send action start
    await websocket.send_json(
        WSActionStartMessage(
            action_type=_action_type_to_voice(result.action_type),
        ).model_dump()
    )

    # Send action result
    await websocket.send_json(
        WSActionResultMessage(
            success=result.success,
            action_type=_action_type_to_voice(result.action_type),
            result_data=result.result_data,
            response_text=result.response_text,
            execution_time_ms=result.execution_time_ms,
        ).model_dump()
    )

    # Generate and stream TTS
    if result.response_text:
        await websocket.send_json(
            WSStateChangeMessage(state=VoiceAssistantState.SPEAKING).model_dump()
        )

        await _stream_tts_response(
            websocket=websocket,
            text=result.response_text,
            config=config,
            user_id=user_id,
        )

    # Return to idle
    await websocket.send_json(
        WSStateChangeMessage(state=VoiceAssistantState.IDLE).model_dump()
    )


async def _stream_tts_response(
    websocket: _VoiceSocket,
    text: str,
    config: dict[str, Any],
    *,
    user_id: Optional[int] = None,
) -> None:
    """Stream TTS audio to WebSocket."""
    try:
        from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
        from tldw_Server_API.app.core.TTS.tts_service_v2 import get_tts_service_v2

        tts_service = await get_tts_service_v2()
        tts_format = config.get("tts_format", "mp3")
        resolved = resolve_tts_request_defaults(
            provider=config.get("tts_provider"),
            model=config.get("tts_model"),
            voice=config.get("tts_voice"),
        )

        request = OpenAISpeechRequest(
            model=resolved.model,
            input=text,
            voice=resolved.voice,
            response_format=tts_format,
            stream=True,
        )

        chunk_count = 0
        total_bytes = 0

        stream = tts_service.generate_speech(
            request=request,
            provider=resolved.provider,
            fallback=True,
            user_id=user_id,
        )
        async with contextlib.aclosing(stream):
            async for chunk in stream:
                if chunk:
                    chunk_count += 1
                    total_bytes += len(chunk)

                    await websocket.send_json(
                        WSTTSChunkMessage(
                            data=base64.b64encode(chunk).decode("ascii"),
                            sequence=chunk_count,
                            format=tts_format,
                        ).model_dump()
                    )

        await websocket.send_json(
            WSTTSEndMessage(
                total_chunks=chunk_count,
                total_bytes=total_bytes,
            ).model_dump()
        )

    except (TTSError, AttributeError, ImportError, ModuleNotFoundError, OSError, RuntimeError, TypeError, ValueError) as e:
        logger.error("TTS streaming failed")
        await websocket.send_json(
            WSErrorMessage(
                error=f"TTS failed: {e}",
                recoverable=True,
            ).model_dump()
        )


async def _stream_workflow_progress(
    websocket: _VoiceSocket,
    run_id: str,
    user_id: int,
    router_instance: VoiceCommandRouter,
) -> None:
    """Stream workflow progress events to WebSocket."""
    stream = None
    terminal_sent = False
    try:
        stream = router_instance.stream_workflow_progress(
            run_id=run_id,
            user_id=user_id,
            poll_interval=0.5,
            timeout_seconds=300.0,
        )
        async for event in stream:
            if event.is_terminal:
                # Send completion message
                await websocket.send_json(
                    WSWorkflowCompleteMessage(
                        run_id=event.run_id,
                        status=event.data.get("status", event.event_type.replace("workflow_", "")),
                        outputs=event.data.get("outputs"),
                        error=event.data.get("error"),
                        duration_ms=event.data.get("duration_ms"),
                        response_text=event.message or "Workflow completed.",
                    ).model_dump()
                )
                terminal_sent = True
                break
            else:
                # Send progress update
                await websocket.send_json(
                    WSWorkflowProgressMessage(
                        run_id=event.run_id,
                        event_type=event.event_type,
                        message=event.message,
                        data=event.data,
                        timestamp=event.timestamp,
                    ).model_dump()
                )

    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, asyncio.TimeoutError) as e:
        logger.error("Workflow progress streaming failed")
        if not terminal_sent:
            await websocket.send_json(
                WSErrorMessage(
                    error=f"Workflow progress failed: {e}",
                    recoverable=True,
                ).model_dump()
            )
    finally:
        if stream is not None:
            try:
                await stream.aclose()
            except Exception as exc:  # noqa: BLE001 -- do not unwind WS after workflow stream finishes
                logger.warning("Workflow progress stream cleanup failed ({})", type(exc).__name__)


#######################################################################################################################
#
# Voice Command Dry-Run
#

class VoiceCommandDryRunRequest(BaseModel):
    """Request payload for voice command dry-run."""
    phrase: str = Field(..., min_length=1, max_length=500)
    command_id: str | None = None


class VoiceCommandDryRunAlternative(BaseModel):
    action_type: str
    confidence: float | None = None
    raw_text: str | None = None


class VoiceCommandDryRunResponse(BaseModel):
    dry_run: bool = True
    phrase: str
    matched: bool
    match_method: str
    matched_phrase: str | None = None
    confidence: float | None = None
    action_type: str
    action_config: dict[str, Any] = {}
    processing_time_ms: float
    alternatives: list[VoiceCommandDryRunAlternative] = []


@router.post(
    "/voice/commands/dry-run",
    response_model=VoiceCommandDryRunResponse,
    summary="Dry-run a voice command phrase",
)
async def voice_command_dry_run(
    payload: VoiceCommandDryRunRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VoiceCommandDryRunResponse:
    """Parse a phrase through the voice pipeline without executing.

    Returns the matched command, confidence score, extracted entities,
    and what action would be taken — without actually running it.
    """
    try:
        from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
        from tldw_Server_API.app.core.VoiceAssistant.llm import VoiceProviderError

        registry = _VoiceAssistant.get_voice_command_registry()
        registry.load_defaults()
        registry.refresh_user_commands(
            db,
            user_id=current_user.id,
            include_disabled=True,
        )
        parser = IntentParser(registry=registry)

        result = await parser.parse(
            text=payload.phrase,
            user_id=current_user.id,
            context=None,
        )

        intent = result.intent
        alternatives = []
        if hasattr(result, "alternatives") and result.alternatives:
            for alt in result.alternatives[:3]:
                alternatives.append(VoiceCommandDryRunAlternative(
                    action_type=alt.action_type.value if hasattr(alt.action_type, "value") else str(alt.action_type),
                    confidence=getattr(alt, "confidence", None),
                    raw_text=getattr(alt, "raw_text", None),
                ))

        return VoiceCommandDryRunResponse(
            phrase=payload.phrase,
            matched=result.match_method != "default",
            match_method=result.match_method,
            matched_phrase=getattr(result, "matched_phrase", None),
            confidence=getattr(intent, "confidence", None),
            action_type=intent.action_type.value if hasattr(intent.action_type, "value") else str(intent.action_type),
            action_config=intent.action_config,
            processing_time_ms=getattr(result, "processing_time_ms", 0.0),
            alternatives=alternatives,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="Voice assistant module not available",
        ) from exc
    except VoiceProviderError as exc:
        if exc.code == "llm_policy_refused":
            status_code = 400
        elif exc.code == "llm_quota_exceeded":
            status_code = 402
        elif exc.code == "provider_rate_limited":
            status_code = 429
        else:
            status_code = 502
        raise HTTPException(
            status_code=status_code,
            detail={"error_code": exc.code, "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error("Voice command dry-run failed")
        raise HTTPException(
            status_code=500,
            detail="Dry-run failed",
        ) from exc


#
# End of voice_assistant.py
#######################################################################################################################
