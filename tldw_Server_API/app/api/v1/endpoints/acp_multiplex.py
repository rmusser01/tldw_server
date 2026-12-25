"""ACP Multiplex sub-module.

Provides a single WebSocket endpoint that multiplexes event streams for
multiple agent sessions over one connection.

``WS /acp/multiplex`` -- send ``STREAM_OPEN`` / ``STREAM_CLOSE`` frames to
subscribe / unsubscribe from session event buses.  Events arrive as
``STREAM_DATA`` frames.  30-second ``PING`` / ``PONG`` keepalive.
"""
from __future__ import annotations

import contextlib
import uuid

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, WebSocketException
from loguru import logger

import tldw_Server_API.app.core.Agent_Client_Protocol.multiplex.manager as _manager
from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import (
    _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS,
    _acp_ws_release_quota,
    _acp_ws_subprotocol,
    _acp_ws_try_acquire_quota,
    _authenticate_ws,
    _enforce_linked_content_access,
    _extract_linked_http_error_code,
    _require_session_access,
    _resolve_acp_session_persona_id,
    get_acp_session_store,
    get_runner_client,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import get_session_event_bus
from tldw_Server_API.app.core.Agent_Client_Protocol.multiplex.protocol import MultiplexMessage

router = APIRouter(prefix="/acp", tags=["acp-multiplex"])


@router.websocket("/multiplex")
async def acp_multiplex_ws(websocket: WebSocket) -> None:
    """Multi-session event multiplexer.

    Authenticates like the ACP session stream (write scope for API keys), accepts,
    creates a :class:`MultiplexManager` backed by the shared session event-bus
    registry, and loops reading client frames until disconnect.
    """
    try:
        user_id = await _authenticate_ws(websocket, required_scope="write")
    except WebSocketException as exc:
        with contextlib.suppress(_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=exc.code)
        return

    try:
        client = await get_runner_client()
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Multiplex WS runner client unavailable")
        with contextlib.suppress(_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4404)
        return

    await websocket.accept(subprotocol=_acp_ws_subprotocol(websocket))
    connection_id = uuid.uuid4().hex[:12]
    logger.info("Multiplex WS connected: {}", connection_id)

    async def _authorize_stream(
        stream_id: str,
    ) -> tuple[bool, str | None, dict[str, str | None] | None]:
        try:
            await _require_session_access(client, session_id=stream_id, user_id=int(user_id))
            store = await get_acp_session_store()
            await _enforce_linked_content_access(
                int(user_id),
                stream_id,
                store=store,
                allow_metadata_on_expired=False,
            )
        except HTTPException as exc:
            if exc.status_code == 404:
                return False, "Unknown session or access denied", None
            return False, _extract_linked_http_error_code(exc), None
        except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            logger.warning("Multiplex WS access check failed")
            return False, "Unable to authorize stream", None

        persona_id = await _resolve_acp_session_persona_id(
            client,
            session_id=stream_id,
            user_id=int(user_id),
        )
        quota_token, _quota_reason = _acp_ws_try_acquire_quota(
            user_id=int(user_id),
            session_id=stream_id,
            persona_id=persona_id,
        )
        if quota_token is None:
            return False, "ACP WebSocket quota exceeded", None
        return True, None, quota_token

    def _release_stream(stream_id: str, quota_token: dict[str, str | None] | None) -> None:
        del stream_id
        _acp_ws_release_quota(quota_token)

    async def _before_emit(stream_id: str) -> str | None:
        try:
            store = await get_acp_session_store()
            await _enforce_linked_content_access(
                int(user_id),
                stream_id,
                store=store,
                allow_metadata_on_expired=False,
            )
            return None
        except HTTPException as exc:
            if exc.status_code == 404:
                return "session_not_found"
            return _extract_linked_http_error_code(exc)
        except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            return "runtime_unavailable"

    manager = _manager.MultiplexManager(
        connection_id=connection_id,
        send_fn=websocket.send_text,
        get_bus_fn=get_session_event_bus,
        authorize_stream_fn=_authorize_stream,
        release_stream_fn=_release_stream,
        before_emit=_before_emit,
    )
    manager.start()

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                await manager.handle_message(raw)
            except Exception:
                logger.exception("Multiplex WS handler failure")
                with contextlib.suppress(_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await websocket.send_text(
                        MultiplexMessage.error("Internal multiplex error").to_json()
                    )
    except WebSocketDisconnect:
        logger.info("Multiplex WS disconnected: {}", connection_id)
    finally:
        await manager.stop()
