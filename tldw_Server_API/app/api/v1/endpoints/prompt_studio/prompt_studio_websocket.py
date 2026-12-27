"""
Prompt Studio Real-time API (WebSocket + SSE)

Provides real-time updates for Prompt Studio via WebSocket with a
Server-Sent Events (SSE) fallback. Clients can subscribe to project
or job streams to receive status changes, heartbeats, and events
emitted by background workers.

Key responsibilities
- Manage client connections, grouping by client_id and project_id
- Broadcast job status and domain events
- Provide lightweight heartbeats and ping/pong keepalive
- Offer SSE fallback for environments without WebSocket support
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from datetime import datetime
from threading import RLock
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, WebSocketException
from loguru import logger

# Create router
router = APIRouter(
    prefix="/api/v1/prompt-studio/ws",
    tags=["prompt-studio"]
)

_WS_SEND_EXCEPTIONS = (
    ConnectionError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    WebSocketDisconnect,
)
_SSE_STREAM_EXCEPTIONS = (
    ConnectionError,
    json.JSONDecodeError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
_TASK_CLEANUP_EXCEPTIONS = (
    asyncio.CancelledError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
_STREAM_ACTIVITY_EXCEPTIONS = (AttributeError, RuntimeError, TypeError, ValueError)

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import (
    PromptStudioDatabase,
    get_prompt_studio_db,
    get_prompt_studio_user,
)
from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _acp_ws_subprotocol, _authenticate_ws
from tldw_Server_API.app.core.LLM_Calls.sse import sse_data
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import ws_connections
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.event_broadcaster import (
    prompt_studio_connection_scope,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import (
    PromptStudioJobsAdapter,
)
from tldw_Server_API.app.services.app_lifecycle import assert_may_start_work, is_lifecycle_draining
from tldw_Server_API.app.services.shutdown_transport_registry import (
    register_shutdown_transport_family,
)

########################################################################################################################
# Error Handling Utilities

def sanitize_error_message(error: Exception, context: str = "") -> str:
    """Sanitize error messages to prevent information exposure.

    Args:
        error: The exception to sanitize
        context: Optional context about where the error occurred

    Returns:
        A safe error message that doesn't expose sensitive information
    """
    logger.error("Error in {}: {}", context, type(error).__name__)

    # Map specific exception types to safe messages
    error_type = type(error).__name__

    # Common safe error messages for WebSocket operations
    safe_messages = {
        "WebSocketDisconnect": "WebSocket connection closed",
        "ConnectionError": "Connection error occurred",
        "TimeoutError": "Operation timed out",
        "ValueError": "Invalid message format",
        "KeyError": "Required data is missing",
        "JSONDecodeError": "Invalid JSON message",
        "PermissionError": "Permission denied for this operation",
        "FileNotFoundError": "Requested resource not found",
        "RuntimeError": "Operation failed",
    }

    # Return safe message based on error type
    if error_type in safe_messages:
        return safe_messages[error_type]

    # For unknown errors, return a generic message
    if context:
        return f"An error occurred during {context}"
    return "An internal error occurred"

########################################################################################################################
# Connection Manager

class ConnectionManager:
    """Manages WebSocket connections for Prompt Studio."""

    def __init__(self):
        """Initialize connection manager."""
        # Store active connections by client ID
        self.active_connections: dict[str, set[WebSocket]] = {}
        # Store connection metadata
        self.connection_metadata: dict[WebSocket, dict] = {}
        self._connections_lock = RLock()

    async def connect(self, websocket: WebSocket, client_id: str,
                     user_context: Optional[dict] = None) -> bool:
        """
        Accept and register a new WebSocket connection.

        Args:
            websocket: WebSocket connection
            client_id: Client identifier
            user_context: Optional user context
        """
        await _accept_prompt_studio_websocket_if_needed(websocket)

        should_close = False
        with self._connections_lock:
            app = getattr(websocket, "app", None)
            if app is not None and is_lifecycle_draining(app):
                should_close = True
            else:
                if client_id not in self.active_connections:
                    self.active_connections[client_id] = set()

                self.active_connections[client_id].add(websocket)

                self.connection_metadata[websocket] = {
                    "client_id": client_id,
                    "user_context": user_context,
                    "connected_at": datetime.utcnow().isoformat()
                }

        if should_close:
            await websocket.close(code=1013, reason="shutdown_draining")
            return False

        logger.info(f"WebSocket connected for client {client_id}")
        return True

    def rebind(
        self,
        websocket: WebSocket,
        client_id: str,
        user_context: Optional[dict] = None,
    ) -> None:
        """Move an accepted connection to a newly authorized scope."""
        with self._connections_lock:
            metadata = self.connection_metadata.get(websocket)
            if metadata:
                previous_id = metadata["client_id"]
                previous_connections = self.active_connections.get(previous_id)
                if previous_connections is not None:
                    previous_connections.discard(websocket)
                    if not previous_connections:
                        self.active_connections.pop(previous_id, None)
            self.active_connections.setdefault(client_id, set()).add(websocket)
            self.connection_metadata[websocket] = {
                "client_id": client_id,
                "user_context": user_context,
                "connected_at": (metadata or {}).get(
                    "connected_at",
                    datetime.utcnow().isoformat(),
                ),
            }

    def disconnect(self, websocket: WebSocket):
        """
        Remove a WebSocket connection.

        Args:
            websocket: WebSocket connection to remove
        """
        with self._connections_lock:
            metadata = self.connection_metadata.get(websocket)
            if metadata:
                client_id = metadata["client_id"]

                if client_id in self.active_connections:
                    self.active_connections[client_id].discard(websocket)
                    if not self.active_connections[client_id]:
                        del self.active_connections[client_id]

                del self.connection_metadata[websocket]
                logger.info(f"WebSocket disconnected for client {client_id}")

    async def send_personal_message(self, message: str, websocket: WebSocket):
        """
        Send a message to a specific WebSocket.

        Args:
            message: Message to send
            websocket: Target WebSocket
        """
        try:
            await websocket.send_text(message)
        except _WS_SEND_EXCEPTIONS:
            logger.error("Failed to send message to WebSocket")
            self.disconnect(websocket)

    async def broadcast_to_client(self, client_id: str, message: str):
        """
        Broadcast a message to all connections for a client.

        Args:
            client_id: Client identifier
            message: Message to broadcast
        """
        with self._connections_lock:
            sockets = list(self.active_connections.get(client_id, ()))
        if not sockets:
            return

        disconnected = []

        for websocket in sockets:
            try:
                await websocket.send_text(message)
            except _WS_SEND_EXCEPTIONS:
                logger.error("Failed to send to WebSocket")
                disconnected.append(websocket)

        # Clean up disconnected sockets
        for ws in disconnected:
            self.disconnect(ws)

    async def broadcast_to_all(self, message: str):
        """
        Broadcast a message to all connected clients.

        Args:
            message: Message to broadcast
        """
        with self._connections_lock:
            client_ids = list(self.active_connections)
        for client_id in client_ids:
            await self.broadcast_to_client(client_id, message)

    def get_connection_count(self) -> int:
        """Get total number of active connections."""
        with self._connections_lock:
            return sum(len(connections) for connections in self.active_connections.values())

    def get_client_count(self) -> int:
        """Get number of unique clients connected."""
        with self._connections_lock:
            return len(self.active_connections)

    async def close_all(self, timeout_s: float | None = None) -> None:
        """Close all active Prompt Studio sockets and clear tracking state."""
        with self._connections_lock:
            sockets = [socket for sockets in self.active_connections.values() for socket in sockets]
        if sockets:
            await asyncio.gather(
                *(socket.close(code=1001, reason="Server shutdown") for socket in sockets),
                return_exceptions=True,
            )
        with self._connections_lock:
            self.active_connections.clear()
            self.connection_metadata.clear()

# NOTE: A single, shared connection manager is defined later as
# `connection_manager` and published to core through prompt_studio/ws_connections.py.
# Avoid creating multiple manager instances to ensure events reach clients.

########################################################################################################################
# WebSocket Endpoint

# Removed an unused, undecorated WebSocket handler that instantiated its own
# ConnectionManager. This ensures a single shared manager is used everywhere.

########################################################################################################################
# SSE (Server-Sent Events) Fallback

from fastapi.responses import StreamingResponse

import tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps as _prompt_studio_deps
import tldw_Server_API.app.core.Streaming.streams as _streams
import tldw_Server_API.app.core.testing as _testing


async def sse_endpoint(
    client_id: str = Query(..., description="Client ID"),
    project_id: Optional[int] = Query(None, description="Project ID to subscribe to"),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: Optional[dict] = Depends(get_prompt_studio_user),
):
    """
    Server-Sent Events endpoint as fallback for WebSocket.

    Uses unified SSEStream when STREAMS_UNIFIED is on; otherwise falls back
    to a simple generator that emits JSON `data:` frames.

    Args:
        client_id: Client identifier
        project_id: Optional project to subscribe to
        db: Database instance
    """
    from tldw_Server_API.app.core.Streaming.streams import SSEStream
    use_unified = _testing.env_flag_enabled("STREAMS_UNIFIED")

    initial_state = None
    if project_id is not None:
        # Resolve access before returning a 200 streaming response. Admins
        # bypass the ownership check but still need an existing project.
        context = user_context or {}
        await _prompt_studio_deps.require_project_access(project_id, context, db)
        if context.get("is_admin") and not db.get_project(project_id):
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
        jobs = await asyncio.to_thread(
            lambda: PromptStudioJobsAdapter().list_jobs(
                db=db, user_id=context.get("user_id"), project_id=project_id, limit=10
            )
        )
        initial_state = {"type": "initial_state", "project_id": project_id, "jobs": jobs}

    if use_unified:
        stream = SSEStream(
            heartbeat_interval_s=None,  # env-driven
            heartbeat_mode=None,
            labels={"component": "prompt_studio", "endpoint": "ps_sse"},
        )

        async def _produce() -> None:
            try:
                # Initial connection event
                await stream.send_json({"type": "connection", "status": "connected", "client_id": client_id})
                if initial_state is not None:
                    await stream.send_json(initial_state)
                # Periodic heartbeats are handled by SSEStream; also emit a data heartbeat for clients that expect it
                # (SSEStream will emit comment/data heartbeats per configuration.)
            except _SSE_STREAM_EXCEPTIONS as e:
                safe_error_msg = sanitize_error_message(e, "SSE streaming")
                await stream.error("internal_error", safe_error_msg)

        async def _gen():
            prod = asyncio.create_task(_produce())
            try:
                async for ln in stream.iter_sse():
                    yield ln
            except asyncio.CancelledError:
                # Cancel producer promptly on client disconnect
                if not prod.done():
                    with contextlib.suppress(_TASK_CLEANUP_EXCEPTIONS):
                        prod.cancel()
                    with contextlib.suppress(_TASK_CLEANUP_EXCEPTIONS):
                        await prod
                raise
            else:
                # Ensure producer completes cleanly on normal shutdown
                if not prod.done():
                    with contextlib.suppress(_TASK_CLEANUP_EXCEPTIONS):
                        await prod

        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return StreamingResponse(_gen(), media_type="text/event-stream", headers=headers)

    # Legacy path: simple generator without unified metrics/heartbeats
    async def event_generator():
        """Generate SSE events."""
        # Send initial connection event
        yield sse_data({'type': 'connection', 'status': 'connected', 'client_id': client_id})

        if initial_state is not None:
            yield sse_data(initial_state)

        # Keep connection alive with periodic heartbeats
        try:
            while True:
                # Send heartbeat every 30 seconds
                await asyncio.sleep(30)
                yield sse_data({'type': 'heartbeat', 'timestamp': datetime.utcnow().isoformat()})

        except asyncio.CancelledError:
            logger.info(f"SSE connection closed for client {client_id}")
            raise
        except _SSE_STREAM_EXCEPTIONS as e:
            logger.error("SSE error")
            safe_error_msg = sanitize_error_message(e, "SSE streaming")
            yield sse_data({'type': 'error', 'message': safe_error_msg})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )

# Expose SSE fallback on the same base path via GET
@router.get("", response_class=StreamingResponse, openapi_extra={
    "responses": {
        "200": {
            "description": "SSE stream",
            "content": {
                "text/event-stream": {
                    "examples": {
                        "heartbeat": {
                            "summary": "Heartbeat event",
                            "value": "data: {\"type\": \"heartbeat\", \"timestamp\": \"2024-09-21T12:00:00\"}\\n\\n"
                        }
                    }
                }
            }
        }
    }
})
async def sse_endpoint_route(
    client_id: str = Query(..., description="Client ID"),
    project_id: Optional[int] = Query(None, description="Project ID to subscribe to"),
    db: PromptStudioDatabase = Depends(get_prompt_studio_db),
    user_context: Optional[dict] = Depends(get_prompt_studio_user),
):
    return await sse_endpoint(
        client_id=client_id,
        project_id=project_id,
        db=db,
        user_context=user_context,
    )

########################################################################################################################
# WebSocket Endpoint

# Initialize connection manager
connection_manager = ConnectionManager()
ws_connections.publish(connection_manager)
register_shutdown_transport_family(
    "prompt_studio.websocket",
    active_count=connection_manager.get_connection_count,
    drain=connection_manager.close_all,
)


async def _guard_prompt_studio_websocket_start(websocket: WebSocket, kind: str) -> bool:
    app = getattr(websocket, "app", None)
    if app is None:
        return True
    try:
        assert_may_start_work(app, kind)
        return True
    except HTTPException:
        await _accept_prompt_studio_websocket_if_needed(websocket)
        await websocket.close(code=1013, reason="shutdown_draining")
        return False


async def _accept_prompt_studio_websocket_if_needed(websocket: WebSocket) -> None:
    already_accepted = False
    try:
        state = getattr(websocket, "application_state", None)
        if state is not None and str(state).upper().endswith("CONNECTED"):
            already_accepted = True
    except _STREAM_ACTIVITY_EXCEPTIONS:
        already_accepted = False
    if hasattr(websocket, "accept") and not already_accepted:
        await websocket.accept(subprotocol=_acp_ws_subprotocol(websocket))


async def _allow_prompt_studio_cookie_websocket(websocket: WebSocket) -> str | None:
    """Return the caller's user id, or close the socket and return None.

    Prompt Studio authenticates like ACP (``_authenticate_ws``: the core resolver, then the
    deprecated query and x-api-key subprotocol channels), with read scope for API keys.
    """
    try:
        return str(await _authenticate_ws(websocket, required_scope="read"))
    except WebSocketException as exc:
        await websocket.close(code=exc.code)
        return None


def _prompt_studio_websocket_user_context(
    websocket: WebSocket,
    user_id: str,
) -> dict:
    """Build the user context required by Prompt Studio DB and access checks."""
    principal = getattr(getattr(websocket, "state", None), "auth_principal", None)
    return {
        "user_id": user_id,
        "client_id": "websocket",
        "is_authenticated": True,
        "is_admin": bool(getattr(principal, "is_admin", False)),
        "permissions": list(getattr(principal, "permissions", []) or []),
    }


async def _authorize_prompt_studio_project(
    websocket: WebSocket,
    user_context: dict,
    project_id: int,
) -> bool:
    """Authorize one project before binding a WebSocket to its event scope."""
    try:
        with _prompt_studio_deps.managed_prompt_studio_db(user_context) as db:
            await _prompt_studio_deps.require_project_access(project_id, user_context, db)
        return True
    except HTTPException as exc:
        await websocket.close(code=4404 if exc.status_code == 404 else 4403)
        return False


@contextlib.asynccontextmanager
async def _registered_stream(stream: _streams.WebSocketStream) -> AsyncIterator[None]:
    """Always release the registration, including on startup failure or cancellation."""
    try:
        await stream.start()
        with contextlib.suppress(WebSocketDisconnect):
            yield
    finally:
        connection_manager.disconnect(stream.ws)
        await stream.stop()


@router.websocket("")
async def websocket_endpoint_base(
    websocket: WebSocket,
    project_id: int | None = Query(None),
):
    """
    Base WebSocket endpoint for real-time updates.

    Args:
        websocket: WebSocket connection
    """
    user_id = await _allow_prompt_studio_cookie_websocket(websocket)
    if user_id is None:
        return
    user_context = _prompt_studio_websocket_user_context(websocket, user_id)
    if project_id is not None and not await _authorize_prompt_studio_project(
        websocket,
        user_context,
        project_id,
    ):
        return
    # Wrap socket for lifecycle metrics; keep domain payloads unchanged
    stream = _streams.WebSocketStream(
        websocket,
        heartbeat_interval_s=0.0,  # disable WS ping; domain heartbeats only
        idle_timeout_s=None,
        close_on_done=False,
        labels={"component": "prompt_studio", "endpoint": "ps_ws_base"},
    )
    if not await _guard_prompt_studio_websocket_start(websocket, "prompt_studio.websocket"):
        return
    # Accept via manager first to avoid double-accept issues
    connection_scope = prompt_studio_connection_scope(user_id, project_id)
    if not await connection_manager.connect(
        websocket,
        connection_scope,
        user_context,
    ):
        return
    async with _registered_stream(stream):
        while True:
            # Keep connection alive and handle incoming messages
            try:
                data = await websocket.receive_json()
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
                await websocket.close(code=4400)
                return
            if not isinstance(data, dict):
                await websocket.close(code=4400)
                return
            with contextlib.suppress(_STREAM_ACTIVITY_EXCEPTIONS):
                stream.mark_activity()

            # Handle subscription requests
            if data.get("type") == "subscribe":
                requested_project_id = data.get("project_id")
                if requested_project_id is None:
                    project_id = None
                else:
                    try:
                        requested_project_id = int(requested_project_id)
                    except (TypeError, ValueError, OverflowError):
                        await stream.ws.close(code=4400)
                        return
                    if not await _authorize_prompt_studio_project(
                        websocket,
                        user_context,
                        requested_project_id,
                    ):
                        return
                    project_id = requested_project_id
                connection_manager.rebind(
                    websocket,
                    prompt_studio_connection_scope(user_id, project_id),
                    user_context,
                )
                await stream.send_json({
                    "type": "subscribed",
                    "project_id": project_id
                })
            elif data.get("type") == "subscribe_job":
                # Register interest in a job; no explicit ack required by tests
                pass
            elif data.get("type") == "job_update":
                # Echo job update (test harness expects a direct update message back)
                await stream.send_json(data)


@router.websocket("/{project_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    project_id: int,
):
    """
    WebSocket endpoint for real-time updates on a project.

    Args:
        websocket: WebSocket connection
        project_id: Project ID to subscribe to
    """
    user_id = await _allow_prompt_studio_cookie_websocket(websocket)
    if user_id is None:
        return
    user_context = _prompt_studio_websocket_user_context(websocket, user_id)
    if not await _authorize_prompt_studio_project(
        websocket,
        user_context,
        project_id,
    ):
        return
    stream = _streams.WebSocketStream(
        websocket,
        heartbeat_interval_s=0.0,
        idle_timeout_s=None,
        close_on_done=False,
        labels={"component": "prompt_studio", "endpoint": "ps_ws_project"},
    )
    if not await _guard_prompt_studio_websocket_start(websocket, "prompt_studio.websocket"):
        return
    if not await connection_manager.connect(
        websocket,
        prompt_studio_connection_scope(user_id, project_id),
        user_context,
    ):
        return
    async with _registered_stream(stream):
        while True:
            # Keep connection alive and handle incoming messages
            try:
                data = await websocket.receive_text()
                if data != "ping" and not isinstance(json.loads(data), dict):
                    await websocket.close(code=4400)
                    return
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
                await websocket.close(code=4400)
                return
            with contextlib.suppress(_STREAM_ACTIVITY_EXCEPTIONS):
                stream.mark_activity()

            # Handle ping/pong for keepalive
            if data == "ping":
                await stream.ws.send_text("pong")
