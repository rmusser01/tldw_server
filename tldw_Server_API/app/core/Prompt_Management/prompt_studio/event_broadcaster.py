# event_broadcaster.py
# Event broadcasting system for Prompt Studio real-time updates

import asyncio
import contextlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import (
    DatabaseError,
    PromptStudioDatabase,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.monitoring import (
    prompt_studio_metrics,
)

########################################################################################################################
# Event Types

class EventType(str, Enum):
    """Types of events that can be broadcast."""

    # Job events
    JOB_CREATED = "job_created"
    JOB_STARTED = "job_started"
    JOB_PROGRESS = "job_progress"
    JOB_COMPLETED = "job_completed"
    JOB_FAILED = "job_failed"
    JOB_CANCELLED = "job_cancelled"
    JOB_RETRYING = "job_retrying"

    # Evaluation events
    EVALUATION_STARTED = "evaluation_started"
    EVALUATION_PROGRESS = "evaluation_progress"
    EVALUATION_COMPLETED = "evaluation_completed"

    # Optimization events
    OPTIMIZATION_STARTED = "optimization_started"
    OPTIMIZATION_ITERATION = "optimization_iteration"
    OPTIMIZATION_COMPLETED = "optimization_completed"

    # Test case events
    TEST_CASE_CREATED = "test_case_created"
    TEST_CASE_UPDATED = "test_case_updated"
    TEST_CASE_DELETED = "test_case_deleted"
    TEST_CASES_GENERATED = "test_cases_generated"

    # Project events
    PROJECT_UPDATED = "project_updated"
    PROJECT_DELETED = "project_deleted"

    # System events
    SYSTEM_MESSAGE = "system_message"
    SYSTEM_WARNING = "system_warning"
    SYSTEM_ERROR = "system_error"

########################################################################################################################
# Event Broadcaster


def prompt_studio_connection_scope(
    user_id: str,
    project_id: Optional[int] = None,
    *,
    client_id: Optional[str] = None,
) -> str:
    """Build a collision-free connection scope for one Prompt Studio user."""
    owner = str(user_id).strip()
    if not owner:
        raise ValueError("Prompt Studio connection scope requires a user ID")
    if client_id is not None:
        channel = ["client", str(client_id)]
    elif project_id is not None:
        channel = ["project", int(project_id)]
    else:
        channel = ["global"]
    return json.dumps(["prompt-studio", owner, *channel], separators=(",", ":"))

class EventBroadcaster:
    """Broadcasts events to connected WebSocket clients."""

    def __init__(self, connection_manager, db: PromptStudioDatabase):
        """
        Initialize EventBroadcaster.

        Args:
            connection_manager: WebSocket connection manager
            db: Database instance
        """
        self.connection_manager = connection_manager
        self.db = db
        self.client_id = db.client_id
        owner = getattr(db, "tenant_user_id", None) or getattr(db, "user_id", None)
        self.user_id = str(owner or "").strip() or None

        # Track subscriptions
        self.subscriptions: dict[str, set[str]] = {}

        # Event queue for async processing
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self._processing = False
        self._process_task = None

    ####################################################################################################################
    # Broadcasting Methods

    async def broadcast_event(self, event_type: EventType, data: dict[str, Any],
                             client_ids: Optional[list[str]] = None,
                             project_id: Optional[int] = None):
        """Send to the owner's authorized scopes, respecting explicit recipient lists."""
        if self.user_id is None:
            return
        # A null client ID would select the owner's general scope.
        if client_ids is not None and (
            not isinstance(client_ids, list)
            or not client_ids
            or any(not isinstance(cid, str) or not cid.strip() for cid in client_ids)
        ):
            return

        if project_id is None:
            project_id = self._resolve_project_id(data)
        if project_id is None:
            # Only system notices can be independent of a project. They still
            # stay within the owner unless the transport is explicitly used.
            if event_type not in (EventType.SYSTEM_MESSAGE, EventType.SYSTEM_WARNING, EventType.SYSTEM_ERROR):
                return
        else:
            # The owner's general socket did not authorize an individual project
            # at connection time. Verify ownership before including that socket.
            try:
                project_id = int(str(project_id))
                if event_type == EventType.PROJECT_DELETED:
                    project = self.db.get_project(project_id, include_deleted=True)
                else:
                    project = self.db.get_project(project_id)
            except (DatabaseError, OverflowError, TypeError, ValueError):
                logger.warning("Prompt Studio event project could not be verified")
                return
            if not project or project.get("user_id") != self.user_id:
                return

        message = json.dumps({
            "type": event_type.value,
            "data": data,
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "project_id": project_id,
        })
        if client_ids is not None:
            scopes = [prompt_studio_connection_scope(self.user_id, client_id=cid) for cid in client_ids]
        else:
            scopes = [prompt_studio_connection_scope(self.user_id)]
            if project_id is not None:
                scopes.append(prompt_studio_connection_scope(self.user_id, project_id))
        for scope in scopes:
            await self.connection_manager.broadcast_to_client(scope, message)

        # Optional metrics per WS message
        with contextlib.suppress(Exception):
            prompt_studio_metrics.record_websocket_message(event_type.value)

    # Backward-compat: some tests patch EventBroadcaster.broadcast; provide a thin wrapper
    async def broadcast(self, *args, **kwargs):  # noqa: D401 - compatibility wrapper
        """Compatibility wrapper that delegates to broadcast_event when possible."""
        if "event_type" in kwargs and "data" in kwargs:
            message = kwargs
            event_type = kwargs["event_type"]
        elif args and isinstance(args[0], dict):
            message = args[0]
            event_type = message.get("type")
        else:
            return
        try:
            await self.broadcast_event(
                EventType(event_type),
                message.get("data", {}),
                message.get("client_ids"),
                message.get("project_id"),
            )
        except (TypeError, ValueError):
            logger.debug("Invalid Prompt Studio compatibility event")

    async def broadcast_job_event(self, job_id: int, event_type: EventType,
                                 additional_data: Optional[dict] = None):
        """
        Broadcast a job-related event.

        Args:
            job_id: Job ID
            event_type: Event type
            additional_data: Additional event data
        """
        # Get job details from core Jobs via adapter
        from .jobs_adapter import PromptStudioJobsAdapter

        if self.user_id is None:
            return
        adapter = PromptStudioJobsAdapter()
        job = adapter.get_job(
            str(job_id),
            db=self.db,
            user_id=self.user_id,
        )

        if not job:
            logger.warning(f"Job {job_id} not found for event broadcast")
            return

        # Prepare event data
        data = {
            "job_id": job_id,
            "job_type": job["job_type"],
            "entity_id": job["entity_id"],
            "status": job["status"],
            "progress": job.get("progress", 0)
        }

        if additional_data:
            data.update(additional_data)

        # Get project ID from entity
        project_id = self._resolve_project_id({
            "project_id": job.get("project_id"),
            f"{job['job_type']}_id": job["entity_id"],
        })
        if project_id is None:
            return

        # Broadcast event
        await self.broadcast_event(
            event_type=event_type,
            data=data,
            project_id=project_id
        )

    async def broadcast_progress(self, job_id: int, progress: float,
                                message: Optional[str] = None):
        """
        Broadcast job progress update.

        Args:
            job_id: Job ID
            progress: Progress percentage (0-100)
            message: Optional progress message
        """
        data = {
            "progress": progress,
            "message": message
        }

        await self.broadcast_job_event(
            job_id=job_id,
            event_type=EventType.JOB_PROGRESS,
            additional_data=data
        )

    async def broadcast_evaluation_progress(self, evaluation_id: int,
                                          tests_completed: int, total_tests: int,
                                          current_test: Optional[str] = None):
        """
        Broadcast evaluation progress.

        Args:
            evaluation_id: Evaluation ID
            tests_completed: Number of tests completed
            total_tests: Total number of tests
            current_test: Currently running test name
        """
        progress = (tests_completed / total_tests * 100) if total_tests > 0 else 0

        data = {
            "evaluation_id": evaluation_id,
            "tests_completed": tests_completed,
            "total_tests": total_tests,
            "progress": progress,
            "current_test": current_test
        }

        await self.broadcast_event(
            event_type=EventType.EVALUATION_PROGRESS,
            data=data
        )

    async def broadcast_optimization_iteration(self, optimization_id: int,
                                              iteration: int, max_iterations: int,
                                              current_metric: float,
                                              best_metric: float,
                                              extra_data: Optional[dict[str, Any]] = None):
        """
        Broadcast optimization iteration update.

        Args:
            optimization_id: Optimization ID
            iteration: Current iteration number
            max_iterations: Maximum iterations
            current_metric: Current iteration metric
            best_metric: Best metric so far
            extra_data: Additional payload fields to include
        """
        data = {
            "optimization_id": optimization_id,
            "iteration": iteration,
            "max_iterations": max_iterations,
            "current_metric": current_metric,
            "best_metric": best_metric,
            "progress": (iteration / max_iterations * 100) if max_iterations > 0 else 0
        }
        if extra_data:
            data.update(extra_data)

        await self.broadcast_event(
            event_type=EventType.OPTIMIZATION_ITERATION,
            data=data
        )

    ####################################################################################################################
    # Subscription Management

    def subscribe(self, client_id: str, entity_type: str, entity_id: int):
        """
        Subscribe a client to entity updates.

        Args:
            client_id: Client ID
            entity_type: Type of entity (job, evaluation, etc.)
            entity_id: Entity ID
        """
        key = f"{entity_type}:{entity_id}"

        if key not in self.subscriptions:
            self.subscriptions[key] = set()

        self.subscriptions[key].add(client_id)
        logger.debug(f"Client {client_id} subscribed to {key}")

    def unsubscribe(self, client_id: str, entity_type: str, entity_id: int):
        """
        Unsubscribe a client from entity updates.

        Args:
            client_id: Client ID
            entity_type: Type of entity
            entity_id: Entity ID
        """
        key = f"{entity_type}:{entity_id}"

        if key in self.subscriptions:
            self.subscriptions[key].discard(client_id)

            # Clean up empty subscriptions
            if not self.subscriptions[key]:
                del self.subscriptions[key]

        logger.debug(f"Client {client_id} unsubscribed from {key}")

    def get_subscribers(self, entity_type: str, entity_id: int) -> set[str]:
        """
        Get subscribers for an entity.

        Args:
            entity_type: Type of entity
            entity_id: Entity ID

        Returns:
            Set of client IDs
        """
        key = f"{entity_type}:{entity_id}"
        return self.subscriptions.get(key, set())

    ####################################################################################################################
    # Event Processing

    async def start_processing(self):
        """Start processing events from the queue."""
        if self._processing:
            logger.warning("Event processing already running")
            return

        self._processing = True
        self._process_task = asyncio.create_task(self._process_events())
        logger.info("Started event processor")

    async def stop_processing(self):
        """Stop processing events."""
        self._processing = False

        if self._process_task:
            self._process_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._process_task

        logger.info("Stopped event processor")

    async def _process_events(self):
        """Process events from the queue."""
        while self._processing:
            try:
                # Get event from queue with timeout
                event = await asyncio.wait_for(
                    self.event_queue.get(),
                    timeout=1.0
                )

                # Process event
                await self._handle_queued_event(event)

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Error processing event: {e}")

    async def _handle_queued_event(self, event: dict[str, Any]):
        """
        Handle a queued event.

        Args:
            event: Event data
        """
        event_type = event.get("type")
        data = event.get("data")
        client_ids = event.get("client_ids")
        project_id = event.get("project_id")

        await self.broadcast_event(
            event_type=EventType(event_type),
            data=data,
            client_ids=client_ids,
            project_id=project_id
        )

    async def queue_event(self, event_type: EventType, data: dict[str, Any],
                         client_ids: Optional[list[str]] = None,
                         project_id: Optional[int] = None):
        """
        Queue an event for async processing.

        Args:
            event_type: Type of event
            data: Event data
            client_ids: Target client IDs
            project_id: Associated project ID
        """
        event = {
            "type": event_type.value,
            "data": data,
            "client_ids": client_ids,
            "project_id": project_id
        }

        await self.event_queue.put(event)

    ####################################################################################################################
    # Helper Methods

    def _resolve_project_id(self, data: dict[str, Any]) -> Optional[int]:
        """Resolve the owning project for event payloads that only carry an entity ID."""
        raw_project_id = data.get("project_id")
        if raw_project_id is not None:
            try:
                return int(str(raw_project_id))
            except (TypeError, ValueError):
                return None

        lookups = (
            ("evaluation_id", "get_evaluation"),
            ("optimization_id", "get_optimization"),
        )
        for id_key, getter_name in lookups:
            entity_id = data.get(id_key)
            getter = getattr(self.db, getter_name, None)
            if entity_id is None or not callable(getter):
                continue
            try:
                entity = getter(int(str(entity_id)))
                if entity and entity.get("project_id") is not None:
                    return int(entity["project_id"])
            except (DatabaseError, KeyError, OverflowError, TypeError, ValueError):
                logger.warning(
                    "Prompt Studio event project lookup failed for {}",
                    id_key,
                )
        return None

########################################################################################################################
# Event Hooks for Integration

class EventHooks:
    """Hooks for integrating event broadcasting into operations."""

    def __init__(self, broadcaster: EventBroadcaster):
        """
        Initialize EventHooks.

        Args:
            broadcaster: EventBroadcaster instance
        """
        self.broadcaster = broadcaster

    async def on_job_created(self, job_id: int):
        """Hook for job creation."""
        await self.broadcaster.broadcast_job_event(
            job_id=job_id,
            event_type=EventType.JOB_CREATED
        )

    async def on_job_started(self, job_id: int):
        """Hook for job start."""
        await self.broadcaster.broadcast_job_event(
            job_id=job_id,
            event_type=EventType.JOB_STARTED
        )

    async def on_job_completed(self, job_id: int, result: dict[str, Any]):
        """Hook for job completion."""
        await self.broadcaster.broadcast_job_event(
            job_id=job_id,
            event_type=EventType.JOB_COMPLETED,
            additional_data={"result": result}
        )

    async def on_job_failed(self, job_id: int, error: str):
        """Hook for job failure."""
        await self.broadcaster.broadcast_job_event(
            job_id=job_id,
            event_type=EventType.JOB_FAILED,
            additional_data={"error": error}
        )

    async def on_test_cases_generated(self, project_id: int, count: int):
        """Hook for test case generation."""
        await self.broadcaster.broadcast_event(
            event_type=EventType.TEST_CASES_GENERATED,
            data={"count": count},
            project_id=project_id
        )
