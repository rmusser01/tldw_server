from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.event_broadcaster import (
    EventBroadcaster,
    EventType,
    prompt_studio_connection_scope,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def test_empty_audiences_remain_empty_in_queued_and_legacy_events():
    manager = AsyncMock()
    events = EventBroadcaster(manager, SimpleNamespace(client_id="app", user_id="11"))
    await events.queue_event(EventType.PROJECT_UPDATED, {}, client_ids=[], project_id=1)
    await events._handle_queued_event(events.event_queue.get_nowait())
    await events.broadcast({"type": "project_updated", "data": {}, "client_ids": [], "project_id": 1})
    manager.broadcast_to_client.assert_not_awaited()
    manager.broadcast_to_all.assert_not_awaited()


async def test_unresolved_private_events_do_not_use_the_general_stream():
    manager = AsyncMock()
    events = EventBroadcaster(manager, SimpleNamespace(client_id="app", user_id="11"))
    await events.broadcast_evaluation_progress(7, 1, 2)
    await events.broadcast_event(EventType.JOB_PROGRESS, {"project_id": "invalid"})
    await events.broadcast_event(EventType.JOB_PROGRESS, {"job_id": 4})
    manager.broadcast_to_client.assert_not_awaited()
    manager.broadcast_to_all.assert_not_awaited()


@pytest.mark.parametrize("project_id", [1, None])
async def test_job_event_uses_database_owner_and_project(monkeypatch, project_id):
    manager = AsyncMock()
    db = SimpleNamespace(client_id="worker", user_id="11", get_project=Mock(return_value={"user_id": "11"}))
    db.get_optimization = Mock(return_value={"project_id": 1})
    events = EventBroadcaster(manager, db)
    job = {"job_type": "optimization", "entity_id": 5, "status": "running", "project_id": project_id}
    adapter = Mock()
    adapter.get_job.return_value = job
    monkeypatch.setattr(jobs_adapter, "PromptStudioJobsAdapter", lambda: adapter)
    await events.broadcast_progress(8, 0.3)
    adapter.get_job.assert_called_once_with("8", db=db, user_id="11")
    assert [call.args[0] for call in manager.broadcast_to_client.await_args_list] == [
        prompt_studio_connection_scope("11"),
        prompt_studio_connection_scope("11", 1),
    ]


async def test_explicit_client_and_system_messages_stay_owner_scoped():
    manager = AsyncMock()
    events = EventBroadcaster(manager, SimpleNamespace(client_id="app", user_id="11"))
    await events.broadcast({"type": "system_warning", "data": {}, "client_ids": ["selected"]})
    await events.broadcast_event(EventType.SYSTEM_MESSAGE, {"message": "ready"})
    assert [call.args[0] for call in manager.broadcast_to_client.await_args_list] == [
        prompt_studio_connection_scope("11", client_id="selected"),
        prompt_studio_connection_scope("11"),
    ]
    manager.broadcast_to_all.assert_not_awaited()


async def test_missing_owner_does_not_fall_back_to_client_or_payload():
    manager = AsyncMock()
    events = EventBroadcaster(manager, SimpleNamespace(client_id="11"))
    await events.broadcast_event(EventType.PROJECT_UPDATED, {"user_id": "11"}, project_id=1)
    manager.broadcast_to_client.assert_not_awaited()
    manager.broadcast_to_all.assert_not_awaited()


async def test_invalid_recipient_cannot_select_general_scope():
    manager = AsyncMock()
    events = EventBroadcaster(manager, SimpleNamespace(client_id="app", user_id="11"))
    await events.broadcast({"type": "system_message", "client_ids": [None], "data": {}})
    await events.broadcast({"type": "unknown", "data": {}})
    manager.broadcast_to_client.assert_not_awaited()


async def test_deleted_project_requires_an_owned_tombstone():
    manager = AsyncMock()
    db = SimpleNamespace(client_id="app", user_id="11", get_project=Mock(return_value={"user_id": "11"}))
    events = EventBroadcaster(manager, db)
    await events.broadcast_event(EventType.PROJECT_DELETED, {}, project_id=1)
    db.get_project.assert_called_once_with(1, include_deleted=True)
    assert manager.broadcast_to_client.await_count == 2
