"""Conversation PATCH commits its Sync update with the edit, including keyword replacements."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import SyncOutboxRequestDrainer
from tldw_Server_API.app.core.Sync.v2.server_origin import capture_server_origin_mutation
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Sync import test_sync_v2_native_history_capture as native
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack
from tldw_Server_API.tests.Sync.test_sync_v2_completion_outbox_end_to_end import (
    DEVICE,
    _Device,
    _later_drain,
)
from tldw_Server_API.tests.Sync.test_sync_v2_completion_outbox_end_to_end import device as device
from tldw_Server_API.tests.Sync.test_sync_v2_completion_outbox_end_to_end import owner_db as owner_db
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import OWNER, wait_for_inline_drain
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import sync_profile as sync_profile

pytestmark = pytest.mark.integration
OwnerDB = tuple[CharactersRAGDB, CharactersRAGDB]


@pytest.fixture
def service(tmp_path: Path, owner_db: OwnerDB, sync_profile: SimpleNamespace) -> SyncV2Service:
    """Use real keyword projections on a second handle to the owner's database."""
    _, _, service = build_ready_notes_sync_stack(tmp_path, user_id=OWNER, notes_db=owner_db[1])
    service.register_device(user_id=OWNER, display_name="Laptop", client_type="chatbook", device_id=DEVICE)
    sync_profile.service = service
    return service


@pytest.fixture
def client(owner_db: OwnerDB) -> Iterator[TestClient]:
    """Mount just the chat routes, with the authenticated owner and isolated product database."""
    app = FastAPI()
    app.include_router(chat.router, prefix="/api/v1/chat")
    app.include_router(chat.conversations_alias_router, prefix="/api/v1/chats")
    app.dependency_overrides[chat.get_chacha_db_for_user] = lambda: owner_db[0]
    app.dependency_overrides[chat.get_request_user] = lambda: SimpleNamespace(id=int(OWNER))
    with TestClient(app) as client:
        yield client


@pytest.fixture
def published(service: SyncV2Service, device: CharactersRAGDB) -> tuple[str, _Device]:
    """Start both sides at the same applied revision, without relying on the update path."""
    cid = str(uuid4())
    capture_server_origin_mutation(
        service,
        user_id=OWNER,
        domain="chat.conversation",
        operation="upsert",
        object_id=cid,
        payload={"title": "Original", "client_id": OWNER, "scope_type": "global", "state": "in-progress"},
        source="test-prerequisite",
    )
    replica = _Device(service, device)
    assert [(item.object_id, item.object_revision) for item in replica.pull()] == [(cid, 1)]
    return cid, replica


@pytest.mark.parametrize("route, extra", [("chat", {}), ("chats", {"keywords": ["review"]})])
def test_patch_reaches_second_device(
    client: TestClient,
    owner_db: OwnerDB,
    published: tuple[str, _Device],
    route: str,
    extra: dict[str, Any],
) -> None:
    cid, replica = published
    response = client.patch(f"/api/v1/{route}/conversations/{cid}", json={"version": 1, "state": "resolved", **extra})
    assert response.status_code == 200, response.text
    assert response.json()["keywords"] == extra.get("keywords", [])
    wait_for_inline_drain()
    assert owner_db[0].sync_outbox.list_pending(OWNER, 10) == []
    assert [(item.domain, item.operation, item.object_id, item.object_revision) for item in replica.pull()] == [
        ("chat.conversation", "upsert", cid, 2)
    ]
    assert replica.database.get_conversation_by_id(cid)["state"] == "resolved"


def test_blocked_dataset_defers_only_publication(
    client: TestClient,
    owner_db: OwnerDB,
    published: tuple[str, _Device],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cid, replica = published
    service = replica.service
    monkeypatch.setattr(native, "USER", OWNER)
    native._block_dataset(service)
    response = client.patch(f"/api/v1/chat/conversations/{cid}", json={"version": 1, "state": "resolved"})
    assert response.status_code == 200, response.text
    wait_for_inline_drain()
    db = owner_db[0]
    assert db.get_conversation_by_id(cid)["state"] == "resolved"
    assert [
        (row["kind"], row["domain"], row["object_id"], row["last_error_code"])
        for row in db.sync_outbox.list_pending(OWNER, 10)
    ] == [("update", "chat.conversation", cid, "sync_projection_predecessor_unresolved")]
    assert replica.pull() == []
    service.resolve_conflict(
        user_id=OWNER,
        conflict_id="conflict-unresolved",
        dataset_id=service.profile(user_id=OWNER).active_dataset_id,
        action="skip",
    )
    assert _later_drain(db, service).published == 1
    assert [(item.object_id, item.object_revision) for item in replica.pull()] == [(cid, 2)]
    assert replica.database.get_conversation_by_id(cid)["state"] == "resolved"


@pytest.mark.parametrize("workspace", [True, False], ids=["workspace", "no-profile"])
def test_local_patch_neither_enqueues_nor_drains(
    client: TestClient,
    owner_db: OwnerDB,
    service: SyncV2Service,
    sync_profile: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    workspace: bool,
) -> None:
    db = owner_db[0]
    scope = {}
    if workspace:
        db.workspace_store.upsert_workspace("private", "Private")
        scope = {"scope_type": "workspace", "workspace_id": "private"}
    else:
        sync_profile.service = None
    cid = db.add_conversation({"title": "Local", "client_id": OWNER, **scope})
    start = Mock()
    monkeypatch.setattr(SyncOutboxRequestDrainer, "start", start)
    response = client.patch(
        f"/api/v1/chat/conversations/{cid}",
        params=scope,
        json={"version": 1, "state": "resolved"},
    )
    assert response.status_code == 200, response.text
    assert db.get_conversation_by_id(cid)["state"] == "resolved"
    assert db.sync_outbox.list_pending(OWNER, 10) == []
    start.assert_not_called()
    if workspace:
        assert sync_profile.lookups == []


@pytest.mark.parametrize("extra", [{}, {"keywords": ["review"]}], ids=["plain", "keywords"])
def test_enqueue_failure_rolls_back_edit(
    client: TestClient,
    owner_db: OwnerDB,
    published: tuple[str, _Device],
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
) -> None:
    cid, replica = published
    db = owner_db[0]
    before = db.get_conversation_by_id(cid)
    enqueue = db.sync_outbox.enqueue

    def fail_after_enqueue(*args: Any, **kwargs: Any) -> None:
        enqueue(*args, **kwargs)
        raise CharactersRAGDBError("Outbox write failed")

    monkeypatch.setattr(db.sync_outbox, "enqueue", fail_after_enqueue)
    start = Mock()
    monkeypatch.setattr(SyncOutboxRequestDrainer, "start", start)
    response = client.patch(f"/api/v1/chat/conversations/{cid}", json={"version": 1, "state": "resolved", **extra})
    assert response.status_code == 500, response.text
    assert db.get_conversation_by_id(cid) == before
    assert db.get_keywords_for_conversation(cid) == []
    assert db.sync_outbox.list_pending(OWNER, 10) == []
    start.assert_not_called()
    assert replica.pull() == []
