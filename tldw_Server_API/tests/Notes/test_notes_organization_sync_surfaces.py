"""Regression coverage for non-Notes API organization mutation surfaces."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.api.v1.endpoints import notes_tasks as notes_tasks_endpoint
from tldw_Server_API.app.api.v1.utils.notes_sync_errors import notes_sync_http_error
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Chat.conversation_enrichment import auto_tag_conversation
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.openwebui_folders import mirror_openwebui_folder_for_conversation
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule
from tldw_Server_API.app.core.Notes.Notes_Library import NotesInteropService
from tldw_Server_API.app.core.Notes.organization_capture import capture_note_upsert, capture_plan
from tldw_Server_API.app.core.Notes.studio_service import NotesStudioService
from tldw_Server_API.app.core.Notes_Tasks.models import TaskActor
from tldw_Server_API.app.core.Notes_Tasks.service import NotesTaskService
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import (
    NotesOrganizationCoordinator,
    NotesOrganizationDomainsIncompleteError,
    NotesOrganizationNotReadyError,
    NotesOrganizationPreflightError,
    NotesOrganizationVersionConflictError,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import capture_server_origin_mutation
from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
    SyncServerOriginBatchAppendError,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.WebClipper.schemas import WebClipperSaveRequest
from tldw_Server_API.app.core.WebClipper.service import WebClipperService
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

pytestmark = pytest.mark.unit


def _patch_active_service(monkeypatch: pytest.MonkeyPatch, service) -> None:
    from tldw_Server_API.app.core.Sync.v2 import server_origin

    monkeypatch.setattr(
        server_origin,
        "get_active_server_origin_sync_service_for_user",
        lambda _user_id, **_: service,
    )


def _domains(sync_store) -> list[str]:
    dataset_id = sync_store.list_datasets_for_user("user-1")[0].dataset_id
    return [
        envelope.domain
        for envelope in sync_store.list_envelopes_after(dataset_id, 0, limit=100)
        if envelope.domain.startswith("notes.") and envelope.routing_metadata.get("source") != "test-prerequisite"
    ]


def _conversation(db, service, *, title: str = "Conversation") -> str:
    conversation_id = str(uuid4())
    capture_server_origin_mutation(
        service,
        user_id="user-1",
        domain="chat.conversation",
        operation="upsert",
        object_id=conversation_id,
        payload={"title": title, "client_id": "user-1", "scope_type": "global"},
        source="test-prerequisite",
    )
    assert db.get_conversation_by_id(conversation_id) is not None
    return conversation_id


def _make_notes_sync_not_ready(service, monkeypatch, state: str) -> None:
    dataset = service.store.list_datasets_for_user("user-1")[0]
    if state == "partial":
        not_ready = replace(
            dataset,
            domains=[domain for domain in dataset.domains if domain != "notes.folder_link"],
        )
    else:
        metadata = dict(dataset.metadata)
        organization = dict(metadata["notes_organization_v1"])
        organization["state"] = state
        organization["error_code"] = "safe_repair_code" if state == "failed" else None
        metadata["notes_organization_v1"] = organization
        not_ready = replace(dataset, metadata=metadata)
    monkeypatch.setattr(service.store, "list_datasets_for_user", lambda _user_id: [not_ready])


def test_conversation_keyword_replace_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service)

    chat_endpoint._replace_conversation_keywords(
        db,
        conversation_id,
        ["alpha", "beta"],
        owner_user_id="user-1",
    )

    assert _domains(sync_store) == [
        "notes.keyword",
        "notes.keyword",
        "notes.keyword_link",
        "notes.keyword_link",
    ]
    assert sorted(row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)) == [
        "alpha",
        "beta",
    ]


def test_conversation_keyword_replace_exact_retry_is_stable(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service)

    chat_endpoint._replace_conversation_keywords(db, conversation_id, ["alpha"], owner_user_id="user-1")
    first = _domains(sync_store)
    chat_endpoint._replace_conversation_keywords(db, conversation_id, ["alpha"], owner_user_id="user-1")

    assert _domains(sync_store) == first == ["notes.keyword", "notes.keyword_link"]


@pytest.mark.parametrize(
    ("state", "error_type"),
    [
        ("partial", NotesOrganizationDomainsIncompleteError),
        ("initializing", NotesOrganizationNotReadyError),
        ("failed", NotesOrganizationNotReadyError),
    ],
)
def test_conversation_keyword_replace_active_not_ready_fails_closed(
    tmp_path,
    monkeypatch,
    state,
    error_type,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service)
    _make_notes_sync_not_ready(service, monkeypatch, state)

    with pytest.raises(error_type):
        chat_endpoint._replace_conversation_keywords(
            db,
            conversation_id,
            ["must-not-write"],
            owner_user_id="user-1",
        )

    assert db.get_keyword_by_text("must-not-write") is None
    assert _domains(sync_store) == []


def test_conversation_keyword_replace_inactive_keeps_legacy_path(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, None)
    conversation_id = _conversation(db, service)

    chat_endpoint._replace_conversation_keywords(db, conversation_id, ["legacy"], owner_user_id="user-1")

    assert [row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)] == ["legacy"]
    assert _domains(sync_store) == []


@pytest.mark.parametrize(
    ("state", "error_code"),
    [
        ("partial", "notes_organization_sync_domains_incomplete"),
        ("initializing", "notes_organization_sync_not_ready"),
        ("failed", "notes_organization_sync_not_ready"),
    ],
)
def test_conversation_patch_preflights_sync_before_product_update(
    tmp_path,
    monkeypatch,
    state,
    error_code,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service)
    before = db.get_conversation_by_id(conversation_id)
    _make_notes_sync_not_ready(service, monkeypatch, state)
    app = FastAPI()
    app.include_router(chat_endpoint.router, prefix="/api/v1/chat")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")

    response = TestClient(app).patch(
        f"/api/v1/chat/conversations/{conversation_id}",
        json={"version": int(before["version"]), "state": "backlog", "keywords": ["blocked"]},
    )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["error_code"] == error_code
    after = db.get_conversation_by_id(conversation_id)
    assert after["state"] == before["state"]
    assert after["version"] == before["version"]
    assert db.get_keyword_by_text("blocked") is None
    assert _domains(sync_store) == []


@pytest.mark.parametrize("state", ["partial", "initializing", "failed"])
def test_auto_tag_preflights_sync_before_conversation_update(
    tmp_path,
    monkeypatch,
    state,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Billing")
    for content in ("invoice payment", "invoice charge", "payment receipt"):
        db.add_message({"conversation_id": conversation_id, "sender": "user", "content": content})
    before = db.get_conversation_by_id(conversation_id)
    _make_notes_sync_not_ready(service, monkeypatch, state)

    with pytest.raises((NotesOrganizationDomainsIncompleteError, NotesOrganizationNotReadyError)):
        auto_tag_conversation(
            db,
            conversation_id,
            owner_user_id="user-1",
            trigger_clustering=False,
        )

    after = db.get_conversation_by_id(conversation_id)
    assert after["topic_label"] == before["topic_label"]
    assert after["version"] == before["version"]
    assert db.get_keywords_for_conversation(conversation_id) == []
    assert _domains(sync_store) == []


def test_conversation_patch_maps_sync_append_failure_to_503(tmp_path, monkeypatch) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service)
    before = db.get_conversation_by_id(conversation_id)

    def fail_append(_envelopes):
        raise SyncServerOriginBatchAppendError("injected")

    monkeypatch.setattr(service.store, "insert_envelopes_atomic", fail_append)
    app = FastAPI()
    app.include_router(chat_endpoint.router, prefix="/api/v1/chat")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")

    response = TestClient(app).patch(
        f"/api/v1/chat/conversations/{conversation_id}",
        json={"version": int(before["version"]), "keywords": ["blocked"]},
    )

    assert response.status_code == 503, response.text
    assert response.json()["detail"]["error_code"] == "sync_server_origin_batch_append_failed"


@pytest.mark.parametrize("make_flashcard", [False, True])
def test_knowledge_save_captures_note_and_tags_before_product_projection(tmp_path, monkeypatch, make_flashcard) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Knowledge")
    app = FastAPI()
    app.include_router(chat_endpoint.router, prefix="/api/v1/chat")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")
    client = TestClient(app)
    monkeypatch.setenv("CHAT_CONNECTORS_V2_ENABLED", "true")

    response = client.post(
        "/api/v1/chat/knowledge/save",
        json={
            "conversation_id": conversation_id,
            "snippet": "Captured evidence",
            "tags": ["alpha", "beta"],
            "make_flashcard": make_flashcard,
            "flashcard_front": "What was captured?",
            "flashcard_back": "Captured evidence",
            "export_to": "notion",
        },
    )

    assert response.status_code == 201, response.text
    assert _domains(sync_store) == [
        "notes.note",
        "notes.keyword",
        "notes.keyword",
        "notes.keyword_link",
        "notes.keyword_link",
    ]
    result = response.json()
    assert (result["export_status"], result["export_job_id"]) == ("unavailable", None)
    note_id = result["note_id"]
    assert db.get_note_by_id(note_id)["conversation_id"] == conversation_id
    assert sorted(row["keyword"] for row in db.get_keywords_for_note(note_id)) == ["alpha", "beta"]
    if make_flashcard:
        card = db.flashcard_store.get_flashcard(result["flashcard_id"])
        assert card["source_ref_id"] == note_id
        assert card["conversation_id"] == conversation_id
    else:
        assert result["flashcard_id"] is None


def test_web_clipper_save_captures_note_keywords_and_folder(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    folder = capture_plan(
        coordinator,
        coordinator.plan_folder_path("Clips", idempotency_key="clips-folder"),
        source="test-prerequisite",
        key="clips-folder",
    )
    assert isinstance(folder, dict)
    clipper = WebClipperService(db=db, user_id="user-1")
    clip_id = str(uuid4())
    request = WebClipperSaveRequest(
        clip_id=clip_id,
        clip_type="article",
        source_url="https://example.com/story",
        source_title="Example Story",
        destination_mode="note",
        note=WebClipperSaveRequest.NotePayload(
            title="Example Story",
            keywords=["alpha"],
            folder_id=int(folder["id"]),
        ),
        content=WebClipperSaveRequest.ContentPayload(visible_body="Body", full_extract="Body"),
    )

    result = clipper.save_clip(request)

    assert result.status == "saved"
    assert _domains(sync_store) == [
        "notes.note",
        "notes.keyword",
        "notes.keyword_link",
        "notes.folder_link",
    ]
    assert [row["path"] for row in db.get_note_folders_for_note(result.note.id)] == ["Clips"]


@pytest.mark.asyncio
async def test_mcp_note_create_and_tag_set_use_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={"roles": []}, user_id="user-1")

    created = await module.execute_tool(
        "notes.create",
        {"title": "MCP note", "content": "Body", "tags": ["alpha"]},
        context=context,
    )
    await module.execute_tool(
        "notes.tags.set",
        {"note_id": created["note_id"], "tags": ["beta"]},
        context=context,
    )

    assert _domains(sync_store) == [
        "notes.note",
        "notes.keyword",
        "notes.keyword_link",
        "notes.keyword",
        "notes.keyword_link",
        "notes.keyword_link",
    ]
    assert [row["keyword"] for row in db.get_keywords_for_note(created["note_id"])] == ["beta"]


@pytest.mark.asyncio
async def test_mcp_note_create_retry_with_case_variant_tags_is_stable(tmp_path, monkeypatch) -> None:
    """Tags keep display casing, but the create key uses their identities (TASK-13950.5)."""
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={"roles": []}, user_id="user-1")
    request = {"title": "MCP retry", "content": "Body"}

    first = await module.execute_tool("notes.create", {**request, "tags": ["Alpha", "Straße"]}, context=context)
    retry = await module.execute_tool("notes.create", {**request, "tags": ["STRASSE", "alpha"]}, context=context)

    assert retry["note_id"] == first["note_id"]
    assert [row["id"] for row in db.search_notes(search_term="MCP retry")] == [first["note_id"]]
    assert sorted(row["keyword"] for row in db.get_keywords_for_note(first["note_id"])) == ["Alpha", "Straße"]


@pytest.mark.asyncio
async def test_mcp_note_write_without_authenticated_owner_fails_closed(tmp_path, monkeypatch) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    context = SimpleNamespace(metadata={"roles": []}, user_id=None)

    with pytest.raises(SyncStoreError, match="authenticated owner"):
        await module.execute_tool(
            "notes.create",
            {"title": "Blocked", "content": "Body", "tags": ["alpha"]},
            context=context,
        )

    assert db.search_notes(search_term="Blocked") == []


def test_auto_tag_background_worker_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Billing")
    for content in ("invoice payment", "invoice charge", "payment receipt"):
        db.add_message({"conversation_id": conversation_id, "sender": "user", "content": content})

    result = auto_tag_conversation(
        db,
        conversation_id,
        owner_user_id="user-1",
        trigger_clustering=False,
    )

    assert result.updated is True
    dataset = sync_store.list_datasets_for_user("user-1")[0]
    links = sync_store.list_envelopes_after(dataset.dataset_id, 0, domains=["notes.keyword_link"], limit=100)
    assert links and all(link.apply_status == "applied" for link in links)
    assert {link.payload["subject_id"] for link in links} == {conversation_id}
    assert {link.payload["keyword_sync_id"] for link in links} == {
        row["sync_id"] for row in db.get_keywords_for_conversation(conversation_id)
    }


@pytest.fixture(params=["sqlite", "postgres"])
def tag_stack(request, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
    from tldw_Server_API.tests.Sync.notes_organization_test_support import ready_notes_service

    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        product, sync = (DatabaseBackendFactory.create_backend(config) for _ in range(2))
        request.addfinalizer(product.get_pool().close_all)
        request.addfinalizer(sync.get_pool().close_all)
        db = CharactersRAGDB(":memory:", client_id="user-1", backend=product)
        store = SyncV2Store(SyncDatabase(backend=sync))
        service = ready_notes_service(db, store, "user-1")
    else:
        db, store, service = build_ready_notes_sync_stack(tmp_path)
    request.addfinalizer(db.close_all_connections)
    from tldw_Server_API.app.core.Sync.v2 import factory

    monkeypatch.setattr(factory, "existing_sync_v2_service_for_user", lambda _: service)
    service.workspace_access_checker = lambda owner, wid, permission: (
        owner == "user-1" and wid in {"billing", "other"} and permission == "sync"
    )
    for wid in ("billing", "other"):
        db.workspace_store.upsert_workspace(wid, wid)
    cid = db.add_conversation({"title": "Billing", "scope_type": "workspace", "workspace_id": "billing"})
    db.add_message({"conversation_id": cid, "sender": "user", "content": "invoice payment"})
    return db, store, service, cid


def test_workspace_auto_tag_canonical_capture(tag_stack, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    personal = store.list_datasets_for_user("user-1")[0]
    other = enroll_workspace_tags(service, user_id="user-1", workspace_id="other")
    dataset = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    assert dataset.workspace_id == "billing" and dataset.scope_type == "workspace"

    def tag():
        return auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)

    def history():
        return store.list_envelopes_after(dataset.dataset_id, 0, limit=100)

    assert tag().updated
    first = history()
    assert first[0].domain == "chat.conversation" and first[0].object_id == cid
    assert first[0].mutation_group_id
    assert {e.mutation_group_id for e in first} == {first[0].mutation_group_id}
    assert [e.mutation_step for e in first] == list(range(len(first)))
    ids = {row["sync_id"] for row in db.get_keywords_for_conversation(cid)}
    assert len(ids) == 2
    assert {e.object_id for e in first if e.domain == "notes.keyword"} == ids
    links = [e for e in first if e.domain == "notes.keyword_link"]
    assert {e.payload["keyword_sync_id"] for e in links} == ids
    assert all(e.payload["subject_id"] == cid for e in links)
    assert tag().updated and history() == first
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.conversation_enrichment._extract_keywords", lambda *_: [])
    assert tag().updated
    assert {e.object_id for e in history() if e.operation == "tombstone"} == {e.object_id for e in links}
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.conversation_enrichment._extract_keywords", lambda *_: ["invoice"])
    assert tag().updated
    assert history()[-1].object_revision == 3
    assert history()[-1].routing_metadata["restore_intent"] is True
    assert all(e.apply_status == "applied" for e in history())
    for untouched in (personal, other):
        assert not store.list_envelopes_after(untouched.dataset_id, 0, limit=100)


def test_workspace_auto_tag_capture_refusal(tag_stack, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    dataset = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    before = db.get_conversation_by_id(cid)
    def reject_link(self, envelopes):
        assert any(e.domain == "notes.keyword_link" for e in envelopes)
        raise SyncStoreError("rejected link")

    monkeypatch.setattr(type(store), "insert_envelopes_atomic", reject_link)
    for allowed, reason in [(True, "batch_append_failed"), (False, "not accessible")]:
        if not allowed:
            service.workspace_access_checker = lambda *_: False
        with pytest.raises(SyncStoreError, match=reason):
            auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
        assert db.get_conversation_by_id(cid) == before
        assert not db.get_keywords_for_conversation(cid)
        assert not store.list_envelopes_after(dataset.dataset_id, 0, limit=100)


def test_workspace_auto_tag_resumes_after_projection_failure(tag_stack, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    dataset = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    before = db.get_conversation_by_id(cid)

    def fail(*args, **kwargs):
        raise ValueError("injected link failure")

    with monkeypatch.context() as patch:
        patch.setattr(NotesOrganizationSyncStore, "apply_relationship", fail)
        with pytest.raises(SyncStoreError, match="materialization_failed"):
            auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
    assert db.get_conversation_by_id(cid) == before
    first = store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    assert first[0].apply_status == "applied"
    assert any(e.apply_status == "failed" for e in first)
    assert auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False).updated
    after = store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    assert [e.server_cursor for e in after] == [e.server_cursor for e in first]
    assert all(e.apply_status == "applied" for e in after)


def test_workspace_auto_tag_never_projects_to_replaced_chat(tag_stack, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, _, service, cid = tag_stack
    enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    original = NotesOrganizationSyncStore.apply_relationship

    def replace_chat(self, **kwargs):
        assert db.hard_delete_conversation(cid)
        assert db.add_conversation({
            "id": cid, "title": "Replacement", "scope_type": "workspace", "workspace_id": "billing",
        }) == cid
        return original(self, **kwargs)

    monkeypatch.setattr(NotesOrganizationSyncStore, "apply_relationship", replace_chat)
    with pytest.raises(SyncStoreError, match="materialization_failed"):
        auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
    assert not db.get_keywords_for_conversation(cid)
    assert db.get_conversation_by_id(cid)["title"] == "Replacement"


def test_workspace_auto_tag_adopts_existing_keyword_and_retires_local_link(tag_stack, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    old = db.add_keyword("outdated")
    assert db.link_conversation_to_keyword(cid, old)
    old_id = db.get_keyword_by_text("outdated")["sync_id"]
    db.add_keyword("Invoice")
    keep_id = db.get_keyword_by_text("Invoice")["sync_id"]
    dataset = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    original = store.list_datasets_for_user
    monkeypatch.setattr(store, "list_datasets_for_user", lambda user: [
        d for d in original(user) if d.scope_type != "personal"
    ])
    result = auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
    assert result.updated
    ids = {row["sync_id"] for row in db.get_keywords_for_conversation(cid)}
    assert keep_id in ids and old_id not in ids
    history = store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    assert all(e.apply_status == "applied" for e in history)
    assert {e.payload["keyword_sync_id"] for e in history if e.operation == "tombstone"} == {old_id}


def test_workspace_tag_review_personal_bootstrap(tag_stack, tmp_path):
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags
    from tldw_Server_API.tests.Sync.notes_organization_test_support import ready_notes_service

    db, _, service, cid = tag_stack
    enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    assert auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False).updated
    personal = SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "fresh-personal.sqlite"))
    ready_notes_service(db, personal, "user-1")
    dataset = personal.list_datasets_for_user("user-1")[0]
    assert dataset.metadata["notes_organization_v1"]["state"] == "ready"
    assert not personal.list_envelopes_after(dataset.dataset_id, 0, domains=["notes.keyword_link"], limit=100)


@pytest.mark.parametrize("change", ["rename", "delete"])
def test_workspace_tag_review_adoption_cannot_clobber_native_keyword(tag_stack, monkeypatch, change):
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    kid = db.add_keyword("invoice")
    version = db.get_keyword_by_id(kid)["version"]
    append = store.insert_envelopes_atomic

    def race(*args, **kwargs):
        accepted = append(*args, **kwargs)
        if change == "delete":
            assert db.soft_delete_keyword(kid, version)
        else:
            db.rename_keyword(kid, "renamed", version)
        return accepted

    monkeypatch.setattr(store, "insert_envelopes_atomic", race)
    for _ in range(2):
        with pytest.raises(SyncStoreError, match="materialization_failed"):
            auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
        assert not db.get_keyword_by_text("invoice")
        if change == "rename":
            assert db.get_keyword_by_text("renamed")["id"] == kid
        assert not db.get_conversation_by_id(cid)["topic_last_tagged_message_id"]


@pytest.mark.parametrize("existing", [True, False])
def test_workspace_tag_legacy_keyword_witness(tag_stack, monkeypatch, existing):
    from tldw_Server_API.app.core.Sync.v2 import workspace_tag_capture

    db, _, service, cid = tag_stack
    workspace_tag_capture.enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    if existing:
        db.add_keyword("invoice")
        db.add_keyword("payment")
    plan = workspace_tag_capture._plan

    def legacy_plan(*args):
        steps, desired = plan(*args)
        return [
            replace(step, routing_metadata={}) if step.domain == "notes.keyword" else step
            for step in steps
        ], desired

    monkeypatch.setattr(workspace_tag_capture, "_plan", legacy_plan)
    if existing:
        assert auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False).updated
    else:
        with pytest.raises(SyncStoreError, match="materialization_failed"):
            auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
        assert not db.get_keyword_by_text("invoice")
        assert not db.get_conversation_by_id(cid)["topic_last_tagged_message_id"]


def test_workspace_tag_review_sqlite_second_device(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, _, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    service.workspace_access_checker = lambda *_: True
    db.workspace_store.upsert_workspace("billing", "Billing")
    enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    writer = CharactersRAGDB(db.db_path_str, client_id="device-b", owner_user_id="user-1")
    try:
        cid = writer.add_conversation({"title": "Billing", "scope_type": "workspace", "workspace_id": "billing"})
        writer.add_message({"conversation_id": cid, "sender": "user", "content": "invoice payment"})
        writer.add_keyword("invoice")
        assert auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False).updated
        assert len(writer.get_keywords_for_conversation(cid)) == 2
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.conversation_enrichment._extract_keywords", lambda *_: [])
        assert auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False).updated
        assert not writer.get_keywords_for_conversation(cid)
    finally:
        writer.close_all_connections()
        db.close_all_connections()


def test_workspace_auto_tag_profile_is_server_only(tag_stack):
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    _, _, service, _ = tag_stack
    dataset = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing")
    assert enroll_workspace_tags(service, user_id="user-1", workspace_id="billing") == dataset
    with pytest.raises(SyncStoreError, match="reserved"):
        service.enroll_dataset(user_id="user-1", scope_type="workspace", workspace_id="billing",
                               metadata=dataset.metadata)
    with pytest.raises(SyncStoreError, match="scope cannot change"):
        service.enroll_dataset(user_id="user-1", dataset_id=dataset.dataset_id)
    with pytest.raises(SyncStoreError, match="workspace_tag_capture_enrollment_immutable"):
        service.enroll_dataset(
            user_id="user-1", dataset_id=dataset.dataset_id, scope_type="workspace", workspace_id="billing"
        )
    with pytest.raises(SyncStoreError, match="server_only"):
        service.push(user_id="user-1", dataset_id=dataset.dataset_id, device_id="frontend-device", envelopes=[])
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        ServerOriginMutationStep,
        capture_server_origin_mutation_batch,
    )

    with pytest.raises(SyncStoreError, match="workspace_tag_plan_invalid"):
        capture_server_origin_mutation_batch(
            service=service, user_id="user-1", workspace_tag_dataset_id=dataset.dataset_id,
            steps=[ServerOriginMutationStep("chat.conversation", "upsert", "foreign", {"workspace_id": "other"})],
            source="workspace-auto-tag", idempotency_key="foreign",
        )
    assert not service.store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
    service.workspace_access_checker = lambda *_: True
    with pytest.raises(SyncStoreError, match="not accessible"):
        service._require_dataset_access(user_id="other-user", dataset_id=dataset.dataset_id)


def test_device_cannot_resolve_a_tag_capture_conflict_but_can_skip_it(tag_stack):
    from tldw_Server_API.app.core.Sync.v2.models import SyncConflictCreate, SyncEnvelopeCreate
    from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import enroll_workspace_tags

    db, store, service, cid = tag_stack
    dataset_id = enroll_workspace_tags(service, user_id="user-1", workspace_id="billing").dataset_id
    auto_tag_conversation(db, cid, owner_user_id="user-1", force=True, trigger_clustering=False)
    source = store.list_envelopes_after(dataset_id, 0, domains=["notes.keyword"], limit=10)[0]
    store.insert_conflict(
        SyncConflictCreate(
            "tag-conflict", dataset_id, source.domain, "whole_object_conflict", source.object_id,
            local_envelope_id=source.client_envelope_id, server_sequence=source.server_cursor,
        )
    )
    store.mark_envelope_apply_status(
        source.server_cursor, apply_status="conflict", apply_error_code="whole_object_conflict"
    )
    count = len(store.list_envelopes_after(dataset_id, 0, limit=100))
    renamed = SyncEnvelopeCreate(
        dataset_id=dataset_id, client_envelope_id="device-write", domain=source.domain, operation="upsert",
        object_id="11111111-1111-4111-8111-111111111111", device_id="frontend-device",
        payload={"keyword": "device"}, payload_hash="sha256:" + "a" * 64,
    )
    assert service.resolve_conflicts_batch(
        user_id="user-1", dataset_id=dataset_id, device_id="frontend-device",
        resolutions=[("tag-conflict", "duplicate_rename", renamed, None, None, None)],
    )[:2] == ([], [0])
    with pytest.raises(SyncStoreError, match="workspace_tag_capture_server_only"):
        service.resolve_conflict(
            user_id="user-1", conflict_id="tag-conflict", action="duplicate_rename", resolution_envelope=renamed
        )
    assert len(store.list_envelopes_after(dataset_id, 0, limit=100)) == count
    # Skipping writes nothing, and is the only way to release the dataset.
    assert service.resolve_conflict(user_id="user-1", conflict_id="tag-conflict", action="skip").status != "unresolved"
    assert store.get_unresolved_materialization_conflict(dataset_id) is None


def test_workspace_auto_tag_cannot_capture_links_into_ready_personal_sync(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    db.workspace_store.upsert_workspace("billing", "Billing")
    conversation_id = db.add_conversation(
        {"title": "Billing", "scope_type": "workspace", "workspace_id": "billing"}
    )
    assert conversation_id is not None
    for content in ("invoice payment", "invoice charge", "payment receipt"):
        db.add_message({"conversation_id": conversation_id, "sender": "user", "content": content})

    with pytest.raises(NotesOrganizationPreflightError) as caught:
        auto_tag_conversation(db, conversation_id, owner_user_id="user-1", trigger_clustering=False)

    assert str(caught.value.__cause__) == "workspace_tag_capture_not_ready"
    assert not db.get_conversation_by_id(conversation_id)["topic_last_tagged_message_id"]
    dataset = sync_store.list_datasets_for_user("user-1")[0]
    assert sync_store.list_envelopes_after(dataset.dataset_id, 0, limit=100) == []
    assert db.get_keywords_for_conversation(conversation_id) == []
    assert db.get_conversation_by_id(conversation_id)["workspace_id"] == "billing"


@pytest.mark.parametrize("state", ["partial", "initializing", "failed"])
@pytest.mark.parametrize("branch", ["insufficient", "no_messages", "manual"])
def test_workspace_auto_tag_skip_and_manual_do_not_require_sync_readiness(tmp_path, monkeypatch, state, branch):
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    db.workspace_store.upsert_workspace("sync-workspace", "Workspace")
    conversation_id = db.add_conversation({"title": "Billing", "scope_type": "workspace", "workspace_id": "sync-workspace"})
    if branch == "manual":
        for content in ("invoice", "payment", "receipt"):
            db.add_message({"conversation_id": conversation_id, "sender": "user", "content": content})
        conversation = db.get_conversation_by_id(conversation_id)
        assert db.update_conversation(conversation_id, {"topic_label": "Manual", "topic_label_source": "manual"}, conversation["version"])
    before = db.get_conversation_by_id(conversation_id)
    _make_notes_sync_not_ready(service, monkeypatch, state)
    result = auto_tag_conversation(db, conversation_id, owner_user_id="user-1", force=branch == "no_messages", trigger_clustering=False)
    assert result.updated is False
    assert result.reason == {"insufficient": "insufficient_new_messages", "no_messages": "no_messages", "manual": "manual_override"}[branch]
    after = db.get_conversation_by_id(conversation_id)
    if branch == "manual":
        assert after["topic_label"] == "Manual"
        assert after["topic_last_tagged_message_id"]
        assert after["version"] == before["version"] + 1
    else:
        assert after == before
    assert db.get_keywords_for_conversation(conversation_id) == []
    assert _domains(sync_store) == []


def test_openwebui_folder_import_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Imported")

    result = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=conversation_id,
        namespace_segments=["OpenWebUI", "Alice"],
        source_path_segments=["Research"],
        source_folder_id="folder-1",
        metadata={"source_user_id": "alice"},
        owner_user_id="user-1",
    )

    assert result.final_collection_id is not None
    assert _domains(sync_store) == [
        "notes.keyword_collection",
        "notes.keyword_collection",
        "notes.keyword_collection",
        "notes.keyword",
        "notes.keyword_collection_link",
        "notes.keyword_link",
    ]


def test_openwebui_folder_import_exact_retry_is_stable(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Imported")
    arguments = {
        "conversation_id": conversation_id,
        "namespace_segments": ["OpenWebUI", "Alice"],
        "source_path_segments": ["Research"],
        "source_folder_id": "folder-1",
        "metadata": {"source_user_id": "alice"},
        "owner_user_id": "user-1",
    }

    first = mirror_openwebui_folder_for_conversation(db, **arguments)
    first_domains = _domains(sync_store)
    second = mirror_openwebui_folder_for_conversation(db, **arguments)

    assert second.collection_ids == first.collection_ids
    assert second.keyword_id == first.keyword_id
    assert _domains(sync_store) == first_domains


def test_openwebui_folder_replay_preserves_original_response_after_collection_rename(
    tmp_path,
    monkeypatch,
) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    root = capture_plan(
        coordinator,
        coordinator.plan_collection_change(None, "OpenWebUI", None, idempotency_key="owui-root"),
        source="test-prerequisite",
        key="owui-root",
    )
    conversation_id = _conversation(db, service, title="Imported")
    arguments = {
        "conversation_id": conversation_id,
        "namespace_segments": ["OpenWebUI", "Alice"],
        "source_path_segments": ["Research"],
        "source_folder_id": "folder-1",
        "metadata": {"source_user_id": "alice"},
        "owner_user_id": "user-1",
    }

    first = mirror_openwebui_folder_for_conversation(db, **arguments)
    capture_plan(
        coordinator,
        coordinator.plan_collection_change(
            int(root["id"]),
            "Renamed OpenWebUI",
            None,
            expected_version=int(root["version"]),
        ),
        source="test-prerequisite",
        key="rename-owui-root",
    )
    second = mirror_openwebui_folder_for_conversation(db, **arguments)

    assert second == first
    assert first.created_collections == 2
    assert first.reused_collections == 1


def test_openwebui_folder_import_append_failure_writes_no_product_state(
    tmp_path,
    monkeypatch,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    conversation_id = _conversation(db, service, title="Imported")

    def fail_append(_envelopes):
        raise SyncServerOriginBatchAppendError("injected")

    monkeypatch.setattr(service.store, "insert_envelopes_atomic", fail_append)

    with pytest.raises(SyncServerOriginBatchAppendError):
        mirror_openwebui_folder_for_conversation(
            db,
            conversation_id=conversation_id,
            namespace_segments=["OpenWebUI", "Alice"],
            source_path_segments=["Research"],
            source_folder_id="folder-1",
            metadata={"source_user_id": "alice"},
            owner_user_id="user-1",
        )

    assert _domains(sync_store) == []
    assert db.get_keyword_collection_by_name("OpenWebUI") is None
    assert db.get_keyword_collection_by_name("Alice") is None
    assert db.get_keyword_collection_by_name("Research") is None
    assert db.get_keywords_for_conversation(conversation_id) == []


def test_notes_interop_workflow_path_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    interop = NotesInteropService(tmp_path / "interop", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)

    note_id = interop.add_note("user-1", "Workflow note", "Body")

    assert db.get_note_by_id(note_id) is not None
    assert _domains(sync_store) == ["notes.note"]


def test_notes_interop_delete_note_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    note_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=note_id,
        title="Delete me",
        content="Body",
        source="test-prerequisite",
    )
    interop = NotesInteropService(tmp_path / "interop-delete-note", "workflow-engine")
    interop._db_instances["user-1"] = db

    assert interop.delete_note(note_id=note_id, user_id="user-1") is True
    first_domains = _domains(sync_store)
    assert interop.delete_note(note_id=note_id, user_id="user-1") is True

    assert db.get_note_by_id(note_id) is None
    assert _domains(sync_store) == first_domains == ["notes.note"]


def test_notes_interop_delete_note_keeps_inactive_legacy_path(tmp_path, monkeypatch) -> None:
    db, sync_store, _service = build_ready_notes_sync_stack(tmp_path)
    monkeypatch.setattr(
        server_origin,
        "get_active_server_origin_sync_service_for_user",
        lambda _user_id: None,
    )
    note_id = db.add_note(title="Delete me", content="Body")
    assert note_id is not None
    interop = NotesInteropService(tmp_path / "interop-delete-note-inactive", "workflow-engine")
    interop._db_instances["user-1"] = db

    assert interop.delete_note(note_id=str(note_id), user_id="user-1") is True

    assert db.get_note_by_id(str(note_id)) is None
    assert _domains(sync_store) == []


@pytest.mark.parametrize("state", ["partial", "initializing", "failed"])
def test_notes_interop_delete_note_fails_closed_when_active_not_ready(
    tmp_path,
    monkeypatch,
    state,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    note_id = str(uuid4())
    note = capture_note_upsert(
        coordinator,
        note_id=note_id,
        title="Keep me",
        content="Body",
        source="test-prerequisite",
    )
    _make_notes_sync_not_ready(service, monkeypatch, state)
    interop = NotesInteropService(tmp_path / f"interop-delete-note-{state}", "workflow-engine")
    interop._db_instances["user-1"] = db

    with pytest.raises((NotesOrganizationDomainsIncompleteError, NotesOrganizationNotReadyError)):
        interop.delete_note(note_id=note_id, user_id="user-1")

    current = db.get_note_by_id(note_id)
    assert current is not None
    assert current["version"] == note["version"]
    assert _domains(sync_store) == []


def test_active_coordinator_requires_explicit_owner(tmp_path) -> None:
    db, _sync_store, _service = build_ready_notes_sync_stack(tmp_path)

    with pytest.raises(SyncStoreError, match="authenticated owner"):
        chat_endpoint._replace_conversation_keywords(
            db,
            str(uuid4()),
            ["alpha"],
            owner_user_id=None,
        )


def test_active_service_lookup_propagates_store_failure(tmp_path, monkeypatch) -> None:
    from tldw_Server_API.app.core.Sync.v2 import factory

    _, store, failing_service = build_ready_notes_sync_stack(tmp_path)

    def fail_lookup(_user_id):
        raise SyncStoreError("lookup failed")

    monkeypatch.setattr(store, "list_datasets_for_user", fail_lookup)

    monkeypatch.setattr(factory, "existing_sync_v2_service_for_user", lambda _user_id: failing_service)

    with pytest.raises(SyncStoreError, match="lookup failed"):
        server_origin.get_active_server_origin_sync_service_for_user("user-1")


@pytest.mark.parametrize("storage_exists", [False, True])
def test_active_service_lookup_returns_none_only_for_authoritative_inactive_state(
    tmp_path,
    monkeypatch,
    storage_exists,
) -> None:
    from tldw_Server_API.app.core.Sync.v2 import factory

    _, store, service = build_ready_notes_sync_stack(tmp_path)
    monkeypatch.setattr(store, "list_datasets_for_user", lambda _owner: [])
    monkeypatch.setattr(factory, "existing_sync_v2_service_for_user", lambda _user_id: service if storage_exists else None)

    assert server_origin.get_active_server_origin_sync_service_for_user("user-1") is None


@pytest.mark.parametrize(
    ("exc", "expected_status", "error_code"),
    [
        (
            NotesOrganizationNotReadyError(state="initializing"),
            409,
            "notes_organization_sync_not_ready",
        ),
        (
            SyncServerOriginBatchAppendError("group-1"),
            503,
            "sync_server_origin_batch_append_failed",
        ),
        (
            NotesOrganizationVersionConflictError(),
            409,
            "notes_organization_version_conflict",
        ),
    ],
)
def test_tasks_and_studio_share_exact_safe_sync_http_mapping(
    exc,
    expected_status,
    error_code,
) -> None:
    mapped = notes_sync_http_error(exc)
    assert mapped.status_code == expected_status
    assert mapped.detail["error_code"] == error_code

    with pytest.raises(HTTPException) as task_error:
        notes_tasks_endpoint._handle_task_error(exc)
    assert task_error.value.status_code == expected_status
    assert task_error.value.detail["error_code"] == error_code


@pytest.mark.parametrize("method_name", ["create_keyword", "add_keyword"])
def test_notes_interop_keyword_create_wrappers_use_active_sync(
    tmp_path,
    monkeypatch,
    method_name,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    interop = NotesInteropService(tmp_path / "interop-keyword", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)

    if method_name == "create_keyword":
        keyword_id = interop.create_keyword(keyword="alpha", user_id="user-1")
    else:
        keyword_id = interop.add_keyword("user-1", "alpha")

    assert keyword_id is not None
    assert _domains(sync_store) == ["notes.keyword"]


@pytest.mark.parametrize(
    ("link_method", "unlink_method"),
    [
        ("link_note_keyword", "unlink_note_keyword"),
        ("link_note_to_keyword", "unlink_note_from_keyword"),
    ],
)
def test_notes_interop_keyword_link_wrappers_use_active_sync(
    tmp_path,
    monkeypatch,
    link_method,
    unlink_method,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    note_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=note_id,
        title="Linked",
        content="Body",
        source="test-prerequisite",
    )
    keyword = capture_plan(
        coordinator,
        coordinator.plan_keyword_create("alpha", idempotency_key="interop-keyword"),
        source="test-prerequisite",
        key="interop-keyword",
    )
    interop = NotesInteropService(tmp_path / "interop-link", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)
    keyword_id = int(keyword["id"])

    if link_method == "link_note_keyword":
        assert interop.link_note_keyword(note_id=note_id, keyword_id=keyword_id, user_id="user-1")
        assert interop.unlink_note_keyword(note_id=note_id, keyword_id=keyword_id, user_id="user-1")
    else:
        assert interop.link_note_to_keyword("user-1", note_id, keyword_id)
        assert interop.unlink_note_from_keyword("user-1", note_id, keyword_id)

    assert _domains(sync_store) == ["notes.keyword_link", "notes.keyword_link"]


@pytest.mark.parametrize("method_name", ["delete_keyword", "soft_delete_keyword"])
def test_notes_interop_keyword_delete_uses_active_sync(tmp_path, monkeypatch, method_name) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    keyword = capture_plan(
        coordinator,
        coordinator.plan_keyword_create("alpha", idempotency_key="delete-keyword"),
        source="test-prerequisite",
        key="delete-keyword",
    )
    interop = NotesInteropService(tmp_path / "interop-delete", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)

    if method_name == "delete_keyword":
        assert interop.delete_keyword(keyword_id=int(keyword["id"]), user_id="user-1")
    else:
        assert interop.soft_delete_keyword("user-1", int(keyword["id"]), int(keyword["version"]))

    assert db.get_keyword_by_text("alpha") is None
    assert _domains(sync_store) == ["notes.keyword"]


@pytest.mark.parametrize("family", ["create", "link", "delete"])
def test_notes_interop_keyword_families_keep_inactive_legacy_path(
    tmp_path,
    monkeypatch,
    family,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, None)
    interop = NotesInteropService(tmp_path / f"interop-inactive-{family}", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)

    if family == "create":
        assert interop.add_keyword("user-1", "legacy") is not None
    elif family == "link":
        note_id = db.add_note(title="Legacy", content="Body")
        keyword_id = db.add_keyword("legacy")
        assert interop.link_note_to_keyword("user-1", str(note_id), int(keyword_id))
    else:
        keyword_id = db.add_keyword("legacy")
        keyword = db.get_keyword_by_id(int(keyword_id))
        assert interop.soft_delete_keyword("user-1", int(keyword_id), int(keyword["version"]))

    assert _domains(sync_store) == []


@pytest.mark.parametrize("family", ["create", "link", "delete"])
@pytest.mark.parametrize("state", ["partial", "initializing", "failed"])
def test_notes_interop_keyword_families_fail_closed_when_active_not_ready(
    tmp_path,
    monkeypatch,
    family,
    state,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    note_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=note_id,
        title="Linked",
        content="Body",
        source="test-prerequisite",
    )
    keyword = capture_plan(
        coordinator,
        coordinator.plan_keyword_create("existing", idempotency_key=f"not-ready-{family}"),
        source="test-prerequisite",
        key=f"not-ready-{family}",
    )
    _make_notes_sync_not_ready(service, monkeypatch, state)
    interop = NotesInteropService(tmp_path / f"interop-not-ready-{family}", "workflow-engine")
    monkeypatch.setattr(interop, "_get_db", lambda _user_id: db)

    with pytest.raises((NotesOrganizationDomainsIncompleteError, NotesOrganizationNotReadyError)):
        if family == "create":
            interop.add_keyword("user-1", "blocked")
        elif family == "link":
            interop.link_note_to_keyword("user-1", note_id, int(keyword["id"]))
        else:
            interop.soft_delete_keyword("user-1", int(keyword["id"]), int(keyword["version"]))

    assert db.get_keyword_by_text("blocked") is None
    assert db.get_keywords_for_note(note_id) == []
    assert db.get_keyword_by_text("existing") is not None
    assert _domains(sync_store) == []


@pytest.mark.asyncio
async def test_notes_studio_derive_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )

    async def generate(request, _context):
        excerpt = str(request["excerpt_text"])
        return {
            "payload": {
                "meta": {"title": "Study Notes", "source_note_id": source_id},
                "sections": [{"id": "notes-1", "kind": "notes", "title": "Notes", "content": excerpt}],
            }
        }

    result = await NotesStudioService(
        db=db,
        user_id="user-1",
        generation_adapter=generate,
    ).derive_from_excerpt(
        source_note_id=source_id,
        excerpt_text="Cells need energy",
        template_type="lined",
        handwriting_mode="off",
    )

    assert result["note"]["title"] == "Study Notes"
    assert _domains(sync_store) == ["notes.note"]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["partial", "initializing", "failed"])
async def test_notes_studio_preflights_readiness_before_generation(
    tmp_path,
    monkeypatch,
    state,
) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )
    _make_notes_sync_not_ready(service, monkeypatch, state)
    generation_calls = 0

    async def generate(_request, _context):
        nonlocal generation_calls
        generation_calls += 1
        return {"payload": {}}

    with pytest.raises((NotesOrganizationDomainsIncompleteError, NotesOrganizationNotReadyError)):
        await NotesStudioService(
            db=db,
            user_id="user-1",
            generation_adapter=generate,
        ).derive_from_excerpt(
            source_note_id=source_id,
            excerpt_text="Cells need energy",
            template_type="lined",
            handwriting_mode="off",
        )

    assert generation_calls == 0


@pytest.mark.asyncio
async def test_notes_studio_derive_exact_retry_skips_generation_and_sidecar_insert(
    tmp_path,
    monkeypatch,
) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )
    generation_calls = 0

    async def generate(request, _context):
        nonlocal generation_calls
        generation_calls += 1
        content = str(request["excerpt_text"]) if generation_calls == 1 else "Different retry output"
        return {
            "payload": {
                "meta": {"title": "Study Notes", "source_note_id": source_id},
                "sections": [
                    {
                        "id": "notes-1",
                        "kind": "notes",
                        "title": "Notes",
                        "content": content,
                    }
                ],
            }
        }

    studio = NotesStudioService(db=db, user_id="user-1", generation_adapter=generate)
    arguments = {
        "source_note_id": source_id,
        "excerpt_text": "Cells need energy",
        "template_type": "lined",
        "handwriting_mode": "off",
    }
    first = await studio.derive_from_excerpt(**arguments)
    second = await studio.derive_from_excerpt(**arguments)

    assert second == first
    assert generation_calls == 1


@pytest.mark.asyncio
async def test_notes_studio_derive_retry_repairs_missing_sidecar_after_capture(
    tmp_path,
    monkeypatch,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )
    generation_calls = 0

    async def generate(request, _context):
        nonlocal generation_calls
        generation_calls += 1
        content = str(request["excerpt_text"]) if generation_calls == 1 else "Different retry output"
        return {
            "payload": {
                "meta": {"title": "Study Notes", "source_note_id": source_id},
                "sections": [
                    {
                        "id": "notes-1",
                        "kind": "notes",
                        "title": "Notes",
                        "content": content,
                    }
                ],
            }
        }

    # The Sync path writes the sidecar via ensure_note_studio_document since 147ad5fc06.
    original_create = db.ensure_note_studio_document
    create_calls = 0

    def fail_first_sidecar_create(**fields):
        nonlocal create_calls
        create_calls += 1
        if create_calls == 1:
            raise RuntimeError("simulated sidecar write failure")
        return original_create(**fields)

    monkeypatch.setattr(db, "ensure_note_studio_document", fail_first_sidecar_create)
    studio = NotesStudioService(db=db, user_id="user-1", generation_adapter=generate)
    arguments = {
        "source_note_id": source_id,
        "excerpt_text": "Cells need energy",
        "template_type": "lined",
        "handwriting_mode": "off",
    }

    with pytest.raises(RuntimeError, match="sidecar write failure"):
        await studio.derive_from_excerpt(**arguments)
    first_domains = _domains(sync_store)

    repaired = await studio.derive_from_excerpt(**arguments)

    assert repaired["studio_document"]["note_id"] == repaired["note"]["id"]
    assert repaired["is_stale"] is False
    assert _domains(sync_store) == first_domains == ["notes.note"]
    assert generation_calls == 1


@pytest.mark.asyncio
async def test_notes_studio_regeneration_replays_manifest_before_version_check(
    tmp_path,
    monkeypatch,
) -> None:
    db, _sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )

    async def generate(_request, _context):
        return {
            "payload": {
                "meta": {"title": "Study Notes", "source_note_id": source_id},
                "sections": [{"id": "n1", "kind": "notes", "title": "Notes", "content": "Cells"}],
            }
        }

    studio = NotesStudioService(db=db, user_id="user-1", generation_adapter=generate)
    derived = await studio.derive_from_excerpt(
        source_note_id=source_id,
        excerpt_text="Cells need energy",
        template_type="lined",
        handwriting_mode="off",
    )
    expected_version = int(derived["note"]["version"])
    current_markdown = str(derived["note"]["content"]) + "\nExtra"
    first = await studio.regenerate_note_markdown(
        note_id=str(derived["note"]["id"]),
        expected_version=expected_version,
        current_markdown=current_markdown,
    )
    second = await studio.regenerate_note_markdown(
        note_id=str(derived["note"]["id"]),
        expected_version=expected_version,
        current_markdown=current_markdown,
    )

    assert second == first


@pytest.mark.asyncio
async def test_notes_studio_regeneration_retry_repairs_stale_sidecar_after_capture(
    tmp_path,
    monkeypatch,
) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    source_id = str(uuid4())
    capture_note_upsert(
        coordinator,
        note_id=source_id,
        title="Source",
        content="Cells need energy to function.",
        source="test-prerequisite",
    )

    async def generate(_request, _context):
        return {
            "payload": {
                "meta": {"title": "Study Notes", "source_note_id": source_id},
                "sections": [{"id": "n1", "kind": "notes", "title": "Notes", "content": "Cells"}],
            }
        }

    studio = NotesStudioService(db=db, user_id="user-1", generation_adapter=generate)
    derived = await studio.derive_from_excerpt(
        source_note_id=source_id,
        excerpt_text="Cells need energy",
        template_type="lined",
        handwriting_mode="off",
    )
    original_upsert = db.upsert_note_studio_document
    upsert_calls = 0

    def fail_first_sidecar_upsert(**fields):
        nonlocal upsert_calls
        upsert_calls += 1
        if upsert_calls == 1:
            raise RuntimeError("simulated sidecar write failure")
        return original_upsert(**fields)

    monkeypatch.setattr(db, "upsert_note_studio_document", fail_first_sidecar_upsert)
    arguments = {
        "note_id": str(derived["note"]["id"]),
        "expected_version": int(derived["note"]["version"]),
        "current_markdown": str(derived["note"]["content"]) + "\nExtra",
    }

    with pytest.raises(RuntimeError, match="sidecar write failure"):
        await studio.regenerate_note_markdown(**arguments)
    first_domains = _domains(sync_store)

    repaired = await studio.regenerate_note_markdown(**arguments)

    assert repaired["is_stale"] is False
    assert _domains(sync_store) == first_domains == ["notes.note", "notes.note"]
    assert upsert_calls == 2


def test_notes_tasks_projection_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    db.bind_local_task_graph_to_dataset(
        owner_user_id="user-1",
        target_dataset_id=sync_store.list_datasets_for_user("user-1")[0].dataset_id,
    )
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id="user-1")
    note_id = str(uuid4())
    note = capture_note_upsert(
        coordinator,
        note_id=note_id,
        title="Tasks",
        content="Intro\n",
        source="test-prerequisite",
    )

    task = NotesTaskService().create_task_for_note(
        db=db,
        note_id=note_id,
        text="Review",
        status="open",
        metadata={},
        expected_note_version=int(note["version"]),
        actor=TaskActor(actor_type="user", actor_id="user-1"),
    )

    assert task["text"] == "Review"
    assert _domains(sync_store) == ["notes.note"]


def test_chatbook_note_import_uses_active_sync_authority(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    chatbooks = ChatbookService(user_id="user-1", db=db)
    extract_dir = tmp_path / "chatbook"
    notes_dir = extract_dir / "content" / "notes"
    notes_dir.mkdir(parents=True)
    (notes_dir / "note_1.md").write_text(
        "---\ntitle: Imported Note\n---\n\nBody",
        encoding="utf-8",
    )
    status = ImportJob(
        job_id="job-1",
        user_id="user-1",
        status=ImportStatus.IN_PROGRESS,
        chatbook_path="fixture",
    )

    chatbooks._import_notes(
        extract_dir,
        ChatbookManifest(
            version=ChatbookVersion.V1,
            name="Fixture",
            description="Fixture",
        ),
        ["1"],
        ConflictResolution.SKIP,
        prefix_imported=False,
        status=status,
    )

    assert status.successful_items == 1
    assert _domains(sync_store) == ["notes.note"]


@pytest.mark.parametrize("route", ["/api/v1/chat/conversations", "/api/v1/chats/conversations"])
def test_synchronized_conversation_patch_rolls_back_projection_failure(tmp_path, monkeypatch, route):
    from tldw_Server_API.tests.Chat.unit.test_chat_conversations_api import _build_app

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    with _build_app(db) as client:

        def patch(values, **fields):
            return client.patch(
                f"{route}/{cid}",
                json={"version": db.get_conversation_by_id(cid)["version"], "keywords": values, **fields},
            )

        assert patch(["old"]).status_code == 200
        before = db.get_conversation_by_id(cid)
        emitted = _domains(store)
        with db.transaction() as conn:
            conn.execute(
                "CREATE TRIGGER fail_link BEFORE INSERT ON conversation_keywords BEGIN SELECT RAISE(ABORT, 'fail link'); END"
            )
        response = patch(["new"], state="resolved")
        assert response.status_code >= 400
        assert db.get_conversation_by_id(cid) == before
        assert [row["keyword"] for row in db.get_keywords_for_conversation(cid)] == ["old"]
        assert _domains(store) == emitted
        with db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_link")
        assert patch(["new"], state="resolved").status_code == 200
        assert patch(["old"]).json()["keywords"] == ["old"]


@contextmanager
def _failed_store_commit(monkeypatch, target, attr):
    transaction = getattr(target, attr)
    depth = 0

    @contextmanager
    def fail_commit(*args, **kwargs):
        nonlocal depth
        depth += 1
        try:
            with transaction(*args, **kwargs) as conn:
                yield conn
                if depth == 1:
                    raise RuntimeError("injected store commit failure")
        finally:
            depth -= 1

    with monkeypatch.context() as patch:
        patch.setattr(target, attr, fail_commit)
        yield


@pytest.mark.parametrize(
    ("failed_store", "recovery"),
    [
        ("journal", "request"),
        ("product", "request"),
        ("product", "resume"),
        ("product", "repair"),
        ("product", "intervening"),
        ("product", "matching_links"),
    ],
)
def test_conversation_keyword_retry_after_store_commit_failure(tmp_path, monkeypatch, failed_store, recovery):
    """A failed commit leaves either no intent or a durable group for the exact retry."""
    from tldw_Server_API.app.core.Notes.organization_capture import conversation_keyword_update

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    version = db.get_conversation_by_id(cid)["version"]
    dataset = store.list_datasets_for_user("user-1")[0]

    def edit(state="resolved"):
        with conversation_keyword_update(
            db,
            cid,
            {"state": state},
            version,
            ["new"],
            owner_user_id="user-1",
            source="chat-api",
        ):
            pass

    target, attr = (store.db, "materialization_transaction") if failed_store == "journal" else (db, "_keyword_publication")
    with _failed_store_commit(monkeypatch, target, attr):
        with pytest.raises(RuntimeError, match="injected store commit failure"):
            edit()
    assert db.get_conversation_by_id(cid)["version"] == version
    assert db.get_keywords_for_conversation(cid) == []
    envelopes = [
        e for e in store.list_envelopes_after(dataset.dataset_id, 0, limit=100) if e.domain.startswith("notes.")
    ]
    if failed_store == "product":
        assert len(envelopes) == 2
        assert all(e.apply_status == "pending" for e in envelopes)
        intent = store.get_conversation_keyword_intent(dataset.dataset_id, envelopes[0].mutation_group_id)
        assert intent["fields"] == {"state": "resolved"}
        assert all("state" not in e.routing_metadata and "fields" not in e.routing_metadata for e in envelopes)
        from tldw_Server_API.app.core.Sync.v2.server_origin_batch import SyncServerOriginBatchIdempotencyConflictError

        with pytest.raises(SyncServerOriginBatchIdempotencyConflictError):
            edit("backlog")
        assert db.get_conversation_by_id(cid)["version"] == version
    else:
        assert envelopes == []
    if recovery in {"intervening", "matching_links"}:
        from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
            SyncServerOriginBatchMaterializationError,
            resume_server_origin_mutation_group,
        )

        db.update_conversation(cid, {"state": "backlog"}, version)
        if recovery == "matching_links":
            from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore

            resource, relationship = envelopes
            projection = NotesOrganizationSyncStore(db)
            projection.apply_resource(
                domain=resource.domain, object_id=resource.object_id, operation="upsert", payload=resource.payload
            )
            projection.apply_relationship(
                domain=relationship.domain,
                object_id=relationship.object_id,
                operation="upsert",
                payload=relationship.payload,
                routing_metadata=relationship.routing_metadata,
            )
        with pytest.raises(SyncServerOriginBatchMaterializationError):
            resume_server_origin_mutation_group(
                service=service,
                dataset_id=dataset.dataset_id,
                mutation_group_id=envelopes[0].mutation_group_id,
            )
        assert db.get_conversation_by_id(cid)["state"] == "backlog"
        expected = ["new"] if recovery == "matching_links" else []
        assert [row["keyword"] for row in db.get_keywords_for_conversation(cid)] == expected
        return
    if recovery == "resume":
        from tldw_Server_API.app.core.Sync.v2.server_origin_batch import resume_server_origin_mutation_group

        result = resume_server_origin_mutation_group(
            service=service,
            dataset_id=dataset.dataset_id,
            mutation_group_id=envelopes[0].mutation_group_id,
        )
        assert result.fully_applied
    elif recovery == "repair":
        service.repair(user_id="user-1", dataset_id=dataset.dataset_id, domains=["notes.keyword_link"])
    else:
        edit()
    assert db.get_conversation_by_id(cid)["state"] == "resolved"
    assert db.get_conversation_by_id(cid)["version"] == version + 1
    assert [row["keyword"] for row in db.get_keywords_for_conversation(cid)] == ["new"]
    assert _domains(store) == ["notes.keyword", "notes.keyword_link"]
    if envelopes:
        assert store.get_conversation_keyword_intent(dataset.dataset_id, envelopes[0].mutation_group_id) is None


def test_busy_conversation_keyword_recovery_stays_retryable(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationBusyError
    from tldw_Server_API.app.core.Notes.organization_capture import conversation_keyword_update
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        SyncServerOriginBatchMaterializationError,
        resume_server_origin_mutation_group,
    )

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    version = db.get_conversation_by_id(cid)["version"]
    dataset_id = store.list_datasets_for_user("user-1")[0].dataset_id
    with _failed_store_commit(monkeypatch, db, "_keyword_publication"):
        with pytest.raises(RuntimeError, match="injected store commit failure"):
            with conversation_keyword_update(
                db, cid, {"state": "resolved"}, version, ["new"], owner_user_id="user-1", source="chat-api"
            ):
                pass
    group = store.list_envelopes_after(dataset_id, 0, domains=["notes.keyword"], limit=10)[0].mutation_group_id

    def busy(**kwargs):
        raise KeywordPublicationBusyError("Keyword publication is busy")

    with monkeypatch.context() as patch:
        patch.setattr(db, "_keyword_publication", busy)
        with pytest.raises(SyncServerOriginBatchMaterializationError) as error:
            resume_server_origin_mutation_group(service=service, dataset_id=dataset_id, mutation_group_id=group)
    assert error.value.retryable is True
    assert store.get_unresolved_materialization_conflict(dataset_id) is None
    assert resume_server_origin_mutation_group(
        service=service, dataset_id=dataset_id, mutation_group_id=group
    ).fully_applied
    assert db.get_conversation_by_id(cid)["state"] == "resolved"


def test_pending_keyword_acknowledgement_recovers_from_journal(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Notes import organization_capture
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import resume_server_origin_mutation_group

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    version = db.get_conversation_by_id(cid)["version"]

    def interrupted(**kwargs):
        raise RuntimeError("interrupted before checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(organization_capture, "resume_server_origin_mutation_group", interrupted)
        with pytest.raises(RuntimeError, match="interrupted before checkpoint"):
            with organization_capture.conversation_keyword_update(
                db,
                cid,
                {"state": "resolved"},
                version,
                ["new"],
                owner_user_id="user-1",
                source="chat-api",
            ):
                pass
    dataset = store.list_datasets_for_user("user-1")[0]
    accepted = [
        e for e in store.list_envelopes_after(dataset.dataset_id, 0, limit=100) if e.domain.startswith("notes.")
    ]
    assert [e.apply_status for e in accepted] == ["pending", "pending"]
    assert [row["keyword"] for row in db.get_keywords_for_conversation(cid)] == ["new"]
    # A later versioned scalar edit survives replay of the older keyword group.
    assert db.update_conversation(cid, {"title": "Later title"}, version + 1)
    result = resume_server_origin_mutation_group(
        service=service,
        dataset_id=dataset.dataset_id,
        mutation_group_id=accepted[0].mutation_group_id,
    )
    assert result.fully_applied
    assert _domains(store) == ["notes.keyword", "notes.keyword_link"]
    assert db.get_conversation_by_id(cid)["title"] == "Later title"
    assert db.get_conversation_by_id(cid)["state"] == "resolved"
    assert db.get_conversation_by_id(cid)["version"] == version + 2


@pytest.mark.parametrize("new_turns", [0, 3])
def test_auto_tag_recovers_an_interrupted_product_commit(tmp_path, monkeypatch, new_turns):
    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    for _ in range(3):
        last = db.add_message({"conversation_id": cid, "sender": "user", "content": "billing invoices"})
    with _failed_store_commit(monkeypatch, db, "_keyword_publication"):
        with pytest.raises(RuntimeError, match="injected store commit failure"):
            auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False)
    assert db.get_conversation_by_id(cid)["topic_last_tagged_message_id"] is None
    for _ in range(new_turns):
        last = db.add_message({"conversation_id": cid, "sender": "user", "content": "budget taxes"})
    if new_turns:
        auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False)
    else:
        dataset = store.list_datasets_for_user("user-1")[0]
        service.repair(user_id="user-1", dataset_id=dataset.dataset_id, domains=["notes.keyword_link"])
    assert db.get_conversation_by_id(cid)["topic_last_tagged_message_id"] == last
    assert not auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False).updated


def test_older_pending_keyword_group_repairs_after_schema_upgrade(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        SyncServerOriginBatchMaterializationError,
        resume_server_origin_mutation_group,
    )

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER fail_legacy_link BEFORE INSERT ON conversation_keywords BEGIN SELECT RAISE(ABORT,'retry'); END"
        )
    with pytest.raises(SyncServerOriginBatchMaterializationError):
        chat_endpoint._replace_conversation_keywords(db, cid, ["legacy"], owner_user_id="user-1")
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER fail_legacy_link")
    with store.db.backend.transaction() as conn:
        store.db.execute("DROP TABLE sync_conversation_keyword_intents", connection=conn)
    store.db.ensure_schema()
    dataset = store.list_datasets_for_user("user-1")[0]
    group = next(
        e.mutation_group_id
        for e in store.list_envelopes_after(dataset.dataset_id, 0, limit=100)
        if e.domain == "notes.keyword"
    )
    assert store.get_conversation_keyword_intent(dataset.dataset_id, group) is None
    assert resume_server_origin_mutation_group(
        service=service, dataset_id=dataset.dataset_id, mutation_group_id=group
    ).fully_applied
    assert [row["keyword"] for row in db.get_keywords_for_conversation(cid)] == ["legacy"]


@pytest.mark.parametrize("mode", ["nested_conflict", "nested_failed", "direct_db_error"])
def test_recover_conversation_update_contains_nested_conflict_and_failure(tmp_path, monkeypatch, mode):
    from tldw_Server_API.app.core.Notes.organization_capture import conversation_keyword_update
    from tldw_Server_API.app.core.Sync.v2.materializers.notes_organization import NotesOrganizationMaterializer
    from tldw_Server_API.app.core.Sync.v2.models import SyncObjectState
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        SyncServerOriginBatchMaterializationError,
        resume_server_origin_mutation_group,
    )

    db, store, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    cid = _conversation(db, service)
    version = db.get_conversation_by_id(cid)["version"]
    dataset = store.list_datasets_for_user("user-1")[0]

    with _failed_store_commit(monkeypatch, db, "_keyword_publication"):
        with pytest.raises(RuntimeError, match="injected store commit failure"):
            with conversation_keyword_update(
                db,
                cid,
                {"state": "resolved"},
                version,
                ["new"],
                owner_user_id="user-1",
                source="chat-api",
            ):
                pass

    envelopes = [
        e for e in store.list_envelopes_after(dataset.dataset_id, 0, limit=100) if e.domain.startswith("notes.")
    ]
    assert len(envelopes) == 2
    keyword_env, link_env = envelopes
    group_id = keyword_env.mutation_group_id

    if mode == "nested_conflict":
        store.upsert_object_state(
            SyncObjectState(
                dataset_id=dataset.dataset_id,
                domain=link_env.domain,
                object_id=link_env.object_id,
                object_revision=9,
                object_hash="f" * 64,
                latest_server_cursor=999,
                deleted=False,
            )
        )
    elif mode == "nested_failed":
        with db.transaction() as conn:
            conn.execute(
                "CREATE TRIGGER fail_recovery_link BEFORE INSERT ON conversation_keywords "
                "BEGIN SELECT RAISE(ABORT, 'nested link failure'); END"
            )
    else:
        with db.transaction() as conn:
            conn.execute(
                "CREATE TRIGGER fail_recovery_conv BEFORE UPDATE ON conversations "
                "BEGIN SELECT RAISE(ABORT, 'transient conversation failure'); END"
            )

    materializer = NotesOrganizationMaterializer(note_db=db, domain=keyword_env.domain)
    with store.materialization_guard(envelopes) as guarded_store:
        result = materializer.apply(keyword_env, store=guarded_store)

    expected_status = "conflict" if mode == "nested_conflict" else "failed"
    expected_code = "whole_object_conflict" if mode == "nested_conflict" else "notes_organization_projection_failed"
    assert result.status == expected_status
    assert result.error_code == expected_code
    if mode == "nested_conflict":
        assert result.conflict_type == "whole_object_conflict"
    else:
        assert result.message

    refreshed = store.list_mutation_group(dataset.dataset_id, group_id)
    assert refreshed[0].apply_status == expected_status
    assert refreshed[0].apply_error_code == expected_code
    assert refreshed[1].apply_status == "pending"
    assert db.get_conversation_by_id(cid)["version"] == version
    assert db.get_conversation_by_id(cid)["state"] != "resolved"
    assert db.get_keywords_for_conversation(cid) == []

    if mode == "nested_conflict":
        with pytest.raises(SyncServerOriginBatchMaterializationError) as exc_info:
            resume_server_origin_mutation_group(
                service=service, dataset_id=dataset.dataset_id, mutation_group_id=group_id
            )
        assert exc_info.value.retryable is False
        repair = service.repair(user_id="user-1", dataset_id=dataset.dataset_id, domains=["notes.keyword"])
        assert repair.conflict_count >= 1
    else:
        repair = service.repair(user_id="user-1", dataset_id=dataset.dataset_id, domains=["notes.keyword"])
        assert repair.failed_count >= 1


def test_insert_envelopes_atomic_rolls_back_partial_writes_with_outer_connection_savepoint(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
    from tldw_Server_API.app.core.Sync.v2.models import DEFAULT_M1_ENCRYPTION_POLICY, SyncEnvelopeCreate
    from tldw_Server_API.app.core.Sync.v2.mutation_group_validation import mutation_group_plan_hash
    from tldw_Server_API.app.core.Sync.v2.server_origin import SERVER_ORIGIN_DEVICE_ID, canonical_payload_hash

    _, store, _ = build_ready_notes_sync_stack(tmp_path)
    dataset = store.list_datasets_for_user("user-1")[0]
    group_id = f"grp-{uuid4()}"

    payloads = [
        {"sync_id": str(uuid4()), "keyword": "alpha", "collection_id": None, "deleted": False},
        {"sync_id": str(uuid4()), "keyword": "beta", "collection_id": None, "deleted": False},
    ]
    hashes = [canonical_payload_hash(payload) for payload in payloads]
    draft_plan = [
        SyncEnvelopeCreate(
            dataset_id=dataset.dataset_id,
            client_envelope_id=f"{group_id}:{index}",
            domain="notes.keyword",
            operation="upsert",
            object_id=payloads[index]["sync_id"],
            device_id=SERVER_ORIGIN_DEVICE_ID,
            object_revision=1,
            schema_version=1,
            adapter_version=1,
            payload=payloads[index],
            payload_hash=hashes[index][0],
            payload_size_bytes=hashes[index][1],
            deleted=False,
            encryption_metadata={"policy": DEFAULT_M1_ENCRYPTION_POLICY},
            routing_metadata={"origin": "server"},
            mutation_group_id=group_id,
            mutation_step=index,
            mutation_step_count=2,
            mutation_plan_hash="0" * 64,
        )
        for index in range(2)
    ]
    plan_hash = mutation_group_plan_hash(draft_plan)
    plan = [replace(item, mutation_plan_hash=plan_hash) for item in draft_plan]

    class _FakePgUniqueError(Exception):
        sqlstate = "23505"
        diag = SimpleNamespace(constraint_name="uq_sync_envelopes_dataset_mutation_group_step")

    real_insert = store.db._insert_envelope_in_transaction
    real_list_rows = store.db._list_mutation_group_rows
    events: list[str] = []

    def fail_on_second_step(envelope, *, connection=None):
        if envelope.mutation_step == 1:
            events.append("raise_unique_step_1")
            raise BackendDatabaseError("duplicate mutation step") from _FakePgUniqueError()
        return real_insert(envelope, connection=connection)

    def trace_list_rows(dataset_id, mutation_group_id, *, connection=None):
        rows = real_list_rows(dataset_id, mutation_group_id, connection=connection)
        if "raise_unique_step_1" in events:
            events.append(f"recovery_lookup_rows={len(rows)}")
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(store.db, "_insert_envelope_in_transaction", fail_on_second_step)
        patch.setattr(store.db, "_list_mutation_group_rows", trace_list_rows)

        with store.db.backend.transaction() as outer_conn:
            outer_conn.set_trace_callback(
                lambda sql: events.append(sql.strip()) if "SAVEPOINT" in sql.upper() else None
            )
            try:
                store.db.put_conversation_keyword_intent(
                    dataset.dataset_id, "outer-marker", {"ok": True}, connection=outer_conn
                )
                with pytest.raises(BackendDatabaseError, match="duplicate mutation step"):
                    store.db.insert_envelopes_atomic(plan, connection=outer_conn)
                # Step 0 must be rolled back via SAVEPOINT without rolling back the outer transaction.
                assert real_list_rows(dataset.dataset_id, group_id, connection=outer_conn) == []
                assert store.db.get_conversation_keyword_intent(
                    dataset.dataset_id, "outer-marker", connection=outer_conn
                ) == {"ok": True}
            finally:
                outer_conn.set_trace_callback(None)

    assert events == [
        "SAVEPOINT sync_insert_envelopes_atomic",
        "raise_unique_step_1",
        "ROLLBACK TO SAVEPOINT sync_insert_envelopes_atomic",
        "RELEASE SAVEPOINT sync_insert_envelopes_atomic",
        "recovery_lookup_rows=0",
    ]
    assert store.list_mutation_group(dataset.dataset_id, group_id) == []
    assert store.get_conversation_keyword_intent(dataset.dataset_id, "outer-marker") == {"ok": True}

    # Verify a subsequent successful outer-connection insert releases the savepoint and commits cleanly.
    success_events: list[str] = []
    with store.db.backend.transaction() as outer_conn:
        outer_conn.set_trace_callback(
            lambda sql: success_events.append(sql.strip()) if "SAVEPOINT" in sql.upper() else None
        )
        try:
            inserted = store.db.insert_envelopes_atomic(plan, connection=outer_conn)
        finally:
            outer_conn.set_trace_callback(None)
    assert len(inserted) == 2
    assert success_events == [
        "SAVEPOINT sync_insert_envelopes_atomic",
        "RELEASE SAVEPOINT sync_insert_envelopes_atomic",
    ]
    assert len(store.list_mutation_group(dataset.dataset_id, group_id)) == 2
