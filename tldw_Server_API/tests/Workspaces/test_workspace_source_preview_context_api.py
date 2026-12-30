from __future__ import annotations

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces as workspaces_endpoint
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class _MediaPreviewDB:
    def __init__(
        self,
        rows: dict[int, dict[str, Any]],
        chunks: dict[int, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.rows = rows
        self.chunks = chunks or {}

    def get_media_by_id(
        self,
        media_id: int,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        _ = (include_deleted, include_trash)
        row = self.rows.get(media_id)
        return dict(row) if row else None

    def get_media_status_by_id(
        self,
        media_id: int,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        row = self.get_media_by_id(
            media_id,
            include_deleted=include_deleted,
            include_trash=include_trash,
        )
        if row is None:
            return None
        content = str(row.pop("content", "") or "")
        row.setdefault("has_content", bool(content.strip()))
        return row

    def has_unvectorized_chunks(self, media_id: int) -> bool:
        return bool(self.chunks.get(media_id))

    def get_unvectorized_chunks_in_range(
        self,
        media_id: int,
        start_index: int,
        end_index: int,
    ) -> list[dict[str, Any]]:
        return [
            dict(chunk)
            for chunk in self.chunks.get(media_id, [])
            if start_index <= int(chunk.get("chunk_index", -1)) <= end_index
        ]


class _JobManagerDouble:
    def __init__(self, jobs: list[dict[str, Any]] | None = None) -> None:
        self.jobs = jobs or []

    def list_jobs(self, **kwargs: Any) -> list[dict[str, Any]]:
        _ = kwargs
        return list(self.jobs)


@pytest.fixture
def workspace_preview_db(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    db.workspace_store.upsert_workspace("ws-preview", "Preview Workspace")
    db.workspace_store.add_workspace_source(
        "ws-preview",
        {
            "id": "src-ready",
            "media_id": 1,
            "title": "Ready source",
            "source_type": "pdf",
            "url": "https://example.test/ready.pdf",
            "position": 0,
            "selected": True,
        },
    )
    db.workspace_store.add_workspace_source(
        "ws-preview",
        {
            "id": "src-pending",
            "media_id": 2,
            "title": "Pending source",
            "source_type": "web",
            "position": 1,
            "selected": True,
        },
    )
    db.workspace_store.add_workspace_source(
        "ws-preview",
        {
            "id": "src-missing",
            "media_id": 99,
            "title": "Missing source",
            "source_type": "docx",
            "position": 2,
            "selected": False,
        },
    )
    return db


@pytest.fixture
def workspace_preview_app():
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")
    return app


async def _allow_rate_limit() -> None:
    return None


async def _user() -> SimpleNamespace:
    return SimpleNamespace(id=1, username="testuser", email="test@example.com", roles=["admin"], is_admin=True)


async def _provider_ready_service_capabilities(
    *,
    workspace_id: str,
    user_id: int | str | None,
) -> dict[str, Any]:
    _ = (workspace_id, user_id)
    return {
        "workspace_services": {
            "provider": {
                "state": "available",
                "reason_code": None,
                "management_surface": "model_settings",
            }
        }
    }


def _install_overrides(
    app: Any,
    db: CharactersRAGDB,
    media_db: Any | None,
    jobs: list[dict[str, Any]] | None = None,
) -> None:
    async def _media_db() -> AsyncGenerator[Any | None, None]:
        yield media_db

    app.dependency_overrides[get_request_user] = _user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = _media_db
    app.dependency_overrides[workspaces_endpoint.try_get_workspace_job_manager] = lambda: _JobManagerDouble(jobs)
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit
    app.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = _allow_rate_limit


def _clear_overrides(app: Any) -> None:
    app.dependency_overrides.pop(get_request_user, None)
    app.dependency_overrides.pop(get_chacha_db_for_user, None)
    app.dependency_overrides.pop(try_get_media_db_for_user, None)
    app.dependency_overrides.pop(workspaces_endpoint.try_get_workspace_job_manager, None)
    app.dependency_overrides.pop(WORKSPACES_READ_RATE_LIMIT, None)
    app.dependency_overrides.pop(WORKSPACES_WRITE_RATE_LIMIT, None)


def _media_db() -> _MediaPreviewDB:
    large_text = (
        "Research workspace captured content starts here. "
        "This text is intentionally long enough to prove preview truncation. "
        "The endpoint must not return unbounded document bodies in page shell responses."
    )
    return _MediaPreviewDB(
        {
            1: {
                "id": 1,
                "title": "Ready source",
                "type": "pdf",
                "content": large_text,
                "chunking_status": "completed",
                "vector_processing": 1,
            },
            2: {
                "id": 2,
                "title": "Pending source",
                "type": "web",
                "content": "",
                "chunking_status": "",
                "vector_processing": 0,
            },
        },
        chunks={
            1: [
                {
                    "chunk_index": 0,
                    "uuid": "chunk-ready-0",
                    "chunk_text": "First chunk with citeable evidence.",
                    "start_char": 0,
                    "end_char": 35,
                    "chunk_type": "text",
                },
                {
                    "chunk_index": 1,
                    "uuid": "chunk-ready-1",
                    "chunk_text": "Second chunk with another evidence point.",
                    "start_char": 36,
                    "end_char": 78,
                    "chunk_type": "text",
                },
            ]
        },
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "suffix",
    ["", "/sources", "/artifacts", "/notes", "/sources/src-ready/preview"],
)
@pytest.mark.parametrize("expected_user_id", ["2", " "])
def test_workspace_content_reads_reject_stale_expected_user(
    workspace_preview_app,
    workspace_preview_db,
    suffix: str,
    expected_user_id: str,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with (
            patch.object(
                workspace_preview_db.workspace_store,
                "get_workspace",
                wraps=workspace_preview_db.workspace_store.get_workspace,
            ) as workspace_read,
            TestClient(workspace_preview_app) as client,
        ):
            response = client.get(
                f"/api/v1/workspaces/ws-preview{suffix}",
                headers={"X-TLDW-Expected-User-ID": expected_user_id},
            )
        assert response.status_code == 412
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["detail"]["code"] == "request_config_scope_changed"
        workspace_read.assert_not_called()
    finally:
        _clear_overrides(workspace_preview_app)


@pytest.mark.integration
@pytest.mark.parametrize(
    "suffix",
    ["", "/sources", "/artifacts", "/notes", "/sources/src-ready/preview"],
)
@pytest.mark.parametrize("expected_user_id", [None, "1"])
def test_workspace_content_reads_accept_current_or_unasserted_user(
    workspace_preview_app,
    workspace_preview_db,
    suffix: str,
    expected_user_id: str | None,
):
    workspace_preview_db.workspace_store.add_workspace_artifact(
        "ws-preview", {"id": "draft", "title": "Workspace draft", "artifact_type": "summary"},
    )
    workspace_preview_db.workspace_store.add_workspace_note(
        "ws-preview", {"title": "Workspace note", "content": "Evidence to review"},
    )
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with TestClient(workspace_preview_app) as client:
            response = client.get(
                f"/api/v1/workspaces/ws-preview{suffix}",
                headers={"X-TLDW-Expected-User-ID": expected_user_id}
                if expected_user_id is not None else {},
            )
        assert response.status_code == 200, response.text
        payload = response.json()
        if suffix == "":
            assert (payload["id"], payload["name"]) == ("ws-preview", "Preview Workspace")
        elif suffix == "/sources":
            assert [source["id"] for source in payload] == ["src-ready", "src-pending", "src-missing"]
        elif suffix == "/artifacts":
            assert [artifact["title"] for artifact in payload] == ["Workspace draft"]
        elif suffix == "/notes":
            assert [note["content"] for note in payload] == ["Evidence to review"]
        else:
            assert (payload["workspace_id"], payload["source_id"], payload["media_id"]) == (
                "ws-preview", "src-ready", 1,
            )
            assert payload["text_preview"].startswith("Research workspace captured content starts here.")
            assert any(
                snippet["kind"] == "chunk" and snippet["text"] == "First chunk with citeable evidence."
                for snippet in payload["snippets"]
            )
    finally:
        _clear_overrides(workspace_preview_app)


@pytest.mark.integration
@pytest.mark.parametrize("method", ["POST", "PUT"])
@pytest.mark.parametrize("expected_user_id", ["2", None, "1"])
def test_workspace_artifact_writes_validate_expected_user(
    workspace_preview_app,
    workspace_preview_db,
    method: str,
    expected_user_id: str | None,
):
    store = workspace_preview_db.workspace_store
    workspace_id = "ws-preview"
    path = f"/api/v1/workspaces/{workspace_id}/artifacts"
    create = {"id": "draft", "artifact_type": "summary", "title": "Original draft"}
    if method == "PUT":
        artifact = store.add_workspace_artifact(workspace_id, create)
        path += "/draft"
        body = {"title": "Updated draft", "version": artifact["version"]}
    else:
        body = create
    before = store.list_workspace_artifacts(workspace_id)
    headers = {"X-TLDW-Expected-User-ID": expected_user_id} if expected_user_id is not None else {}
    _install_overrides(workspace_preview_app, workspace_preview_db, None)
    try:
        with patch.object(store, "get_workspace", wraps=store.get_workspace) as workspace_read:
            with TestClient(workspace_preview_app) as client:
                response = client.request(method, path, json=body, headers=headers)
        if expected_user_id == "2":
            assert response.status_code == 412, response.text
            assert response.headers["cache-control"] == "no-store"
            assert response.json()["detail"]["code"] == "request_config_scope_changed"
            workspace_read.assert_not_called()
            assert store.list_workspace_artifacts(workspace_id) == before
        else:
            assert response.status_code == (201 if method == "POST" else 200), response.text
            [saved] = store.list_workspace_artifacts(workspace_id)
            assert saved["title"] == body["title"]
    finally:
        _clear_overrides(workspace_preview_app)


@pytest.mark.integration
def test_workspace_context_combines_sources_readiness_capabilities_and_preview_refs(
    workspace_preview_app,
    workspace_preview_db,
    monkeypatch,
):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.service_capabilities.collect_workspace_service_capabilities",
        _provider_ready_service_capabilities,
        raising=True,
    )
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/context")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["workspace_id"] == "ws-preview"
    assert payload["workspace_kind"] == "research_workspace"
    assert payload["workspace"]["id"] == "ws-preview"
    assert payload["sources"]["summary"]["total"] == 3
    assert payload["partial_errors"] == []

    sources = {source["id"]: source for source in payload["sources"]["items"]}
    assert sources["src-ready"]["state"] == "queryable"
    assert sources["src-ready"]["readiness"]["citation_ready"] is True
    assert sources["src-ready"]["preview"] == {
        "available": True,
        "detail_href": "/api/v1/workspaces/ws-preview/sources/src-ready/preview",
        "snippet_count": None,
        "total_chars": None,
        "unavailable_reason": None,
    }

    assert sources["src-pending"]["state"] == "extracting"
    assert sources["src-pending"]["preview"]["available"] is False
    assert sources["src-pending"]["preview"]["unavailable_reason"] == "extraction_pending"
    assert payload["capabilities"]["allowed_actions"]["ask_grounded_questions"]["allowed"] is True
    assert payload["services"]["mcp"]["management_surface"] == "mcp_hub"


@pytest.mark.integration
def test_workspace_context_includes_attached_primary_root(
    workspace_preview_app,
    tmp_path,
    monkeypatch,
):
    db = CharactersRAGDB(db_path=str(tmp_path / "project-context-chacha.db"), client_id="user-1")
    db.workspace_store.upsert_workspace("ws-project-context", "Project Workspace")
    db.workspace_store.upsert_workspace_primary_root(
        "ws-project-context",
        {
            "root_id": "root-1",
            "backend": "host_local",
            "display_name": "Local project",
            "absolute_root": "/Users/researcher/local-project",
            "root_state": "attached",
            "indexing_state": "ready",
            "mcp_trust_state": "trusted",
        },
    )

    async def _service_capabilities(*, workspace_id: str, user_id: int | str | None) -> dict[str, Any]:
        _ = (workspace_id, user_id)
        return {
            "workspace_services": {
                "preview": {"state": "available", "reason_code": None},
            },
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.service_capabilities.collect_workspace_service_capabilities",
        _service_capabilities,
        raising=True,
    )
    _install_overrides(workspace_preview_app, db, _MediaPreviewDB({}))
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-project-context/context")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["workspace_profile"] == "project"
    assert payload["workspace_kind"] == "project_workspace"
    assert payload["project_root"]["state"] == "attached"
    assert payload["project_root"]["backend"] == "host_local"
    assert payload["project_root"]["display_name"] == "Local project"
    assert payload["project_root"]["path_hint"] == "Local project"
    assert payload["allowed_actions"]["write_files"]["allowed"] is True


@pytest.mark.integration
def test_workspace_context_reports_jobs_partial_error_when_jobs_manager_unavailable(
    workspace_preview_app,
    workspace_preview_db,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    workspace_preview_app.dependency_overrides[
        workspaces_endpoint.try_get_workspace_job_manager
    ] = lambda: None
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/context")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert {
        "scope": "jobs",
        "code": "jobs_unavailable",
        "message": "Jobs service is unavailable; in-flight ingestion progress may be incomplete.",
    } in payload["partial_errors"]


@pytest.mark.integration
def test_workspace_context_filters_active_jobs_to_workspace_sources(
    workspace_preview_app,
    workspace_preview_db,
):
    jobs = [
        {
            "id": 101,
            "uuid": "uuid-matched",
            "status": "processing",
            "job_type": "workspace_source_ingest",
            "progress_percent": 55,
            "progress_message": "Chunking ready source",
            "error_code": "unsafe/error code with spaces",
            "payload": {"workspace_id": "ws-preview", "media_id": 1},
        },
        {
            "id": 102,
            "uuid": "uuid-wrong-workspace",
            "status": "processing",
            "job_type": "workspace_source_ingest",
            "progress_percent": 60,
            "progress_message": "Processing matching media in another workspace",
            "payload": {"workspace_id": "ws-other", "media_id": 1},
        },
        {
            "id": 202,
            "uuid": "uuid-unrelated",
            "status": "processing",
            "job_type": "workspace_source_ingest",
            "progress_percent": 20,
            "progress_message": "Processing another workspace source",
            "payload": {"media_id": 777},
        },
        {
            "id": 203,
            "uuid": "uuid-missing-workspace-id",
            "status": "processing",
            "job_type": "workspace_source_ingest",
            "progress_percent": 35,
            "progress_message": "Processing matching media without workspace scope",
            "payload": {"media_id": 1},
        },
        {
            "id": 303,
            "uuid": "uuid-finished",
            "status": "completed",
            "job_type": "workspace_source_ingest",
            "progress_percent": 100,
            "payload": {"media_id": 1},
        },
    ]
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db(), jobs)
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/context")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [job["uuid"] for job in payload["active_jobs"]] == ["uuid-matched"]
    assert payload["active_jobs"][0]["error_code"] is None


@pytest.mark.unit
def test_workspace_job_status_payload_truncates_safe_error_code() -> None:
    safe_code = "a" * 200

    payload = workspaces_endpoint._job_status_payload({"error_code": safe_code})

    assert payload["error_code"] == "a" * 128


@pytest.mark.integration
def test_workspace_context_reports_partial_error_when_media_db_unavailable(
    workspace_preview_app,
    workspace_preview_db,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, None)
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/context")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["sources"]["summary"]["missing"] == 3
    assert payload["partial_errors"] == [
        {
            "scope": "sources",
            "code": "media_db_unavailable",
            "message": "Media database is unavailable; source readiness is conservative.",
        }
    ]


@pytest.mark.integration
def test_workspace_source_preview_returns_bounded_content_and_chunk_evidence(
    workspace_preview_app,
    workspace_preview_db,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get(
                "/api/v1/workspaces/ws-preview/sources/src-ready/preview?max_chars=60&chunk_limit=2"
            )
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["source_id"] == "src-ready"
    assert payload["media_id"] == 1
    assert payload["preview_mode"] == "available"
    assert payload["content_available"] is True
    assert payload["text_total_chars"] > 60
    assert len(payload["text_preview"]) == 60
    assert payload["text_truncated"] is True
    assert payload["readiness"]["citation_ready"] is True

    snippets = payload["snippets"]
    assert snippets[0]["kind"] == "content_excerpt"
    assert snippets[0]["text"] == payload["text_preview"]
    assert snippets[1] == {
        "id": "chunk-ready-0",
        "source_id": "src-ready",
        "media_id": 1,
        "kind": "chunk",
        "text": "First chunk with citeable evidence.",
        "start_char": 0,
        "end_char": 35,
        "chunk_index": 0,
        "chunk_uuid": "chunk-ready-0",
        "chunk_type": "text",
    }


@pytest.mark.integration
def test_workspace_source_preview_reports_pending_extraction(
    workspace_preview_app,
    workspace_preview_db,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/sources/src-pending/preview")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["preview_mode"] == "pending"
    assert payload["content_available"] is False
    assert payload["unavailable_reason"] == "extraction_pending"
    assert payload["text_preview"] is None
    assert payload["snippets"] == []


@pytest.mark.integration
def test_workspace_source_preview_reports_missing_media(
    workspace_preview_app,
    workspace_preview_db,
):
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/ws-preview/sources/src-missing/preview")
    finally:
        _clear_overrides(workspace_preview_app)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["preview_mode"] == "missing_media"
    assert payload["content_available"] is False
    assert payload["unavailable_reason"] == "media_not_found"
    assert payload["readiness"]["text_extracted"] is False


@pytest.mark.integration
@pytest.mark.parametrize(
    ("workspace", "source", "version", "expected"),
    [
        ("ws-preview", "src-ready", 1, 200),
        ("ws-preview", "src-ready", 7, 404),
        ("ws-preview", "src-ready", 0, 422),
        ("ws-preview", "foreign-source", 1, 404),
        ("foreign-workspace", "src-ready", 1, 404),
        ("removed-workspace", "src-ready", 1, 404),
    ],
)
def test_workspace_pinned_preview_checks_membership_before_version_read(
    workspace_preview_app,
    workspace_preview_db,
    workspace,
    source,
    version,
    expected,
):
    if workspace == "removed-workspace":
        workspace_preview_db.workspace_store.delete_workspace("ws-preview", workspace_preview_db.workspace_store.get_workspace("ws-preview")["version"])
        workspace = "ws-preview"
    db = _media_db()
    calls = []

    def get_version(media_id, version_number=None, include_content=True):
        calls.append((media_id, version_number, include_content))
        return {"version_number": 1, "content": "old snapshot"} if version_number == 1 else None

    db.get_document_version = get_version
    _install_overrides(workspace_preview_app, workspace_preview_db, db)
    try:
        with TestClient(workspace_preview_app, raise_server_exceptions=False) as client:
            response = client.get(f"/api/v1/workspaces/{workspace}/sources/{source}/preview?version_number={version}")
    finally:
        _clear_overrides(workspace_preview_app)
    assert response.status_code == expected, response.text
    if expected == 200:
        payload = response.json()
        assert payload["document_version_number"] == 1
        assert payload["text_preview"] == "old snapshot"
        assert all(item["kind"] != "chunk" for item in payload["snippets"])
    if (
        expected in {200, 404}
        and workspace == "ws-preview"
        and source == "src-ready"
        and workspace_preview_db.workspace_store.get_workspace(workspace)
    ):
        assert calls == [(1, version, True)]
    else:
        assert calls == []


@pytest.mark.integration
def test_preview_reads_one_keyed_source_in_a_large_workspace(workspace_preview_app, workspace_preview_db):
    """A preview must never enumerate unrelated workspace sources."""
    from unittest.mock import patch

    store = workspace_preview_db.workspace_store
    with workspace_preview_db.transaction():
        for index in range(250):
            store.add_workspace_source("ws-preview", {"id": f"extra-{index}", "media_id": index + 100})
    _install_overrides(workspace_preview_app, workspace_preview_db, _media_db())
    try:
        with (
            patch.object(store, "get_workspace_source", wraps=store.get_workspace_source) as keyed,
            patch.object(store, "list_workspace_sources", wraps=store.list_workspace_sources) as listed,
            TestClient(workspace_preview_app) as client,
        ):
            response = client.get("/api/v1/workspaces/ws-preview/sources/src-ready/preview?max_chars=1&chunk_limit=0")
    finally:
        _clear_overrides(workspace_preview_app)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["source_id"] == "src-ready"
    assert len(payload["text_preview"]) == 1
    assert payload["text_total_chars"] > 1
    listed.assert_not_called()
    keyed.assert_called_once_with("ws-preview", "src-ready")


@pytest.mark.integration
@pytest.mark.parametrize("source_id", ["missing", "foreign"])
def test_preview_rejects_unknown_or_other_workspace_sources_before_media_reads(
    workspace_preview_app, workspace_preview_db, monkeypatch, source_id
):
    """A matching source ID in another workspace does not authorize the preview."""
    store = workspace_preview_db.workspace_store
    store.upsert_workspace("ws-other", "Other")
    store.add_workspace_source("ws-other", {"id": "foreign", "media_id": 1})
    media = _media_db()
    monkeypatch.setattr(media, "get_media_status_by_id", lambda *a, **kw: pytest.fail("read foreign media"))
    _install_overrides(workspace_preview_app, workspace_preview_db, media)
    try:
        with TestClient(workspace_preview_app) as client:
            response = client.get(f"/api/v1/workspaces/ws-preview/sources/{source_id}/preview")
    finally:
        _clear_overrides(workspace_preview_app)
    assert response.status_code == 404
    assert response.json()["detail"] == "Workspace source not found"


@pytest.mark.integration
def test_preview_limits_native_rows_before_materialization(
    workspace_preview_app, workspace_preview_db, monkeypatch, tmp_path
):
    """Inspect the head, pinned version and evidence text at the DB cursor boundary."""
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository

    media = MediaDatabase(db_path=str(tmp_path / "preview.db"), client_id="1")
    body = "🌱" * 530_000 + "最後"
    evidence = "🍃" * 20_000
    reads = []
    chunk_queries = []
    execute = media.execute_query

    def record_query(query, params=None, **kwargs):
        cursor = execute(query, params, **kwargs)
        if "unvectorizedmediachunks" in query.lower():
            chunk_queries.append(query)

        def record(row):
            if row is not None:
                for key, value in dict(row).items():
                    if key in {"content", "chunk_text"}:
                        reads.append((key, len(value)))
            return row

        return SimpleNamespace(
            fetchone=lambda: record(cursor.fetchone()),
            fetchall=lambda: [record(row) for row in cursor.fetchall()],
        )

    try:
        media_id, _, _ = MediaRepository.from_legacy_db(media).add_text_media(
            title="Large", media_type="text", content=body, owner_user_id=1
        )
        assert media_id == 1
        media.process_unvectorized_chunks(
            media_id,
            [
                {
                    "text": evidence,
                    "chunk_index": 0,
                    "start_char": 42,
                    "end_char": 42 + len(evidence),
                    "chunk_type": "text",
                }
            ],
        )
        monkeypatch.setattr(media, "execute_query", record_query)
        _install_overrides(workspace_preview_app, workspace_preview_db, media)
        route = "/api/v1/workspaces/ws-preview/sources/src-ready/preview"
        with TestClient(workspace_preview_app) as client:
            for query in ("chunk_limit=0", "version_number=1&chunk_limit=3"):
                reads.clear()
                response = client.get(f"{route}?max_chars=1&{query}")
                assert response.status_code == 200, response.text
                preview = response.json()
                assert preview["text_preview"] == "🌱"
                assert preview["text_total_chars"] == len(body)
                assert preview["text_truncated"] is True
                assert preview["snippets"][0]["end_char"] == 1
                assert chunk_queries == []
                assert reads == [("content", 1)]

            reads.clear()
            response = client.get(f"{route}?max_chars=7&chunk_limit=1")
            assert response.status_code == 200, response.text
            snippet = response.json()["snippets"][1]
            assert snippet["text"] == evidence[:7]
            assert (snippet["start_char"], snippet["end_char"]) == (42, 49)
            assert snippet["id"] == snippet["chunk_uuid"]
            assert snippet["chunk_index"] == 0
            assert snippet["chunk_type"] == "text"
            assert len(chunk_queries) == 1
            assert reads == [("content", 7), ("chunk_text", 7)]
    finally:
        _clear_overrides(workspace_preview_app)
        media.close_connection()


@pytest.mark.postgres
@pytest.mark.integration
def test_preview_postgres_keeps_leading_whitespace_and_excludes_trashed_pins(pg_restricted_backend):
    """The whole document determines availability even when the visible prefix is blank."""
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Workspaces.source_preview import build_workspace_source_preview

    with scoped_context(user_id=341):
        db = MediaDatabase(":memory:", client_id="341", backend=pg_restricted_backend)
        try:
            text = "\u2003\t漢🌱"
            media_id, _, _ = db.add_media_with_keywords(
                title="Unicode preview",
                media_type="text",
                content=text,
                owner_user_id=341,
                url="https://fixture.invalid/preview",
                visibility="personal",
            )
            db.process_unvectorized_chunks(
                media_id, [{"text": "漢🌱", "chunk_index": 0, "start_char": 2, "end_char": 4}]
            )
            kwargs = {
                "workspace_id": "preview",
                "source": {"id": "src", "media_id": media_id},
                "source_status": {},
                "media_db": db,
                "max_chars": 1,
                "chunk_limit": 1,
            }
            preview = build_workspace_source_preview(**kwargs)
            assert preview["text_preview"] == text[:1]
            assert preview["text_total_chars"] == len(text)
            assert preview["snippets"][1]["text"] == "漢"
            assert preview["snippets"][1]["end_char"] == 3
            pinned = build_workspace_source_preview(**kwargs, version_number=1)
            assert pinned["text_preview"] == text[:1]
            assert pinned["text_total_chars"] == len(text)
            assert db.mark_as_trash(media_id)
            assert not build_workspace_source_preview(**kwargs, version_number=1)["content_available"]
        finally:
            db.release_context_connection()


@pytest.mark.unit
def test_preview_prefers_bounded_reader_and_clips_oversized_adapter_results():
    """A lightweight reader receives both limits and cannot expand citation text."""
    from tldw_Server_API.app.core.Workspaces.source_preview import build_workspace_source_preview

    calls = []

    def excerpt(media_id, *, max_chars, version_number):
        calls.append((media_id, max_chars, version_number))
        return "abcd", 11

    def chunks(media_id, start_index, end_index, *, max_chars):
        calls.append((media_id, start_index, end_index, max_chars))
        return [{"chunk_text": "evidence", "start_char": 8, "end_char": 16}]

    reader = SimpleNamespace(get_media_preview_excerpt=excerpt, get_unvectorized_chunk_excerpts=chunks)
    preview = build_workspace_source_preview(
        workspace_id="preview",
        source={"id": "src", "media_id": 1},
        source_status={},
        media_db=reader,
        max_chars=3,
        chunk_limit=1,
    )
    assert calls == [(1, 3, None), (1, 0, 0, 3)]
    assert preview["text_preview"] == "abc"
    assert preview["text_total_chars"] == 11
    assert preview["snippets"][1]["text"] == "evi"
    assert preview["snippets"][1]["end_char"] == 11


@pytest.mark.integration
def test_preview_keeps_leading_whitespace_chunk_and_skips_blank_chunks(tmp_path):
    """Non-blank chunks with leading whitespace >= max_chars remain visible while blank chunks are skipped."""
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
    from tldw_Server_API.app.core.Workspaces.source_preview import build_workspace_source_preview

    media = MediaDatabase(db_path=str(tmp_path / "whitespace_chunks.db"), client_id="1")
    try:
        media_id, _, _ = MediaRepository.from_legacy_db(media).add_text_media(
            title="Whitespace chunks", media_type="text", content="\u2003\t漢🌱", owner_user_id=1
        )
        media.process_unvectorized_chunks(
            media_id,
            [
                {"text": "   \t  ", "chunk_index": 0, "start_char": 0, "end_char": 6, "chunk_type": "text"},
                {"text": "\u2003\t漢🌱", "chunk_index": 1, "start_char": 6, "end_char": 10, "chunk_type": "text"},
            ],
        )
        preview = build_workspace_source_preview(
            workspace_id="preview",
            source={"id": "src", "media_id": media_id},
            source_status={},
            media_db=media,
            max_chars=1,
            chunk_limit=2,
        )
        chunk_snippets = [s for s in preview["snippets"] if s["kind"] == "chunk"]
        assert len(chunk_snippets) == 1
        assert chunk_snippets[0]["chunk_index"] == 1
        assert chunk_snippets[0]["text"] == "\u2003"
        assert (chunk_snippets[0]["start_char"], chunk_snippets[0]["end_char"]) == (6, 7)
    finally:
        media.close_connection()
