from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces as workspaces_endpoint
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_DELETE_RATE_LIMIT,
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.Workspaces import runtime_bindings

_BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]
_URL = "/api/v1/workspaces/ws-runtime/runtime-bindings"


@pytest.fixture
def db(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[CharactersRAGDB]:
    if getattr(request, "param", "sqlite") == "postgres":
        yield request.getfixturevalue("postgres_db")
        return
    database = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        yield database
    finally:
        database.close_connection()


@pytest.fixture
def workspace_fastapi_app() -> FastAPI:
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")
    return app


@pytest.fixture
def workspace_client(workspace_fastapi_app: FastAPI, db: CharactersRAGDB) -> Iterator[TestClient]:
    async def _allow_rate_limit() -> None:
        return None

    workspace_fastapi_app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    workspace_fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    workspace_fastapi_app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit
    workspace_fastapi_app.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = _allow_rate_limit
    workspace_fastapi_app.dependency_overrides[WORKSPACES_DELETE_RATE_LIMIT] = _allow_rate_limit
    try:
        with TestClient(workspace_fastapi_app, raise_server_exceptions=False) as client:
            yield client
    finally:
        workspace_fastapi_app.dependency_overrides.pop(get_request_user, None)
        workspace_fastapi_app.dependency_overrides.pop(get_chacha_db_for_user, None)
        workspace_fastapi_app.dependency_overrides.pop(WORKSPACES_READ_RATE_LIMIT, None)
        workspace_fastapi_app.dependency_overrides.pop(WORKSPACES_WRITE_RATE_LIMIT, None)
        workspace_fastapi_app.dependency_overrides.pop(WORKSPACES_DELETE_RATE_LIMIT, None)


def _descriptor_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "binding_id": "acp-session-1",
        "binding_kind": "acp_session",
        "owner_domain": "acp",
        "locator_ref": "session-1",
        "label": "ACP Session",
        "status": "runtime_missing",
        "path_hint": "/Users/example/agent-workspace",
        "portability": "metadata_only",
        "metadata": {
            "agent": "codex",
            "absolute_root": "/Users/example/private/agent-workspace",
        },
    }
    payload.update(overrides)
    return payload


def test_workspace_runtime_binding_api_upserts_lists_gets_and_archives(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")

    response = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(),
    )
    assert response.status_code == 201
    created = response.json()
    assert created["binding_id"] == "acp-session-1"
    assert created["status"] == "runtime-missing"
    assert created["path_hint"] == "agent-workspace"
    assert created["metadata"] == {"agent": "codex", "absolute_root": "agent-workspace"}
    assert created["redaction_report"]["redacted_fields"] == [
        "metadata.absolute_root",
        "path_hint",
    ]
    assert "absolute_root" not in created
    assert [event["event_type"] for event in db.workspace_store.list_workspace_activity_events("ws-runtime", limit=5)] == [
        "runtime_binding.upserted"
    ]
    repeated = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(),
    )
    assert repeated.status_code == 201
    assert [event["event_type"] for event in db.workspace_store.list_workspace_activity_events("ws-runtime", limit=5)] == [
        "runtime_binding.upserted"
    ]

    listed = workspace_client.get(
        "/api/v1/workspaces/ws-runtime/runtime-bindings?binding_kind=acp_session"
    )
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["binding_id"] == "acp-session-1"
    path = "/api/v1/workspaces/ws-runtime/runtime-bindings"
    for params in ({"binding_kind": "repo"}, {"owner_domain": "mcp"}):
        assert workspace_client.get(path, params=params).json()["items"] == []

    fetched = workspace_client.get(
        "/api/v1/workspaces/ws-runtime/runtime-bindings/acp-session-1"
    )
    assert fetched.status_code == 200
    assert fetched.json()["owner_domain"] == "acp"

    deleted = workspace_client.delete(
        "/api/v1/workspaces/ws-runtime/runtime-bindings/acp-session-1"
    )
    assert deleted.status_code == 204
    assert workspace_client.get(path).json()["total"] == 0
    archived = workspace_client.get(path, params={"include_archived": True})
    assert archived.json()["items"][0]["status"] == "archived"
    events = db.workspace_store.list_workspace_activity_events("ws-runtime", limit=5)
    assert [event["event_type"] for event in events] == [
        "runtime_binding.archived",
        "runtime_binding.upserted",
    ]
    assert events[0]["resource_type"] == "workspace_runtime_binding"
    assert events[0]["resource_id"] == "acp-session-1"
    assert events[0]["metadata"] == {
        "binding_kind": "acp_session",
        "owner_domain": "acp",
        "status": "archived",
    }
    assert (
        workspace_client.get(
            "/api/v1/workspaces/ws-runtime/runtime-bindings/acp-session-1"
        ).status_code
        == 404
    )


def test_workspace_runtime_binding_api_rejects_unknown_binding_kind(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")

    response = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(binding_kind="unknown_runtime"),
    )

    assert response.status_code == 422


def test_workspace_runtime_binding_api_rejects_secret_metadata_key(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")

    response = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(metadata={"OPENAI_API_KEY": "sk-secret"}),
    )

    assert response.status_code == 422


def test_workspace_runtime_binding_api_rejects_client_redaction_report(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")

    response = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(
            redaction_report={"redacted": True, "redacted_fields": ["metadata.agent"]},
        ),
    )

    assert response.status_code == 422


@pytest.mark.parametrize("db", _BACKENDS, indirect=True)
def test_unchanged_post_normalizes_once_and_reads_one_prior_row(
    workspace_client: TestClient, db: CharactersRAGDB
) -> None:
    """An active retry is read-only and must preserve the initial redaction report."""
    store = db.workspace_store
    store.upsert_workspace("ws-runtime", "Runtime Workspace")
    payload = _descriptor_payload()
    initial = workspace_client.post(_URL, json=payload)
    assert initial.status_code == 201
    with (
        patch.object(
            runtime_bindings,
            "normalize_runtime_binding_payload",
            wraps=runtime_bindings.normalize_runtime_binding_payload,
        ) as normalize,
        patch.object(
            runtime_bindings,
            "normalize_runtime_binding_json_object",
            wraps=runtime_bindings.normalize_runtime_binding_json_object,
        ) as normalize_json,
        patch.object(
            store, "_get_workspace_runtime_binding_with_conn", wraps=store._get_workspace_runtime_binding_with_conn
        ) as inside,
    ):
        repeated = workspace_client.post(_URL, json=payload)
    assert repeated.status_code == 201
    assert repeated.json() == initial.json()
    assert len(store.list_workspace_activity_events("ws-runtime")) == 1
    fields = [call.kwargs["field_name"] for call in normalize_json.call_args_list]
    assert normalize.call_count == 1
    assert inside.call_count == 1
    assert fields.count("redaction_report") == 1
    assert fields.count("metadata") <= 2


@pytest.mark.parametrize("db", _BACKENDS, indirect=True)
@pytest.mark.parametrize("prior", ["absent", "active", "archived"])
def test_concurrent_equivalent_posts_emit_one_transition(
    workspace_client: TestClient,
    db: CharactersRAGDB,
    prior: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Start two storage transactions together after any endpoint reads have finished."""
    store = db.workspace_store
    store.upsert_workspace("ws-runtime", "Runtime Workspace")
    if prior != "absent":
        store.upsert_workspace_runtime_binding("ws-runtime", _descriptor_payload())
    if prior == "archived":
        store.archive_workspace_runtime_binding("ws-runtime", "acp-session-1")
    expected_version = {"absent": 1, "active": 2, "archived": 3}[prior]
    ready = Barrier(2, timeout=15)
    calls = count()
    transaction = db.transaction

    def start_together(*args: Any, **kwargs: Any) -> Any:
        # Activity writes use their own later transactions.
        if next(calls) < 2:
            ready.wait()
        return transaction(*args, **kwargs)

    def post(status: str) -> tuple[int, dict[str, Any]]:
        with TestClient(workspace_client.app) as client:
            response = client.post(_URL, json=_descriptor_payload(status=status))
            return response.status_code, response.json()

    monkeypatch.setattr(db, "transaction", start_together)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(post, ["inspect_only", "inspect-only"]))

    assert [status for status, _ in results] == [201, 201]
    assert [body["version"] for _, body in results] == [expected_version] * 2
    assert results[0][1] == results[1][1]
    events = store.list_workspace_activity_events("ws-runtime")
    assert [event["event_type"] for event in events] == ["runtime_binding.upserted"]
    assert events[0]["metadata"]["status"] == "inspect-only"


@pytest.mark.parametrize("db", _BACKENDS, indirect=True)
def test_direct_storage_validates_raw_input_and_derives_redaction(db: CharactersRAGDB) -> None:
    """Supplying serialized fields cannot bypass raw validation or author a report."""
    store = db.workspace_store
    store.upsert_workspace("ws-runtime", "Runtime Workspace")
    forged = {"redacted": False, "redacted_fields": [], "rejected_fields": []}
    payload = _descriptor_payload(redaction_report=forged, redaction_report_json="{}", metadata_json="{}")
    with pytest.raises(InputError):
        store.upsert_workspace_runtime_binding("ws-runtime", {**payload, "metadata": {"api_key": "invalid"}})
    with pytest.raises(InputError):
        store.upsert_workspace_runtime_binding("ws-runtime", {**payload, "status": "archived"})
    with pytest.raises(InputError, match="exceeds"):
        oversized = {"absolute_root": "/" + "x" * 16384 + "/project"}
        store.upsert_workspace_runtime_binding("ws-runtime", {**payload, "metadata": oversized})
    saved = store.upsert_workspace_runtime_binding("ws-runtime", payload)
    assert saved["version"] == 1
    assert saved["metadata"]["absolute_root"] == "agent-workspace"
    assert saved["redaction_report"]["redacted_fields"] == ["metadata.absolute_root", "path_hint"]
    assert "/Users/" not in repr(saved)
    assert store.upsert_workspace_runtime_binding("ws-runtime", payload) == saved


def test_mutating_request_fields_cannot_replace_validated_redactions(db: CharactersRAGDB) -> None:
    """A trusted snapshot must be independent from mutable Pydantic fields and dictionaries."""
    from tldw_Server_API.app.api.v1.schemas.workspace_schemas import WorkspaceRuntimeBindingDescriptorUpsertRequest

    store = db.workspace_store
    store.upsert_workspace("ws-runtime", "Runtime Workspace")
    request = WorkspaceRuntimeBindingDescriptorUpsertRequest(**_descriptor_payload())
    exposed = request.normalized_payload()
    exposed["redaction_report"]["redacted_fields"].clear()
    request.metadata["absolute_root"] = "/private/changed"
    request.path_hint = "/private/changed"
    assert request.normalized_payload()["redaction_report"]["redacted_fields"] == [
        "metadata.absolute_root",
        "path_hint",
    ]
    saved, changed = store.upsert_validated_workspace_runtime_binding(
        "ws-runtime",
        request.validated_descriptor,
        user_id="1",
    )
    assert changed is True
    assert saved["metadata"]["absolute_root"] == "agent-workspace"
    assert saved["path_hint"] == "agent-workspace"
    assert saved["redaction_report"]["redacted_fields"] == ["metadata.absolute_root", "path_hint"]
    with pytest.raises(InputError):
        store.upsert_validated_workspace_runtime_binding("ws-runtime", exposed)


def test_runtime_binding_response_payload_normalizes_naive_datetimes() -> None:
    """PostgreSQL naive UTC datetimes normalize consistently across all response consumers."""
    from datetime import datetime

    payload = runtime_bindings.runtime_binding_response_payload(
        {
            "binding_id": "acp-session-1",
            "workspace_id": "ws-runtime",
            "metadata_json": "{}",
            "redaction_report_json": "{}",
            "created_at": datetime(2026, 12, 28, 12, 34, 56, 789000),
            "updated_at": datetime(2026, 12, 28, 12, 35, 0, 123000),
        }
    )
    assert payload["created_at"] == "2026-12-28T12:34:56.789Z"
    assert payload["updated_at"] == "2026-12-28T12:35:00.123Z"


def test_workspace_runtime_binding_api_rejects_archived_status_on_upsert(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")

    response = workspace_client.post(
        "/api/v1/workspaces/ws-runtime/runtime-bindings",
        json=_descriptor_payload(status="archived"),
    )

    assert response.status_code == 422


def test_workspace_runtime_binding_api_returns_404_for_missing_workspace(
    workspace_client: TestClient,
) -> None:
    response = workspace_client.post(
        "/api/v1/workspaces/missing/runtime-bindings",
        json=_descriptor_payload(),
    )

    assert response.status_code == 404


def test_workspace_runtime_binding_api_rejects_writes_to_archived_workspace(
    workspace_client: TestClient,
    db: CharactersRAGDB,
) -> None:
    workspace = db.workspace_store.upsert_workspace("ws-archived", "Archived Workspace")
    db.workspace_store.update_workspace("ws-archived", {"archived": True}, expected_version=workspace["version"])

    response = workspace_client.post(
        "/api/v1/workspaces/ws-archived/runtime-bindings",
        json=_descriptor_payload(),
    )

    assert response.status_code == 409


def test_runtime_binding_list_reads_each_table_once_off_loop(
    workspace_client: TestClient,
    workspace_fastapi_app: FastAPI,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real SQL and both normalized filters through the mounted route."""
    db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")
    path = "/api/v1/workspaces/ws-runtime/runtime-bindings"
    created = workspace_client.post(path, json=_descriptor_payload())
    assert created.status_code == 201, created.text
    loop_threads: list[int] = []
    reads: list[tuple[str, int]] = []
    execute = db.execute_query

    async def record_loop() -> None:
        loop_threads.append(threading.get_ident())

    def record_query(query: str, *args: Any, **kwargs: Any) -> Any:
        tokens = query.lower().split()
        if tokens and tokens[0] == "select" and "from" in tokens:
            reads.append((tokens[tokens.index("from") + 1], threading.get_ident()))
        return execute(query, *args, **kwargs)

    workspace_fastapi_app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = record_loop
    monkeypatch.setattr(db, "execute_query", record_query)
    response = workspace_client.get(path, params={"binding_kind": " ACP_SESSION ", "owner_domain": " AcP ", "limit": 1})

    assert response.status_code == 200, response.text
    assert response.json() == {"workspace_id": "ws-runtime", "items": [created.json()], "total": 1}
    assert [table for table, _ in reads] == ["workspaces", "workspace_runtime_bindings"]
    assert loop_threads and all(thread not in loop_threads for _, thread in reads)


@pytest.mark.parametrize("field", ["binding_kind", "owner_domain"])
@pytest.mark.parametrize("exists", [False, True])
def test_runtime_binding_list_checks_workspace_before_filter(
    workspace_client: TestClient, db: CharactersRAGDB, field: str, exists: bool
) -> None:
    if exists:
        db.workspace_store.upsert_workspace("ws-runtime", "Runtime Workspace")
    response = workspace_client.get("/api/v1/workspaces/ws-runtime/runtime-bindings", params={field: "unsupported"})

    if exists:
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["code"] == "workspace_runtime_binding_filter_invalid"
        assert detail["details"]["field"] == field
    else:
        assert response.status_code == 404
        assert response.json()["detail"] == "Workspace not found"
