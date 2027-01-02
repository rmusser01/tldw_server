"""End-to-end SQLite/PostgreSQL Jobs acceptance for shared Workspace clones."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps, auth_deps
from tldw_Server_API.app.api.v1.endpoints import sharing
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_media_by_id,
    get_media_repository,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.clone_snapshot_repository import (
    OperationOwnedMediaPublicationState,
)
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import SLIDES_ARCHIVE_EXACT_FIELDS
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Sharing.shared_workspace_access_service import (
    SharedWorkspaceAccessContext,
    SharedWorkspaceNotFound,
)
from tldw_Server_API.app.core.Sharing.shared_workspace_clone_jobs_worker import (
    CloneFinalizationOutcome,
    SharedWorkspaceCloneRuntime,
    cleanup_shared_workspace_clone,
    finalize_shared_workspace_clone,
    handle_shared_workspace_clone_job,
    reconcile_shared_workspace_clone_jobs,
)

pytestmark = pytest.mark.integration

_IDEMPOTENCY_KEY = "clone-acceptance-request-0001"
_SOURCE_WORKSPACE_ID = "workspace-alpha"


def _context() -> SharedWorkspaceAccessContext:
    return SharedWorkspaceAccessContext(
        share_id=42,
        workspace_id=_SOURCE_WORKSPACE_ID,
        owner_user_id=7,
        recipient_user_id=9,
        share_scope_type="team",
        share_scope_id=11,
        access_level="view_chat",
        allow_clone=True,
        owner_display_name="Research owner",
        shared_at="2026-08-20T18:00:00+00:00",
        workspace={
            "id": _SOURCE_WORKSPACE_ID,
            "name": "Evidence review",
            "description": "Review set",
        },
        policy_actions={
            "clone_workspace": {"allowed": True, "reason_code": None},
        },
    )


class _AccessService:
    def __init__(self) -> None:
        self.error: Exception | None = None

    async def resolve(self, *, share_id: int, recipient_user_id: int):
        if self.error is not None:
            raise self.error
        context = _context()
        assert (share_id, recipient_user_id) == (
            context.share_id,
            context.recipient_user_id,
        )
        return context

    async def resolve_clone(self, *, share_id: int, recipient_user_id: int):
        return await self.resolve(
            share_id=share_id,
            recipient_user_id=recipient_user_id,
        )


class _ShareRepo:
    async def get_share(self, share_id: int) -> dict[str, Any] | None:
        assert share_id == 42
        return {
            "id": 42,
            "workspace_id": _SOURCE_WORKSPACE_ID,
            "owner_user_id": 7,
            "revoked_at": None,
        }


@dataclass
class _Harness:
    client: TestClient
    app: FastAPI
    jobs: JobManager
    access: _AccessService
    source: CharactersRAGDB
    target: CharactersRAGDB
    runtime: SharedWorkspaceCloneRuntime
    principal: dict[str, Any]
    jobs_dsn: str | None


@pytest.fixture(
    params=(
        pytest.param("sqlite", id="sqlite"),
        pytest.param("postgres", id="postgres", marks=pytest.mark.pg_jobs),
    )
)
def clone_harness(request, monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("JOBS_METRICS_GAUGES_ENABLED", "false")
    monkeypatch.setenv("JOBS_DISABLE_LEASE_ENFORCEMENT", "true")
    jobs_dsn: str | None = None
    if request.param == "postgres":
        pg_temp_db = request.getfixturevalue("pg_temp_db")
        jobs_dsn = str(pg_temp_db["dsn"])
        from tldw_Server_API.app.core.Jobs.pg_migrations import (
            ensure_job_counters_pg,
            ensure_jobs_tables_pg,
        )

        ensure_jobs_tables_pg(jobs_dsn)
        ensure_job_counters_pg(jobs_dsn)
        jobs = JobManager(None, backend="postgres", db_url=jobs_dsn)
    else:
        jobs = JobManager(tmp_path / "clone-acceptance-jobs.db")
    source = CharactersRAGDB(
        str(tmp_path / "clone-source.db"),
        client_id="owner-7",
    )
    target = CharactersRAGDB(
        str(tmp_path / "clone-target.db"),
        client_id="recipient-9",
    )
    source.workspace_store.upsert_workspace(
        _SOURCE_WORKSPACE_ID,
        "Evidence review",
        description="Review set",
    )
    source.workspace_store.add_workspace_source(
        _SOURCE_WORKSPACE_ID,
        {
            "id": "source-1",
            "title": "Source one",
            "source_type": "document",
            "position": 0,
        },
    )
    source.workspace_store.add_workspace_note(
        _SOURCE_WORKSPACE_ID,
        {"title": "Research note", "content": "Grounded observation"},
    )
    source.workspace_store.add_workspace_artifact(
        _SOURCE_WORKSPACE_ID,
        {
            "id": "artifact-1",
            "artifact_type": "report",
            "title": "Draft report",
            "content": "Evidence summary",
        },
    )

    source_media = type("SourceMedia", (), {})()
    source_media.read_media_clone_snapshots = lambda _media_ids: {}
    target_media = type("TargetMedia", (), {})()
    target_media.read_operation_owned_clone_media_readiness = (
        lambda *, operation_id, items: {}
    )
    target_media.list_operation_owned_clone_media = (
        lambda *, operation_id, limit=100: []
    )
    target_media.read_operation_owned_clone_media_publication_state = (
        lambda *, operation_id, limit=100: OperationOwnedMediaPublicationState(
            total_count=0,
            pending_count=0,
            pending=(),
        )
    )

    @contextmanager
    def _media_session(owner_user_id: int):
        yield source_media if owner_user_id == 7 else target_media

    async def _load_chacha(owner_user_id: int):
        return source if owner_user_id == 7 else target

    access = _AccessService()
    runtime = SharedWorkspaceCloneRuntime(
        jobs=jobs,
        access_service=access,
        load_chacha_db=_load_chacha,
        media_session_factory=_media_session,
        share_repo=_ShareRepo(),
        vector_retrieval_configured=True,
    )
    principal: dict[str, Any] = {
        "value": AuthPrincipal(
            kind="user",
            user_id=9,
            username="recipient",
            permissions=["sharing.read"],
        ),
        "user": User(
            id=9,
            username="recipient",
            email="recipient@example.test",
            password_hash="hash",
        ),
    }

    async def _principal():
        return principal["value"]

    async def _user():
        return principal["user"]

    async def _rate_limit(*_args, **_kwargs):
        return None

    async def _audit(*_args, **_kwargs):
        return None

    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", _rate_limit)
    monkeypatch.setattr(sharing, "_audit_log_best_effort", _audit)
    monkeypatch.setattr(sharing, "_get_audit_service", lambda: object())
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(sharing.router, prefix="/api/v1")
    app.dependency_overrides[auth_deps.get_auth_principal] = _principal
    app.dependency_overrides[sharing.get_request_user] = _user
    app.dependency_overrides[sharing.get_shared_workspace_access_service] = (
        lambda: access
    )
    app.dependency_overrides[sharing.try_get_job_manager] = lambda: jobs
    client = TestClient(app, raise_server_exceptions=False)

    try:
        yield _Harness(
            client=client,
            app=app,
            jobs=jobs,
            access=access,
            source=source,
            target=target,
            runtime=runtime,
            principal=principal,
            jobs_dsn=jobs_dsn,
        )
    finally:
        client.close()
        source.close_all_connections()
        target.close_all_connections()


def _post(harness: _Harness):
    return harness.client.post(
        "/api/v1/sharing/shared-with-me/42/clone",
        headers={"Idempotency-Key": _IDEMPOTENCY_KEY},
        json={"name": "Recipient evidence copy"},
    )


async def _run_worker_once(harness: _Harness) -> CloneFinalizationOutcome | bool:
    sdk = WorkerSDK(
        harness.jobs,
        WorkerConfig(
            domain="sharing",
            queue="workspace-clone",
            worker_id="clone-acceptance-worker",
            lease_seconds=60,
            retry_on_exception=False,
        ),
    )
    terminal = asyncio.Event()
    outcome: dict[str, CloneFinalizationOutcome | bool] = {}

    async def _completed(job: dict[str, Any], result: dict[str, Any]) -> None:
        outcome["value"] = await finalize_shared_workspace_clone(
            job,
            result,
            runtime=harness.runtime,
        )
        terminal.set()
        sdk.stop()

    async def _failed(job: dict[str, Any], _exc: Exception) -> None:
        outcome["value"] = await cleanup_shared_workspace_clone(
            job,
            runtime=harness.runtime,
            patch_terminal_result=True,
        )
        terminal.set()
        sdk.stop()

    worker = asyncio.create_task(
        sdk.run(
            handler=lambda job: handle_shared_workspace_clone_job(
                job,
                runtime=harness.runtime,
            ),
            job_type="workspace_clone",
            on_completed=_completed,
            on_failed=_failed,
        )
    )
    await asyncio.wait_for(terminal.wait(), timeout=10)
    await asyncio.wait_for(worker, timeout=10)
    return outcome["value"]


def _archive_job(harness: _Harness, operation_id: str) -> None:
    projection = ", ".join(("id", *SLIDES_ARCHIVE_EXACT_FIELDS))
    if harness.jobs_dsn is not None:
        import psycopg

        with psycopg.connect(harness.jobs_dsn) as conn, conn.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO jobs_archive ({projection}) "  # nosec B608
                f"SELECT {projection} FROM jobs WHERE uuid = %s",  # nosec B608
                (operation_id,),
            )
            cursor.execute("DELETE FROM jobs WHERE uuid = %s", (operation_id,))
        return
    with sqlite3.connect(harness.jobs.db_path) as connection:
        connection.execute(
            f"INSERT INTO jobs_archive ({projection}) "  # nosec B608
            f"SELECT {projection} FROM jobs WHERE uuid = ?",  # nosec B608
            (operation_id,),
        )
        connection.execute("DELETE FROM jobs WHERE uuid = ?", (operation_id,))


@pytest.mark.asyncio
async def test_empty_clone_survives_worker_restart_with_default_name(
    clone_harness: _Harness,
) -> None:
    """Reopen Jobs after acceptance and check publication from the recipient API."""
    harness = clone_harness
    source = harness.source.workspace_store
    target = harness.target.workspace_store
    source.delete_workspace_source(_SOURCE_WORKSPACE_ID, "source-1")
    source.delete_workspace_artifact(_SOURCE_WORKSPACE_ID, "artifact-1")
    (note,) = source.list_workspace_notes(_SOURCE_WORKSPACE_ID)
    source.delete_workspace_note(_SOURCE_WORKSPACE_ID, note["id"])

    def submit():
        return harness.client.post(
            "/api/v1/sharing/shared-with-me/42/clone",
            headers={"Idempotency-Key": _IDEMPOTENCY_KEY},
            json={},
        )

    response = submit()
    assert response.status_code == 202
    admitted = response.json()
    workspace_id = admitted["workspace_id"]
    assert target.get_workspace(workspace_id) is None
    events = []

    class Audit:
        async def log(self, event_type: str, **fields: Any) -> None:
            events.append((event_type, fields["metadata"], target.get_workspace(workspace_id)))

    # The API retains its original manager. The worker only gets the durable store.
    harness.jobs = (
        JobManager(None, backend="postgres", db_url=harness.jobs_dsn)
        if harness.jobs_dsn is not None
        else JobManager(harness.jobs.db_path)
    )
    runtime = harness.runtime
    harness.runtime = SharedWorkspaceCloneRuntime(
        jobs=harness.jobs,
        access_service=harness.access,
        load_chacha_db=runtime.load_chacha_db,
        media_session_factory=runtime.media_session_factory,
        share_repo=runtime.share_repo,
        audit_service=Audit(),
    )
    assert await _run_worker_once(harness) is CloneFinalizationOutcome.PUBLISHED
    status = harness.client.get(admitted["poll_href"]).json()
    assert status["status"] == "succeeded"
    assert submit().json() == status
    assert source.get_workspace(workspace_id) is None
    assert target.get_workspace(_SOURCE_WORKSPACE_ID) is None
    ((event, metadata, published),) = events
    assert event == "share.cloned"
    assert metadata["operation_id"] == admitted["operation_id"]
    assert published["id"] == workspace_id
    assert published["name"] == "Evidence review"
    assert published["description"] == "Review set"
    assert not any(status["result"]["counts"].values())


@pytest.mark.asyncio
async def test_partial_clone_replay_reports_only_committed_items(
    clone_harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay must preserve the counts and the one successful write."""
    harness = clone_harness
    harness.source.workspace_store.add_workspace_note(
        _SOURCE_WORKSPACE_ID,
        {"title": "Keep", "content": "Second note"},
    )
    target = harness.target.workspace_store
    add_note = target.add_workspace_note

    def reject_write(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("target write failed")

    def write_one_note(workspace_id: str, payload: dict[str, Any]):
        if payload["title"] == "Keep":
            return add_note(workspace_id, payload)
        raise RuntimeError("target note failed")

    with monkeypatch.context() as writes:
        writes.setattr(target, "add_workspace_source", reject_write)
        writes.setattr(target, "add_workspace_note", write_one_note)
        writes.setattr(target, "add_workspace_artifact", reject_write)
        admitted = _post(harness).json()
        assert await _run_worker_once(harness) is CloneFinalizationOutcome.PUBLISHED

    status = harness.client.get(admitted["poll_href"]).json()
    assert status["status"] == "succeeded"
    assert status["result"]["outcome"] == "partial"
    assert _post(harness).json() == status
    workspace_id = admitted["workspace_id"]
    counts = status["result"]["counts"]
    notes = target.list_workspace_notes(workspace_id)
    assert [note["title"] for note in notes] == ["Keep"]
    assert counts["notes_copied"] == len(notes)
    assert counts["sources_copied"] == len(target.list_workspace_sources(workspace_id)) == 0
    assert counts["artifacts_copied"] == len(target.list_workspace_artifacts(workspace_id)) == 0
    for kind in ("sources", "notes", "artifacts"):
        assert counts[f"{kind}_failed"] == 1


@pytest.mark.asyncio
async def test_api_worker_publication_and_archived_replay_are_one_durable_flow(
    clone_harness: _Harness,
) -> None:
    first = _post(clone_harness)
    response_loss_replay = _post(clone_harness)

    assert first.status_code == 202
    assert response_loss_replay.json() == first.json()

    outcome = await _run_worker_once(clone_harness)
    operation = first.json()
    status = clone_harness.client.get(operation["poll_href"])

    assert outcome is CloneFinalizationOutcome.PUBLISHED
    assert status.status_code == 200
    assert status.json()["status"] == "succeeded"
    assert status.json()["result"]["outcome"] == "partial"
    assert status.json()["result"]["readiness"]["vector_search"] == (
        "needs_indexing"
    )
    workspace = clone_harness.target.workspace_store.get_workspace(operation["workspace_id"])
    assert workspace["id"] == operation["workspace_id"]
    assert workspace["name"] == "Recipient evidence copy"
    assert workspace["description"] == "Review set"
    counts = status.json()["result"]["counts"]
    for kind in ("sources", "notes", "artifacts"):
        assert counts[f"{kind}_copied"] == 1
        assert counts[f"{kind}_failed"] == 0
    assert len(clone_harness.target.workspace_store.list_workspace_sources(operation["workspace_id"])) == 1
    assert len(clone_harness.target.workspace_store.list_workspace_notes(operation["workspace_id"])) == 1
    assert len(clone_harness.target.workspace_store.list_workspace_artifacts(operation["workspace_id"])) == 1

    _archive_job(clone_harness, operation["operation_id"])
    clone_harness.access.error = SharedWorkspaceNotFound()
    archived_replay = _post(clone_harness)

    assert archived_replay.status_code == 200
    assert archived_replay.json() == status.json()

    clone_harness.principal["value"] = AuthPrincipal(
        kind="user",
        user_id=10,
        username="other-recipient",
        permissions=["sharing.read"],
    )
    clone_harness.principal["user"] = User(
        id=10,
        username="other-recipient",
        email="other@example.test",
        password_hash="hash",
    )
    assert clone_harness.client.get(operation["poll_href"]).status_code == 404


@pytest.mark.asyncio
async def test_hard_exit_reconciliation_keeps_target_hidden_until_publication(
    clone_harness: _Harness,
) -> None:
    admitted = _post(clone_harness).json()
    job = clone_harness.jobs.acquire_next_job(
        domain="sharing",
        queue="workspace-clone",
        worker_id="clone-hard-exit-worker",
        lease_seconds=60,
        job_type="workspace_clone",
    )
    assert job is not None
    result = await handle_shared_workspace_clone_job(
        job,
        runtime=clone_harness.runtime,
    )
    assert clone_harness.jobs.complete_job(
        int(job["id"]),
        result=result,
        worker_id="clone-hard-exit-worker",
        lease_id=str(job["lease_id"]),
    )

    before = clone_harness.client.get(admitted["poll_href"])
    assert before.json()["status"] == "running"
    assert before.json()["progress"]["phase"] == "finalizing"
    assert clone_harness.target.workspace_store.get_workspace(admitted["workspace_id"]) is None

    summary = await reconcile_shared_workspace_clone_jobs(
        jobs=clone_harness.jobs,
        runtime=clone_harness.runtime,
        limit=10,
    )
    after = clone_harness.client.get(admitted["poll_href"])

    assert summary["published"] == 1
    assert after.json()["status"] == "succeeded"
    assert clone_harness.target.workspace_store.get_workspace(admitted["workspace_id"])["id"] == (
        admitted["workspace_id"]
    )


@pytest.mark.asyncio
async def test_revocation_before_execution_fails_without_leaving_a_target(
    clone_harness: _Harness,
) -> None:
    admitted = _post(clone_harness).json()
    clone_harness.access.error = SharedWorkspaceNotFound()

    cleaned = await _run_worker_once(clone_harness)
    status = clone_harness.client.get(admitted["poll_href"])

    assert cleaned is True
    assert status.json()["status"] == "failed"
    assert status.json()["error"] == {
        "code": "clone_access_revoked",
        "message_key": "sharing.clone.errors.clone_access_revoked",
        "message": "Access to the shared workspace ended before the copy completed.",
        "cleanup_state": "complete",
    }
    assert clone_harness.target.workspace_store.get_workspace(admitted["workspace_id"]) is None


@pytest.mark.asyncio
async def test_fatal_publication_failure_is_cleaned_and_bounded(
    clone_harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admitted = _post(clone_harness).json()

    def _fail_publication(**_kwargs):
        raise RuntimeError("private publication database detail")

    monkeypatch.setattr(
        clone_harness.target.workspace_store,
        "publish_clone_target",
        _fail_publication,
    )
    cleaned = await _run_worker_once(clone_harness)
    status = clone_harness.client.get(admitted["poll_href"])

    assert cleaned is True
    assert status.json()["status"] == "failed"
    assert status.json()["error"]["code"] == "clone_failed"
    assert status.json()["error"]["message_key"] == (
        "sharing.clone.errors.clone_failed"
    )
    assert status.json()["error"]["cleanup_state"] == "complete"
    assert "private" not in str(status.json())
    assert clone_harness.target.workspace_store.get_workspace(admitted["workspace_id"]) is None


_SOURCE_TEXT = "High water is recorded at noon in the tide log."


@pytest.fixture
def restricted_media_clone(
    clone_harness: _Harness,
    pg_restricted_backend,
    monkeypatch: pytest.MonkeyPatch,
):
    """Give the harness real Media sessions on a role that row security applies to."""
    monkeypatch.setattr(DB_Deps, "get_content_backend_instance", lambda: pg_restricted_backend)
    monkeypatch.setattr(DB_Deps, "_media_db_factories", {})
    with (
        scoped_context(user_id=7, is_admin=False),
        DB_Deps.managed_media_db_for_owner(7) as media,
    ):
        media_id = get_media_repository(media).add_media_with_keywords(
            url="tide://log",
            title="Tide log",
            media_type="document",
            content=_SOURCE_TEXT,
            keywords=["tide"],
            overwrite=False,
        )[0]
    source = clone_harness.source.workspace_store
    source.delete_workspace_source(_SOURCE_WORKSPACE_ID, "source-1")
    source.add_workspace_source(
        _SOURCE_WORKSPACE_ID,
        {
            "id": "source-2",
            "media_id": media_id,
            "title": "Tide log",
            "source_type": "document",
            "position": 0,
        },
    )
    clone_harness.runtime.media_session_factory = DB_Deps.managed_media_db_for_owner
    # Otherwise every clone is "partial" with a missing-vector-index warning.
    clone_harness.runtime.vector_retrieval_configured = False
    # The worker runs outside a request, so nothing around it may supply a scope.
    assert get_scope() is None
    return clone_harness


def _visible_text(user_id: int, media_id: int) -> str | None:
    with (
        scoped_context(user_id=user_id, is_admin=False),
        DB_Deps.managed_media_db_for_owner(user_id) as media,
    ):
        row = get_media_by_id(media, media_id)
        return None if row is None else row["content"]


def _staged_media(backend) -> int:
    with scoped_context(user_id=9, is_admin=True), backend.transaction() as connection:
        return connection.execute(
            "SELECT count(*) AS n FROM media WHERE system_operation_id IS NOT NULL"
        ).fetchone()["n"]


async def _stage_and_exit(harness: _Harness) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy into staged rows, then stop as a worker that dies before it reports would."""
    job = harness.jobs.acquire_next_job(
        domain="sharing",
        queue="workspace-clone",
        worker_id="clone-hard-exit-worker",
        lease_seconds=60,
        job_type="workspace_clone",
    )
    return job, await handle_shared_workspace_clone_job(job, runtime=harness.runtime)


@pytest.mark.asyncio
@pytest.mark.parametrize("clone_harness", ["sqlite"], indirect=True)
@pytest.mark.parametrize(
    "ambient_scope",
    [
        None,
        {"user_id": 999, "is_admin": True},
        # Only this one fails when the source read alone loses its scope.
        {"user_id": 999, "is_admin": False},
    ],
    ids=["no-scope", "other-admin", "other-user"],
)
@pytest.mark.parametrize("hard_exit", [False, True], ids=["finalized", "reconciled"])
async def test_worker_copies_media_as_each_session_owner_under_row_security(
    restricted_media_clone: _Harness,
    pg_restricted_backend,
    ambient_scope: dict[str, Any] | None,
    hard_exit: bool,
) -> None:
    """The copy is complete and belongs to the recipient, whatever scope the worker inherits."""
    harness = restricted_media_clone
    admitted = _post(harness).json()

    async def _drive() -> None:
        if not hard_exit:
            assert await _run_worker_once(harness) is CloneFinalizationOutcome.PUBLISHED
            return
        job, result = await _stage_and_exit(harness)
        assert harness.jobs.complete_job(
            int(job["id"]),
            result=result,
            worker_id="clone-hard-exit-worker",
            lease_id=str(job["lease_id"]),
        )
        assert _staged_media(pg_restricted_backend) == 1
        summary = await reconcile_shared_workspace_clone_jobs(
            jobs=harness.jobs, runtime=harness.runtime, limit=10
        )
        assert summary["published"] == 1

    with nullcontext() if ambient_scope is None else scoped_context(**ambient_scope):
        await _drive()

    status = harness.client.get(admitted["poll_href"]).json()
    assert status["status"] == "succeeded"
    assert status["result"]["outcome"] == "complete"
    assert status["result"]["counts"]["operation_owned_media_count"] == 1
    assert _staged_media(pg_restricted_backend) == 0
    (copied,) = harness.target.workspace_store.list_workspace_sources(admitted["workspace_id"])
    assert _visible_text(9, copied["media_id"]) == _SOURCE_TEXT
    assert _visible_text(7, copied["media_id"]) is None
    assert _visible_text(10, copied["media_id"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("clone_harness", ["sqlite"], indirect=True)
async def test_permission_removed_after_media_is_staged_deletes_the_staged_copy(
    restricted_media_clone: _Harness,
    pg_restricted_backend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup must find and delete staged rows that only the recipient's scope can see."""
    harness = restricted_media_clone
    admitted = _post(harness).json()
    target = harness.target.workspace_store
    add_source = target.add_workspace_source
    staged: list[int] = []

    def _revoke_after_staging(*args: Any, **kwargs: Any):
        staged.append(_staged_media(pg_restricted_backend))
        harness.access.error = SharedWorkspaceNotFound()
        return add_source(*args, **kwargs)

    monkeypatch.setattr(target, "add_workspace_source", _revoke_after_staging)

    assert await _run_worker_once(harness) is True

    status = harness.client.get(admitted["poll_href"]).json()
    assert status["status"] == "failed"
    assert status["error"]["code"] == "clone_access_revoked"
    assert status["error"]["cleanup_state"] == "complete"
    assert staged == [1]
    assert _staged_media(pg_restricted_backend) == 0
    assert target.get_workspace(admitted["workspace_id"]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("clone_harness", ["sqlite"], indirect=True)
async def test_reconciliation_deletes_media_left_staged_by_a_failed_worker(
    restricted_media_clone: _Harness,
    pg_restricted_backend,
) -> None:
    """An unscoped listing would look empty and record a cleanup that never happened."""
    harness = restricted_media_clone
    admitted = _post(harness).json()
    job, _result = await _stage_and_exit(harness)
    assert _staged_media(pg_restricted_backend) == 1
    assert harness.jobs.fail_job(
        int(job["id"]),
        error="worker exited",
        retryable=False,
        worker_id="clone-hard-exit-worker",
        lease_id=str(job["lease_id"]),
    )

    summary = await reconcile_shared_workspace_clone_jobs(
        jobs=harness.jobs, runtime=harness.runtime, limit=10
    )

    assert summary["cleaned"] == 1
    assert _staged_media(pg_restricted_backend) == 0
    assert harness.target.workspace_store.get_workspace(admitted["workspace_id"]) is None
