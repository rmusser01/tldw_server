"""Release contract tests for ACP completion artifact promotion."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Orchestration.artifact_promotion import (
    promote_acp_completion_artifacts,
)
from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
    TaskCompletionSignal,
    TaskReviewDecision,
)
from tldw_Server_API.app.core.Agent_Orchestration.models import (
    ACPWorkspace,
    AgentProject,
    AgentRun,
    AgentTask,
    TaskStatus,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import (
    CANONICAL_WORKSPACE_ID_METADATA_KEY,
)
from tldw_Server_API.app.core.exceptions import WorkspaceArtifactExportStateError
from tldw_Server_API.app.core.Workspaces.workspace_artifact_exports import (
    export_workspace_artifact_version,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def note_db(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    db.workspace_store.upsert_workspace("workspace-alpha", "Alpha Workspace")
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture
def promotion_context():
    workspace = ACPWorkspace(
        id=9,
        name="Linked ACP Workspace",
        root_path="workspace-root",
        metadata={
            CANONICAL_WORKSPACE_ID_METADATA_KEY: "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    project = AgentProject(
        id=3,
        name="Release Signoff",
        workspace_id=workspace.id,
        user_id=1,
    )
    task = AgentTask(
        id=42,
        project_id=project.id,
        title="Create traceable ACP brief",
        status=TaskStatus.REVIEW,
        agent_type="codex",
        reviewer_agent_type="reviewer",
        review_count=1,
        max_review_attempts=3,
        user_id=1,
    )
    run = AgentRun(
        id=7,
        task_id=task.id,
        session_id="session-abc",
        agent_type="codex",
    )
    review_run = AgentRun(
        id=8,
        task_id=task.id,
        session_id="session-review",
        agent_type="reviewer",
    )
    review_decision = TaskReviewDecision(
        approved=True,
        feedback="Reviewer accepted the source-grounded brief.",
        raw_payload={"approved": True, "status": "accepted"},
    )
    return {
        "workspace": workspace,
        "project": project,
        "task": task,
        "run": run,
        "review_run": review_run,
        "review_decision": review_decision,
    }


def _brief_artifact(**overrides: Any) -> dict[str, Any]:
    artifact = {
        "id": "brief-1",
        "artifact_type": "workspace_brief",
        "title": "ACP Research Brief",
        "status": "completed",
        "content": "# Brief\nGrounded answer with citations.",
        "content_type": "text/markdown",
        "preview_text": "Grounded answer with citations.",
        "summary": "Grounded answer.",
        "source_lineage": {
            "sources": [
                {
                    "source_id": "src-1",
                    "source_type": "media",
                    "label": "Transcript",
                    "citation_spans": [{"start": 12, "end": 48}],
                }
            ]
        },
        "review_metadata": {"rubric": "release-signoff"},
        "version_metadata": {"revision_reason": "initial accepted version"},
        "export_refs": [{"format": "legacy", "artifact_version_id": "brief-1:v1"}],
        "redaction": {
            "support_safe": True,
            "redacted": False,
            "retention_class": "standard",
        },
        "schema_version": 1,
    }
    artifact.update(overrides)
    return artifact


def _completion_signal(artifacts: list[Any], *, summary: str = "Brief ready") -> TaskCompletionSignal:
    return TaskCompletionSignal(
        status="completed",
        summary=summary,
        artifacts=artifacts,
        raw_payload={"status": "completed", "summary": summary, "artifacts": artifacts},
    )


def _promote(
    note_db: CharactersRAGDB,
    promotion_context: dict[str, Any],
    artifacts: list[Any],
    *,
    final_status: TaskStatus = TaskStatus.COMPLETE,
    review_decision: TaskReviewDecision | None = None,
    review_run: AgentRun | None = None,
    summary: str = "Brief ready",
):
    return promote_acp_completion_artifacts(
        note_db,
        task=promotion_context["task"],
        project=promotion_context["project"],
        workspace=promotion_context["workspace"],
        run=promotion_context["run"],
        completion_signal=_completion_signal(artifacts, summary=summary),
        final_status=final_status,
        review_decision=(
            promotion_context["review_decision"]
            if review_decision is None
            else review_decision
        ),
        review_run=promotion_context["review_run"] if review_run is None else review_run,
    )


def test_accepted_acp_completion_promotes_exportable_traceable_artifact(
    note_db,
    promotion_context,
):
    result = _promote(note_db, promotion_context, [_brief_artifact()])

    assert result.created_artifact_ids == ["brief-1"]
    assert result.updated_artifact_ids == []
    assert result.skipped == []
    assert result.errors == []

    artifact = note_db.workspace_store.get_workspace_artifact("workspace-alpha", "brief-1")
    assert artifact is not None
    assert artifact["review_state"] == "accepted"
    assert artifact["owner_scope"] == "workspace"
    assert artifact["owner_id"] == "workspace-alpha"
    assert artifact["root_artifact_id"] == "brief-1"
    assert artifact["artifact_version_id"] == "brief-1:v1"
    assert artifact["previous_version_id"] is None
    assert artifact["producer_metadata"] == {
        "producer_type": "acp",
        "producer_id": "42",
        "task_id": "42",
        "task_ref": "acp-task:42",
        "project_id": "3",
        "acp_workspace_id": "9",
        "canonical_workspace_id": "workspace-alpha",
        "run_id": "7",
        "session_id": "session-abc",
        "agent_type": "codex",
        "completion_status": "completed",
        "review_run_id": "8",
        "review_session_id": "session-review",
        "reviewer_agent_type": "reviewer",
    }
    assert artifact["source_lineage"]["sources"][0]["source_id"] == "src-1"
    assert artifact["review_metadata"]["decision"] == "accepted"
    assert artifact["review_metadata"]["feedback_present"] is True
    assert artifact["version_metadata"]["completion_summary"] == "Brief ready"
    assert artifact["export_refs"][0] == {
        "format": "legacy",
        "artifact_version_id": "brief-1:v1",
    }
    assert artifact["redaction"] == {
        "support_safe": True,
        "redacted": False,
        "retention_class": "standard",
    }
    assert artifact["schema_version"] == 1

    exported = export_workspace_artifact_version(
        artifact,
        export_format="json",
        generated_at="2026-05-15T12:00:00+00:00",
    )
    exported_payload = json.loads(exported["content"])
    assert exported["artifact_version_id"] == "brief-1:v1"
    assert exported["export_ref"]["artifact_version_id"] == "brief-1:v1"
    assert exported_payload["metadata"]["producer_metadata"]["session_id"] == "session-abc"
    assert exported_payload["metadata"]["source_lineage"]["sources"][0]["source_id"] == "src-1"
    assert exported_payload["metadata"]["redaction"]["support_safe"] is True


def test_accepted_acp_completion_updates_existing_artifact_with_version_lineage(
    note_db,
    promotion_context,
):
    first = _promote(note_db, promotion_context, [_brief_artifact()])
    assert first.created_artifact_ids == ["brief-1"]

    second_run = replace(
        promotion_context["run"],
        id=11,
        session_id="session-updated",
    )
    promotion_context = {**promotion_context, "run": second_run}
    result = _promote(
        note_db,
        promotion_context,
        [
            _brief_artifact(
                content="# Brief\nUpdated, still grounded answer.",
                preview_text="Updated, still grounded answer.",
                summary="Updated grounded answer.",
                version_metadata={"revision_reason": "review follow-up incorporated"},
                export_refs=[],
                schema_version=2,
            )
        ],
        summary="Updated brief ready",
    )

    assert result.created_artifact_ids == []
    assert result.updated_artifact_ids == ["brief-1"]
    assert result.errors == []

    artifact = note_db.workspace_store.get_workspace_artifact("workspace-alpha", "brief-1")
    assert artifact is not None
    assert artifact["version"] == 2
    assert artifact["artifact_version_id"] == "brief-1:v2"
    assert artifact["previous_version_id"] == "brief-1:v1"
    assert artifact["producer_metadata"]["run_id"] == "11"
    assert artifact["producer_metadata"]["session_id"] == "session-updated"
    assert artifact["version_metadata"]["completion_summary"] == "Updated brief ready"
    assert artifact["version_metadata"]["revision_reason"] == "review follow-up incorporated"
    assert artifact["schema_version"] == 2

    versions = note_db.workspace_store.list_workspace_artifact_versions("workspace-alpha", "brief-1")
    assert [version["artifact_version_id"] for version in versions] == [
        "brief-1:v1",
        "brief-1:v2",
    ]
    assert versions[0]["previous_version_id"] is None
    assert versions[1]["previous_version_id"] == "brief-1:v1"
    assert versions[1]["source_lineage"]["sources"][0]["source_id"] == "src-1"


@pytest.mark.parametrize(
    ("final_status", "review_decision", "expected_reason"),
    [
        (
            TaskStatus.TRIAGE,
            TaskReviewDecision(approved=False, feedback="Rejected", raw_payload={}),
            "rejected",
        ),
        (
            TaskStatus.IN_PROGRESS,
            TaskReviewDecision(approved=False, feedback="Needs work", raw_payload={}),
            "needs_revision",
        ),
    ],
)
def test_non_accepted_acp_completion_does_not_promote_artifacts(
    note_db,
    promotion_context,
    final_status,
    review_decision,
    expected_reason,
):
    result = _promote(
        note_db,
        promotion_context,
        [_brief_artifact()],
        final_status=final_status,
        review_decision=review_decision,
    )

    assert result.created_artifact_ids == []
    assert result.updated_artifact_ids == []
    assert result.errors == []
    assert result.skipped == [{"artifact_id": "brief-1", "reason": expected_reason}]
    assert note_db.workspace_store.list_workspace_artifacts("workspace-alpha") == []


def test_malformed_and_non_promotable_acp_artifacts_are_reported_without_partial_create(
    note_db,
    promotion_context,
):
    result = _promote(
        note_db,
        promotion_context,
        [
            _brief_artifact(id="bad-redaction", redaction={"support_safe": "yes"}),
            _brief_artifact(id="missing-lineage", source_lineage={}),
            {
                "id": "session-log-1",
                "artifact_type": "session_log",
                "title": "Raw execution log",
                "content": "Tool trace",
                "source_lineage": {"sources": [{"source_id": "src-1"}]},
            },
        ],
    )

    assert result.created_artifact_ids == []
    assert result.updated_artifact_ids == []
    assert result.errors == [
        {"artifact_id": "bad-redaction", "reason": "invalid_redaction"},
        {"artifact_id": "missing-lineage", "reason": "missing_source_lineage"},
    ]
    assert result.skipped == [{"artifact_id": "session-log-1", "reason": "not_promotable"}]
    assert note_db.workspace_store.list_workspace_artifacts("workspace-alpha") == []


def test_unaccepted_traceable_artifact_snapshot_remains_non_exportable(note_db):
    artifact = note_db.workspace_store.add_workspace_artifact(
        "workspace-alpha",
        {
            "id": "brief-draft",
            "artifact_type": "workspace_brief",
            "title": "Draft Brief",
            "content": "Draft",
            "review_state": "needs_revision",
            "producer_metadata": {"producer_type": "acp", "session_id": "session-draft"},
            "source_lineage": {"sources": [{"source_id": "src-1"}]},
            "redaction": {"support_safe": True, "redacted": False},
        },
    )

    with pytest.raises(WorkspaceArtifactExportStateError, match="workspace_artifact_not_accepted"):
        export_workspace_artifact_version(artifact, export_format="md")


@pytest.mark.parametrize(
    ("status", "artifact_type", "reason"),
    [
        (TaskStatus.TRIAGE, "workspace_brief", "rejected"),
        (TaskStatus.COMPLETE, "session_evidence", "not_promotable"),
    ],
)
def test_declined_or_unpromotable_signal_never_opens_inventory(
    note_db, promotion_context, status, artifact_type, reason
):
    connection = note_db.get_connection()
    statements = []
    connection.set_trace_callback(statements.append)
    try:
        result = _promote(
            note_db, promotion_context, [_brief_artifact(artifact_type=artifact_type)], final_status=status
        )
    finally:
        connection.set_trace_callback(None)
    assert result.skipped == [{"artifact_id": "brief-1", "reason": reason}]
    assert not [sql for sql in statements if "from workspace" in sql.lower()]


def _workspace_reads(statements):
    """Split workspace reads into full lookups and the deletion check each write makes."""
    reads = [" ".join(sql.lower().split()) for sql in statements if "from workspaces " in sql.lower()]
    lookups = [sql for sql in reads if sql.startswith("select * ")]
    checks = [sql for sql in reads if sql.startswith("select id ") and "native_chat_admission_closed" in sql]
    assert len(lookups) + len(checks) == len(reads)
    return len(lookups), len(checks)


def test_only_candidate_headers_are_read_before_writing_a_large_workspace(note_db, promotion_context):
    """A single nominated ID must not hydrate any of the 10,000 unrelated records."""
    with note_db.transaction() as conn:
        conn.executemany(
            "INSERT INTO workspace_artifacts (workspace_id, id, artifact_type, title, content) "
            "VALUES ('workspace-alpha', ?, 'workspace_brief', 'manual', ?)",
            ((f"manual-{i}", "irrelevant" * 64) for i in range(10_000)),
        )
    connection = note_db.get_connection()
    statements = []
    connection.set_trace_callback(statements.append)
    try:
        result = _promote(note_db, promotion_context, [_brief_artifact()])
    finally:
        connection.set_trace_callback(None)
    assert result.created_artifact_ids == ["brief-1"]
    queries = [" ".join(sql.lower().split()) for sql in statements]
    before_insert = queries[
        : next(i for i, sql in enumerate(queries) if sql.startswith("insert into workspace_artifacts"))
    ]
    inventory = [sql for sql in before_insert if "from workspace_artifacts" in sql]
    assert len(inventory) == 1
    assert "'brief-1'" in inventory[0] and "workspace-alpha" in inventory[0]
    assert "*" not in inventory[0] and "content" not in inventory[0]
    assert _workspace_reads(statements) == (1, 1)


def test_multiple_candidates_reuse_workspace_and_handle_duplicates_in_order(note_db, promotion_context):
    connection = note_db.get_connection()
    statements = []
    connection.set_trace_callback(statements.append)
    try:
        result = _promote(
            note_db,
            promotion_context,
            [_brief_artifact(), _brief_artifact(id="other"), _brief_artifact(content="revision")],
        )
    finally:
        connection.set_trace_callback(None)
    assert result.created_artifact_ids == ["brief-1", "other"]
    assert result.updated_artifact_ids == ["brief-1"]
    assert result.errors == []
    assert _workspace_reads(statements) == (1, 3)
    assert note_db.workspace_store.get_workspace_artifact("workspace-alpha", "brief-1")["content"] == "revision"


def test_unrelated_producers_cannot_replace_manual_or_other_task_content(note_db, promotion_context):
    store = note_db.workspace_store
    original = store.add_workspace_artifact("workspace-alpha", _brief_artifact(content="manual"))
    original_versions = store.list_workspace_artifact_versions("workspace-alpha", "brief-1")
    first = _promote(note_db, promotion_context, [_brief_artifact(), _brief_artifact(id="shared", content="first")])
    other = {
        **promotion_context,
        "task": replace(promotion_context["task"], id=99),
        "run": replace(promotion_context["run"], id=12, task_id=99),
    }
    second = _promote(
        note_db,
        other,
        [
            _brief_artifact(),
            _brief_artifact(id="bad", title=""),
            _brief_artifact(id=None, root_artifact_id="shared", producer_metadata={"producer_id": "42"}),
            _brief_artifact(id="separate"),
        ],
    )
    assert first.created_artifact_ids == ["shared"]
    assert first.errors == [{"artifact_id": "brief-1", "reason": "artifact_id_collision"}]
    assert second.created_artifact_ids == ["separate"]
    assert second.updated_artifact_ids == []
    assert second.errors == [
        {"artifact_id": "brief-1", "reason": "artifact_id_collision"},
        {"artifact_id": "bad", "reason": "missing_title"},
        {"artifact_id": "shared", "reason": "artifact_id_collision"},
    ]
    assert store.get_workspace_artifact("workspace-alpha", "brief-1") == original
    assert store.list_workspace_artifact_versions("workspace-alpha", "brief-1") == original_versions
    assert store.get_workspace_artifact("workspace-alpha", "shared")["content"] == "first"
    assert len(store.list_workspace_artifact_versions("workspace-alpha", "shared")) == 1


def test_canonical_scope_and_missing_workspace_keep_fallback_ids_stable(note_db, promotion_context):
    fallback = _brief_artifact(id=None)
    first = _promote(note_db, promotion_context, [fallback])
    replay = _promote(note_db, promotion_context, [fallback])
    assert first.created_artifact_ids == replay.updated_artifact_ids == ["acp-task-42-run-7-1"]
    context = {
        **promotion_context,
        "workspace": replace(
            promotion_context["workspace"], metadata={CANONICAL_WORKSPACE_ID_METADATA_KEY: "workspace-beta"}
        ),
    }
    missing = _promote(note_db, context, [fallback])
    assert missing.errors == [{"artifact_id": "acp-task-42-run-7-1", "reason": "workspace_not_found"}]
    note_db.workspace_store.upsert_workspace("workspace-beta", "Beta")
    assert _promote(note_db, context, [fallback]).created_artifact_ids == first.created_artifact_ids


def test_recreated_artifact_cannot_be_overwritten_by_a_stale_promotion(note_db, promotion_context, monkeypatch):
    store = note_db.workspace_store
    assert _promote(note_db, promotion_context, [_brief_artifact()]).created_artifact_ids == ["brief-1"]
    original_update = store.update_workspace_artifact

    def replace_before_update(workspace_id, artifact_id, updates, **kwargs):
        store.delete_workspace_artifact(workspace_id, artifact_id)
        store.add_workspace_artifact(workspace_id, _brief_artifact(content="new manual draft"))
        return original_update(workspace_id, artifact_id, updates, **kwargs)

    monkeypatch.setattr(store, "update_workspace_artifact", replace_before_update)
    result = _promote(note_db, promotion_context, [_brief_artifact(content="stale")])
    assert result.updated_artifact_ids == []
    assert result.errors == [{"artifact_id": "brief-1", "reason": "artifact_id_collision"}]
    assert store.get_workspace_artifact("workspace-alpha", "brief-1")["content"] == "new manual draft"


def test_concurrent_same_producer_revision_is_not_overwritten(note_db, promotion_context, monkeypatch):
    store = note_db.workspace_store
    assert _promote(note_db, promotion_context, [_brief_artifact()]).created_artifact_ids == ["brief-1"]
    original_update = store.update_workspace_artifact

    def advance_before_update(workspace_id, artifact_id, updates, **kwargs):
        original_update(workspace_id, artifact_id, {"content": "winner"}, expected_version=1)
        return original_update(workspace_id, artifact_id, updates, **kwargs)

    monkeypatch.setattr(store, "update_workspace_artifact", advance_before_update)
    result = _promote(note_db, promotion_context, [_brief_artifact(content="stale")])
    assert result.errors == [{"artifact_id": "brief-1", "reason": "version_conflict"}]
    assert store.get_workspace_artifact("workspace-alpha", "brief-1")["content"] == "winner"


def test_different_acp_workspace_cannot_reuse_task_number(note_db, promotion_context):
    assert _promote(note_db, promotion_context, [_brief_artifact()]).created_artifact_ids == ["brief-1"]
    other = {**promotion_context, "workspace": replace(promotion_context["workspace"], id=10)}
    result = _promote(note_db, other, [_brief_artifact(content="unrelated")])
    assert result.errors == [{"artifact_id": "brief-1", "reason": "artifact_id_collision"}]
    assert note_db.workspace_store.get_workspace_artifact("workspace-alpha", "brief-1")["version"] == 1


def test_concurrent_manual_insert_reports_a_collision(note_db, promotion_context, monkeypatch):
    store = note_db.workspace_store
    original_add = store.add_workspace_artifact

    def claim_id_before_add(workspace_id, payload):
        original_add(workspace_id, _brief_artifact(content="manual"))
        return original_add(workspace_id, payload)

    monkeypatch.setattr(store, "add_workspace_artifact", claim_id_before_add)
    result = _promote(note_db, promotion_context, [_brief_artifact()])
    assert result.errors == [{"artifact_id": "brief-1", "reason": "artifact_id_collision"}]
    assert store.get_workspace_artifact("workspace-alpha", "brief-1")["content"] == "manual"


def test_unrelated_database_constraint_is_not_a_version_conflict(note_db, promotion_context, monkeypatch):
    def fail_before_add(workspace_id, payload):
        raise sqlite3.IntegrityError("failed check")

    monkeypatch.setattr(note_db.workspace_store, "add_workspace_artifact", fail_before_add)
    result = _promote(note_db, promotion_context, [_brief_artifact()])
    assert result.errors == [{"artifact_id": "brief-1", "reason": "promotion_failed"}]


def test_postgres_constraint_or_backend_db_error_isolates_per_artifact(note_db, promotion_context, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import (
        ConstraintViolationError,
        UniqueConstraintError,
    )
    from tldw_Server_API.app.core.DB_Management.backends.base import (
        DatabaseError as BackendDatabaseError,
    )
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    original_add = note_db.workspace_store.add_workspace_artifact
    original_prov = note_db.workspace_store.get_workspace_artifact_provenance

    def fail_selected(workspace_id, payload):
        if payload["id"] == "pg-fk":
            raise ConstraintViolationError("fk violation")
        if payload["id"] == "chacha-err":
            raise CharactersRAGDBError("db error")
        if payload["id"] == "reread-fail":
            raise UniqueConstraintError("duplicate key")
        return original_add(workspace_id, payload)

    def fail_conflict_reread(workspace_id, artifact_ids):
        if artifact_ids == ["reread-fail"]:
            raise BackendDatabaseError("transient read error")
        return original_prov(workspace_id, artifact_ids)

    monkeypatch.setattr(note_db.workspace_store, "add_workspace_artifact", fail_selected)
    monkeypatch.setattr(note_db.workspace_store, "get_workspace_artifact_provenance", fail_conflict_reread)
    result = _promote(
        note_db,
        promotion_context,
        [
            _brief_artifact(id="pg-fk"),
            _brief_artifact(id="chacha-err"),
            _brief_artifact(id="reread-fail"),
            _brief_artifact(id="survivor"),
        ],
    )
    assert result.created_artifact_ids == ["survivor"]
    assert result.errors == [
        {"artifact_id": "pg-fk", "reason": "promotion_failed"},
        {"artifact_id": "chacha-err", "reason": "promotion_failed"},
        {"artifact_id": "reread-fail", "reason": "promotion_failed"},
    ]
