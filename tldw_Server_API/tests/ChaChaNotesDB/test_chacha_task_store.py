"""Tests for task-backed note storage."""

from __future__ import annotations

import inspect

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.task_store import TaskStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.Notes_Tasks.markdown_parser import parse_note_checklists
from tldw_Server_API.app.core.Notes_Tasks.models import TaskActor
from tldw_Server_API.app.core.Notes_Tasks.service import NotesTaskService

pytestmark = pytest.mark.unit

LOCAL_UNBOUND = "local-unbound"


@pytest.fixture()
def db(tmp_path) -> CharactersRAGDB:
    database = CharactersRAGDB(
        db_path=str(tmp_path / "task_store.sqlite"),
        client_id="task-store-user",
    )
    yield database
    database.close_connection()


def test_task_store_has_no_postgres_v59_sql_bridge() -> None:
    source = inspect.getsource(TaskStore)

    assert "_uses_postgres_v59_schema" not in source
    assert "PostgreSQL schema v59" not in source
    assert "FROM note_tasks WHERE client_id = ?" not in source
    for legacy_sql in (
        "t.client_id",
        "events.client_id",
        "task.client_id",
        "WHERE client_id = ? AND id = ? AND version",
    ):
        assert legacy_sql not in source


def test_bind_local_task_graph_has_one_strict_postgres_and_sqlite_contract() -> None:
    source = inspect.getsource(TaskStore)
    bind_source = inspect.getsource(TaskStore.bind_local_task_graph_to_dataset)

    assert "only supported by SQLite" not in bind_source
    assert "LOCK TABLE note_task_scope_authority, notes, note_tasks" in source
    assert "IN ACCESS EXCLUSIVE MODE" in source
    assert "_get_schema_version_postgres" in source
    assert "_verify_note_task_schema_postgres" in source
    assert "FOR UPDATE" in source
    assert "NO FORCE ROW LEVEL SECURITY" in source
    assert "FORCE ROW LEVEL SECURITY" in source
    assert "_note_task_v60_hash" in source
    assert "complete-set verification" in source


def test_compatibility_resolver_is_one_indexed_authority_lookup() -> None:
    source = inspect.getsource(TaskStore.resolve_task_compatibility_dataset_id)

    assert "note_task_scope_authority" in source
    assert "SELECT dataset_id FROM note_task_scope_authority" in source
    assert "task_graph_bound = TRUE" in source
    assert "read_only=True" in source
    for forbidden in (
        "ACCESS EXCLUSIVE",
        "ROW LEVEL SECURITY",
        "SELECT DISTINCT",
        "_BIND_TABLE_ORDER",
        "_verify_note_task_schema_postgres",
    ):
        assert forbidden not in source


def test_postgres_task_scope_uses_transaction_local_settings() -> None:
    scope_source = inspect.getsource(TaskStore._scope)
    setter_source = inspect.getsource(TaskStore._set_postgres_dataset_scope)
    guard_source = inspect.getsource(TaskStore._require_authorized_write_scope)
    resolver_source = inspect.getsource(
        TaskStore.resolve_task_compatibility_dataset_id
    )

    assert "set_config('app.current_dataset_id', ?, false)" not in scope_source
    assert "set_config('app.current_dataset_id', ?, true)" in setter_source
    assert "_set_postgres_dataset_scope" in guard_source
    assert "set_config('app.current_dataset_id'" not in resolver_source


def test_every_task_graph_write_checks_the_private_scope_authority() -> None:
    for method_name in (
        "create_task",
        "update_unlinked_task_metadata_record_only",
        "update_task_record",
        "set_task_projection",
        "mark_task_unlinked",
        "soft_delete_task",
        "record_task_event",
        "mark_task_activity_read",
        "mark_task_activity_dismissed",
        "set_reconciliation_state",
        "create_task_projection_drift",
        "compare_and_set_task_projection_drift",
    ):
        source = inspect.getsource(getattr(TaskStore, method_name))
        assert "_require_authorized_write_scope" in source, method_name


def test_empty_bind_persists_immutable_authority_and_guards_writes(
    db: CharactersRAGDB,
) -> None:
    zero_counts = {
        table: 0 for table, _ordering in db.task_store._BIND_TABLE_ORDER
    }

    assert db.bind_local_task_graph_to_dataset(
        owner_user_id=db.client_id,
        target_dataset_id="dataset-a",
    ) == zero_counts
    assert db.resolve_task_compatibility_dataset_id(
        owner_user_id=db.client_id
    ) == "dataset-a"
    authority = db.execute_query(
        "SELECT task_graph_bound,moodboard_graph_bound,studio_graph_bound "
        "FROM note_task_scope_authority WHERE owner_user_id=?",
        (db.client_id,),
    ).fetchone()
    assert tuple(authority) == (1, 0, 0)  # nosec B101
    assert db.bind_local_task_graph_to_dataset(
        owner_user_id=db.client_id,
        target_dataset_id="dataset-a",
    ) == zero_counts
    with pytest.raises(ConflictError, match="immutable"):
        db.bind_local_task_graph_to_dataset(
            owner_user_id=db.client_id,
            target_dataset_id="dataset-b",
        )

    note_id = _create_note(db)
    with pytest.raises(ConflictError, match="scope conflicts"):
        db.create_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            note_id=note_id,
            text="Wrong scope",
        )
    task = db.create_task(
        owner_user_id=db.client_id,
        dataset_id="dataset-a",
        note_id=note_id,
        text="Bound scope",
    )
    rebound = db.bind_local_task_graph_to_dataset(
        owner_user_id=db.client_id,
        target_dataset_id="dataset-a",
    )
    assert rebound["note_tasks"] == 1
    assert db.get_task(
        owner_user_id=db.client_id,
        dataset_id="dataset-a",
        task_id=task["id"],
    )["id"] == task["id"]


def test_idempotent_bind_rejects_authority_sentinel_inconsistency(
    db: CharactersRAGDB,
) -> None:
    db.bind_local_task_graph_to_dataset(
        owner_user_id=db.client_id,
        target_dataset_id="dataset-a",
    )
    note_id = _create_note(db)
    now = db._get_current_utc_timestamp_iso()
    db.execute_query(
        "INSERT INTO note_task_reconciliation_state("
        "owner_user_id,dataset_id,note_id,note_version,status,reconciled_at,"
        "item_count,warning_count,cursor) VALUES (?,?,?,?,?,?,?,?,?)",
        (db.client_id, LOCAL_UNBOUND, note_id, 1, "complete", now, 0, 0, None),
    )

    with pytest.raises(ConflictError, match="authority conflicts"):
        db.bind_local_task_graph_to_dataset(
            owner_user_id=db.client_id,
            target_dataset_id="dataset-a",
        )


def test_canonical_task_store_methods_are_keyword_only_scope_first() -> None:
    methods = (
        "get_task_projection",
        "get_note_reconciliation_snapshot",
        "list_live_projected_tasks",
        "create_task",
        "get_task",
        "list_tasks",
        "update_unlinked_task_metadata_record_only",
        "update_task_record",
        "set_task_projection",
        "mark_task_unlinked",
        "soft_delete_task",
        "record_task_event",
        "list_task_activity",
        "list_recent_task_activity",
        "list_recent_unread_task_activity",
        "mark_task_activity_read",
        "mark_task_activity_dismissed",
        "get_task_activity_read_state",
        "get_reconciliation_state",
        "set_reconciliation_state",
        "create_task_projection_drift",
        "get_task_projection_drift",
        "list_task_projection_drifts",
        "compare_and_set_task_projection_drift",
        "candidate_notes_for_task_discovery",
        "count_candidate_notes_for_task_discovery",
    )
    for method_name in methods:
        parameters = tuple(inspect.signature(getattr(TaskStore, method_name)).parameters.values())
        assert tuple(parameter.name for parameter in parameters[:3]) == (  # nosec B101
            "self",
            "owner_user_id",
            "dataset_id",
        ), method_name
        assert all(  # nosec B101
            parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters[1:]
        ), method_name

    assert not hasattr(TaskStore, "get_task_scoped")  # nosec B101
    assert not hasattr(TaskStore, "resolve_task_compatibility_scope")  # nosec B101
    with pytest.raises(TypeError):
        TaskStore.get_task(object())


def _create_note(db: CharactersRAGDB, content: str = "- [ ] Review source\n") -> str:
    note_id = db.add_note(title="Task Note", content=content)
    assert note_id is not None  # nosec B101
    return note_id


def _create_task(db: CharactersRAGDB, note_id: str, *, task_id: str = "task-1") -> dict:
    created = db.create_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task_id,
        note_id=note_id,
        text="Review source",
        status="open",
        metadata={"due_date": "2026-06-10"},
        actor_type="user",
        actor_id="user-1",
    )
    assert created["id"] == task_id  # nosec B101
    return created


def test_record_task_event_requires_note_and_task_note_consistency(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    other_note_id = db.add_note(title="Other", content="Body")
    _create_task(db, note_id)

    with pytest.raises(InputError, match="note_id"):
        db.record_task_event(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=None,
            event_type="updated",
            actor_type="user",
        )
    with pytest.raises(ConflictError, match="does not match"):
        db.record_task_event(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=other_note_id,
            event_type="updated",
            actor_type="user",
        )
    with pytest.raises(ConflictError, match="note not found"):
        db.record_task_event(
            owner_user_id="other-owner",
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=note_id,
            event_type="updated",
            actor_type="user",
        )


def _create_named_task(
    db: CharactersRAGDB,
    note_id: str,
    *,
    task_id: str,
    text: str,
    metadata: dict | None = None,
) -> dict:
    created = db.create_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task_id,
        note_id=note_id,
        text=text,
        status="open",
        metadata=metadata or {},
        actor_type="user",
        actor_id="user-1",
    )
    assert created["id"] == task_id  # nosec B101
    return created


def _set_projection(
    db: CharactersRAGDB,
    task_id: str,
    note_id: str,
    *,
    note_version: int = 1,
    projection_status: str = "live",
) -> dict:
    return db.set_task_projection(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task_id,
        note_id=note_id,
        note_version=note_version,
        line_number=1,
        start_offset=0,
        end_offset=20,
        normalized_text_hash="sha256:review",
        occurrence_index=0,
        block_fingerprint="block-1",
        raw_line="- [ ] Review source",
        has_child_content=False,
        projection_status=projection_status,
    )


def _force_projection_status_drift(
    db: CharactersRAGDB,
    task_id: str,
    *,
    task_status: str,
    projection_status: str,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            "UPDATE note_tasks SET projection_status = ? WHERE id = ?",
            (task_status, task_id),
        )
        conn.execute(
            "UPDATE task_note_projections SET projection_status = ? WHERE task_id = ?",
            (projection_status, task_id),
        )


def _force_projection_note_drift(db: CharactersRAGDB, task_id: str, note_id: str) -> None:
    with db.transaction() as conn:
        conn.execute(
            "UPDATE task_note_projections SET note_id = ? WHERE task_id = ?",
            (note_id, task_id),
        )


def _create_projection_drift(
    db: CharactersRAGDB,
    note_id: str,
    task_id: str,
    *,
    drift_id: str = "drift-1",
    reason_code: str = "both_changed",
) -> dict:
    return db.create_task_projection_drift(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        drift_id=drift_id,
        note_id=note_id,
        task_id=task_id,
        marker_base_revision=1,
        marker_base_hash="sha256:" + "a" * 64,
        note_head_cursor=11,
        note_head_hash="sha256:" + "b" * 64,
        task_head_cursor=12,
        task_head_hash="sha256:" + "c" * 64,
        reason_code=reason_code,
    )


def test_projection_drift_create_is_scoped_privacy_safe_and_idempotent(
    db: CharactersRAGDB,
) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)

    created = _create_projection_drift(db, note_id, task["id"])
    replayed = _create_projection_drift(db, note_id, task["id"])

    assert replayed == created  # nosec B101
    assert created["status"] == "open"  # nosec B101
    assert set(created) == {  # nosec B101
        "owner_user_id",
        "dataset_id",
        "id",
        "note_id",
        "task_id",
        "marker_base_revision",
        "marker_base_hash",
        "note_head_cursor",
        "note_head_hash",
        "task_head_cursor",
        "task_head_hash",
        "reason_code",
        "status",
        "created_at",
        "updated_at",
        "resolved_at",
    }
    assert db.get_task_projection_drift(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        task_id=task["id"],
        drift_id="drift-1",
    ) == created
    assert db.get_task_projection_drift(
        owner_user_id="other-owner",
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        task_id=task["id"],
        drift_id="drift-1",
    ) is None


def test_projection_drift_stable_id_rejects_changed_claims(
    db: CharactersRAGDB,
) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    _create_projection_drift(db, note_id, task["id"])

    with pytest.raises(ConflictError, match="changed claims"):
        db.create_task_projection_drift(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            drift_id="drift-1",
            note_id=note_id,
            task_id=task["id"],
            marker_base_revision=1,
            marker_base_hash="sha256:" + "a" * 64,
            note_head_cursor=99,
            note_head_hash="sha256:" + "d" * 64,
            task_head_cursor=12,
            task_head_hash="sha256:" + "c" * 64,
            reason_code="both_changed",
        )


def test_projection_drift_page_is_bounded_and_scope_filtered(
    db: CharactersRAGDB,
) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    for index in range(3):
        _create_projection_drift(
            db,
            note_id,
            task["id"],
            drift_id=f"drift-{index}",
        )

    page = db.list_task_projection_drifts(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        task_id=task["id"],
        status="open",
        limit=2,
        offset=1,
    )

    assert [row["id"] for row in page] == ["drift-1", "drift-0"]  # nosec B101
    assert db.list_task_projection_drifts(
        owner_user_id=db.client_id,
        dataset_id="other-dataset",
        note_id=note_id,
        task_id=task["id"],
        status="open",
    ) == []


def test_projection_drift_resolution_requires_exact_current_claims(
    db: CharactersRAGDB,
) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    _create_projection_drift(db, note_id, task["id"])

    with pytest.raises(ConflictError, match="changed concurrently"):
        db.compare_and_set_task_projection_drift(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            note_id=note_id,
            task_id=task["id"],
            drift_id="drift-1",
            expected_note_head_cursor=11,
            expected_note_head_hash="sha256:" + "b" * 64,
            expected_task_head_cursor=99,
            expected_task_head_hash="sha256:" + "d" * 64,
            status="resolved",
        )

    resolved = db.compare_and_set_task_projection_drift(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        task_id=task["id"],
        drift_id="drift-1",
        expected_note_head_cursor=11,
        expected_note_head_hash="sha256:" + "b" * 64,
        expected_task_head_cursor=12,
        expected_task_head_hash="sha256:" + "c" * 64,
        status="resolved",
    )

    assert resolved["status"] == "resolved"  # nosec B101
    assert resolved["resolved_at"] is not None  # nosec B101
    with pytest.raises(ConflictError, match="changed concurrently"):
        db.compare_and_set_task_projection_drift(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            note_id=note_id,
            task_id=task["id"],
            drift_id="drift-1",
            expected_note_head_cursor=11,
            expected_note_head_hash="sha256:" + "b" * 64,
            expected_task_head_cursor=12,
            expected_task_head_hash="sha256:" + "c" * 64,
            status="dismissed",
        )


def _projection_count(db: CharactersRAGDB, task_id: str) -> int:
    with db.transaction() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS count FROM task_note_projections WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    return int(row["count"])


def _projection_row(db: CharactersRAGDB, task_id: str) -> dict:
    with db.transaction() as conn:
        row = conn.execute(
            """
            SELECT task_id,
                   note_id,
                   note_version,
                   line_number,
                   start_offset,
                   end_offset,
                   normalized_text_hash,
                   occurrence_index,
                   block_fingerprint,
                   raw_line,
                   projection_status
              FROM task_note_projections
             WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()
    assert row is not None  # nosec B101
    return dict(row)


def _delete_projection(db: CharactersRAGDB, task_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM task_note_projections WHERE task_id = ?", (task_id,))


def _event_count(db: CharactersRAGDB, task_id: str, event_type: str) -> int:
    events = db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id=task_id)
    return sum(1 for event in events if event["event_type"] == event_type)


def test_create_task_record_and_list_by_note(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)

    task = _create_task(db, note_id)

    assert task["note_id"] == note_id  # nosec B101
    assert task["text"] == "Review source"  # nosec B101
    assert task["status"] == "open"  # nosec B101
    assert task["metadata_json"] == {"due_date": "2026-06-10"}  # nosec B101
    assert task["projection_status"] == "live"  # nosec B101
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert task["client_id"] == "task-store-user"  # nosec B101
    fetched = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
    assert fetched == task  # nosec B101
    listed = db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id)
    assert [row["id"] for row in listed] == ["task-1"]  # nosec B101


def test_active_task_reads_exclude_tasks_for_soft_deleted_notes(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)

    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    assert db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1") is None  # nosec B101
    assert (
        db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)["id"]
        == task["id"]
    )  # nosec B101
    assert (
        db.list_tasks(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
        )
        == []
    )  # nosec B101
    assert db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id) == []  # nosec B101


def test_create_task_rejects_soft_deleted_notes(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    with pytest.raises(ConflictError, match="note.*deleted"):
        db.create_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-soft-deleted-note",
            note_id=note_id,
            text="Review source",
            actor_type="user",
            actor_id="user-1",
        )
    assert db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, include_deleted=True) == []  # nosec B101


def test_create_task_rejects_deleted_projection_status(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)

    with pytest.raises(InputError, match="deleted"):
        db.create_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-deleted-projection",
            note_id=note_id,
            text="Review source",
            projection_status="deleted",
            actor_type="user",
            actor_id="user-1",
        )
    assert db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, include_deleted=True) == []  # nosec B101


def test_list_helpers_clamp_negative_limits(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    for index in range(3):
        _create_task(db, note_id, task_id=f"task-{index}")

    assert len(db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=-10)) == 1  # nosec B101
    assert len(db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=-10)) == 1  # nosec B101


def test_list_tasks_filters_query_and_metadata_before_limit_and_offset(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_named_task(db, note_id, task_id="task-a", text="Alpha filler", metadata={"priority": "low"})
    _create_named_task(db, note_id, task_id="task-b", text="Beta filler", metadata={"priority": "low"})
    _create_named_task(db, note_id, task_id="task-c", text="Needle first", metadata={"priority": "high"})
    _create_named_task(db, note_id, task_id="task-d", text="Needle second", metadata={"priority": "high"})

    queried = db.list_tasks(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id, query="needle", limit=1
    )
    second_high = db.list_tasks(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        metadata_filters={"priority": "high"},
        offset=1,
        limit=1,
    )
    combined = db.list_tasks(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        query="needle",
        metadata_filters={"priority": "high"},
        limit=10,
    )

    assert [task["id"] for task in queried] == ["task-c"]  # nosec B101
    assert [task["id"] for task in second_high] == ["task-d"]  # nosec B101
    assert [task["id"] for task in combined] == ["task-c", "task-d"]  # nosec B101


def test_list_recent_task_activity_returns_newest_without_changing_default_order(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    first = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="user",
    )
    second = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="agent",
    )
    third = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="agent",
    )

    ascending_events = db.list_task_activity(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id=task["id"], limit=10
    )
    recent_events = db.list_recent_task_activity(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id=task["id"], limit=2
    )

    assert [event["id"] for event in ascending_events[-3:]] == [first["id"], second["id"], third["id"]]  # nosec B101
    assert [event["id"] for event in recent_events] == [third["id"], second["id"]]  # nosec B101


def test_list_recent_unread_task_activity_filters_read_state_before_limit(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    older_unread_event = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="agent",
    )
    newer_dismissed_event = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="agent",
    )
    db.mark_task_activity_dismissed(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=newer_dismissed_event["id"], user_id=db.client_id
    )

    user_one_events = db.list_recent_unread_task_activity(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, user_id=db.client_id, actor_type="agent", limit=1
    )
    user_two_events = db.list_recent_unread_task_activity(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, user_id="user-2", actor_type="agent", limit=1
    )

    assert [event["id"] for event in user_one_events] == [older_unread_event["id"]]  # nosec B101
    assert user_two_events == []  # nosec B101


def test_list_helpers_reject_nonnumeric_limits(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)

    with pytest.raises(InputError, match="limit"):
        db.list_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit="many")


def test_candidate_notes_for_task_discovery_clamps_oversized_limits(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for index in range(3):
        _create_note(db, content=f"- [ ] Review source {index}\n")
    monkeypatch.setattr(db.task_store, "_MAX_LIMIT", 2, raising=False)

    candidates = db.candidate_notes_for_task_discovery(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=10_000
    )

    assert len(candidates) == 2  # nosec B101


def test_update_status_uses_optimistic_locking(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)

    updated = db.update_task_record(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        status="done",
        actor_type="user",
        actor_id="user-1",
    )

    assert updated["status"] == "done"  # nosec B101
    assert updated["version"] == 2  # nosec B101
    assert updated["completed_at"] is not None  # nosec B101
    with pytest.raises(ConflictError, match="version mismatch"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            status="open",
            actor_type="user",
            actor_id="user-1",
        )


def test_update_task_record_rejects_zero_rowcount_update(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    original_execute = db.task_store._execute

    class _ZeroRowcount:
        rowcount = 0

    def _simulate_concurrent_update(conn, query, params=None):
        if "UPDATE note_tasks" in query and "version = version + 1" in query:
            return _ZeroRowcount()
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_concurrent_update)

    with pytest.raises(ConflictError, match="version mismatch"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            status="done",
            actor_type="user",
            actor_id="user-1",
        )


def test_reopen_clears_completed_at_and_records_event_history(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)

    db.update_task_record(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        status="done",
        actor_type="user",
        actor_id="user-1",
    )
    reopened = db.update_task_record(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=2,
        status="open",
        actor_type="user",
        actor_id="user-1",
    )

    assert reopened["status"] == "open"  # nosec B101
    assert reopened["completed_at"] is None  # nosec B101
    events = db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
    status_events = [event for event in events if event["event_type"] == "status_changed"]
    assert [event["old_value_json"]["status"] for event in status_events] == ["open", "done"]  # nosec B101
    assert [event["new_value_json"]["status"] for event in status_events] == ["done", "open"]  # nosec B101


def test_update_task_record_rejects_deleted_tasks(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        allow_record_only=True,
        actor_type="user",
        actor_id="user-1",
    )

    with pytest.raises(ConflictError, match="deleted"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=deleted["version"],
            status="open",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["version"] == deleted["version"]  # nosec B101
    assert task["deleted"] in (1, True)  # nosec B101


def test_update_task_record_rejects_soft_deleted_parent_note(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    with pytest.raises(ConflictError, match="note.*deleted"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            status="done",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["status"] == "open"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_update_task_record_rejects_projection_status_updates(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    with pytest.raises(InputError, match="projection_status"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_status="unlinked",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_update_task_record_rejects_ambiguous_projected_tasks(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id, projection_status="ambiguous")

    with pytest.raises(ConflictError, match="ambiguous"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=2,
            status="done",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["status"] == "open"  # nosec B101
    assert task["version"] == 2  # nosec B101


def test_update_task_record_rejects_drifted_ambiguous_projection_status(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _force_projection_status_drift(
        db,
        "task-1",
        task_status="live",
        projection_status="ambiguous",
    )

    with pytest.raises(ConflictError, match="projection status mismatch"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            status="done",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["status"] == "open"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_update_task_record_rejects_drifted_projection_note_ownership(db: CharactersRAGDB) -> None:
    owning_note_id = _create_note(db, content="- [ ] Owning note\n")
    other_note_id = _create_note(db, content="- [ ] Other note\n")
    _create_task(db, owning_note_id)
    _set_projection(db, "task-1", owning_note_id)
    _force_projection_note_drift(db, "task-1", other_note_id)

    with pytest.raises(ConflictError, match="projection ownership mismatch"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            status="done",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    events = db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
    assert task["status"] == "open"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert [event["event_type"] for event in events] == ["created"]  # nosec B101


def test_update_task_record_rejects_unlinked_projected_tasks_by_default(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    unlinked = db.mark_task_unlinked(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        actor_type="system",
        actor_id="reconciler",
    )

    with pytest.raises(ConflictError, match="unlinked"):
        db.update_task_record(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=unlinked["version"],
            text="Review source again",
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["text"] == "Review source"  # nosec B101
    assert task["version"] == unlinked["version"]  # nosec B101


def test_mark_task_unlinked_rejects_drifted_unlinked_projection_status(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _force_projection_status_drift(
        db,
        "task-1",
        task_status="live",
        projection_status="unlinked",
    )

    with pytest.raises(ConflictError, match="projection status mismatch"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_mark_task_unlinked_rejects_zero_rowcount_update(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_execute = db.task_store._execute
    projection_update_attempted = False

    class _ZeroRowcount:
        rowcount = 0

    def _simulate_concurrent_update(conn, query, params=None):
        nonlocal projection_update_attempted
        if "UPDATE note_tasks" in query and "version = version + 1" in query:
            return _ZeroRowcount()
        if "UPDATE task_note_projections" in query:
            projection_update_attempted = True
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_concurrent_update)

    with pytest.raises(ConflictError, match="version mismatch"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    assert projection_update_attempted is False  # nosec B101


def test_mark_task_unlinked_rejects_deleted_tasks(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        projection_note_id=note_id,
        projection_note_version=1,
        projection_line_number=1,
        actor_type="user",
        actor_id="user-1",
    )

    with pytest.raises(ConflictError, match="deleted"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=deleted["version"],
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "deleted"  # nosec B101
    assert task["version"] == deleted["version"]  # nosec B101


def test_mark_task_unlinked_rejects_soft_deleted_parent_note(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    with pytest.raises(ConflictError, match="note.*deleted"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_mark_task_unlinked_rejects_missing_live_projection_row(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _delete_projection(db, "task-1")

    with pytest.raises(ConflictError, match="projection.*missing"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _event_count(db, "task-1", "unlinked") == 0  # nosec B101


def test_mark_task_unlinked_rejects_projection_update_zero_rowcount(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_execute = db.task_store._execute
    race_applied = False

    def _simulate_projection_delete_race(conn, query, params=None):
        nonlocal race_applied
        if not race_applied and "UPDATE task_note_projections" in query:
            race_applied = True
            original_execute(conn, "DELETE FROM task_note_projections WHERE task_id = ?", ("task-1",))
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_projection_delete_race)

    with pytest.raises(ConflictError, match="projection.*changed"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _projection_count(db, "task-1") == 1  # nosec B101
    assert _event_count(db, "task-1", "unlinked") == 0  # nosec B101


def test_mark_task_unlinked_rejects_projection_locator_refresh_race(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_projection = _projection_row(db, "task-1")
    original_execute = db.task_store._execute
    race_applied = False

    def _simulate_projection_locator_refresh_race(conn, query, params=None):
        nonlocal race_applied
        if not race_applied and "UPDATE task_note_projections" in query:
            race_applied = True
            original_execute(
                conn,
                """
                UPDATE task_note_projections
                   SET note_version = ?,
                       line_number = ?,
                       start_offset = ?,
                       end_offset = ?,
                       normalized_text_hash = ?,
                       occurrence_index = ?,
                       block_fingerprint = ?,
                       raw_line = ?
                 WHERE task_id = ?
                """,
                (2, 2, 4, 24, "sha256:refreshed", 1, "block-2", "- [ ] Review source refreshed", "task-1"),
            )
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_projection_locator_refresh_race)

    with pytest.raises(ConflictError, match="projection.*changed"):
        db.mark_task_unlinked(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="system",
            actor_id="reconciler",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _projection_row(db, "task-1") == original_projection  # nosec B101
    assert _event_count(db, "task-1", "unlinked") == 0  # nosec B101


def test_soft_delete_projected_task_transactionally(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    with db.transaction() as conn:
        monkeypatch.setattr(
            db,
            "transaction",
            lambda: pytest.fail("task helper should use the explicit transaction connection"),
        )
        deleted = db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
            conn=conn,
        )

    assert deleted["deleted"] in (1, True)  # nosec B101
    assert deleted["projection_status"] == "deleted"  # nosec B101
    assert deleted["version"] == 2  # nosec B101
    fetched = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
    assert fetched is None  # nosec B101
    included = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert included is not None  # nosec B101
    assert included["deleted"] in (1, True)  # nosec B101


def test_soft_delete_task_rejects_soft_deleted_parent_note(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    with pytest.raises(ConflictError, match="note.*deleted"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert delete_events == []  # nosec B101


def test_soft_delete_task_rejects_repeat_delete_without_new_version_or_event(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        projection_note_id=note_id,
        projection_note_version=1,
        projection_line_number=1,
        actor_type="user",
        actor_id="user-1",
    )

    with pytest.raises(ConflictError, match="deleted"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=deleted["version"],
            allow_record_only=True,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["version"] == deleted["version"]  # nosec B101
    assert len(delete_events) == 1  # nosec B101


def test_set_task_projection_rejects_deleted_tasks(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        projection_note_id=note_id,
        projection_note_version=1,
        projection_line_number=1,
        actor_type="user",
        actor_id="user-1",
    )

    with pytest.raises(ConflictError, match="deleted"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=note_id,
            note_version=2,
            line_number=1,
            start_offset=0,
            end_offset=20,
            normalized_text_hash="sha256:review-again",
            occurrence_index=0,
            block_fingerprint="block-2",
            raw_line="- [ ] Review source",
            has_child_content=False,
            projection_status="live",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "deleted"  # nosec B101
    assert task["version"] == deleted["version"]  # nosec B101


def test_set_task_projection_rejects_soft_deleted_parent_note(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    assert db.soft_delete_note(note_id, expected_version=1) is True  # nosec B101

    with pytest.raises(ConflictError, match="note.*deleted"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=note_id,
            note_version=2,
            line_number=1,
            start_offset=0,
            end_offset=20,
            normalized_text_hash="sha256:review-again",
            occurrence_index=0,
            block_fingerprint="block-2",
            raw_line="- [ ] Review source",
            has_child_content=False,
            projection_status="live",
        )
    assert _projection_count(db, "task-1") == 0  # nosec B101


def test_set_task_projection_rejects_projection_status_race(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_execute = db.task_store._execute
    race_applied = False

    def _simulate_projection_status_race(conn, query, params=None):
        nonlocal race_applied
        if not race_applied and "UPDATE note_tasks" in query and "SET projection_status" in query:
            race_applied = True
            original_execute(
                conn,
                "UPDATE note_tasks SET projection_status = ? WHERE id = ?",
                ("unlinked", "task-1"),
            )
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_projection_status_race)

    with pytest.raises(ConflictError, match="projection.*changed"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=note_id,
            note_version=2,
            line_number=1,
            start_offset=0,
            end_offset=20,
            normalized_text_hash="sha256:review-race",
            occurrence_index=0,
            block_fingerprint="block-race",
            raw_line="- [ ] Review source",
            has_child_content=False,
            projection_status="live",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_set_task_projection_bumps_version_when_projection_status_changes(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    db.set_task_projection(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        note_id=note_id,
        note_version=2,
        line_number=1,
        start_offset=0,
        end_offset=20,
        normalized_text_hash="sha256:review-ambiguous",
        occurrence_index=0,
        block_fingerprint="block-ambiguous",
        raw_line="- [ ] Review source",
        has_child_content=False,
        projection_status="ambiguous",
    )

    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "ambiguous"  # nosec B101
    assert task["version"] == 2  # nosec B101


def test_set_task_projection_refresh_does_not_bump_live_task_version(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    db.set_task_projection(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        note_id=note_id,
        note_version=2,
        line_number=2,
        start_offset=1,
        end_offset=21,
        normalized_text_hash="sha256:review-refresh",
        occurrence_index=0,
        block_fingerprint="block-refresh",
        raw_line="- [ ] Review source",
        has_child_content=False,
        projection_status="live",
    )

    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_soft_delete_task_rejects_ambiguous_projection_without_mutation(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id, projection_status="ambiguous")

    with pytest.raises(ConflictError, match="ambiguous"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=2,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["projection_status"] == "ambiguous"  # nosec B101
    assert task["version"] == 2  # nosec B101
    assert delete_events == []  # nosec B101


def test_soft_delete_task_rejects_drifted_unlinked_projection_status(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _force_projection_status_drift(
        db,
        "task-1",
        task_status="live",
        projection_status="unlinked",
    )

    with pytest.raises(ConflictError, match="projection status mismatch"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert delete_events == []  # nosec B101


def test_set_task_projection_rejects_deleted_projection_status_for_active_task(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    with pytest.raises(InputError, match="deleted"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=note_id,
            note_version=2,
            line_number=1,
            start_offset=0,
            end_offset=20,
            normalized_text_hash="sha256:review-deleted",
            occurrence_index=0,
            block_fingerprint="block-deleted",
            raw_line="- [ ] Review source",
            has_child_content=False,
            projection_status="deleted",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["projection_status"] == "live"  # nosec B101


def test_set_task_projection_requires_task_note_ownership(db: CharactersRAGDB) -> None:
    owning_note_id = _create_note(db, content="- [ ] Owning note\n")
    other_note_id = _create_note(db, content="- [ ] Other note\n")
    _create_task(db, owning_note_id)

    with pytest.raises(ConflictError, match="owning note"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=other_note_id,
            note_version=1,
            line_number=1,
            start_offset=0,
            end_offset=16,
            normalized_text_hash="sha256:other",
            occurrence_index=0,
            block_fingerprint="block-other",
            raw_line="- [ ] Other note",
            has_child_content=False,
        )
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        allow_record_only=True,
        actor_type="user",
        actor_id="user-1",
    )
    assert deleted["deleted"] in (1, True)  # nosec B101


def test_set_task_projection_rejects_drifted_projection_note_ownership(db: CharactersRAGDB) -> None:
    owning_note_id = _create_note(db, content="- [ ] Owning note\n")
    other_note_id = _create_note(db, content="- [ ] Other note\n")
    _create_task(db, owning_note_id)
    _set_projection(db, "task-1", owning_note_id)
    _force_projection_note_drift(db, "task-1", other_note_id)

    with pytest.raises(ConflictError, match="projection ownership mismatch"):
        db.set_task_projection(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            note_id=owning_note_id,
            note_version=2,
            line_number=1,
            start_offset=0,
            end_offset=20,
            normalized_text_hash="sha256:review-again",
            occurrence_index=0,
            block_fingerprint="block-2",
            raw_line="- [ ] Review source",
            has_child_content=False,
            projection_status="live",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101


def test_soft_delete_task_rejects_drifted_projection_note_ownership(db: CharactersRAGDB) -> None:
    owning_note_id = _create_note(db, content="- [ ] Owning note\n")
    other_note_id = _create_note(db, content="- [ ] Other note\n")
    _create_task(db, owning_note_id)
    _set_projection(db, "task-1", owning_note_id)
    _force_projection_note_drift(db, "task-1", other_note_id)

    with pytest.raises(ConflictError, match="projection ownership mismatch"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=owning_note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert delete_events == []  # nosec B101


def test_soft_delete_task_rejects_missing_live_projection_row(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _delete_projection(db, "task-1")

    with pytest.raises(ConflictError, match="projection.*missing"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _event_count(db, "task-1", "deleted") == 0  # nosec B101


def test_record_only_soft_delete_allows_missing_live_projection_row(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    _delete_projection(db, "task-1")

    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        allow_record_only=True,
        actor_type="user",
        actor_id="user-1",
    )

    assert deleted["deleted"] in (1, True)  # nosec B101
    assert deleted["projection_status"] == "deleted"  # nosec B101
    assert deleted["version"] == 2  # nosec B101
    assert _projection_count(db, "task-1") == 0  # nosec B101


def test_soft_delete_task_rejects_projection_update_zero_rowcount(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_execute = db.task_store._execute
    race_applied = False

    def _simulate_projection_delete_race(conn, query, params=None):
        nonlocal race_applied
        if not race_applied and "UPDATE task_note_projections" in query:
            race_applied = True
            original_execute(conn, "DELETE FROM task_note_projections WHERE task_id = ?", ("task-1",))
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_projection_delete_race)

    with pytest.raises(ConflictError, match="projection.*changed"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _projection_count(db, "task-1") == 1  # nosec B101
    assert _event_count(db, "task-1", "deleted") == 0  # nosec B101


def test_soft_delete_task_rejects_projection_locator_refresh_race(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_projection = _projection_row(db, "task-1")
    original_execute = db.task_store._execute
    race_applied = False

    def _simulate_projection_locator_refresh_race(conn, query, params=None):
        nonlocal race_applied
        if not race_applied and "UPDATE task_note_projections" in query:
            race_applied = True
            original_execute(
                conn,
                """
                UPDATE task_note_projections
                   SET note_version = ?,
                       line_number = ?,
                       start_offset = ?,
                       end_offset = ?,
                       normalized_text_hash = ?,
                       occurrence_index = ?,
                       block_fingerprint = ?,
                       raw_line = ?
                 WHERE task_id = ?
                """,
                (2, 2, 4, 24, "sha256:refreshed", 1, "block-2", "- [ ] Review source refreshed", "task-1"),
            )
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_projection_locator_refresh_race)

    with pytest.raises(ConflictError, match="projection.*changed"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["projection_status"] == "live"  # nosec B101
    assert task["version"] == 1  # nosec B101
    assert _projection_row(db, "task-1") == original_projection  # nosec B101
    assert _event_count(db, "task-1", "deleted") == 0  # nosec B101


def test_soft_delete_task_rejects_zero_rowcount_update(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    original_execute = db.task_store._execute
    projection_update_attempted = False

    class _ZeroRowcount:
        rowcount = 0

    def _simulate_concurrent_update(conn, query, params=None):
        nonlocal projection_update_attempted
        if "UPDATE note_tasks" in query and "version = version + 1" in query:
            return _ZeroRowcount()
        if "UPDATE task_note_projections" in query:
            projection_update_attempted = True
        return original_execute(conn, query, params)

    monkeypatch.setattr(db.task_store, "_execute", _simulate_concurrent_update)

    with pytest.raises(ConflictError, match="version mismatch"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            projection_note_id=note_id,
            projection_note_version=1,
            projection_line_number=1,
            actor_type="user",
            actor_id="user-1",
        )
    assert projection_update_attempted is False  # nosec B101


def test_record_only_soft_delete_is_allowed_for_unlinked_task(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    unlinked = db.mark_task_unlinked(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        actor_type="system",
        actor_id="reconciler",
    )
    assert unlinked["projection_status"] == "unlinked"  # nosec B101
    assert unlinked["version"] == 2  # nosec B101
    deleted = db.soft_delete_task(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=2,
        allow_record_only=True,
        actor_type="user",
        actor_id="user-1",
    )

    assert deleted["deleted"] in (1, True)  # nosec B101
    assert deleted["projection_status"] == "deleted"  # nosec B101
    assert deleted["version"] == 3  # nosec B101


def test_soft_delete_task_rejects_unlinked_without_record_only(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)
    unlinked = db.mark_task_unlinked(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        expected_version=1,
        actor_type="system",
        actor_id="reconciler",
    )

    with pytest.raises(ConflictError, match="unlinked"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=unlinked["version"],
            actor_type="user",
            actor_id="user-1",
        )
    task = db.get_task(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1", include_deleted=True)
    delete_events = [
        event
        for event in db.list_task_activity(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id="task-1")
        if event["event_type"] == "deleted"
    ]
    assert task["deleted"] in (0, False)  # nosec B101
    assert task["version"] == unlinked["version"]  # nosec B101
    assert delete_events == []  # nosec B101


def test_rejects_ambiguous_projection_deletion(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    _set_projection(db, "task-1", note_id)

    with pytest.raises(InputError, match="projection deletion is ambiguous"):
        db.soft_delete_task(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="task-1",
            expected_version=1,
            actor_type="user",
            actor_id="user-1",
        )


def test_reconciliation_state_is_recorded_per_note_version(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)

    first = db.set_reconciliation_state(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        note_version=1,
        status="clean",
        item_count=1,
        warning_count=0,
        cursor="line:1",
    )
    assert first["note_version"] == 1  # nosec B101
    assert first["status"] == "clean"  # nosec B101
    second = db.set_reconciliation_state(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        note_version=2,
        status="warnings",
        item_count=2,
        warning_count=1,
        cursor="line:2",
    )
    assert second["note_version"] == 2  # nosec B101
    assert second["status"] == "warnings"  # nosec B101
    fetched = db.get_reconciliation_state(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id)
    assert fetched == second  # nosec B101


def test_set_reconciliation_state_maps_missing_note_fk_to_conflict(db: CharactersRAGDB) -> None:
    with pytest.raises(ConflictError, match="note"):
        db.set_reconciliation_state(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            note_id="missing-note",
            note_version=1,
            status="clean",
            item_count=0,
            warning_count=0,
        )


def test_record_task_event_maps_duplicate_event_id_to_conflict(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        event_id="event-1",
        note_id=note_id,
        event_type="created",
        actor_type="user",
        actor_id="user-1",
    )

    with pytest.raises(ConflictError, match="event.*already exists"):
        db.record_task_event(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            event_id="event-1",
            note_id=note_id,
            event_type="created",
            actor_type="user",
            actor_id="user-1",
        )


def test_record_task_event_maps_missing_task_fk_to_conflict(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    with pytest.raises(ConflictError, match="task not found"):
        db.record_task_event(
            owner_user_id=db.client_id,
            dataset_id=LOCAL_UNBOUND,
            task_id="missing-task",
            note_id=note_id,
            event_type="updated",
            actor_type="user",
            actor_id="user-1",
        )


def test_mark_task_activity_read_maps_missing_event_fk_to_conflict(db: CharactersRAGDB) -> None:
    with pytest.raises(ConflictError, match="event"):
        db.mark_task_activity_read(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id="missing-event", user_id=db.client_id
        )


def test_mark_task_activity_dismissed_maps_missing_event_fk_to_conflict(db: CharactersRAGDB) -> None:
    with pytest.raises(ConflictError, match="event"):
        db.mark_task_activity_dismissed(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id="missing-event", user_id=db.client_id
        )


def test_activity_read_and_dismiss_state_is_per_user(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    event = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        note_id=note_id,
        event_type="status_changed",
        actor_type="agent",
        actor_id="assistant-1",
        old_value={"status": "open"},
        new_value={"status": "done"},
        tool_name="notes.tasks.update_status",
        policy_mode="autonomous",
    )

    assert (
        db.get_task_activity_read_state(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id
        )
        is None
    )  # nosec B101
    read = db.mark_task_activity_read(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id
    )
    assert read["event_id"] == event["id"]  # nosec B101
    assert read["user_id"] == db.client_id  # nosec B101
    assert read["read_at"] is not None  # nosec B101
    assert read["dismissed_at"] is None  # nosec B101
    dismissed = db.mark_task_activity_dismissed(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id
    )
    assert dismissed["read_at"] == read["read_at"]  # nosec B101
    assert dismissed["dismissed_at"] is not None  # nosec B101
    assert (
        db.get_task_activity_read_state(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id="user-2"
        )
        is None
    )  # nosec B101


def test_activity_read_and_dismiss_helpers_accept_explicit_transaction_connection(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)
    event = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id="task-1",
        note_id=note_id,
        event_type="status_changed",
        actor_type="agent",
        actor_id="assistant-1",
        old_value={"status": "open"},
        new_value={"status": "done"},
    )

    with db.transaction() as conn:
        monkeypatch.setattr(
            db,
            "transaction",
            lambda: pytest.fail("task activity helpers should use the explicit transaction connection"),
        )
        read = db.mark_task_activity_read(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id, conn=conn
        )
        dismissed = db.mark_task_activity_dismissed(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id, conn=conn
        )

    assert read["read_at"] is not None  # nosec B101
    assert dismissed["dismissed_at"] is not None  # nosec B101


def test_candidate_notes_for_task_discovery_excludes_currently_reconciled_notes(db: CharactersRAGDB) -> None:
    note_id = _create_note(db, content="Intro\n- [ ] Review source\n")
    plain_note_id = _create_note(db, content="No checklist here")

    candidates = db.candidate_notes_for_task_discovery(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=10)
    assert [row["id"] for row in candidates] == [note_id]  # nosec B101
    db.set_reconciliation_state(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        note_version=1,
        status="clean",
        item_count=1,
        warning_count=0,
    )

    assert db.candidate_notes_for_task_discovery(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=10) == []  # nosec B101
    assert plain_note_id not in {row["id"] for row in candidates}  # nosec B101


def test_candidate_notes_for_task_discovery_matches_parser_checkbox_bullets_and_spacing(db: CharactersRAGDB) -> None:
    dash_note_id = _create_note(db, content="- [ ] Dash task\n")
    star_note_id = _create_note(db, content="* [x] Star task\n")
    plus_note_id = _create_note(db, content="+ [X] Plus task\n")
    tab_note_id = _create_note(db, content="-\t[ ] Tab task\n")
    spaced_note_id = _create_note(db, content="*   [x] Spaced task\n")

    candidates = db.candidate_notes_for_task_discovery(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=10)

    assert {row["id"] for row in candidates} == {  # nosec B101
        dash_note_id,
        star_note_id,
        plus_note_id,
        tab_note_id,
        spaced_note_id,
    }


def test_candidate_notes_for_task_discovery_excludes_current_warning_state_until_note_changes(
    db: CharactersRAGDB,
) -> None:
    note_id = _create_note(db, content="- [ ] Review @due(not-a-date)\n")
    db.set_reconciliation_state(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        note_version=1,
        status="warnings",
        item_count=1,
        warning_count=1,
    )

    assert db.candidate_notes_for_task_discovery(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, limit=10) == []  # nosec B101
    assert (
        db.count_candidate_notes_for_task_discovery(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id
        )
        == 0
    )  # nosec B101

    db.update_note(
        note_id=note_id,
        update_data={"content": "- [ ] Review @due(not-a-date)\n- [ ] Follow up\n"},
        expected_version=1,
    )

    assert (
        db.count_candidate_notes_for_task_discovery(
            owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note_id
        )
        == 1
    )  # nosec B101


def test_scoped_task_lookup_requires_exact_owner_and_dataset(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    _create_task(db, note_id)

    assert (
        db.get_task(  # nosec B101
            owner_user_id=db.client_id,
            dataset_id="local-unbound",
            task_id="task-1",
        )["id"]
        == "task-1"
    )
    assert (
        db.get_task(  # nosec B101
            owner_user_id="other-owner",
            dataset_id="local-unbound",
            task_id="task-1",
        )
        is None
    )
    assert (
        db.get_task(  # nosec B101
            owner_user_id=db.client_id,
            dataset_id="other-dataset",
            task_id="task-1",
        )
        is None
    )


def test_canonical_task_store_rejects_omitted_scope(db: CharactersRAGDB) -> None:
    with pytest.raises(TypeError):
        db.get_task(task_id="missing-task")


def test_projection_and_unlink_versions_do_not_change_canonical_identity(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    created = _create_task(db, note_id)
    _set_projection(db, created["id"], note_id)

    unlinked = db.mark_task_unlinked(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, task_id=created["id"], expected_version=created["version"]
    )

    assert unlinked["version"] == created["version"] + 1  # nosec B101
    assert unlinked["canonical_revision"] == created["canonical_revision"]  # nosec B101
    assert unlinked["canonical_hash"] == created["canonical_hash"]  # nosec B101


def test_canonical_task_mutation_advances_revision_and_hash_once(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    created = _create_task(db, note_id)

    updated = db.update_task_record(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=created["id"],
        expected_version=created["version"],
        text="Review canonical source",
    )

    assert updated["version"] == created["version"] + 1  # nosec B101
    assert updated["canonical_revision"] == created["canonical_revision"] + 1  # nosec B101
    assert updated["canonical_hash"] != created["canonical_hash"]  # nosec B101


def test_bind_local_task_graph_rekeys_complete_scope_atomically(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    task = _create_task(db, note_id)
    _set_projection(db, task["id"], note_id)
    event = db.record_task_event(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        task_id=task["id"],
        note_id=note_id,
        event_type="updated",
        actor_type="user",
    )
    db.mark_task_activity_read(
        owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, event_id=event["id"], user_id=db.client_id
    )
    db.set_reconciliation_state(
        owner_user_id=db.client_id,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        note_version=1,
        status="clean",
        item_count=1,
        warning_count=0,
    )
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO task_projection_drifts (
                owner_user_id,dataset_id,id,note_id,task_id,marker_base_revision,
                marker_base_hash,reason_code,status,created_at,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                db.client_id,
                "local-unbound",
                "drift-1",
                note_id,
                task["id"],
                1,
                task["canonical_hash"],
                "both_changed",
                "open",
                task["created_at"],
                task["updated_at"],
            ),
        )

    result = db.bind_local_task_graph_to_dataset(
        owner_user_id=db.client_id,
        target_dataset_id="dataset-a",
    )

    assert result == {  # nosec B101
        "note_tasks": 1,
        "task_note_projections": 1,
        "task_events": 2,
        "task_event_read_state": 1,
        "note_task_reconciliation_state": 1,
        "task_projection_drifts": 1,
    }
    assert (
        db.get_task(  # nosec B101
            owner_user_id=db.client_id, dataset_id="local-unbound", task_id=task["id"]
        )
        is None
    )
    assert (
        db.get_task(  # nosec B101
            owner_user_id=db.client_id, dataset_id="dataset-a", task_id=task["id"]
        )["id"]
        == task["id"]
    )


def test_bind_local_task_graph_rejects_target_collision_without_partial_rekey(db: CharactersRAGDB) -> None:
    note_id = _create_note(db)
    local_task = _create_task(db, note_id, task_id="collision-task")
    db.execute_query(
        "INSERT INTO note_task_scope_authority(owner_user_id,dataset_id) VALUES (?,?)",
        (db.client_id, "dataset-a"),
    )
    db.create_task(
        owner_user_id=db.client_id,
        dataset_id="dataset-a",
        task_id=local_task["id"],
        note_id=note_id,
        text="Existing target task",
    )
    db.execute_query(
        "DELETE FROM note_task_scope_authority WHERE owner_user_id=?",
        (db.client_id,),
    )

    with pytest.raises(ConflictError, match="collision"):
        db.bind_local_task_graph_to_dataset(
            owner_user_id=db.client_id,
            target_dataset_id="dataset-a",
        )

    assert (
        db.get_task(  # nosec B101
            owner_user_id=db.client_id, dataset_id="local-unbound", task_id=local_task["id"]
        )["id"]
        == local_task["id"]
    )


def test_discovery_preserves_parser_results_for_imported_and_fenced_bullets(db: CharactersRAGDB) -> None:
    bodies = [
        "- [ ] Dash", "* [x] Star", "+ [X] Plus", "-   [ ] Wide", "*\t[x] Tab", "+ \t [ ] Mixed",
        "```markdown\n+ [ ] Example\n```", "Plain prose",
    ]
    notes = {_create_note(db, body): body for body in bodies}
    scope = {"owner_user_id": db.client_id, "dataset_id": LOCAL_UNBOUND}
    selected = db.candidate_notes_for_task_discovery(**scope)
    assert len(selected) == db.count_candidate_notes_for_task_discovery(**scope)  # nosec B101
    NotesTaskService().reconcile_stale_notes(
        db=db, owner_user_id=db.client_id, limit=10, actor=TaskActor(actor_type="system", actor_id="sweep"),
    )
    for note_id, body in notes.items():
        parsed = parse_note_checklists(note_id=note_id, note_version=1, content=body)
        tasks = db.list_tasks(**scope, note_id=note_id)
        assert [(t["text"], t["status"]) for t in tasks] == [  # nosec B101
            (item.text, "done" if item.checked else "open") for item in parsed.items
        ]


def test_projection_only_discovery_uses_active_owner_and_dataset_without_reconciliation_state(db: CharactersRAGDB) -> None:
    scope = {"owner_user_id": db.client_id, "dataset_id": LOCAL_UNBOUND}
    live_note = _create_note(db, "No markup")
    tombstone = _create_note(db, "Also no markup")
    _create_note(db, "Never projected")
    for note in (live_note, tombstone):
        _create_task(db, note, task_id=note)
        _set_projection(db, note, note)
    db.soft_delete_note(tombstone, expected_version=1)
    assert db.get_reconciliation_state(**scope, note_id=live_note) is None  # nosec B101
    for owner, dataset, expected in (
        (db.client_id, LOCAL_UNBOUND, [live_note]), ("other", LOCAL_UNBOUND, []), (db.client_id, "other", []),
    ):
        key = {"owner_user_id": owner, "dataset_id": dataset}
        assert [row["id"] for row in db.candidate_notes_for_task_discovery(**key, limit=1)] == expected  # nosec B101
        assert db.count_candidate_notes_for_task_discovery(**key) == len(expected)  # nosec B101
        assert db.count_candidate_notes_for_task_discovery(**key, note_id=live_note) == len(expected)  # nosec B101


@pytest.mark.parametrize("size", [1, 500])
def test_unchanged_reconciliation_reads_live_tasks_and_locators_in_bulk(db, monkeypatch, size) -> None:
    service = NotesTaskService()
    note = _create_note(db, "\n".join(f"- [ ] Task {i}" for i in range(size)))
    scope = {"owner_user_id": db.client_id, "dataset_id": LOCAL_UNBOUND}
    args = {"db": db, "note_id": note, "owner_user_id": db.client_id, "actor": TaskActor(actor_type="system")}
    initial = service.reconcile_note_current(**args)
    assert initial.created_count == size  # nosec B101
    first_id = initial.created_task_ids[0]
    initial_pair = {
        "task": db.get_task(**scope, task_id=first_id),
        "projection": db.get_task_projection(**scope, task_id=first_id),
    }
    loader = db.task_store.list_live_projected_tasks
    reads = []
    pairs = []

    def measure(**kwargs):
        sql = []
        conn = kwargs["conn"]
        conn.set_trace_callback(sql.append)
        try:
            result = loader(**kwargs)
        finally:
            conn.set_trace_callback(None)
        reads.append(sum(query.lstrip().upper().startswith("SELECT") for query in sql))
        pairs.extend(result)
        return result

    monkeypatch.setattr(db.task_store, "list_live_projected_tasks", measure)
    unchanged = service.reconcile_note_current(**args)
    assert reads == [1]  # nosec B101
    assert (unchanged.created_count, unchanged.updated_count, unchanged.unlinked_count) == (0, 0, 0)  # nosec B101
    assert set(unchanged.matched_task_ids) == set(initial.created_task_ids)  # nosec B101
    ordering = [(pair["task"]["created_at"], pair["task"]["id"]) for pair in pairs]
    assert ordering == sorted(ordering)  # nosec B101
    assert next(pair for pair in pairs if pair["task"]["id"] == first_id) == initial_pair  # nosec B101


@pytest.mark.parametrize(
    ("damage", "reason"),
    [("missing", "missing"), ("wrong_status", "status mismatch"), ("wrong_note", "ownership mismatch")],
)
def test_bulk_live_projection_load_retains_conflicts_and_owner_isolation(db, damage, reason) -> None:
    note = _create_note(db)
    task_id = "projected-task"
    _create_task(db, note, task_id=task_id)
    if damage != "missing":
        _set_projection(db, task_id, note)
        if damage == "wrong_status":
            _force_projection_status_drift(db, task_id, task_status="live", projection_status="unlinked")
        else:
            _force_projection_note_drift(db, task_id, _create_note(db))
    loader = db.task_store.list_live_projected_tasks
    assert loader(owner_user_id="other", dataset_id=LOCAL_UNBOUND, note_id=note) == []  # nosec B101
    assert loader(owner_user_id=db.client_id, dataset_id="other", note_id=note) == []  # nosec B101
    with pytest.raises(ConflictError, match=reason):
        loader(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=note)


def test_another_owners_locator_cannot_satisfy_a_missing_live_projection(db: CharactersRAGDB) -> None:
    task_id = "overlapping-id"
    local_note = _create_note(db)
    _create_task(db, local_note, task_id=task_id)
    other = CharactersRAGDB(str(db.db_path), client_id="other")
    try:
        other_note = _create_note(other)
        _create_task(other, other_note, task_id=task_id)
        _set_projection(other, task_id, other_note)
        foreign, = other.task_store.list_live_projected_tasks(
            owner_user_id=other.client_id, dataset_id=LOCAL_UNBOUND, note_id=other_note,
        )
        assert foreign["projection"]["note_id"] == other_note  # nosec B101
        with pytest.raises(ConflictError, match="missing"):
            db.task_store.list_live_projected_tasks(owner_user_id=db.client_id, dataset_id=LOCAL_UNBOUND, note_id=local_note)
    finally:
        other.close_all_connections()
