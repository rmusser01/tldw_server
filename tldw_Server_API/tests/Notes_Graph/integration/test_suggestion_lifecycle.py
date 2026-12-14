from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.suggestion_content import content_fingerprint

pytestmark = pytest.mark.integration

DATASET_ID = "dataset-1"
NOW = datetime(2026, 8, 27, 16, 0, tzinfo=timezone.utc)


def _new_db(tmp_path, *, backend=None) -> CharactersRAGDB:
    db = CharactersRAGDB(
        str(tmp_path / "suggestion-lifecycle.db") if backend is None else ":memory:",
        client_id="owner-1",
        backend=backend,
    )
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO note_task_scope_authority(owner_user_id,dataset_id) VALUES (?,?)",
            (db.client_id, DATASET_ID),
        )
    return db


def _scope(db: CharactersRAGDB, conn) -> None:
    if db.note_graph_suggestion_store.is_postgres:
        conn.execute("SELECT set_config('app.current_dataset_id', ?, true)", (DATASET_ID,))


def _read_graph_row(db: CharactersRAGDB, statement: str, params: tuple[object, ...] = ()):
    with db.transaction(preserve_existing=True) as conn:
        _scope(db, conn)
        return conn.execute(statement, params).fetchone()


def _note_fingerprint(db: CharactersRAGDB, note_id: str) -> str:
    note = db.get_note_by_id(note_id, include_deleted=True)
    assert note is not None
    return content_fingerprint(note["title"], note["content"])


def _expected_run_envelope(run) -> dict[str, object]:
    return {
        "run_id": run.id,
        "provider": run.provider,
        "model": run.model,
        "state": run.state.value,
        "revision": run.revision,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "suggestion_count": run.suggestion_count,
        "related_note_count": run.related_note_count,
        "tag_count": run.tag_count,
        "invalid_item_count": run.invalid_item_count,
        "cancellation_available": run.state.value in {"admitting", "queued", "running"},
        "error_code": run.error_code,
        "guidance_key": run.guidance_key,
    }


def _seed_run(
    db: CharactersRAGDB,
    *,
    source_id: str,
    state: str,
    run_id: str,
    job_id: str | None = None,
) -> None:
    with db.transaction() as conn:
        _scope(db, conn)
        conn.execute(
            "INSERT INTO note_graph_suggestion_runs("
            "id,owner_user_id,dataset_id,source_note_id,source_fingerprint,provider,model,capability_revision,prompt_contract_version,job_id,expected_completion_token,state,revision,created_at,expires_at"
            ") VALUES (?,?,?,?,?,'openai','model-a','cap-v1','prompt-v1',?,? ,?,1,?,?)",
            (
                run_id,
                db.client_id,
                DATASET_ID,
                source_id,
                _note_fingerprint(db, source_id),
                job_id,
                f"completion-{run_id}" if job_id else None,
                state,
                NOW.isoformat(),
                (NOW + timedelta(days=90)).isoformat(),
            ),
        )


def _seed_related_suggestion(
    db: CharactersRAGDB,
    *,
    run_id: str,
    suggestion_id: str,
    source_id: str,
    target_id: str,
    state: str,
) -> None:
    with db.transaction() as conn:
        _scope(db, conn)
        conn.execute(
            "INSERT INTO note_graph_suggestions("
            "id,run_id,owner_user_id,dataset_id,kind,source_note_id,source_fingerprint,target_note_id,target_fingerprint,match_strength,rationale,state,revision,created_at,updated_at"
            ") VALUES (?,?,?,?, 'related_note',?,?,?,?, 'strong','safe rationale',?,1,?,?)",
            (
                suggestion_id,
                run_id,
                db.client_id,
                DATASET_ID,
                source_id,
                _note_fingerprint(db, source_id),
                target_id,
                _note_fingerprint(db, target_id),
                state,
                NOW.isoformat(),
                NOW.isoformat(),
            ),
        )


def _exercise_source_lifecycle(db: CharactersRAGDB) -> None:
    cases = (
        ("admitting", None, "stale"),
        ("admitting", "job-admitting", "cancelling"),
        ("queued", "job-queued", "stale"),
        ("running", "job-running", "cancelling"),
        ("publishing", "job-publishing", "stale"),
    )
    for index, (initial, job_id, expected) in enumerate(cases):
        source_id = f"00000000-0000-4000-8000-{index + 1:012d}"
        target_id = f"00000000-0000-4000-8000-{index + 101:012d}"
        run_id = f"run-source-{initial}-{index}"
        db.add_note(f"Source {initial}", "body", note_id=source_id)
        db.add_note(f"Target {initial}", "body", note_id=target_id)
        _seed_run(db, source_id=source_id, state=initial, run_id=run_id, job_id=job_id)
        if initial == "publishing":
            _seed_related_suggestion(
                db,
                run_id=run_id,
                suggestion_id="source-publishing-staged",
                source_id=source_id,
                target_id=target_id,
                state="staged",
            )

        assert db.update_note(source_id, {"content": "changed"}, expected_version=1)
        with db.transaction() as conn:
            _scope(db, conn)
            run = conn.execute(
                "SELECT state,revision,error_code FROM note_graph_suggestion_runs "
                "WHERE owner_user_id=? AND dataset_id=? AND id=?",
                (db.client_id, DATASET_ID, run_id),
            ).fetchone()
            receipts = conn.execute(
                "SELECT id,operation_kind,state,resource_identity,replay_envelope "
                "FROM note_graph_suggestion_operation_receipts WHERE owner_user_id=? AND dataset_id=? AND resource_identity=?",
                (db.client_id, DATASET_ID, run_id),
            ).fetchall()
        assert run["state"] == expected
        assert int(run["revision"]) == 2
        if initial in {"queued", "running"} or (initial == "admitting" and job_id):
            assert len(receipts) == 1
            assert receipts[0]["operation_kind"] == "run_cancel"
            assert receipts[0]["state"] == "in_progress"
            assert receipts[0]["id"] == db.note_graph_suggestion_store.cancellation_operation_id(
                dataset_id=DATASET_ID,
                run_id=run_id,
                run_revision=1,
            )
            assert "changed" not in str(receipts[0]["replay_envelope"])
        else:
            assert receipts == []
        if initial == "running":
            assert run["error_code"] == "notes_graph_source_changed"
        if initial == "publishing":
            assert db.execute_query(
                "SELECT COUNT(*) AS count FROM note_graph_suggestions WHERE run_id=?",
                (run_id,),
            ).fetchone()["count"] == 0


def _exercise_target_and_restore_lifecycle(db: CharactersRAGDB) -> None:
    source = "00000000-0000-4000-8000-000000000500"
    target = "00000000-0000-4000-8000-000000000501"
    db.add_note("Source", "body", note_id=source)
    db.add_note("Target", "body", note_id=target)

    _seed_run(db, source_id=source, state="succeeded", run_id="run-pending")
    _seed_related_suggestion(
        db,
        run_id="run-pending",
        suggestion_id="pending-target",
        source_id=source,
        target_id=target,
        state="pending",
    )
    assert db.update_note(target, {"title": "Target changed"}, expected_version=1)
    row = _read_graph_row(
        db,
        "SELECT state,revision,decision_reason FROM note_graph_suggestions WHERE id='pending-target'"
    )
    assert (row["state"], int(row["revision"]), row["decision_reason"]) == (
        "stale",
        2,
        "target_changed",
    )

    assert db.soft_delete_note(target, expected_version=2)
    assert db.restore_note(target, expected_version=3)
    restored = _read_graph_row(
        db,
        "SELECT state,revision FROM note_graph_suggestions WHERE id='pending-target'"
    )
    assert (restored["state"], int(restored["revision"])) == ("stale", 2)


def _exercise_source_and_target_suggestion_state_matrix(db: CharactersRAGDB) -> None:
    for role, states in (("source", ("pending", "rejected", "accepting")), ("target", ("rejected",))):
        for index, state in enumerate(states):
            source = f"10000000-0000-4000-8000-{index + (100 if role == 'source' else 200):012d}"
            target = f"10000000-0000-4000-8000-{index + (300 if role == 'source' else 400):012d}"
            run_id = f"run-{role}-{state}"
            suggestion_id = f"suggestion-{role}-{state}"
            db.add_note(f"{role} {state} source", "body", note_id=source)
            db.add_note(f"{role} {state} target", "body", note_id=target)
            _seed_run(db, source_id=source, state="succeeded", run_id=run_id)
            _seed_related_suggestion(
                db,
                run_id=run_id,
                suggestion_id=suggestion_id,
                source_id=source,
                target_id=target,
                state=state,
            )
            changed_note = source if role == "source" else target
            assert db.update_note(changed_note, {"content": "changed"}, expected_version=1)
            row = _read_graph_row(
                db,
                "SELECT state,revision,decision_reason FROM note_graph_suggestions WHERE id=?",
                (suggestion_id,),
            )
            assert (row["state"], int(row["revision"]), row["decision_reason"]) == (
                "stale",
                2,
                f"{role}_changed",
            )


def _exercise_sync_and_soft_delete_entry_points(db: CharactersRAGDB) -> None:
    sync_source = "20000000-0000-4000-8000-000000000001"
    db.add_note("Sync source", "body", note_id=sync_source)
    _seed_run(db, source_id=sync_source, state="queued", run_id="run-sync", job_id="job-sync")
    assert db.upsert_note_from_sync(
        note_id=sync_source,
        title="Sync source changed",
        content="changed",
        conversation_id=None,
        message_id=None,
        sync_client_id=db.client_id,
        object_revision=2,
        object_hash="ignored",
        expected_product_version=1,
        projection_timestamp=(NOW + timedelta(minutes=1)).isoformat(),
    )
    assert _read_graph_row(
        db,
        "SELECT state FROM note_graph_suggestion_runs WHERE id='run-sync'"
    )["state"] == "stale"

    for index, operation in enumerate(("soft_delete_note", "delete_note")):
        source = f"20000000-0000-4000-8000-{index + 10:012d}"
        db.add_note(f"Delete source {index}", "body", note_id=source)
        _seed_run(
            db,
            source_id=source,
            state="queued",
            run_id=f"run-delete-entry-{index}",
            job_id=f"job-delete-entry-{index}",
        )
        if operation == "soft_delete_note":
            assert db.soft_delete_note(source, expected_version=1)
        else:
            assert db.delete_note(source, expected_version=1, hard_delete=False)
        assert _read_graph_row(
            db,
            "SELECT state FROM note_graph_suggestion_runs WHERE id=?",
            (f"run-delete-entry-{index}",),
        )["state"] == "stale"


def _exercise_accepting_target_fence(db: CharactersRAGDB) -> None:
    source = "00000000-0000-4000-8000-000000000600"
    target = "00000000-0000-4000-8000-000000000601"
    db.add_note("Source accepting", "body", note_id=source)
    db.add_note("Target accepting", "body", note_id=target)
    _seed_run(db, source_id=source, state="succeeded", run_id="run-accepting")
    _seed_related_suggestion(
        db,
        run_id="run-accepting",
        suggestion_id="accepting-target",
        source_id=source,
        target_id=target,
        state="accepting",
    )
    with db.transaction() as conn:
        _scope(db, conn)
        conn.execute(
            "UPDATE note_graph_suggestions SET acceptance_lease_token='old-fence',acceptance_lease_expires_at=? "
            "WHERE id='accepting-target'",
            ((NOW + timedelta(minutes=5)).isoformat(),),
        )

    assert db.soft_delete_note(target, expected_version=1)
    row = _read_graph_row(
        db,
        "SELECT state,revision,acceptance_lease_token,acceptance_lease_expires_at "
        "FROM note_graph_suggestions WHERE id='accepting-target'"
    )
    assert (row["state"], int(row["revision"])) == ("stale", 2)
    assert row["acceptance_lease_token"] is None
    assert row["acceptance_lease_expires_at"] is None


def _exercise_tag_membership_does_not_invalidate(db: CharactersRAGDB) -> None:
    source = "00000000-0000-4000-8000-000000000700"
    target = "00000000-0000-4000-8000-000000000701"
    db.add_note("Source tag", "body", note_id=source)
    db.add_note("Target tag", "body", note_id=target)
    _seed_run(db, source_id=source, state="succeeded", run_id="run-tag")
    _seed_related_suggestion(
        db,
        run_id="run-tag",
        suggestion_id="tag-sibling",
        source_id=source,
        target_id=target,
        state="pending",
    )
    before = _note_fingerprint(db, source)
    keyword_id = db.add_keyword("new tag")
    assert keyword_id is not None
    assert db.link_note_to_keyword(source, keyword_id)
    assert _note_fingerprint(db, source) == before
    sibling = _read_graph_row(
        db,
        "SELECT state,revision FROM note_graph_suggestions WHERE id='tag-sibling'"
    )
    assert (sibling["state"], int(sibling["revision"])) == ("pending", 1)


def _exercise_hard_delete_cascades(db: CharactersRAGDB) -> None:
    source = "00000000-0000-4000-8000-000000000800"
    target = "00000000-0000-4000-8000-000000000801"
    db.add_note("Source delete", "body", note_id=source)
    db.add_note("Target delete", "body", note_id=target)
    _seed_run(db, source_id=source, state="succeeded", run_id="run-delete")
    _seed_related_suggestion(
        db,
        run_id="run-delete",
        suggestion_id="delete-suggestion",
        source_id=source,
        target_id=target,
        state="pending",
    )
    with db.transaction() as conn:
        _scope(db, conn)
        conn.execute(
            "INSERT INTO note_graph_suggestion_operation_receipts("
            "id,operation_kind,owner_user_id,dataset_id,source_note_id,resource_identity,"
            "idempotency_key_digest,request_fingerprint,state,http_status,replay_envelope,"
            "created_at,completed_at,expires_at) "
            "VALUES ('delete-receipt','run_admit',?,?,?,?,?,?, 'completed',200,?, ?,?,?)",
            (
                db.client_id,
                DATASET_ID,
                source,
                "run-delete",
                "sha256:key",
                "sha256:request",
                '{"run_id":"run-delete","state":"queued"}',
                NOW.isoformat(),
                NOW.isoformat(),
                (NOW + timedelta(days=90)).isoformat(),
            ),
        )
        conn.execute(
            "INSERT INTO note_graph_suggestion_evidence(suggestion_id,owner_user_id,dataset_id,side,ordinal,note_id,field,content_fingerprint,start_offset,end_offset) "
            "VALUES ('delete-suggestion',?,?, 'source',0,?,'content',?,0,4)",
            (db.client_id, DATASET_ID, source, _note_fingerprint(db, source)),
        )
    assert db.delete_note(source, hard_delete=True)
    assert _read_graph_row(
        db,
        "SELECT COUNT(*) AS count FROM note_graph_suggestion_runs WHERE id='run-delete'"
    )["count"] == 0
    assert _read_graph_row(
        db,
        "SELECT COUNT(*) AS count FROM note_graph_suggestions WHERE id='delete-suggestion'"
    )["count"] == 0
    assert _read_graph_row(
        db,
        "SELECT COUNT(*) AS count FROM note_graph_suggestion_evidence "
        "WHERE suggestion_id='delete-suggestion'"
    )["count"] == 0
    assert _read_graph_row(
        db,
        "SELECT COUNT(*) AS count FROM note_graph_suggestion_operation_receipts "
        "WHERE id='delete-receipt'"
    )["count"] == 0


def _exercise_lifecycle_contract(db: CharactersRAGDB) -> None:
    _exercise_source_lifecycle(db)
    _exercise_target_and_restore_lifecycle(db)
    _exercise_source_and_target_suggestion_state_matrix(db)
    _exercise_sync_and_soft_delete_entry_points(db)
    _exercise_accepting_target_fence(db)
    _exercise_tag_membership_does_not_invalidate(db)
    _exercise_hard_delete_cascades(db)


def _exercise_invalidation_rollback(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    source = "30000000-0000-4000-8000-000000000001"
    target = "30000000-0000-4000-8000-000000000002"
    db.add_note("Rollback source", "original body", note_id=source)
    db.add_note("Rollback target", "target body", note_id=target)
    _seed_run(db, source_id=source, state="succeeded", run_id="run-rollback")
    _seed_related_suggestion(
        db,
        run_id="run-rollback",
        suggestion_id="suggestion-rollback",
        source_id=source,
        target_id=target,
        state="pending",
    )
    original = db.note_graph_suggestion_store.invalidate_for_note_change

    def invalidate_then_fail(*, note_id, conn):
        original(note_id=note_id, conn=conn)
        raise RuntimeError("forced invalidation failure")

    monkeypatch.setattr(
        db.note_graph_suggestion_store,
        "invalidate_for_note_change",
        invalidate_then_fail,
    )
    with pytest.raises(RuntimeError, match="forced invalidation failure"):
        db.update_note(source, {"title": "Changed", "content": "changed"}, expected_version=1)
    with pytest.raises(RuntimeError, match="forced invalidation failure"):
        db.soft_delete_note(source, expected_version=1)

    note = db.get_note_by_id(source, include_deleted=True)
    assert note is not None
    assert (note["title"], note["content"], int(note["version"]), bool(note["deleted"])) == (
        "Rollback source",
        "original body",
        1,
        False,
    )
    run = _read_graph_row(
        db,
        "SELECT state,revision FROM note_graph_suggestion_runs WHERE id='run-rollback'"
    )
    suggestion = _read_graph_row(
        db,
        "SELECT state,revision FROM note_graph_suggestions WHERE id='suggestion-rollback'"
    )
    assert (run["state"], int(run["revision"])) == ("succeeded", 1)
    assert (suggestion["state"], int(suggestion["revision"])) == ("pending", 1)


def test_sqlite_note_lifecycle_invalidates_in_same_product_transactions(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_lifecycle_contract(db)
    finally:
        db.close_all_connections()


def test_postgres_note_lifecycle_invalidates_in_same_product_transactions(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_lifecycle_contract(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_note_and_suggestion_invalidation_roll_back_together(tmp_path, monkeypatch) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_invalidation_rollback(db, monkeypatch)
    finally:
        db.close_all_connections()


def test_postgres_note_and_suggestion_invalidation_roll_back_together(
    tmp_path,
    pg_database_config,
    monkeypatch,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_invalidation_rollback(db, monkeypatch)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_active_run_identity_matches_sqlite_full_tuple(tmp_path, pg_database_config) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    source = "00000000-0000-4000-8000-000000000900"
    try:
        db.add_note("Source identity", "body", note_id=source)
        common = {
            "dataset_id": DATASET_ID,
            "source_note_id": source,
            "source_fingerprint": _note_fingerprint(db, source),
            "provider": "openai",
            "capability_revision": "cap-v1",
            "prompt_contract_version": "prompt-v1",
            "now": NOW,
        }
        first = db.note_graph_suggestion_store.admit_run(
            **common, model="model-a", idempotency_key="postgres-key-a"
        )
        second = db.note_graph_suggestion_store.admit_run(
            **common, model="model-b", idempotency_key="postgres-key-b"
        )
        assert first.run.id != second.run.id
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_durable_publication_and_decision_state_machine(tmp_path, pg_database_config) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    source = "00000000-0000-4000-8000-000000000910"
    target = "00000000-0000-4000-8000-000000000911"
    try:
        db.add_note("Postgres source", "source body", note_id=source)
        db.add_note("Postgres target", "target body", note_id=target)
        source_fingerprint = _note_fingerprint(db, source)
        target_fingerprint = _note_fingerprint(db, target)
        store = db.note_graph_suggestion_store
        admission = store.admit_run(
            dataset_id=DATASET_ID,
            source_note_id=source,
            source_fingerprint=source_fingerprint,
            provider="openai",
            model="model-a",
            capability_revision="cap-v1",
            prompt_contract_version="prompt-v1",
            idempotency_key="postgres-state-machine",
            now=NOW,
        )
        assert store.admit_run(
            dataset_id=DATASET_ID,
            source_note_id=source,
            source_fingerprint=source_fingerprint,
            provider="openai",
            model="model-a",
            capability_revision="cap-v1",
            prompt_contract_version="prompt-v1",
            idempotency_key="postgres-state-machine",
            now=NOW,
        ).disposition == "in_progress"
        queued = store.bind_admitted_run(
            dataset_id=DATASET_ID,
            run_id=admission.run.id,
            expected_state="admitting",
            expected_revision=1,
            job_id="postgres-job",
            completion_token="postgres-completion",
            replay_envelope={"run_id": admission.run.id, "state": "queued"},
            now=NOW,
        )
        running = store.start_run(
            dataset_id=DATASET_ID,
            run_id=queued.id,
            expected_state="queued",
            expected_revision=queued.revision,
            expected_job_id=queued.job_id,
            acquired_completion_token="postgres-worker-lease",
            now=NOW,
        )
        publishing = store.stage_suggestions(
            dataset_id=DATASET_ID,
            run_id=running.id,
            expected_state="running",
            expected_revision=running.revision,
            expected_job_id=running.job_id,
            expected_completion_token=running.expected_completion_token,
            result_digest=f"sha256:{'9' * 64}",
            candidates=(
                {
                    "id": "postgres-suggestion",
                    "kind": "related_note",
                    "target_note_id": target,
                    "target_fingerprint": target_fingerprint,
                    "match_strength": "strong",
                    "rationale": "Bounded rationale",
                    "evidence": (
                        {
                            "side": "source",
                            "ordinal": 0,
                            "note_id": source,
                            "field": "content",
                            "content_fingerprint": source_fingerprint,
                            "start_offset": 0,
                            "end_offset": 6,
                        },
                    ),
                },
            ),
            invalid_item_count=0,
            now=NOW,
        )
        succeeded = store.activate_staged_run(
            dataset_id=DATASET_ID,
            run_id=publishing.id,
            expected_state="publishing",
            expected_revision=publishing.revision,
            observed_job_id=publishing.job_id,
            observed_completion_token=publishing.expected_completion_token,
            observed_result_digest=publishing.result_digest,
            now=NOW,
        )
        assert succeeded.state.value == "succeeded"
        claim = store.claim_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="postgres-suggestion",
            expected_revision=1,
            expected_source_fingerprint=source_fingerprint,
            expected_target_fingerprint=target_fingerprint,
            idempotency_key="postgres-accept",
            now=NOW,
        )
        released = store.release_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="postgres-suggestion",
            decision_receipt_id=claim.suggestion.decision_receipt_id,
            expected_state="accepting",
            expected_revision=claim.suggestion.revision,
            expected_lease_token=claim.suggestion.acceptance_lease_token,
            now=NOW,
        )
        pending = released.suggestion
        assert pending is not None
        rejected = store.reject_suggestion(
            dataset_id=DATASET_ID,
            suggestion_id="postgres-suggestion",
            expected_revision=pending.revision,
            expected_source_fingerprint=source_fingerprint,
            expected_target_fingerprint=target_fingerprint,
            idempotency_key="postgres-reject",
            now=NOW,
        )
        reset = store.reset_rejections(
            dataset_id=DATASET_ID,
            source_note_id=source,
            source_fingerprint=source_fingerprint,
            expected_revision=rejected.rejection_set.revision,
            idempotency_key="postgres-reset",
            now=NOW,
        )
        assert reset.rejection_set.revision == 2
        assert reset.rejection_set.rejection_count == 0
        assert store.cleanup_retention(
            dataset_id=DATASET_ID,
            now=NOW + timedelta(days=31),
            limit=100,
        ) == {"suggestions": 1, "receipts": 0, "runs": 0, "rejection_sets": 0}
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def _admit_for(db: CharactersRAGDB, source: str, key: str, *, model: str = "model-a"):
    return db.note_graph_suggestion_store.admit_run(
        dataset_id=DATASET_ID,
        source_note_id=source,
        source_fingerprint=_note_fingerprint(db, source),
        provider="openai",
        model=model,
        capability_revision="cap-v1",
        prompt_contract_version="prompt-v1",
        idempotency_key=key,
        now=NOW,
    )


def _running_for(db: CharactersRAGDB, source: str, key: str, *, model: str = "model-a"):
    store = db.note_graph_suggestion_store
    admission = _admit_for(db, source, key, model=model)
    queued = store.bind_admitted_run(
        dataset_id=DATASET_ID,
        run_id=admission.run.id,
        expected_state="admitting",
        expected_revision=admission.run.revision,
        job_id=f"job-{key}",
        completion_token=f"completion-{key}",
        replay_envelope={"run_id": admission.run.id, "state": "queued"},
        now=NOW,
    )
    return store.start_run(
        dataset_id=DATASET_ID,
        run_id=queued.id,
        expected_state="queued",
        expected_revision=queued.revision,
        expected_job_id=queued.job_id,
        acquired_completion_token=f"worker-{key}",
        now=NOW,
    )


def _stage_for(
    db: CharactersRAGDB,
    *,
    source: str,
    key: str,
    candidates: tuple[dict[str, object], ...],
    model: str = "model-a",
    digest_char: str = "7",
):
    running = _running_for(db, source, key, model=model)
    return db.note_graph_suggestion_store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=running.id,
        expected_state="running",
        expected_revision=running.revision,
        expected_job_id=running.job_id,
        expected_completion_token=running.expected_completion_token,
        result_digest=f"sha256:{digest_char * 64}",
        candidates=candidates,
        invalid_item_count=0,
        now=NOW,
    )


def _activate(db: CharactersRAGDB, publishing):
    return db.note_graph_suggestion_store.activate_staged_run(
        dataset_id=DATASET_ID,
        run_id=publishing.id,
        expected_state="publishing",
        expected_revision=publishing.revision,
        observed_job_id=publishing.job_id,
        observed_completion_token=publishing.expected_completion_token,
        observed_result_digest=publishing.result_digest,
        now=NOW,
    )


def _publish_related(
    db: CharactersRAGDB,
    *,
    source: str,
    target: str,
    key: str,
    suggestion_id: str,
    model: str = "model-a",
):
    publishing = _stage_for(
        db,
        source=source,
        key=key,
        model=model,
        candidates=(
            {
                "id": suggestion_id,
                "kind": "related_note",
                "target_note_id": target,
                "target_fingerprint": _note_fingerprint(db, target),
                "match_strength": "strong",
                "rationale": "Bounded rationale",
                "evidence": (),
            },
        ),
    )
    return _activate(db, publishing)


def _accepting_snapshot(db: CharactersRAGDB, suggestion_id: str) -> tuple[object, ...]:
    with db.transaction() as conn:
        row = conn.execute(
            "SELECT state,revision,acceptance_lease_token,acceptance_lease_expires_at,"
            "decision_receipt_id FROM note_graph_suggestions WHERE id=?",
            (suggestion_id,),
        ).fetchone()
    assert row is not None
    return tuple(dict(row).values())


def _exercise_accepting_duplicate_activation(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    source = "60000000-0000-4000-8000-000000000001"
    target = "60000000-0000-4000-8000-000000000002"
    other = "60000000-0000-4000-8000-000000000003"
    db.add_note("Accepting source", "body", note_id=source)
    db.add_note("Accepting target", "body", note_id=target)
    db.add_note("Accepting other", "body", note_id=other)

    _publish_related(
        db,
        source=source,
        target=target,
        key="accepting-related-original",
        suggestion_id="accepting-related",
    )
    related_claim = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="accepting-related",
        expected_revision=1,
        expected_source_fingerprint=_note_fingerprint(db, source),
        expected_target_fingerprint=_note_fingerprint(db, target),
        idempotency_key="accepting-related-claim",
        now=NOW,
    )
    assert related_claim.suggestion is not None
    related_before = _accepting_snapshot(db, "accepting-related")
    related_publishing = _stage_for(
        db,
        source=target,
        key="accepting-related-reverse",
        model="model-b",
        digest_char="a",
        candidates=(
            {
                "id": "filtered-related",
                "kind": "related_note",
                "target_note_id": source,
                "target_fingerprint": _note_fingerprint(db, source),
                "match_strength": "strong",
                "rationale": "Canonical reverse duplicate",
                "evidence": (),
            },
            {
                "id": "published-related",
                "kind": "related_note",
                "target_note_id": other,
                "target_fingerprint": _note_fingerprint(db, other),
                "match_strength": "possible",
                "rationale": "Unrelated candidate",
                "evidence": (),
            },
        ),
    )
    related_result = _activate(db, related_publishing)
    assert (related_result.state.value, related_result.suggestion_count) == ("succeeded", 2)
    assert _accepting_snapshot(db, "accepting-related") == related_before
    assert [(row["id"], row["state"]) for row in db.execute_query(
        "SELECT id,state FROM note_graph_suggestions WHERE run_id=? ORDER BY id",
        (related_publishing.id,),
    ).fetchall()] == [
        ("filtered-related", "pending"),
        ("published-related", "pending"),
    ]

    original_tag_publishing = _stage_for(
        db,
        source=source,
        key="accepting-tag-original",
        model="model-c",
        digest_char="b",
        candidates=(
            {
                "id": "accepting-tag",
                "kind": "tag",
                "normalized_tag": "canonical tag",
                "display_tag": "Canonical Tag",
                "keyword_sync_id": None,
                "match_strength": "strong",
                "rationale": "Original tag",
                "evidence": (),
            },
        ),
    )
    _activate(db, original_tag_publishing)
    tag_claim = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="accepting-tag",
        expected_revision=1,
        expected_source_fingerprint=_note_fingerprint(db, source),
        expected_target_fingerprint=None,
        idempotency_key="accepting-tag-claim",
        now=NOW,
    )
    assert tag_claim.suggestion is not None
    tag_before = _accepting_snapshot(db, "accepting-tag")

    keyword_id = db.add_keyword("Legacy Tag")
    keyword = db.get_keyword_by_id(keyword_id)
    assert keyword is not None
    tag_publishing = _stage_for(
        db,
        source=source,
        key="accepting-tag-reresolve",
        model="model-d",
        digest_char="c",
        candidates=(
            {
                "id": "filtered-tag",
                "kind": "tag",
                "normalized_tag": "legacy tag",
                "display_tag": "Legacy Tag",
                "keyword_sync_id": keyword["sync_id"],
                "match_strength": "strong",
                "rationale": "Renamed duplicate",
                "evidence": (),
            },
            {
                "id": "published-tag",
                "kind": "tag",
                "normalized_tag": "independent tag",
                "display_tag": "Independent Tag",
                "keyword_sync_id": None,
                "match_strength": "possible",
                "rationale": "Unrelated candidate",
                "evidence": (),
            },
        ),
    )
    db.rename_keyword(keyword_id, "Canonical Tag", expected_version=1)
    tag_result = _activate(db, tag_publishing)
    assert (tag_result.state.value, tag_result.suggestion_count) == ("succeeded", 2)
    assert _accepting_snapshot(db, "accepting-tag") == tag_before
    assert [(row["id"], row["state"]) for row in db.execute_query(
        "SELECT id,state FROM note_graph_suggestions WHERE run_id=? ORDER BY id",
        (tag_publishing.id,),
    ).fetchall()] == [
        ("filtered-tag", "pending"),
        ("published-tag", "pending"),
    ]


def _exercise_capability_failure_replay(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    capability_source = "70000000-0000-4000-8000-000000000001"
    db.add_note("Capability replay source", "body", note_id=capability_source)

    capability = _admit_for(db, capability_source, "capability-change")
    failed = store.fail_admission(
        dataset_id=DATASET_ID,
        run_id=capability.run.id,
        expected_state="admitting",
        expected_revision=capability.run.revision,
        error_code="notes_graph_capabilities_changed_before_queue",
        guidance_key="retry_generation",
        now=NOW,
    )
    assert failed.error_code == "notes_graph_capabilities_changed_before_queue"
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (failed.id,))
    capability_replay = _admit_for(db, capability_source, "capability-change")
    assert capability_replay.run is None
    assert capability_replay.replay_envelope == _expected_run_envelope(failed)


def _exercise_task5_store_protocol(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    cancel_source = "70000000-0000-4000-8000-000000000002"
    state_source = "70000000-0000-4000-8000-000000000003"
    stale_source = "70000000-0000-4000-8000-000000000004"
    publication_source = "70000000-0000-4000-8000-000000000005"
    publication_target = "70000000-0000-4000-8000-000000000006"
    queued_stale_source = "70000000-0000-4000-8000-000000000007"
    missing_cancel_source = "70000000-0000-4000-8000-000000000008"
    for index, note_id in enumerate(
        (
            cancel_source,
            state_source,
            stale_source,
            publication_source,
            publication_target,
            queued_stale_source,
            missing_cancel_source,
        )
    ):
        db.add_note(f"Protocol note {index}", "body", note_id=note_id)

    running = _running_for(db, cancel_source, "cancel-admit")
    cancellation = store.admit_run_cancellation(
        dataset_id=DATASET_ID,
        run_id=running.id,
        expected_state="running",
        expected_revision=running.revision,
        reason="user_cancelled",
        idempotency_key="cancel-key",
        now=NOW,
    )
    assert cancellation.run is not None
    assert cancellation.run.state.value == "cancelling"
    continuation = store.get_run_cancellation_continuation(
        dataset_id=DATASET_ID,
        operation_id=cancellation.operation_id,
    )
    assert continuation.operation_id == cancellation.operation_id
    with pytest.raises(RuntimeError, match="notes_graph_suggestion_idempotency_mismatch"):
        store.admit_run_cancellation(
            dataset_id=DATASET_ID,
            run_id=running.id,
            expected_state="running",
            expected_revision=running.revision,
            reason="notes_graph_source_changed",
            idempotency_key="cancel-key",
            now=NOW,
        )
    with pytest.raises(RuntimeError, match="notes_graph_run_conflict"):
        store.complete_run_cancellation_receipt(
            dataset_id=DATASET_ID,
            run_id=running.id,
            operation_id=cancellation.operation_id,
            expected_state="cancelling",
            expected_revision=running.revision,
            now=NOW,
        )
    completed = store.complete_run_cancellation_receipt(
        dataset_id=DATASET_ID,
        run_id=running.id,
        operation_id=cancellation.operation_id,
        expected_state="cancelling",
        expected_revision=cancellation.run.revision,
        now=NOW,
    )
    assert completed.replay_envelope == {
        "run_id": running.id,
        "state": "cancelling",
        "revision": cancellation.run.revision,
    }
    cancellation_claim = _claim_maintenance_run(db, running.id)
    cancelled = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=running.id,
        expected_state="cancelling",
        expected_revision=cancellation_claim.revision,
        maintenance_lease_token=cancellation_claim.maintenance_lease_token,
        observation="terminal_succeeded",
        error_code=None,
        guidance_key=None,
        now=NOW,
    )
    assert cancelled.state.value == "cancelled"
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (cancelled.id,))
    cancellation_replay = store.admit_run_cancellation(
        dataset_id=DATASET_ID,
        run_id=running.id,
        expected_state="running",
        expected_revision=running.revision,
        reason="user_cancelled",
        idempotency_key="cancel-key",
        now=NOW,
    )
    assert cancellation_replay.run is None
    assert cancellation_replay.replay_envelope == completed.replay_envelope

    queued_stale_admission = _admit_for(db, queued_stale_source, "queued-stale")
    queued_stale = store.bind_admitted_run(
        dataset_id=DATASET_ID,
        run_id=queued_stale_admission.run.id,
        expected_state="admitting",
        expected_revision=queued_stale_admission.run.revision,
        job_id="job-queued-stale",
        completion_token="completion-queued-stale",
        replay_envelope={"run_id": queued_stale_admission.run.id, "state": "queued"},
        now=NOW,
    )
    assert db.update_note(queued_stale_source, {"content": "changed"}, expected_version=1)
    queued_stale_operation = store.cancellation_operation_id(
        dataset_id=DATASET_ID,
        run_id=queued_stale.id,
        run_revision=queued_stale.revision,
    )
    queued_stale_continuation = store.get_run_cancellation_continuation(
        dataset_id=DATASET_ID,
        operation_id=queued_stale_operation,
    )
    assert queued_stale_continuation.run is not None
    assert queued_stale_continuation.run.state.value == "stale"
    queued_stale_completed = store.complete_run_cancellation_receipt(
        dataset_id=DATASET_ID,
        run_id=queued_stale.id,
        operation_id=queued_stale_operation,
        expected_state="stale",
        expected_revision=queued_stale.revision + 1,
        now=NOW,
    )
    assert queued_stale_completed.replay_envelope == {
        "run_id": queued_stale.id,
        "state": "stale",
        "revision": queued_stale.revision + 1,
    }

    missing_cancel_running = _running_for(db, missing_cancel_source, "missing-cancel")
    missing_cancellation = store.admit_run_cancellation(
        dataset_id=DATASET_ID,
        run_id=missing_cancel_running.id,
        expected_state="running",
        expected_revision=missing_cancel_running.revision,
        reason="user_cancelled",
        idempotency_key="missing-cancel-key",
        now=NOW,
    )
    db.execute_query(
        "DELETE FROM note_graph_suggestion_runs WHERE id=?",
        (missing_cancel_running.id,),
    )
    with pytest.raises(RuntimeError, match="notes_graph_run_cancel_resource_missing"):
        store.admit_run_cancellation(
            dataset_id=DATASET_ID,
            run_id=missing_cancel_running.id,
            expected_state="running",
            expected_revision=missing_cancel_running.revision,
            reason="user_cancelled",
            idempotency_key="missing-cancel-key",
            now=NOW,
        )
    assert missing_cancellation.operation_id

    missing_admitting = _admit_for(db, state_source, "missing-admitting")
    missing_claim = _claim_maintenance_run(db, missing_admitting.run.id)
    missing = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=missing_admitting.run.id,
        expected_state="admitting",
        expected_revision=missing_claim.revision,
        maintenance_lease_token=missing_claim.maintenance_lease_token,
        observation="definitively_missing",
        error_code=None,
        guidance_key=None,
        now=NOW,
    )
    assert (missing.state.value, missing.error_code) == ("failed", "notes_graph_job_missing")

    queued_admission = _admit_for(db, state_source, "cancelled-queued", model="model-queued")
    queued = store.bind_admitted_run(
        dataset_id=DATASET_ID,
        run_id=queued_admission.run.id,
        expected_state="admitting",
        expected_revision=queued_admission.run.revision,
        job_id="job-cancelled-queued",
        completion_token="completion-cancelled-queued",
        replay_envelope={"run_id": queued_admission.run.id, "state": "queued"},
        now=NOW,
    )
    queued_claim = _claim_maintenance_run(db, queued.id)
    queued_cancelled = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=queued.id,
        expected_state="queued",
        expected_revision=queued_claim.revision,
        maintenance_lease_token=queued_claim.maintenance_lease_token,
        observation="terminal_cancelled",
        error_code=None,
        guidance_key=None,
        now=NOW,
    )
    assert queued_cancelled.state.value == "cancelled"

    state_running = _running_for(db, state_source, "state-missing", model="model-running")
    state_claim = _claim_maintenance_run(db, state_running.id)
    state_missing = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=state_running.id,
        expected_state="running",
        expected_revision=state_claim.revision,
        maintenance_lease_token=state_claim.maintenance_lease_token,
        observation="terminal_succeeded",
        error_code=None,
        guidance_key=None,
        now=NOW,
    )
    assert (state_missing.state.value, state_missing.error_code) == (
        "failed",
        "notes_graph_publication_state_missing",
    )

    stale_running = _running_for(db, stale_source, "stale-precedence")
    assert db.update_note(stale_source, {"content": "changed"}, expected_version=1)
    stale_claim = _claim_maintenance_run(db, stale_running.id)
    stale = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=stale_running.id,
        expected_state="cancelling",
        expected_revision=stale_claim.revision,
        maintenance_lease_token=stale_claim.maintenance_lease_token,
        observation="terminal_failed",
        error_code="notes_graph_provider_unavailable",
        guidance_key="retry_generation",
        now=NOW,
    )
    assert (stale.state.value, stale.error_code) == ("stale", "notes_graph_source_changed")

    for suffix, observation, expected_code in (
        ("mismatch", "publication_receipt_mismatch", "notes_graph_publication_receipt_mismatch"),
        ("missing", "publication_receipt_missing", "notes_graph_publication_receipt_missing"),
    ):
        publishing = _stage_for(
            db,
            source=publication_source,
            key=f"publication-{suffix}",
            model=f"model-{suffix}",
            digest_char="d" if suffix == "mismatch" else "e",
            candidates=(
                {
                    "id": f"publication-{suffix}-staged",
                    "kind": "related_note",
                    "target_note_id": publication_target,
                    "target_fingerprint": _note_fingerprint(db, publication_target),
                    "match_strength": "strong",
                    "rationale": "Hidden staged candidate",
                    "evidence": (),
                },
            ),
        )
        publishing_claim = _claim_maintenance_run(db, publishing.id)
        reconciled = store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=publishing.id,
            expected_state="publishing",
            expected_revision=publishing_claim.revision,
            maintenance_lease_token=publishing_claim.maintenance_lease_token,
            observation=observation,
            error_code=None,
            guidance_key=None,
            now=NOW,
        )
        assert (reconciled.state.value, reconciled.error_code) == ("failed", expected_code)
        assert db.execute_query(
            "SELECT COUNT(*) AS count FROM note_graph_suggestions WHERE run_id=?",
            (publishing.id,),
        ).fetchone()["count"] == 0

    invalid = _running_for(db, publication_source, "invalid-reconcile", model="model-invalid")
    invalid_claim = _claim_maintenance_run(db, invalid.id)
    with pytest.raises(ValueError, match="notes_graph_maintenance_contract_invalid"):
        store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=invalid.id,
            expected_state="running",
            expected_revision=invalid_claim.revision,
            maintenance_lease_token=invalid_claim.maintenance_lease_token,
            observation="terminal_failed",
            error_code="provider said private text",
            guidance_key="retry_generation",
            now=NOW,
        )
    with pytest.raises(ValueError, match="notes_graph_maintenance_contract_invalid"):
        store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=invalid.id,
            expected_state="running",
            expected_revision=invalid_claim.revision,
            maintenance_lease_token=invalid_claim.maintenance_lease_token,
            observation="publication_receipt_missing",
            error_code=None,
            guidance_key=None,
            now=NOW,
        )
    unchanged = db.execute_query(
        "SELECT state,revision FROM note_graph_suggestion_runs WHERE id=?",
        (invalid.id,),
    ).fetchone()
    assert (unchanged["state"], int(unchanged["revision"])) == (
        "running",
        invalid_claim.revision,
    )


def _exercise_receipt_cleanup_and_acceptance_fences(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    admission_source = "40000000-0000-4000-8000-000000000001"
    db.add_note("Admission receipt source", "body", note_id=admission_source)
    admission = _admit_for(db, admission_source, "admission-terminal")
    terminal_run = store.fail_admission(
        dataset_id=DATASET_ID,
        run_id=admission.run.id,
        expected_state="admitting",
        expected_revision=admission.run.revision,
        error_code="notes_graph_admission_failed",
        guidance_key="retry_generation",
        now=NOW,
    )
    assert terminal_run.state.value == "failed"
    assert store.cleanup_retention(
        dataset_id=DATASET_ID,
        now=NOW + timedelta(days=31),
        limit=100,
    )["runs"] == 1
    admission_replay = _admit_for(db, admission_source, "admission-terminal")
    assert admission_replay.disposition == "terminal_replay"
    assert admission_replay.run is None
    assert admission_replay.replay_envelope["error_code"] == "notes_graph_admission_failed"
    with pytest.raises(RuntimeError, match="notes_graph_suggestion_idempotency_mismatch"):
        _admit_for(db, admission_source, "admission-terminal", model="model-b")

    missing_source = "40000000-0000-4000-8000-000000000002"
    db.add_note("Missing admission source", "body", note_id=missing_source)
    missing_admission = _admit_for(db, missing_source, "admission-missing")
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (missing_admission.run.id,))
    with pytest.raises(RuntimeError, match="notes_graph_run_admit_resource_missing"):
        _admit_for(db, missing_source, "admission-missing")

    reject_source = "40000000-0000-4000-8000-000000000010"
    reject_target = "40000000-0000-4000-8000-000000000011"
    db.add_note("Reject source", "body", note_id=reject_source)
    db.add_note("Reject target", "body", note_id=reject_target)
    _publish_related(
        db,
        source=reject_source,
        target=reject_target,
        key="reject-publication",
        suggestion_id="reject-cleanup",
    )
    source_fp = _note_fingerprint(db, reject_source)
    target_fp = _note_fingerprint(db, reject_target)
    rejected = store.reject_suggestion(
        dataset_id=DATASET_ID,
        suggestion_id="reject-cleanup",
        expected_revision=1,
        expected_source_fingerprint=source_fp,
        expected_target_fingerprint=target_fp,
        idempotency_key="reject-terminal",
        now=NOW,
    )
    with db.transaction() as conn:
        _scope(db, conn)
        conn.execute("UPDATE notes SET content='obsolete target' WHERE id=?", (reject_target,))
    assert store.cleanup_retention(
        dataset_id=DATASET_ID,
        now=NOW + timedelta(days=31),
        limit=100,
    )["suggestions"] == 1
    reject_replay = store.reject_suggestion(
        dataset_id=DATASET_ID,
        suggestion_id="reject-cleanup",
        expected_revision=1,
        expected_source_fingerprint=source_fp,
        expected_target_fingerprint=target_fp,
        idempotency_key="reject-terminal",
        now=NOW + timedelta(days=31),
    )
    assert reject_replay.disposition == "terminal_replay"
    assert reject_replay.envelope == rejected.envelope
    assert reject_replay.suggestion is None
    with pytest.raises(RuntimeError, match="notes_graph_suggestion_idempotency_mismatch"):
        store.reject_suggestion(
            dataset_id=DATASET_ID,
            suggestion_id="reject-cleanup",
            expected_revision=2,
            expected_source_fingerprint=source_fp,
            expected_target_fingerprint=target_fp,
            idempotency_key="reject-terminal",
            now=NOW + timedelta(days=31),
        )

    decision_source = "40000000-0000-4000-8000-000000000020"
    decision_target = "40000000-0000-4000-8000-000000000021"
    db.add_note("Decision source", "body", note_id=decision_source)
    db.add_note("Decision target", "body", note_id=decision_target)
    _publish_related(
        db,
        source=decision_source,
        target=decision_target,
        key="decision-publication",
        suggestion_id="decision-cleanup",
    )
    decision_source_fp = _note_fingerprint(db, decision_source)
    decision_target_fp = _note_fingerprint(db, decision_target)
    first = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        expected_revision=1,
        expected_source_fingerprint=decision_source_fp,
        expected_target_fingerprint=decision_target_fp,
        idempotency_key="decision-old-key",
        now=NOW,
    )
    released = store.release_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        decision_receipt_id=first.suggestion.decision_receipt_id,
        expected_state="accepting",
        expected_revision=first.suggestion.revision,
        expected_lease_token=first.suggestion.acceptance_lease_token,
        now=NOW + timedelta(minutes=1),
    )
    second = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        expected_revision=3,
        expected_source_fingerprint=decision_source_fp,
        expected_target_fingerprint=decision_target_fp,
        idempotency_key="decision-new-key",
        now=NOW + timedelta(minutes=2),
    )
    old_replay = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        expected_revision=1,
        expected_source_fingerprint=decision_source_fp,
        expected_target_fingerprint=decision_target_fp,
        idempotency_key="decision-old-key",
        now=NOW + timedelta(minutes=2),
    )
    assert old_replay.envelope == released.envelope
    assert old_replay.suggestion is None
    assert second.suggestion.acceptance_lease_token not in str(old_replay.envelope)
    with pytest.raises(RuntimeError, match="notes_graph_receipt_conflict"):
        store.release_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="decision-cleanup",
            decision_receipt_id=first.suggestion.decision_receipt_id,
            expected_state="accepting",
            expected_revision=second.suggestion.revision,
            expected_lease_token=second.suggestion.acceptance_lease_token,
            now=NOW + timedelta(minutes=3),
        )
    released_second = store.release_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        decision_receipt_id=second.suggestion.decision_receipt_id,
        expected_state="accepting",
        expected_revision=second.suggestion.revision,
        expected_lease_token=second.suggestion.acceptance_lease_token,
        now=NOW + timedelta(minutes=3),
    )
    db.execute_query("DELETE FROM note_graph_suggestions WHERE id='decision-cleanup'")
    decision_replay = store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="decision-cleanup",
        expected_revision=3,
        expected_source_fingerprint=decision_source_fp,
        expected_target_fingerprint=decision_target_fp,
        idempotency_key="decision-new-key",
        now=NOW + timedelta(days=31),
    )
    assert decision_replay.envelope == released_second.envelope
    assert decision_replay.suggestion is None
    with pytest.raises(RuntimeError, match="notes_graph_suggestion_idempotency_mismatch"):
        store.claim_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="decision-cleanup",
            expected_revision=4,
            expected_source_fingerprint=decision_source_fp,
            expected_target_fingerprint=decision_target_fp,
            idempotency_key="decision-new-key",
            now=NOW + timedelta(days=31),
        )

    missing_decision_source = "40000000-0000-4000-8000-000000000030"
    missing_decision_target = "40000000-0000-4000-8000-000000000031"
    db.add_note("Missing decision source", "body", note_id=missing_decision_source)
    db.add_note("Missing decision target", "body", note_id=missing_decision_target)
    _publish_related(
        db,
        source=missing_decision_source,
        target=missing_decision_target,
        key="missing-decision-publication",
        suggestion_id="missing-decision",
    )
    missing_source_fp = _note_fingerprint(db, missing_decision_source)
    missing_target_fp = _note_fingerprint(db, missing_decision_target)
    store.claim_acceptance(
        dataset_id=DATASET_ID,
        suggestion_id="missing-decision",
        expected_revision=1,
        expected_source_fingerprint=missing_source_fp,
        expected_target_fingerprint=missing_target_fp,
        idempotency_key="missing-decision-key",
        now=NOW,
    )
    db.execute_query("DELETE FROM note_graph_suggestions WHERE id='missing-decision'")
    with pytest.raises(RuntimeError, match="notes_graph_suggestion_accept_resource_missing"):
        store.claim_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="missing-decision",
            expected_revision=1,
            expected_source_fingerprint=missing_source_fp,
            expected_target_fingerprint=missing_target_fp,
            idempotency_key="missing-decision-key",
            now=NOW,
        )
    with pytest.raises(ValueError, match="notes_graph_cleanup_limit_invalid"):
        store.cleanup_retention(dataset_id=DATASET_ID, now=NOW, limit=101)


def _exercise_reverse_and_tag_activation(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    source = "50000000-0000-4000-8000-000000000001"
    target = "50000000-0000-4000-8000-000000000002"
    db.add_note("Canonical source", "body", note_id=source)
    db.add_note("Canonical target", "body", note_id=target)
    _publish_related(db, source=source, target=target, key="canonical-forward", suggestion_id="forward")
    _publish_related(db, source=target, target=source, key="canonical-reverse", suggestion_id="reverse")
    rows = db.execute_query(
        "SELECT id,state FROM note_graph_suggestions "
        "WHERE id IN ('forward','reverse') ORDER BY id"
    ).fetchall()
    assert [(row["id"], row["state"]) for row in rows] == [
        ("forward", "stale"),
        ("reverse", "pending"),
    ]
    store.reject_suggestion(
        dataset_id=DATASET_ID,
        suggestion_id="reverse",
        expected_revision=1,
        expected_source_fingerprint=_note_fingerprint(db, target),
        expected_target_fingerprint=_note_fingerprint(db, source),
        idempotency_key="canonical-reject",
        now=NOW,
    )
    suppressed = _publish_related(
        db,
        source=source,
        target=target,
        key="canonical-suppressed",
        suggestion_id="suppressed",
        model="model-b",
    )
    assert suppressed.suggestion_count == 0

    keyword_id = db.add_keyword("Research")
    keyword = db.get_keyword_by_id(keyword_id)
    assert keyword is not None
    tag_running = _running_for(db, source, "tag-reresolve", model="model-c")
    tag_publishing = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=tag_running.id,
        expected_state="running",
        expected_revision=tag_running.revision,
        expected_job_id=tag_running.job_id,
        expected_completion_token=tag_running.expected_completion_token,
        result_digest=f"sha256:{'8' * 64}",
        candidates=(
            {
                "id": "renamed-tag",
                "kind": "tag",
                "normalized_tag": "research",
                "display_tag": "Research",
                "keyword_sync_id": keyword["sync_id"],
                "match_strength": "possible",
                "rationale": "Bounded rationale",
                "evidence": (),
            },
        ),
        invalid_item_count=0,
        now=NOW,
    )
    db.rename_keyword(keyword_id, "Deep Research", expected_version=1)
    tag_result = store.activate_staged_run(
        dataset_id=DATASET_ID,
        run_id=tag_publishing.id,
        expected_state="publishing",
        expected_revision=tag_publishing.revision,
        observed_job_id=tag_publishing.job_id,
        observed_completion_token=tag_publishing.expected_completion_token,
        observed_result_digest=tag_publishing.result_digest,
        now=NOW,
    )
    assert tag_result.state.value == "succeeded"
    with db.transaction() as conn:
        renamed_row = conn.execute(
            "SELECT normalized_tag,display_tag FROM note_graph_suggestions WHERE id='renamed-tag'"
        ).fetchone()
    assert (renamed_row["normalized_tag"], renamed_row["display_tag"]) == (
        "deep research",
        "Deep Research",
    )

    deleted_id = db.add_keyword("Disposable")
    deleted = db.get_keyword_by_id(deleted_id)
    assert deleted is not None
    deleted_running = _running_for(db, source, "tag-deleted", model="model-e")
    deleted_publishing = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=deleted_running.id,
        expected_state="running",
        expected_revision=deleted_running.revision,
        expected_job_id=deleted_running.job_id,
        expected_completion_token=deleted_running.expected_completion_token,
        result_digest=f"sha256:{'5' * 64}",
        candidates=(
            {
                "id": "deleted-tag",
                "kind": "tag",
                "normalized_tag": "disposable",
                "display_tag": "Disposable",
                "keyword_sync_id": deleted["sync_id"],
                "match_strength": "possible",
                "rationale": "Bounded rationale",
                "evidence": (),
            },
            {
                "id": "surviving-tag",
                "kind": "tag",
                "normalized_tag": "surviving",
                "display_tag": "Surviving",
                "keyword_sync_id": None,
                "match_strength": "possible",
                "rationale": "Bounded rationale",
                "evidence": (),
            },
        ),
        invalid_item_count=0,
        now=NOW,
    )
    assert db.soft_delete_keyword(deleted_id, expected_version=1)
    deleted_result = store.activate_staged_run(
        dataset_id=DATASET_ID,
        run_id=deleted_publishing.id,
        expected_state="publishing",
        expected_revision=deleted_publishing.revision,
        observed_job_id=deleted_publishing.job_id,
        observed_completion_token=deleted_publishing.expected_completion_token,
        observed_result_digest=deleted_publishing.result_digest,
        now=NOW,
    )
    assert deleted_result.state.value == "succeeded"
    assert deleted_result.suggestion_count == 1
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT id FROM note_graph_suggestions WHERE run_id=? ORDER BY id",
            (deleted_publishing.id,),
        ).fetchall()
    assert [str(row["id"]) for row in rows] == ["surviving-tag"]

    member_id = db.add_keyword("Already Present")
    member = db.get_keyword_by_id(member_id)
    assert member is not None
    assert db.link_note_to_keyword(source, member_id)
    member_running = _running_for(db, source, "tag-membership", model="model-d")
    member_publishing = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=member_running.id,
        expected_state="running",
        expected_revision=member_running.revision,
        expected_job_id=member_running.job_id,
        expected_completion_token=member_running.expected_completion_token,
        result_digest=f"sha256:{'6' * 64}",
        candidates=(
            {
                "id": "present-tag",
                "kind": "tag",
                "normalized_tag": "already present",
                "display_tag": "Already Present",
                "keyword_sync_id": member["sync_id"],
                "match_strength": "possible",
                "rationale": "Bounded rationale",
                "evidence": (),
            },
        ),
        invalid_item_count=0,
        now=NOW,
    )
    member_result = store.activate_staged_run(
        dataset_id=DATASET_ID,
        run_id=member_publishing.id,
        expected_state="publishing",
        expected_revision=member_publishing.revision,
        observed_job_id=member_publishing.job_id,
        observed_completion_token=member_publishing.expected_completion_token,
        observed_result_digest=member_publishing.result_digest,
        now=NOW,
    )
    assert member_result.suggestion_count == 0


def _claim_maintenance_run(
    db: CharactersRAGDB,
    run_id: str,
    *,
    now: datetime = NOW,
):
    claims = db.note_graph_suggestion_store.claim_runs_for_maintenance(
        dataset_id=DATASET_ID,
        limit=100,
        now=now,
    )
    return next(claim for claim in claims if claim.id == run_id)


def _exercise_maintenance_claim_fences(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    run_ids = ("maintenance-a", "maintenance-b", "maintenance-c")
    for index, run_id in enumerate(run_ids, start=1):
        source_id = f"80000000-0000-4000-8000-{index:012d}"
        db.add_note(f"Maintenance {index}", "body", note_id=source_id)
        _seed_run(db, source_id=source_id, state="running", run_id=run_id, job_id=f"job-{run_id}")

    for invalid_limit in (0, -1, 101):
        with pytest.raises(ValueError, match="notes_graph_maintenance_limit_invalid"):
            store.claim_runs_for_maintenance(
                dataset_id=DATASET_ID,
                limit=invalid_limit,
                now=NOW,
            )

    first = store.claim_runs_for_maintenance(dataset_id=DATASET_ID, limit=2, now=NOW)
    assert [claim.id for claim in first] == ["maintenance-a", "maintenance-b"]
    assert all(claim.revision == 2 for claim in first)
    assert all(claim.maintenance_lease_token for claim in first)
    assert all(
        claim.maintenance_lease_expires_at == (NOW + timedelta(minutes=5)).isoformat()
        for claim in first
    )

    competing = store.claim_runs_for_maintenance(dataset_id=DATASET_ID, limit=2, now=NOW)
    assert [claim.id for claim in competing] == ["maintenance-c"]
    assert not ({claim.id for claim in first} & {claim.id for claim in competing})
    claimed_c = competing[0]

    db.execute_query(
        "UPDATE note_graph_suggestion_runs SET expires_at=? WHERE id='maintenance-c'",
        ((NOW - timedelta(days=31)).isoformat(),),
    )
    cleanup = store.cleanup_retention(dataset_id=DATASET_ID, now=NOW, limit=100)
    retained_c = db.execute_query(
        "SELECT state,revision,maintenance_lease_token FROM note_graph_suggestion_runs "
        "WHERE id='maintenance-c'"
    ).fetchone()
    assert cleanup["runs"] == 0
    assert (
        retained_c["state"],
        int(retained_c["revision"]),
        retained_c["maintenance_lease_token"],
    ) == ("running", claimed_c.revision, claimed_c.maintenance_lease_token)

    with pytest.raises(RuntimeError, match="notes_graph_maintenance_lease_conflict"):
        store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=claimed_c.id,
            expected_state="running",
            expected_revision=claimed_c.revision,
            maintenance_lease_token="wrong-token",
            observation="terminal_succeeded",
            error_code=None,
            guidance_key=None,
            now=NOW,
        )
    unchanged_c = db.execute_query(
        "SELECT state,revision,maintenance_lease_token FROM note_graph_suggestion_runs "
        "WHERE id='maintenance-c'"
    ).fetchone()
    assert (
        unchanged_c["state"],
        int(unchanged_c["revision"]),
        unchanged_c["maintenance_lease_token"],
    ) == ("running", claimed_c.revision, claimed_c.maintenance_lease_token)

    released_c = store.release_run_maintenance_lease(
        dataset_id=DATASET_ID,
        run_id=claimed_c.id,
        expected_state="running",
        expected_revision=claimed_c.revision,
        maintenance_lease_token=claimed_c.maintenance_lease_token,
        now=NOW,
    )
    assert released_c.revision == claimed_c.revision + 1
    assert released_c.maintenance_lease_token is None
    assert released_c.maintenance_lease_expires_at is None

    reclaimed_c = store.claim_runs_for_maintenance(dataset_id=DATASET_ID, limit=1, now=NOW)[0]
    assert reclaimed_c.id == "maintenance-c"
    assert reclaimed_c.revision == released_c.revision + 1
    assert reclaimed_c.maintenance_lease_token != claimed_c.maintenance_lease_token

    after_expiry = store.claim_runs_for_maintenance(
        dataset_id=DATASET_ID,
        limit=100,
        now=NOW + timedelta(minutes=5),
    )
    assert [claim.id for claim in after_expiry] == list(run_ids)
    reclaimed = {claim.id: claim for claim in after_expiry}
    assert reclaimed["maintenance-c"].maintenance_lease_token != reclaimed_c.maintenance_lease_token
    with pytest.raises(RuntimeError, match="notes_graph_maintenance_lease_conflict"):
        store.release_run_maintenance_lease(
            dataset_id=DATASET_ID,
            run_id=reclaimed_c.id,
            expected_state="running",
            expected_revision=reclaimed_c.revision,
            maintenance_lease_token=reclaimed_c.maintenance_lease_token,
            now=NOW + timedelta(minutes=5),
        )

    released_a = store.release_run_maintenance_lease(
        dataset_id=DATASET_ID,
        run_id=reclaimed["maintenance-a"].id,
        expected_state="running",
        expected_revision=reclaimed["maintenance-a"].revision,
        maintenance_lease_token=reclaimed["maintenance-a"].maintenance_lease_token,
        now=NOW + timedelta(minutes=5),
    )
    assert (released_a.state.value, released_a.revision) == (
        "running",
        reclaimed["maintenance-a"].revision + 1,
    )

    terminal_b = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=reclaimed["maintenance-b"].id,
        expected_state="running",
        expected_revision=reclaimed["maintenance-b"].revision,
        maintenance_lease_token=reclaimed["maintenance-b"].maintenance_lease_token,
        observation="terminal_succeeded",
        error_code=None,
        guidance_key=None,
        now=NOW + timedelta(minutes=5),
    )
    assert (
        terminal_b.state.value,
        terminal_b.error_code,
        terminal_b.guidance_key,
        terminal_b.maintenance_lease_token,
        terminal_b.maintenance_lease_expires_at,
    ) == ("failed", "notes_graph_publication_state_missing", "retry_generation", None, None)

    source_c = "80000000-0000-4000-8000-000000000003"
    assert db.update_note(source_c, {"content": "changed while claimed"}, expected_version=1)
    cancelled_c = db.execute_query(
        "SELECT state,revision,maintenance_lease_token,maintenance_lease_expires_at "
        "FROM note_graph_suggestion_runs WHERE id='maintenance-c'"
    ).fetchone()
    assert (
        cancelled_c["state"],
        int(cancelled_c["revision"]),
        cancelled_c["maintenance_lease_token"],
        cancelled_c["maintenance_lease_expires_at"],
    ) == ("cancelling", reclaimed["maintenance-c"].revision + 1, None, None)
    cancellation_receipt = db.execute_query(
        "SELECT id,state FROM note_graph_suggestion_operation_receipts "
        "WHERE resource_identity='maintenance-c' AND operation_kind='run_cancel'"
    ).fetchone()
    assert (
        cancellation_receipt["id"],
        cancellation_receipt["state"],
    ) == (
        store.cancellation_operation_id(
            dataset_id=DATASET_ID,
            run_id="maintenance-c",
            run_revision=reclaimed["maintenance-c"].revision,
        ),
        "in_progress",
    )
    with pytest.raises(RuntimeError, match="notes_graph_maintenance_lease_conflict"):
        store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id="maintenance-c",
            expected_state="cancelling",
            expected_revision=int(cancelled_c["revision"]),
            maintenance_lease_token=reclaimed["maintenance-c"].maintenance_lease_token,
            observation="terminal_cancelled",
            error_code=None,
            guidance_key=None,
            now=NOW + timedelta(minutes=5),
        )


def _exercise_operation_specific_error_contracts(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    invalid_source = "81000000-0000-4000-8000-000000000001"
    db.add_note("Invalid admission pairs", "body", note_id=invalid_source)
    invalid_admission = _admit_for(db, invalid_source, "invalid-admission-pairs")
    for error_code, guidance_key in (
        ("notes_graph_publication_receipt_missing", "retry_generation"),
        ("notes_graph_capabilities_changed_before_queue", "contact_administrator"),
        ("provider included private text", "retry_generation"),
    ):
        with pytest.raises(ValueError, match="notes_graph_admission_failure_contract_invalid"):
            store.fail_admission(
                dataset_id=DATASET_ID,
                run_id=invalid_admission.run.id,
                expected_state="admitting",
                expected_revision=invalid_admission.run.revision,
                error_code=error_code,
                guidance_key=guidance_key,
                now=NOW,
            )
        unchanged = db.execute_query(
            "SELECT state,revision FROM note_graph_suggestion_runs WHERE id=?",
            (invalid_admission.run.id,),
        ).fetchone()
        assert (unchanged["state"], int(unchanged["revision"])) == (
            "admitting",
            invalid_admission.run.revision,
        )

    valid_failed = store.fail_admission(
        dataset_id=DATASET_ID,
        run_id=invalid_admission.run.id,
        expected_state="admitting",
        expected_revision=invalid_admission.run.revision,
        error_code="notes_graph_admission_failed",
        guidance_key="retry_generation",
        now=NOW,
    )
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (valid_failed.id,))
    valid_replay = _admit_for(db, invalid_source, "invalid-admission-pairs")
    assert valid_replay.run is None
    assert valid_replay.replay_envelope == _expected_run_envelope(valid_failed)
    capability_source = "81000000-0000-4000-8000-000000000002"
    db.add_note("Capability admission", "body", note_id=capability_source)
    capability = _admit_for(db, capability_source, "round-three-capability")
    capability_failed = store.fail_admission(
        dataset_id=DATASET_ID,
        run_id=capability.run.id,
        expected_state="admitting",
        expected_revision=capability.run.revision,
        error_code="notes_graph_capabilities_changed_before_queue",
        guidance_key="retry_generation",
        now=NOW,
    )
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (capability_failed.id,))
    assert (
        _admit_for(db, capability_source, "round-three-capability").replay_envelope
        == _expected_run_envelope(capability_failed)
    )

    job_missing_source = "81000000-0000-4000-8000-000000000003"
    db.add_note("Missing admission job", "body", note_id=job_missing_source)
    job_missing_admission = _admit_for(db, job_missing_source, "round-three-job-missing")
    job_missing_claim = _claim_maintenance_run(db, job_missing_admission.run.id)
    job_missing = store.reconcile_run_after_job_lookup(
        dataset_id=DATASET_ID,
        run_id=job_missing_claim.id,
        expected_state="admitting",
        expected_revision=job_missing_claim.revision,
        maintenance_lease_token=job_missing_claim.maintenance_lease_token,
        observation="definitively_missing",
        error_code=None,
        guidance_key=None,
        now=NOW,
    )
    assert (job_missing.error_code, job_missing.guidance_key) == (
        "notes_graph_job_missing",
        "retry_generation",
    )
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (job_missing.id,))
    assert (
        _admit_for(db, job_missing_source, "round-three-job-missing").replay_envelope
        == _expected_run_envelope(job_missing)
    )

    worker_pairs = (
        ("notes_graph_capabilities_changed_before_provider", "retry_generation"),
        ("notes_graph_fingerprint_stale", "refresh_note"),
        ("notes_graph_fts_not_ready", "contact_administrator"),
        ("notes_graph_provider_retry_policy_unsupported", "configure_provider"),
        ("notes_graph_provider_unavailable", "retry_generation"),
        ("notes_graph_source_too_large", "refresh_note"),
        ("notes_graph_suggestion_no_valid_items", "retry_generation"),
        ("notes_graph_suggestion_suppression_limit", "refresh_note"),
    )
    for index, (error_code, guidance_key) in enumerate(worker_pairs, start=10):
        source_id = f"81000000-0000-4000-8000-{index:012d}"
        db.add_note(f"Worker failure {index}", "body", note_id=source_id)
        running = _running_for(db, source_id, f"worker-failure-{index}")
        claim = _claim_maintenance_run(db, running.id)
        failed = store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=claim.id,
            expected_state="running",
            expected_revision=claim.revision,
            maintenance_lease_token=claim.maintenance_lease_token,
            observation="terminal_failed",
            error_code=error_code,
            guidance_key=guidance_key,
            now=NOW,
        )
        assert (failed.state.value, failed.error_code, failed.guidance_key) == (
            "failed",
            error_code,
            guidance_key,
        )

    unsafe_source = "81000000-0000-4000-8000-000000000100"
    db.add_note("Unsafe worker pair", "body", note_id=unsafe_source)
    unsafe_running = _running_for(db, unsafe_source, "unsafe-worker-pair")
    unsafe_claim = _claim_maintenance_run(db, unsafe_running.id)
    for error_code, guidance_key in (
        ("notes_graph_provider_unavailable", "contact_administrator"),
        ("notes_graph_publication_receipt_mismatch", "retry_generation"),
        ("private provider output", "retry_generation"),
    ):
        with pytest.raises(ValueError, match="notes_graph_maintenance_contract_invalid"):
            store.reconcile_run_after_job_lookup(
                dataset_id=DATASET_ID,
                run_id=unsafe_claim.id,
                expected_state="running",
                expected_revision=unsafe_claim.revision,
                maintenance_lease_token=unsafe_claim.maintenance_lease_token,
                observation="terminal_failed",
                error_code=error_code,
                guidance_key=guidance_key,
                now=NOW,
            )
        unchanged = db.execute_query(
            "SELECT state,revision,maintenance_lease_token FROM note_graph_suggestion_runs WHERE id=?",
            (unsafe_claim.id,),
        ).fetchone()
        assert (
            unchanged["state"],
            int(unchanged["revision"]),
            unchanged["maintenance_lease_token"],
        ) == (
            "running",
            unsafe_claim.revision,
            unsafe_claim.maintenance_lease_token,
        )
    with pytest.raises(ValueError, match="notes_graph_maintenance_contract_invalid"):
        store.reconcile_run_after_job_lookup(
            dataset_id=DATASET_ID,
            run_id=unsafe_claim.id,
            expected_state="running",
            expected_revision=unsafe_claim.revision,
            maintenance_lease_token=unsafe_claim.maintenance_lease_token,
            observation="publication_receipt_missing",
            error_code=None,
            guidance_key=None,
            now=NOW,
        )

    corrupted_source = "81000000-0000-4000-8000-000000000101"
    db.add_note("Corrupted replay", "body", note_id=corrupted_source)
    corrupted = _admit_for(db, corrupted_source, "corrupted-replay")
    corrupted_failed = store.fail_admission(
        dataset_id=DATASET_ID,
        run_id=corrupted.run.id,
        expected_state="admitting",
        expected_revision=corrupted.run.revision,
        error_code="notes_graph_admission_failed",
        guidance_key="retry_generation",
        now=NOW,
    )
    db.execute_query("DELETE FROM note_graph_suggestion_runs WHERE id=?", (corrupted_failed.id,))
    db.execute_query(
        "UPDATE note_graph_suggestion_operation_receipts SET replay_envelope=? WHERE id=?",
        (
            '{"error_code":"notes_graph_capabilities_changed_before_queue",'
            '"guidance_key":"contact_administrator","run_id":"unsafe","state":"failed"}',
            corrupted.run.admission_receipt_id,
        ),
    )
    with pytest.raises(RuntimeError, match="notes_graph_receipt_envelope_invalid"):
        _admit_for(db, corrupted_source, "corrupted-replay")


def _exercise_review_fix_maintenance_store_contract(db: CharactersRAGDB) -> None:
    store = db.note_graph_suggestion_store
    assert store.list_maintenance_dataset_ids(limit=100) == ()

    admitting_source = "83000000-0000-4000-8000-000000000001"
    publishing_source = "83000000-0000-4000-8000-000000000002"
    expiring_source = "83000000-0000-4000-8000-000000000003"
    cancelling_source = "83000000-0000-4000-8000-000000000004"
    for index, note_id in enumerate(
        (admitting_source, publishing_source, expiring_source, cancelling_source),
        start=1,
    ):
        db.add_note(f"Maintenance review {index}", "body", note_id=note_id)

    admitting = _admit_for(db, admitting_source, "durable-admitting-no-job")
    assert admitting.run is not None and admitting.run.job_id is None
    assert store.list_maintenance_dataset_ids(limit=100) == (DATASET_ID,)

    cancelling_running = _running_for(db, cancelling_source, "maintenance-cancellation")
    cancellation = store.admit_run_cancellation(
        dataset_id=DATASET_ID,
        run_id=cancelling_running.id,
        expected_state="running",
        expected_revision=cancelling_running.revision,
        reason="user_cancelled",
        idempotency_key="maintenance-cancellation-command",
        now=NOW,
    )
    context = store.get_run_cancellation_maintenance_context(
        dataset_id=DATASET_ID,
        run_id=cancelling_running.id,
    )
    assert (context.operation_id, context.state, context.created_at) == (
        cancellation.operation_id,
        "in_progress",
        NOW.isoformat(),
    )
    continuation = store.get_run_cancellation_continuation(
        dataset_id=DATASET_ID,
        operation_id=context.operation_id,
    )
    assert continuation.run is not None and continuation.run.id == cancelling_running.id

    publishing_running = _running_for(db, publishing_source, "leased-publication")
    publishing = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=publishing_running.id,
        expected_state="running",
        expected_revision=publishing_running.revision,
        expected_job_id=publishing_running.job_id,
        expected_completion_token=publishing_running.expected_completion_token,
        result_digest=f"sha256:{'a' * 64}",
        candidates=(),
        invalid_item_count=0,
        now=NOW,
    )
    claimed = _claim_maintenance_run(db, publishing.id)
    with pytest.raises(RuntimeError, match="notes_graph_maintenance_lease_conflict"):
        store.activate_staged_run_from_maintenance(
            dataset_id=DATASET_ID,
            run_id=claimed.id,
            expected_state="publishing",
            expected_revision=claimed.revision,
            maintenance_lease_token="wrong-lease",
            observed_job_id=claimed.job_id,
            observed_completion_token=claimed.expected_completion_token,
            observed_result_digest=claimed.result_digest,
            now=NOW,
        )
    unchanged = store.get_run(dataset_id=DATASET_ID, run_id=claimed.id)
    assert (unchanged.state.value, unchanged.revision, unchanged.maintenance_lease_token) == (
        "publishing",
        claimed.revision,
        claimed.maintenance_lease_token,
    )
    activated = store.activate_staged_run_from_maintenance(
        dataset_id=DATASET_ID,
        run_id=claimed.id,
        expected_state="publishing",
        expected_revision=claimed.revision,
        maintenance_lease_token=claimed.maintenance_lease_token,
        observed_job_id=claimed.job_id,
        observed_completion_token=claimed.expected_completion_token,
        observed_result_digest=claimed.result_digest,
        now=NOW,
    )
    assert (activated.state.value, activated.maintenance_lease_token) == ("succeeded", None)

    expiring_running = _running_for(db, expiring_source, "expired-publication-lease")
    expiring = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=expiring_running.id,
        expected_state="running",
        expected_revision=expiring_running.revision,
        expected_job_id=expiring_running.job_id,
        expected_completion_token=expiring_running.expected_completion_token,
        result_digest=f"sha256:{'b' * 64}",
        candidates=(),
        invalid_item_count=0,
        now=NOW,
    )
    expired_claim = _claim_maintenance_run(db, expiring.id)
    with pytest.raises(RuntimeError, match="notes_graph_maintenance_lease_conflict"):
        store.activate_staged_run_from_maintenance(
            dataset_id=DATASET_ID,
            run_id=expired_claim.id,
            expected_state="publishing",
            expected_revision=expired_claim.revision,
            maintenance_lease_token=expired_claim.maintenance_lease_token,
            observed_job_id=expired_claim.job_id,
            observed_completion_token=expired_claim.expected_completion_token,
            observed_result_digest=expired_claim.result_digest,
            now=NOW + timedelta(minutes=5),
        )
    still_publishing = store.get_run(dataset_id=DATASET_ID, run_id=expired_claim.id)
    assert still_publishing.state.value == "publishing"


def _exercise_worker_completion_token_fences(db: CharactersRAGDB) -> None:
    source = "90000000-0000-4000-8000-000000000001"
    db.add_note("Worker token source", "body", note_id=source)
    store = db.note_graph_suggestion_store
    admission = store.admit_run(
        dataset_id=DATASET_ID,
        source_note_id=source,
        source_fingerprint=_note_fingerprint(db, source),
        provider="openai",
        model="model-a",
        capability_revision="cap-v1",
        prompt_contract_version="prompt-v1",
        idempotency_key="worker-token-fence",
        now=NOW,
    )
    queued = store.bind_admitted_run(
        dataset_id=DATASET_ID,
        run_id=admission.run.id,
        expected_state="admitting",
        expected_revision=admission.run.revision,
        job_id="job-worker-token",
        completion_token="placeholder-worker-token",
        replay_envelope={"run_id": admission.run.id, "state": "queued"},
        now=NOW,
    )
    loaded = store.get_run(dataset_id=DATASET_ID, run_id=queued.id)
    assert loaded == queued
    with pytest.raises(RuntimeError, match="notes_graph_run_not_found"):
        store.get_run(dataset_id=DATASET_ID, run_id="missing-worker-run")

    for overrides in (
        {"expected_job_id": "wrong-job"},
        {"expected_revision": queued.revision + 1},
    ):
        kwargs = {
            "dataset_id": DATASET_ID,
            "run_id": queued.id,
            "expected_state": "queued",
            "expected_revision": queued.revision,
            "expected_job_id": queued.job_id,
            "acquired_completion_token": "lease-worker-token",
            "now": NOW,
        }
        kwargs.update(overrides)
        with pytest.raises(RuntimeError, match="notes_graph_run_conflict"):
            store.start_run(**kwargs)

    for unsafe_token in ("", " ", "unsafe/token"):
        with pytest.raises(ValueError, match="notes_graph_worker_binding_contract_invalid"):
            store.start_run(
                dataset_id=DATASET_ID,
                run_id=queued.id,
                expected_state="queued",
                expected_revision=queued.revision,
                expected_job_id=queued.job_id,
                acquired_completion_token=unsafe_token,
                now=NOW,
            )

    unchanged = db.execute_query(
        "SELECT state,revision,job_id,expected_completion_token FROM note_graph_suggestion_runs "
        "WHERE id=?",
        (queued.id,),
    ).fetchone()
    assert tuple(
        unchanged[column]
        for column in ("state", "revision", "job_id", "expected_completion_token")
    ) == (
        "queued",
        queued.revision,
        "job-worker-token",
        "placeholder-worker-token",
    )

    running = store.start_run(
        dataset_id=DATASET_ID,
        run_id=queued.id,
        expected_state="queued",
        expected_revision=queued.revision,
        expected_job_id="job-worker-token",
        acquired_completion_token="lease-worker-token",
        now=NOW,
    )
    assert running.state.value == "running"
    assert running.job_id == "job-worker-token"
    assert running.expected_completion_token == "lease-worker-token"

    for overrides in (
        {"expected_job_id": "wrong-job"},
        {"expected_completion_token": "stale-lease-token"},
        {"expected_revision": running.revision + 1},
    ):
        kwargs = {
            "dataset_id": DATASET_ID,
            "run_id": running.id,
            "expected_state": "running",
            "expected_revision": running.revision,
            "expected_job_id": running.job_id,
            "expected_completion_token": running.expected_completion_token,
            "result_digest": f"sha256:{'a' * 64}",
            "candidates": (),
            "invalid_item_count": 0,
            "now": NOW,
        }
        kwargs.update(overrides)
        with pytest.raises(RuntimeError, match="notes_graph_run_conflict"):
            store.stage_suggestions(**kwargs)

    assert db.execute_query(
        "SELECT COUNT(*) AS count FROM note_graph_suggestions WHERE run_id=?",
        (running.id,),
    ).fetchone()["count"] == 0
    still_running = db.execute_query(
        "SELECT state,revision,job_id,expected_completion_token FROM note_graph_suggestion_runs "
        "WHERE id=?",
        (running.id,),
    ).fetchone()
    assert tuple(
        still_running[column]
        for column in ("state", "revision", "job_id", "expected_completion_token")
    ) == (
        "running",
        running.revision,
        "job-worker-token",
        "lease-worker-token",
    )

    publishing = store.stage_suggestions(
        dataset_id=DATASET_ID,
        run_id=running.id,
        expected_state="running",
        expected_revision=running.revision,
        expected_job_id="job-worker-token",
        expected_completion_token="lease-worker-token",
        result_digest=f"sha256:{'b' * 64}",
        candidates=(),
        invalid_item_count=0,
        now=NOW,
    )
    assert publishing.state.value == "publishing"
    assert publishing.job_id == "job-worker-token"
    assert publishing.expected_completion_token == "lease-worker-token"


def test_sqlite_fix_round_receipts_identities_tags_and_fences(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_receipt_cleanup_and_acceptance_fences(db)
        _exercise_reverse_and_tag_activation(db)
    finally:
        db.close_all_connections()


def test_postgres_fix_round_receipts_identities_tags_and_fences(tmp_path, pg_database_config) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_receipt_cleanup_and_acceptance_fences(db)
        _exercise_reverse_and_tag_activation(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_activation_preserves_accepting_and_publishes_identity_duplicates(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_accepting_duplicate_activation(db)
    finally:
        db.close_all_connections()


def test_postgres_activation_preserves_accepting_and_publishes_identity_duplicates(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_accepting_duplicate_activation(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_fix_round_two_exposes_closed_task5_store_protocol(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_task5_store_protocol(db)
    finally:
        db.close_all_connections()


def test_postgres_fix_round_two_exposes_closed_task5_store_protocol(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_task5_store_protocol(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_fix_round_two_replays_capability_change_failure_without_run(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_capability_failure_replay(db)
    finally:
        db.close_all_connections()


def test_postgres_fix_round_two_replays_capability_change_failure_without_run(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_capability_failure_replay(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_fix_round_three_claims_and_fences_maintenance(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_maintenance_claim_fences(db)
    finally:
        db.close_all_connections()


def test_postgres_fix_round_three_claims_and_fences_maintenance(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_maintenance_claim_fences(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_fix_round_three_closes_error_guidance_pairs(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_operation_specific_error_contracts(db)
    finally:
        db.close_all_connections()


def test_postgres_fix_round_three_closes_error_guidance_pairs(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_operation_specific_error_contracts(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_worker_completion_token_binding_and_staging_are_fenced(tmp_path) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_worker_completion_token_fences(db)
    finally:
        db.close_all_connections()


def test_postgres_worker_completion_token_binding_and_staging_are_fenced(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_worker_completion_token_fences(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_review_fix_discovers_durable_scopes_and_fences_publication_lease(
    tmp_path,
) -> None:
    db = _new_db(tmp_path)
    try:
        _exercise_review_fix_maintenance_store_contract(db)
    finally:
        db.close_all_connections()


def test_postgres_review_fix_discovers_durable_scopes_and_fences_publication_lease(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    try:
        _exercise_review_fix_maintenance_store_contract(db)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_task7_transaction_guard_finalizer_and_expired_takeover(
    tmp_path,
    pg_database_config,
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = _new_db(tmp_path, backend=backend)
    source = "90000000-0000-4000-8000-000000000701"
    target = "90000000-0000-4000-8000-000000000702"
    takeover_target = "90000000-0000-4000-8000-000000000704"
    try:
        db.add_note("Task 7 source", "body", note_id=source)
        db.add_note("Task 7 target", "body", note_id=target)
        db.add_note("Task 7 takeover target", "body", note_id=takeover_target)
        store = db.note_graph_suggestion_store
        _publish_related(
            db,
            source=source,
            target=target,
            key="task7-pg-finalize-run",
            suggestion_id="task7-pg-finalize",
        )
        finalized_fence = store.claim_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="task7-pg-finalize",
            expected_revision=1,
            expected_source_fingerprint=_note_fingerprint(db, source),
            expected_target_fingerprint=_note_fingerprint(db, target),
            idempotency_key="task7-pg-finalize-key",
            now=NOW,
        ).suggestion
        assert finalized_fence is not None
        accepted_edge_id = "90000000-0000-4000-8000-000000000703"
        with db.transaction() as conn:
            store.guard_acceptance_in_transaction(
                conn=conn,
                fence=finalized_fence,
                now=NOW,
            )
            db.notes_link_store.upsert(
                edge_id=accepted_edge_id,
                payload={
                    "source_note_id": source,
                    "target_note_id": target,
                    "type": "manual",
                    "directed": False,
                    "weight": 1.0,
                    "label": None,
                    "properties": {},
                    "created_at": NOW.isoformat(),
                    "last_modified": NOW.isoformat(),
                    "created_by": "server-origin",
                },
                expected_version=None,
                conn=conn,
            )
            accepted = store.finalize_acceptance_in_transaction(
                conn=conn,
                fence=finalized_fence,
                accepted_resource_identity=accepted_edge_id,
                now=NOW,
            )
        assert accepted.envelope["state"] == "accepted"
        assert db.notes_link_store.get(accepted_edge_id) is not None

        _publish_related(
            db,
            source=source,
            target=takeover_target,
            key="task7-pg-takeover-run",
            suggestion_id="task7-pg-takeover",
            model="model-b",
        )
        old_fence = store.claim_acceptance(
            dataset_id=DATASET_ID,
            suggestion_id="task7-pg-takeover",
            expected_revision=1,
            expected_source_fingerprint=_note_fingerprint(db, source),
            expected_target_fingerprint=_note_fingerprint(db, takeover_target),
            idempotency_key="task7-pg-takeover-key",
            now=NOW,
        ).suggestion
        assert old_fence is not None
        claims = store.claim_expired_acceptances(
            dataset_id=DATASET_ID,
            limit=100,
            now=NOW + timedelta(minutes=5, seconds=1),
        )
        assert [claim.id for claim in claims] == ["task7-pg-takeover"]
        with db.transaction() as conn:
            with pytest.raises(RuntimeError, match="notes_graph_suggestion_conflict"):
                store.guard_acceptance_in_transaction(
                    conn=conn,
                    fence=old_fence,
                    now=NOW + timedelta(minutes=5, seconds=1),
                )
        released = store.resolve_expired_acceptance(
            fence=claims[0],
            accepted_resource_identity=None,
            resolved_keyword_sync_id=None,
            now=NOW + timedelta(minutes=5, seconds=1),
        )
        assert released.envelope["state"] == "pending"
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
