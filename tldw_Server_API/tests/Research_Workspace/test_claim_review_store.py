"""Owner review storage contracts exercised with native cards and real database transactions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Barrier
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import (
    migrated_runtime,  # noqa: F401 -- pytest fixture
)

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

CARD = {
    "id": "table",
    "artifact_type": "data_table",
    "status": "completed",
    "title": "Output",
    "content": "| Output |\n| --- |\n| 13% |\n| 13% |",
    "review_metadata": {"approved": True},
    "version_metadata": {
        "workspaceClient": {
            "schemaVersion": 1,
            "data": {
                "verification": {"verdict": "grounded"},
                "table": {"headers": ["Output"], "rows": [["13%"], ["13%"]]},
            },
        }
    },
}
SCOPE = ("real", "table")
VERSION = "table:v1"
TABLES = ("ledgers", "operations", "runs", "occurrences", "decisions", "candidates")


def _scope(user=101):
    return scoped_context(user_id=user, org_ids=[], team_ids=[], is_admin=False)


def _create(db):
    native = db.workspace_store
    native.upsert_workspace("real", "Research")
    native.add_workspace_source("real", {"id": "s", "media_id": 7, "selected": True})
    native.add_workspace_artifact("real", CARD)


@pytest.fixture(params=["sqlite", "postgres"])
def library(request, tmp_path):
    with _scope():
        backend = request.getfixturevalue("migrated_runtime").backend if request.param == "postgres" else None
        db = CharactersRAGDB(tmp_path / "library.db", "101", backend=backend)
        try:
            _create(db)
            yield db
        finally:
            db.close_all_connections()


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _inputs():
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import Inputs, Source

    return Inputs((Source("s", 1, 7, "media-uuid", "v1", _digest("Output: 13%")),), _digest("policy"))


def _checked(base):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import CheckedRun, Finding, Passage

    return CheckedRun(
        base=base,
        operation_id=str(uuid4()),
        job_uuid=str(uuid4()),
        attempt_id=str(uuid4()),
        completion_digest=_digest("successful completion"),
        inputs=_inputs(),
        parser_version="1",
        verdict="failed",
        expected_units=2,
        findings=(
            Finding(
                "data_table:row:1",
                1,
                "claim-1",
                _digest("Output: 13%"),
                _digest("Output"),
                "verified",
                (Passage("s", 8, 11, _digest("13%")),),
            ),
            Finding("data_table:row:2", 2, "claim-2", _digest("Output: 13%"), _digest("Output"), "refuted"),
        ),
    )


def _run(store):
    base = store.enroll(*SCOPE, VERSION)
    check = _checked(base)
    run_id = store.install(check, current=_inputs())
    head = store.head(*SCOPE)
    assert head.run_id == run_id
    return head, store.occurrences(head, current=_inputs())[0]["occurrence_id"]


def _command():
    return {"operation_id": str(uuid4()), "action": "approve", "expected_review_version": 0, "current": _inputs()}


def test_sqlite_upgrade_preserves_untrusted_card_and_refuses_incomplete_schema(tmp_path, monkeypatch):
    path = tmp_path / "upgrade.db"
    with _scope(), monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 104)
        old = CharactersRAGDB(path, "101")
        try:
            _create(old)
            # The ledger tables do not exist yet, so an edit must not touch them.
            old.workspace_store.update_workspace_artifact(*SCOPE, {"content": "new"}, expected_version=1)
        finally:
            old.close_connection()
    with _scope():
        db = CharactersRAGDB(path, "101")
        try:
            with db.transaction() as conn:
                assert conn.execute("SELECT COUNT(*) FROM workspace_claim_ledgers").fetchone()[0] == 0
                assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
                conn.execute("DROP INDEX workspace_claim_run_history")
        finally:
            db.close_all_connections()
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "101")


def test_only_owner_can_enroll_and_legacy_metadata_grants_nothing(library):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict, ReviewUnavailable

    store = library.workspace_store.claim_reviews
    assert store.head(*SCOPE) is None
    with pytest.raises(ReviewConflict):
        store.enroll(*SCOPE, "table:v0")
    base = store.enroll(*SCOPE, VERSION)
    assert base.revision == 0 and base.run_id is None
    assert base == store.enroll(*SCOPE, VERSION)
    with pytest.raises(ReviewConflict):
        store.decide(base, str(uuid4()), **_command())
    with _scope(202), pytest.raises(ReviewUnavailable):
        store.head(*SCOPE)
    for fields in (
        {"owner_id": "202"},
        {"redaction": {"redacted": True}},
        {"version_metadata": {"workspaceClient": {"templateId": "literature_matrix"}}},
        {"version_metadata": {"workspaceClient": {"removedFromStudio": True}}},
    ):
        key = str(uuid4())
        library.workspace_store.add_workspace_artifact("real", dict(CARD, id=key, **fields))
        with pytest.raises(ReviewUnavailable):
            store.enroll("real", key, key + ":v1")


def test_exact_replay_is_stable_and_decisions_never_change_the_saved_card(library):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
        InvalidReview,
        ReviewConflict,
        ReviewUnavailable,
    )

    native = library.workspace_store
    before = native.get_workspace_artifact(*SCOPE)
    store = native.claim_reviews
    base = store.enroll(*SCOPE, VERSION)
    check = _checked(base)
    run_id = store.install(check, current=_inputs())
    assert store.install(check, current=_inputs()) == run_id
    with pytest.raises(ReviewConflict):
        store.install(replace(check, verdict="grounded"), current=_inputs())
    head = store.head(*SCOPE)
    first, second = store.occurrences(head, current=_inputs())
    occurrence = first["occurrence_id"]
    assert occurrence != second["occurrence_id"]
    with pytest.raises(InvalidReview):
        store.decide(head, second["occurrence_id"], **_command())
    with pytest.raises(InvalidReview):
        store.decide(head, occurrence, **dict(_command(), action="flag", reason=" "))
    command = _command()
    event = store.decide(head, occurrence, **command)
    assert store.decide(head, occurrence, **command) == event
    with pytest.raises(ReviewConflict):
        store.decide(head, occurrence, **dict(command, reason="changed intent"))
    with pytest.raises(ReviewConflict):
        store.decide(head, occurrence, **dict(command, operation_id=check.operation_id))
    with _scope(202), pytest.raises(ReviewUnavailable):
        store.decide(head, occurrence, **command)
    with pytest.raises(ReviewConflict):
        store.decide(head, occurrence, **_command())
    updated = store.head(*SCOPE)
    with pytest.raises(ReviewConflict):
        store.decide(updated, occurrence, **dict(_command(), action="reopen"))
    store.decide(updated, occurrence, **dict(_command(), action="reopen", expected_review_version=1))
    latest = store.head(*SCOPE)
    rows = store.occurrences(latest, current=_inputs())
    assert [(r["action"], r["review_version"]) for r in rows] == [("pending", 2), ("pending", 0)]
    history = store.history(latest, occurrence, current=_inputs())
    assert [(r["actor"], r["action"]) for r in history] == [("101", "approve"), ("101", "reopen")]
    assert history[1]["previous_event_id"] == event
    assert store.decide(head, occurrence, **command) == event
    assert native.get_workspace_artifact(*SCOPE) == before
    assert len(native.list_workspace_artifact_versions(*SCOPE)) == 1


def test_stale_run_source_drift_save_restore_and_recreation(library):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict

    native = library.workspace_store
    store = native.claim_reviews
    head, occurrence = _run(store)
    changed = replace(_inputs(), sources=(replace(_inputs().sources[0], content_digest=_digest("31%")),))
    for inputs in (changed, replace(_inputs(), policy_digest=_digest("new"))):
        with pytest.raises(ReviewConflict):
            store.decide(head, occurrence, **dict(_command(), current=inputs))
    old_check = _checked(head)
    store.decide(head, occurrence, **_command())
    with pytest.raises(ReviewConflict):
        store.install(old_check, current=_inputs())
    latest = store.head(*SCOPE)
    native.delete_workspace_source("real", "s")
    native.add_workspace_source("real", {"id": "s", "media_id": 7, "selected": True})
    with pytest.raises(ReviewConflict):
        store.occurrences(latest, current=_inputs())
    with pytest.raises(ReviewConflict):
        store.decide(store.head(*SCOPE), occurrence, **dict(_command(), action="reopen", expected_review_version=1))
    native.update_workspace_artifact(*SCOPE, {"content": "new"}, expected_version=1)
    native.update_workspace_artifact(*SCOPE, {"content": CARD["content"]}, expected_version=2)
    assert store.head(*SCOPE).run_id is None
    with pytest.raises(ReviewConflict):
        store.decide(latest, occurrence, **_command())
    native.delete_workspace_artifact(*SCOPE)
    native.add_workspace_artifact("real", CARD)
    assert store.enroll(*SCOPE, VERSION).ledger_id != head.ledger_id
    with pytest.raises(ReviewConflict):
        store.install(old_check, current=_inputs())
    with library.transaction() as conn:
        for table in TABLES[1:]:
            assert conn.execute(f"SELECT COUNT(*) AS n FROM workspace_claim_{table}").fetchone()["n"] == 0  # nosec B608


def test_postgres_forces_owner_policy_on_all_tables_and_rejects_missing_policy(request, tmp_path):
    runtime = request.getfixturevalue("migrated_runtime")
    with _scope():
        db = CharactersRAGDB(tmp_path / "pg.db", "101", backend=runtime.backend)
        try:
            _create(db)
            store = db.workspace_store.claim_reviews
            head, occurrence = _run(store)
            store.decide(head, occurrence, **_command())
        finally:
            db.close_connection()
    with _scope(202):
        other = CharactersRAGDB(tmp_path / "other.db", "202", backend=runtime.backend)
        try:
            with other.transaction() as conn:
                for table in TABLES:
                    assert not conn.execute(f"SELECT * FROM workspace_claim_{table}").fetchall()  # nosec B608
        finally:
            other.close_connection()
    with _scope(), runtime.admin.transaction() as conn:
        conn.execute("DROP POLICY workspace_claim_tenant ON workspace_claim_candidates")
    with _scope(), pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(tmp_path / "bad.db", "101", backend=runtime.backend)


def test_decision_rollback_and_independent_writers(library, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict

    store = library.workspace_store.claim_reviews
    head, occurrence = _run(store)
    command = _command()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("failed before head advance")

        patch.setattr(type(store), "_advance", fail)
        with pytest.raises(RuntimeError, match="failed before head advance"):
            store.decide(head, occurrence, **command)
    assert store.head(*SCOPE) == head
    assert not store.history(head, occurrence, current=_inputs())
    second = CharactersRAGDB(
        tmp_path / "library.db", "101", backend=library.backend if library.backend_type.value == "postgresql" else None
    )
    barrier = Barrier(2)

    def write(db, intent):
        with _scope():
            barrier.wait(timeout=30)
            try:
                return db.workspace_store.claim_reviews.decide(head, occurrence, **intent)
            except ReviewConflict:
                return None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(write, (library, second), (command, _command())))
        assert outcomes.count(None) == 1
        latest = store.head(*SCOPE)
        assert latest.revision == head.revision + 1
        assert len(store.history(latest, occurrence, current=_inputs())) == 1
    finally:
        second.close_connection()


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_failed_upgrade_rolls_back_and_can_retry(request, engine, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_claim_review_schema as schema
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    path = tmp_path / "before.db"

    def old_db(patch):
        if backend is None:
            patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 104)
        else:
            patch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 110)
        return CharactersRAGDB(path, "101", backend=backend)

    def fail(*args):
        raise SchemaError("injected review migration failure")

    with _scope(), monkeypatch.context() as patch:
        old = old_db(patch)
        try:
            _create(old)
        finally:
            old.close_connection()
    with _scope(), monkeypatch.context() as patch:
        patch.setattr(schema, "verify_" + engine, fail)
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "101", backend=backend)
    with _scope(), monkeypatch.context() as patch:
        old = old_db(patch)
        try:
            with old.transaction() as conn:
                assert not old.backend.table_exists("workspace_claim_ledgers", connection=conn)
        finally:
            old.close_connection()
    with _scope():
        db = CharactersRAGDB(path, "101", backend=backend)
        try:
            assert db.workspace_store.get_workspace_artifact(*SCOPE)["content"] == CARD["content"]
            with db.transaction() as conn:
                assert not conn.execute("SELECT * FROM workspace_claim_ledgers").fetchall()
        finally:
            db.close_all_connections()


def test_independent_owners_can_reuse_card_and_operation_ids_and_reopen_privately(tmp_path):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewConflict

    command = dict(_command(), action="flag", reason="private note")
    identities = []
    for owner in (101, 202):
        with _scope(owner):
            path = tmp_path / f"{owner}.db"
            db = CharactersRAGDB(path, str(owner))
            try:
                _create(db)
                store = db.workspace_store.claim_reviews
                head, occurrence = _run(store)
                if identities:
                    with pytest.raises(ReviewConflict):
                        store.decide(*identities[0], **command)
                identities.append((head, occurrence))
                event = store.decide(head, occurrence, **command)
            finally:
                db.close_all_connections()
            db = CharactersRAGDB(path, str(owner))
            try:
                store = db.workspace_store.claim_reviews
                assert store.decide(head, occurrence, **command) == event
                (row,) = store.history(store.head(*SCOPE), occurrence, current=_inputs())
                assert (row["actor"], row["reason"]) == (str(owner), "private note")
                assert "private note" not in str(db.workspace_store.list_workspace_artifacts("real"))
            finally:
                db.close_all_connections()
    assert identities[0][0].ledger_id != identities[1][0].ledger_id


def test_soft_delete_revokes_visibility_and_invalidates_outstanding_writes(library):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewUnavailable

    native = library.workspace_store
    store = native.claim_reviews
    head, occurrence = _run(store)
    store.decide(head, occurrence, **_command())
    before = store.head(*SCOPE)
    native.delete_workspace("real", native.get_workspace("real")["version"])
    with pytest.raises(ReviewUnavailable):
        store.history(before, occurrence, current=_inputs())
    with library.transaction() as conn:
        row = conn.execute("SELECT current_run_id, revision FROM workspace_claim_ledgers").fetchone()
        assert row["current_run_id"] is None and row["revision"] > before.revision


def test_inconsistent_or_incomplete_checks_cannot_authorize_approval(library):
    from tldw_Server_API.app.core.Research_Workspace.claim_ledger import (
        InvalidReview,
        ReviewConflict,
        ReviewUnavailable,
    )

    store = library.workspace_store.claim_reviews
    base = store.enroll(*SCOPE, VERSION)
    check = _checked(base)
    first, second = check.findings
    for finding in (
        replace(first, assertion_digest=_digest("31%")),
        replace(first, claim_id=second.claim_id),
        replace(first, evidence=(replace(first.evidence[0], source_id="foreign"),)),
    ):
        with pytest.raises(InvalidReview):
            store.install(replace(check, findings=(finding, second)), current=_inputs())
    with pytest.raises(ReviewConflict):
        store.install(check, current=replace(_inputs(), policy_digest=_digest("other")))
    assert store.head(*SCOPE) == base
    incomplete = replace(
        check,
        findings=(
            replace(first, evidence=()),
            replace(second, issues=("truncated",), status="verified", evidence=first.evidence),
        ),
    )
    store.install(incomplete, current=_inputs())
    latest = store.head(*SCOPE)
    for item in store.occurrences(latest, current=_inputs()):
        with pytest.raises(InvalidReview):
            store.decide(latest, item["occurrence_id"], **_command())
    bad = {"workspaceClient": {"schemaVersion": 1, "data": {"table": {"headers": ["Error rate"], "rows": [["31%"]]}}}}
    library.workspace_store.update_workspace_artifact(*SCOPE, {"version_metadata": bad}, expected_version=1)
    with pytest.raises(ReviewUnavailable):
        store.enroll(*SCOPE, "table:v2")


def test_account_erasure_removes_every_owned_workspace_and_nobody_elses(library):
    """Deleted workspaces and unfinished clones are kept data too, with the private reviews inside them."""
    native = library.workspace_store
    _run(native.claim_reviews)
    native.upsert_workspace("deleted", "Deleted")
    native.delete_workspace("deleted", native.get_workspace("deleted")["version"])
    clone = {"operation_id": "op", "request_fingerprint": "f", "description": None, "workspace_profile": "research"}
    native.reserve_clone_target(workspace_id="staged", name="Staged", **clone)
    native.reserve_clone_target(workspace_id="dropped", name="Dropped", **clone)
    native.discard_clone_target(workspace_id="dropped", operation_id="op")
    owned = ["deleted", "dropped", "real", "staged"]
    postgres = library.backend_type == BackendType.POSTGRESQL
    # PostgreSQL holds many owners. A SQLite file has one, whose older workspaces can carry a device label.
    with _scope(202 if postgres else 101):
        other = CharactersRAGDB(library.db_path, "202" if postgres else "old", backend=library.backend if postgres else None)
        other.workspace_store.upsert_workspace("other", "Other")
    if not postgres:
        owned.insert(2, "other")
    assert native.owned_workspace_ids() == owned

    assert native.erase_owned_workspaces() == owned

    with library.transaction() as conn:
        for table in TABLES:
            assert conn.execute(f"SELECT COUNT(*) AS n FROM workspace_claim_{table}").fetchone()["n"] == 0  # nosec B608
    with _scope(202 if postgres else 101):
        assert [row["id"] for row in other.workspace_store.list_workspaces()] == (["other"] if postgres else [])
        other.close_connection()
    assert native.erase_owned_workspaces() == native.owned_workspace_ids() == []


def _add_chat(db, **scope):
    chat_id = db.add_conversation({"title": "Private title", **scope})
    message_id = db.add_message({"conversation_id": chat_id, "sender": "user", "content": "Private words"})
    if key := db.workspace_store._workspace_sync_id_column():  # PostgreSQL. SQLite logs through triggers.
        for entity, row in (("conversations", chat_id), ("messages", message_id)):
            db.execute_query(
                f"INSERT INTO sync_log(entity, {key}, operation, timestamp, client_id, version, payload) "  # nosec B608
                "VALUES (?, ?, 'create', CURRENT_TIMESTAMP, ?, 1, '{\"content\": \"Private words\"}')",
                (entity, row, db.client_id), commit=True,
            )
    return {chat_id, message_id}


def _logged_chats(db):
    key = db.workspace_store._workspace_sync_id_column() or "entity_id"
    rows = db.execute_query(
        f"SELECT {key} AS ref FROM sync_log WHERE entity IN ('conversations', 'messages') "  # nosec B608
        "AND operation IN ('create', 'update')"
    ).fetchall()
    return {row["ref"] for row in rows}


IN_WORKSPACE = {"scope_type": "workspace", "workspace_id": "real"}


def test_account_erasure_leaves_no_copy_of_workspace_chats_in_the_sync_log(library):
    """Erasing workspaces deletes their chats, so a later chat erasure can no longer find what the log kept."""
    inside, outside = _add_chat(library, **IN_WORKSPACE), _add_chat(library)
    assert _logged_chats(library) == inside | outside

    library.workspace_store.erase_owned_workspaces()

    assert _logged_chats(library) == outside
    assert {row["id"] for row in library.execute_query("SELECT id FROM conversations").fetchall()} < outside


def test_account_erasure_never_deletes_a_late_chat_without_its_log_copies(library, monkeypatch):
    """Someone can still write in another tab. That run fails and can be repeated."""
    native, late = library.workspace_store, []
    first, erase = _add_chat(library, **IN_WORKSPACE), native._erase_workspace_chat

    def erase_then_write(chat_id):
        erase(chat_id)
        if not late:
            late.append(_add_chat(library, **IN_WORKSPACE))

    monkeypatch.setattr(native, "_erase_workspace_chat", erase_then_write)
    with pytest.raises(CharactersRAGDBError, match="workspace_delete_incomplete"):
        native.erase_owned_workspaces()
    assert _logged_chats(library) == late[0] and not late[0] & first
    assert native.owned_workspace_ids() == ["real"]

    assert native.erase_owned_workspaces() == ["real"]
    assert _logged_chats(library) == set()


def test_account_erasure_keeps_a_chat_whose_log_copies_could_not_be_removed(library, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import workspace_store

    chat, stage = _add_chat(library, **IN_WORKSPACE), workspace_store.stage_snapshot_cleanup

    def failing(*args, **kwargs):
        stage(*args, **kwargs)

        def cleanup():
            raise RuntimeError("log unavailable")

        return cleanup

    with monkeypatch.context() as patch:
        patch.setattr(workspace_store, "stage_snapshot_cleanup", failing)
        with pytest.raises(CharactersRAGDBError, match="workspace_delete_incomplete"):
            library.workspace_store.erase_owned_workspaces()
    assert _logged_chats(library) == chat
    assert library.execute_query("SELECT id FROM conversations").fetchone()["id"] in chat

    assert library.workspace_store.erase_owned_workspaces() == ["real"]
    assert _logged_chats(library) == set()


def test_a_rated_chat_can_be_erased_with_its_workspace(library):
    chat = _add_chat(library, **IN_WORKSPACE)
    chat_id = library.execute_query("SELECT id FROM conversations").fetchone()["id"]
    library.execute_query(
        "INSERT INTO conversation_feedback(id, conversation_id, user_notes) VALUES ('f', ?, 'Private note')",
        (chat_id,), commit=True,
    )
    assert chat_id in chat and library.workspace_store.erase_owned_workspaces() == ["real"]
    assert library.execute_query("SELECT id FROM conversation_feedback").fetchall() == []
